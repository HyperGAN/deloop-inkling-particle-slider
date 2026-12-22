"""Optional accelerated inference through Inkling v3's native frozen tower.

Keep all attention adapters at layers 6 through 17. The only change to the
layers outside the band is the execution of their existing packed experts.
"""

from contextlib import ExitStack, contextmanager

import torch

from .expert_dispatch import _Experts, ordered_experts


@contextmanager
def ordered_prefill(tower):
    """Use under torch.no_grad() on the original 24-layer resident text model."""
    from inkling2_sliders.packed import PackedExperts

    from .native_inkling import BAND

    if torch.is_grad_enabled() or tower.training:
        raise ValueError("ordered_prefill requires explicit no-grad evaluation")
    with ExitStack() as scope:
        scope.enter_context(ordered_experts(tower, chunk=16))
        for i, layer in enumerate(tower.layers):
            if i in BAND:
                continue
            mlp = layer.mlp
            original = mlp.experts
            if (
                type(original) is not PackedExperts
                or not original.resident
                or original.training
                or original.num_experts != 128
                or any(t.requires_grad or not t.is_cuda for t in original.buffers())
            ):
                raise ValueError(
                    f"layer {i} needs original frozen resident packed experts"
                )
            scope.callback(setattr, mlp, "experts", original)
            mlp.experts = _Experts(original, 16)
        yield
