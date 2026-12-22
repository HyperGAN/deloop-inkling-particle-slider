"""An optional Inkling CUDA kernel optimization for resident packed experts.

Keep each expert's two BF16 linear projections in their original shapes.
Group only the independent pointwise SwiGLU evaluations, within a single
native route chunk, without changing any expert selection or accumulation.
"""

from contextlib import ExitStack, contextmanager

import torch
from expert_routing import project
from inkling2_sliders.packed import PackedExperts
from torch import nn

from deloop_inkling.native_inkling import BAND


class GroupedActivation(PackedExperts):
    """Use the original decoder, dispatch, checkpointing, single-token path and weights."""

    def __init__(self, source):
        nn.Module.__init__(self)
        if type(source) is not PackedExperts or not source.resident or source.training:
            raise ValueError("expected frozen resident Inkling experts")
        self.num_experts = source.num_experts
        self.activation = source.activation
        self.resident = True
        self.gate_up = source.gate_up
        self.down = source.down
        self.register_buffer("fp8_values", source.fp8_values, persistent=False)
        self.eval()

    def _project_chunk(self, hidden, expert_weights, selected, cpu_selection, routes):
        gate_up = self.gate_up.decode(selected, self.fp8_values, hidden.dtype)
        down = self.down.decode(selected, self.fp8_values, hidden.dtype)
        return project(hidden, expert_weights, gate_up, down, routes, self.activation)


@contextmanager
def grouped(tower, indices=BAND):
    if torch.is_grad_enabled() and any(p.requires_grad for p in tower.parameters()):
        raise ValueError("grouping needs frozen host weights")
    with ExitStack() as stack:
        for i in indices:
            mlp = tower.layers[i].mlp
            source = mlp.experts
            replacement = GroupedActivation(source)
            stack.callback(setattr, mlp, "experts", source)
            mlp.experts = replacement
        yield
