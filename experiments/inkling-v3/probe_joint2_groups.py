"""Opt-in, zero-update tests for different resident expert dispatch strategies.

These variants are deliberately kept out of the qualified training path. A
single changed response, gradient or loss rules out an exact replacement.
"""

from contextlib import ExitStack, contextmanager

import torch
from expert_routing import padded, routes_for
from joint2_expert_groups import GroupedActivation, grouped
from torch.utils.checkpoint import checkpoint

from deloop_inkling.native_inkling import BAND


class ProbeExperts(GroupedActivation):
    def __init__(self, source, group_size, method):
        super().__init__(source)
        if method not in ("linear", "padded") or group_size not in (8, 16, 32):
            raise ValueError("unsupported grouped projection")
        self.width = group_size
        self.method = method

    def _apply_chunk(self, hidden, weights, chosen, locations):
        if self.method == "linear":
            return self._project_chunk(hidden, weights, chosen, None, locations)
        up = self.gate_up.decode(chosen, self.fp8_values, hidden.dtype)
        down = self.down.decode(chosen, self.fp8_values, hidden.dtype)
        return padded(hidden, weights, up, down, locations, self.activation)

    def forward(self, hidden, expert_indices, expert_weights):
        if hidden.size(0) == 1 and not torch.is_grad_enabled():
            return self._single_token(hidden, expert_indices, expert_weights)
        with torch.no_grad():
            active, routes = routes_for(expert_indices, self.num_experts)
        y = torch.zeros_like(hidden, dtype=torch.float32)
        selected = torch.tensor(active, dtype=torch.long, device=hidden.device)
        for start in range(0, len(active), self.width):
            loc = tuple(routes[start : start + self.width])
            args = (hidden, expert_weights, selected[start : start + self.width], loc)
            if torch.is_grad_enabled() and (
                hidden.requires_grad or expert_weights.requires_grad
            ):
                contributions = checkpoint(
                    self._apply_chunk,
                    *args,
                    use_reentrant=False,
                    preserve_rng_state=False,
                )
            else:
                contributions = self._apply_chunk(*args)
            for (_, tokens), x in zip(loc, contributions, strict=True):
                y.index_add_(0, tokens, x.float())
        return y.to(hidden.dtype)


@contextmanager
def variant(tower, mode):
    if mode == "stock":
        yield
        return
    if mode == "grouped":
        with grouped(tower):
            yield
        return
    method, number = mode.split("-")
    if any(p.requires_grad for p in tower.parameters()):
        raise ValueError("expected a frozen model")
    with ExitStack() as stack:
        for i in BAND:
            layer = tower.layers[i].mlp
            original = layer.experts
            replacement = ProbeExperts(original, int(number), method)
            stack.callback(setattr, layer, "experts", original)
            layer.experts = replacement
        yield
