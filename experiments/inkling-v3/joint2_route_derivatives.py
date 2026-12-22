"""Isolate differences between exact-shape expert matmuls and route reductions.

All variants keep each original frozen projection and activation. They differ
only in the shapes of the reads and reductions that surround these matrices.
These probes run on fixed inputs. They are not part of the trained model.
"""

from contextlib import ExitStack, contextmanager

import probe_joint2_dispatch as dispatch
import torch
from joint2_expert_groups import GroupedActivation

from deloop_inkling.native_inkling import BAND


def calculate(layer, hidden, indices, weights, mode, width=16):
    if mode not in ("aggregate", "individual", "scatter", "separate"):
        raise ValueError("unknown reduction")
    r = dispatch.plan(indices, layer.num_experts)
    if mode in ("individual", "separate"):
        x = torch.cat([hidden[t] for t in r.tokens.split(r.sizes)])
    else:
        x = dispatch.Gather.apply(hidden, r.tokens, r.by_expert)

    def linear(values, projection):
        return dispatch.FrozenProjection.apply(
            values, projection, layer.fp8_values, r, width
        )

    both = linear(x, layer.gate_up)
    live = layer.activation(both[:, 0::2], both[:, 1::2])
    y = linear(live, layer.down)
    if mode in ("scatter", "separate"):
        routed = torch.cat(
            [
                part * weights[t, s, None]
                for part, t, s in zip(
                    y.split(r.sizes),
                    r.tokens.split(r.sizes),
                    r.slots.split(r.sizes),
                    strict=True,
                )
            ]
        )
    else:
        routed = y * weights[r.tokens, r.slots, None]
    combined = dispatch.Combine.apply(routed.float(), r.tokens, r.by_expert)
    return combined.to(hidden.dtype)


class Reordered(GroupedActivation):
    def __init__(self, original, mode, chunk):
        super().__init__(original)
        self.mode = mode
        self.width = chunk

    def forward(self, hidden, expert_indices, expert_weights):
        if hidden.size(0) == 1 and not torch.is_grad_enabled():
            return self._single_token(hidden, expert_indices, expert_weights)
        return calculate(
            self, hidden, expert_indices, expert_weights, self.mode, self.width
        )


@contextmanager
def variant(tower, name):
    method, width = name.split("-")
    if any(p.requires_grad for p in tower.parameters()):
        raise ValueError("requires frozen base")
    with ExitStack() as scopes:
        for j in BAND:
            layer = tower.layers[j].mlp
            source = layer.experts
            scopes.callback(setattr, layer, "experts", source)
            layer.experts = Reordered(source, method, int(width))
        yield
