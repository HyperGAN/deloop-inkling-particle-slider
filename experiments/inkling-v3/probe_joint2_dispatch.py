"""Experimental Inkling dispatch for a frozen packed MoE, excluded from training.

The hidden and router derivatives both propagate. The forward first gathers
all routes in native (expert, route, token) order. The inverse scatter is a
sequence of K additions in expert order. Repeated hidden-state contributions
are accumulated in reverse expert order in the VJP. Keep each BF16 GEMM at its
native size. Compare every slider gradient with the untouched implementation
on the actual model before drawing any performance conclusion.
"""

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass

import torch
from joint2_expert_groups import GroupedActivation
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from deloop_inkling.native_inkling import BAND


@dataclass(frozen=True)
class RoutePlan:
    selected: torch.Tensor
    sizes: tuple[int, ...]
    tokens: torch.Tensor
    slots: torch.Tensor
    by_expert: torch.Tensor


def plan(indices, experts):
    if indices.ndim != 2 or not indices.numel() or indices.dtype != torch.long:
        raise ValueError("expected nonempty top-k router indices")
    n = indices.shape[0]
    flat = indices.T.flatten()
    counts = torch.zeros(experts, device=indices.device, dtype=torch.int32)
    counts.scatter_add_(0, flat, torch.ones_like(flat, dtype=torch.int32))
    order = flat.argsort(stable=True)
    slots, tokens = order // n, order % n
    # Map (token, increasing expert rank) to a row of the compact projections.
    # topk selects distinct experts at each token.
    inverse = order.argsort().view(-1, n).T
    by_expert = inverse.gather(1, indices.argsort(dim=1)).T.contiguous()
    active = [(i, k) for i, k in enumerate(counts.tolist()) if k]
    selected = torch.tensor(
        [i for i, _ in active], device=indices.device, dtype=torch.long
    )
    return RoutePlan(selected, tuple(k for _, k in active), tokens, slots, by_expert)


def accumulate(values, rows):
    out = values.index_select(0, rows[0])
    for ids in rows[1:]:
        out = out + values.index_select(0, ids)
    return out


class Gather(torch.autograd.Function):
    """The adjoint of disjoint per-expert reads, retaining BF16 addition order."""

    @staticmethod
    def forward(ctx, hidden, tokens, by_expert):
        ctx.save_for_backward(by_expert)
        return hidden.index_select(0, tokens)

    @staticmethod
    def backward(ctx, grad):
        (ordered,) = ctx.saved_tensors
        return accumulate(grad, ordered.flip(0)), None, None


class Combine(torch.autograd.Function):
    """Sum K routes at each token, with the exact inverse permutation for the VJP."""

    @staticmethod
    def forward(ctx, contributions, tokens, by_expert):
        ctx.save_for_backward(tokens)
        return accumulate(contributions, by_expert)

    @staticmethod
    def backward(ctx, grad):
        (tokens,) = ctx.saved_tensors
        return grad.index_select(0, tokens), None, None


def projected(x, projection, table, routing, chunk, transpose=False):
    pieces = x.split(routing.sizes)
    states = []
    for i in range(0, len(pieces), chunk):
        selected = routing.selected[i : i + chunk]
        weights = projection.decode(selected, table, x.dtype)
        if weights.requires_grad:
            raise ValueError("expert weights must be frozen")
        for part, w in zip(pieces[i : i + chunk], weights.unbind(), strict=True):
            states.append(torch.mm(part, w) if transpose else F.linear(part, w))
    return torch.cat(states)


class FrozenProjection(torch.autograd.Function):
    """Apply a frozen linear. Its input VJP needs the weight but no input activation.

    Re-decode the packed weight in backward and multiply on the original
    individual matrices. No dense trainable matrix or model math on CPU.
    """

    @staticmethod
    def forward(ctx, x, projection, table, routing, chunk):
        ctx.payload = projection, table, routing, chunk
        return projected(x, *ctx.payload)

    @staticmethod
    def backward(ctx, grad):
        return projected(grad, *ctx.payload, transpose=True), None, None, None, None


def dispatch(layer, hidden, indices, weights, method, chunk):
    if method not in ("checkpoint", "vjp") or chunk < 1:
        raise ValueError("unsupported expert dispatch")
    routing = plan(indices, layer.num_experts)
    rows = Gather.apply(hidden, routing.tokens, routing.by_expert)

    def linear(x, projection):
        args = x, projection, layer.fp8_values, routing, chunk
        if not torch.is_grad_enabled() or not x.requires_grad:
            return projected(*args)
        if method == "checkpoint":
            return checkpoint(
                projected, *args, use_reentrant=False, preserve_rng_state=False
            )
        return FrozenProjection.apply(*args)

    both = linear(rows, layer.gate_up)
    h = layer.activation(both[:, 0::2], both[:, 1::2])
    up = linear(h, layer.down)
    contributions = up * weights[routing.tokens, routing.slots, None]
    result = Combine.apply(contributions.float(), routing.tokens, routing.by_expert)
    return result.to(hidden.dtype)


class Routed(GroupedActivation):
    def __init__(self, source, method, chunk):
        super().__init__(source)
        self.method = method
        self.chunk = chunk

    def forward(self, hidden, expert_indices, expert_weights):
        if hidden.size(0) == 1 and not torch.is_grad_enabled():
            return self._single_token(hidden, expert_indices, expert_weights)
        return dispatch(
            self, hidden, expert_indices, expert_weights, self.method, self.chunk
        )


@contextmanager
def variant(tower, mode):
    if any(p.requires_grad for p in tower.parameters()):
        raise ValueError("expected a frozen tower")
    method, size = mode.split("-")
    with ExitStack() as stack:
        for i in BAND:
            layer = tower.layers[i].mlp
            previous = layer.experts
            replacement = Routed(previous, method, int(size))
            stack.callback(setattr, layer, "experts", previous)
            layer.experts = replacement
        yield
