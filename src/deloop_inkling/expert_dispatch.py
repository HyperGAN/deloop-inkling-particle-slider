"""Opt-in dispatch for Inkling-v3's frozen, resident packed experts.

Only the bookkeeping around the original BF16 matrix multiplications changes.
Both the hidden-state and router derivatives are required. Keep this context
active for the full lifetime of a *new* training engine, including construction
and any checkpoint loading, so the engine fingerprints the actual host classes.
"""

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class _Routes:
    experts: torch.Tensor
    lengths: tuple[int, ...]
    tokens: torch.Tensor
    slots: torch.Tensor
    inverse: torch.Tensor
    by_expert: torch.Tensor


def _routes(ids, num_experts):
    # The native dispatch reads one-hot(ids).permute(2,1,0).nonzero().
    # Sort the route-major positions stably to retain that lexicographic order.
    n, _ = ids.shape
    flat = ids.T.flatten()
    sizes = torch.zeros(num_experts, device=ids.device, dtype=torch.int32)
    sizes.scatter_add_(0, flat, torch.ones_like(flat, dtype=torch.int32))
    order = flat.argsort(stable=True)
    inverse = order.argsort().view(-1, n).T.contiguous()
    # Each token has distinct expert IDs from topk. Precompute the exact order
    # of its additions, separately from the order in which GEMMs are launched.
    by_expert = inverse.gather(1, ids.argsort(dim=1)).T.contiguous()
    active = [(i, size) for i, size in enumerate(sizes.tolist()) if size]
    selected = torch.tensor([i for i, _ in active], dtype=torch.long, device=ids.device)
    return _Routes(
        selected,
        tuple(size for _, size in active),
        order % n,
        order // n,
        inverse,
        by_expert,
    )


def _ordered_sum(values, rows):
    # Stock index_add_ adds one contribution at a time. A parallel reduction
    # along the top-k axis would allow a different BF16 rounding order.
    items = rows.unbind()
    total = values.index_select(0, items[0])
    for index in items[1:]:
        total = total + values.index_select(0, index)
    return total


class _ReadHidden(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, routes):
        ctx.routes = routes
        return hidden.index_select(0, routes.tokens)

    @staticmethod
    def backward(ctx, grad):
        # The original separate expert reads backpropagate in reverse order.
        return _ordered_sum(grad, ctx.routes.by_expert.flip(0)), None


def _project(values, frozen, table, routes, chunk, *, transpose):
    pieces = values.split(routes.lengths)
    out = []
    for start in range(0, len(pieces), chunk):
        ids = routes.experts[start : start + chunk]
        decoded = frozen.decode(ids, table, values.dtype)
        inputs = pieces[start : start + chunk]
        for x, w in zip(inputs, decoded.unbind(), strict=True):
            out.append(x.mm(w) if transpose else F.linear(x, w))
    return torch.cat(out)


class _FrozenLinear(torch.autograd.Function):
    """Keep the packed weights. Re-decode for the input derivative dY @ W."""

    @staticmethod
    def forward(ctx, x, projection, table, routes, chunk):
        ctx.data_for_backward = projection, table, routes, chunk
        return _project(x, *ctx.data_for_backward, transpose=False)

    @staticmethod
    def backward(ctx, grad):
        dx = _project(grad, *ctx.data_for_backward, transpose=True)
        return dx, None, None, None, None


class _Combine(torch.autograd.Function):
    @staticmethod
    def forward(ctx, values, weights, routes):
        gains = weights[routes.tokens, routes.slots, None]
        ctx.save_for_backward(values, gains)
        ctx.routes = routes
        return _ordered_sum(values * gains, routes.by_expert)

    @staticmethod
    def backward(ctx, grad):
        values, gains = ctx.saved_tensors
        routes = ctx.routes
        dy = grad.index_select(0, routes.tokens)
        dx = (dy * gains).to(values.dtype)
        # Preserve the native per-expert reduction shape. One sum across
        # the concatenation can change the CUDA reduction tree for a row.
        products = (dy * values).split(routes.lengths)
        dw = torch.cat([part.sum(1) for part in products])
        return dx, dw[routes.inverse], None


def _dispatch(layer, hidden, indices, weights, chunk):
    routes = _routes(indices, layer.num_experts)
    gathered = _ReadHidden.apply(hidden, routes)
    both = _FrozenLinear.apply(gathered, layer.gate_up, layer.fp8_values, routes, chunk)
    active = layer.activation(both[:, 0::2], both[:, 1::2])
    out = _FrozenLinear.apply(active, layer.down, layer.fp8_values, routes, chunk)
    return _Combine.apply(out, weights, routes).to(hidden.dtype)


class _Experts(nn.Module):
    def __init__(self, source, chunk):
        super().__init__()
        self.original = source
        self.chunk = chunk
        self.eval()

    def extra_repr(self):
        return f"chunk={self.chunk}"

    def forward(self, hidden, expert_indices, expert_weights):
        if hidden.size(0) == 1 and not torch.is_grad_enabled():
            return self.original(hidden, expert_indices, expert_weights)
        if (
            self.training
            or self.original.training
            or hidden.dtype != torch.bfloat16
            or hidden.ndim != 2
            or hidden.shape[1] != 2304
            or not hidden.size(0)
            or expert_indices.dtype != torch.long
            or expert_weights.dtype != torch.float32
            or expert_weights.shape != expert_indices.shape
            or expert_weights.shape != (hidden.shape[0], 8)
            or not hidden.is_cuda
            or expert_weights.device != hidden.device
            or expert_indices.device != hidden.device
            or torch.is_autocast_enabled("cuda")
        ):
            raise ValueError(
                "requires Inkling v3 CUDA BF16 states, FP32 routes and no autocast"
            )
        return _dispatch(
            self.original, hidden, expert_indices, expert_weights, self.chunk
        )


@contextmanager
def ordered_experts(tower, *, chunk=16):
    """Use a reversible fast path for the 12 frozen GPU-resident loop layers."""
    from inkling2_sliders.packed import PackedExperts

    from .native_inkling import BAND

    if (
        len(tower.layers) != 24
        or chunk not in (8, 16, 32)
        or any(p.requires_grad for p in tower.parameters())
    ):
        raise ValueError("requires frozen Inkling v3 and a supported decode group")
    with ExitStack() as scope:
        for i in BAND:
            mlp = tower.layers[i].mlp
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
            mlp.experts = _Experts(original, chunk)
        yield
