"""Tensor operations shared by native routing and the expert dispatch comparison.

These helpers only need PyTorch, so CPU tests can check order and gradients
without importing the optional Inkling host or its CUDA kernels.
"""

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence


def project(hidden, expert_weights, gate_up, down, routes, activation):
    lengths = [int(indices.numel()) for _, indices in routes]
    if (
        not lengths
        or min(lengths) < 1
        or len(lengths) != gate_up.shape[0]
        or len(lengths) != down.shape[0]
    ):
        raise ValueError("incomplete route chunk")
    gates = torch.cat(
        [
            F.linear(hidden[tokens], gate_up[slot])
            for slot, (_, tokens) in enumerate(routes)
        ]
    )
    pooled = activation(gates[:, 0::2], gates[:, 1::2])
    values = pooled.split(lengths)
    return tuple(
        F.linear(x, down[slot]) * expert_weights[tokens, route, None]
        for slot, (x, (route, tokens)) in enumerate(zip(values, routes, strict=True))
    )


def routes_for(indices, n_experts):
    """Return active expert IDs and (route,token) pairs in native lexicographic order."""
    if indices.ndim != 2 or not indices.numel():
        raise ValueError("expected nonempty token and route indices")
    n = indices.shape[0]
    flat = indices.T.flatten()
    counts = torch.zeros(n_experts, dtype=torch.int32, device=indices.device)
    counts.scatter_add_(0, flat, torch.ones_like(flat, dtype=torch.int32))
    stable = torch.argsort(flat, stable=True)
    ids = torch.stack([stable // n, stable % n], dim=1)
    active = [(expert, size) for expert, size in enumerate(counts.tolist()) if size]
    offsets = ids.split([size for _, size in active])
    return [expert for expert, _ in active], [block.unbind(-1) for block in offsets]


def padded(hidden, weights, up, down, routes, activation):
    """A comparison candidate only. A larger batched GEMM may round differently."""
    stack = pad_sequence([hidden[ids] for _, ids in routes], batch_first=True)
    both = torch.bmm(stack, up.transpose(1, 2))
    features = activation(both[..., 0::2], both[..., 1::2])
    projected = torch.bmm(features, down.transpose(1, 2))
    return tuple(
        projected[i, : tokens.numel()] * weights[tokens, slot, None]
        for i, (slot, tokens) in enumerate(routes)
    )
