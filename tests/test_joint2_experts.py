"""Keep each routed matmul and its gradients independent during SwiGLU grouping."""

from importlib import import_module
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F


@pytest.mark.parametrize("lengths", [(1,), (4, 1, 3), (1, 5, 1, 4, 3, 2, 5, 1)])
def test_activation_only_grouping_has_exact_route_outputs_and_gradients(
    monkeypatch, lengths
):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "experiments/inkling-v3")
    )
    packed = import_module("expert_routing")
    rng = torch.Generator().manual_seed(18)
    hidden = torch.randn(7, 24, generator=rng, requires_grad=True)
    weights = torch.randn(7, len(lengths), generator=rng, requires_grad=True)
    up = torch.randn(len(lengths), 16, 24, generator=rng)
    down = torch.randn(len(lengths), 24, 8, generator=rng)
    routes = [
        (torch.full((n,), s, dtype=torch.long), torch.randperm(7, generator=rng)[:n])
        for s, n in enumerate(lengths)
    ]

    def act(gate, value):
        return (
            torch.tanh(gate.float())
            * torch.sigmoid(gate.float())
            * torch.tanh(value.float())
        ).to(gate.dtype)

    ref = []
    for i, (route, tokens) in enumerate(routes):
        x = F.linear(hidden[tokens], up[i])
        ref.append(
            F.linear(act(x[:, ::2], x[:, 1::2]), down[i]) * weights[tokens, route, None]
        )
    new = packed.project(hidden, weights, up, down, routes, act)
    assert all(torch.equal(a, b) for a, b in zip(ref, new, strict=True))
    directions = tuple(torch.randn(r.shape, generator=rng) for r in ref)
    old_gradient = torch.autograd.grad(ref, (hidden, weights), directions)
    gradient = torch.autograd.grad(new, (hidden, weights), directions)
    assert all(torch.equal(a, b) for a, b in zip(old_gradient, gradient, strict=True))
    with pytest.raises(ValueError):
        packed.project(hidden, weights, up, down, routes[:-1], act)


@pytest.mark.parametrize(
    "tokens,experts,routes", [(2, 5, 3), (7, 8, 2), (31, 64, 4), (111, 128, 8)]
)
def test_direct_expert_dispatch_preserves_native_order(
    monkeypatch, tokens, experts, routes
):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "experiments/inkling-v3")
    )
    fast = import_module("expert_routing")
    gen = torch.Generator().manual_seed(tokens + experts)
    ids = torch.stack(
        [torch.randperm(experts, generator=gen)[:routes] for _ in range(tokens)]
    )
    selected, rows = fast.routes_for(ids, experts)
    ref = F.one_hot(ids, num_classes=experts).permute(2, 1, 0).nonzero()
    assert selected == ref[:, 0].unique().tolist()
    for i, (slots, indices) in zip(selected, rows, strict=True):
        assert torch.equal(torch.stack((slots, indices), 1), ref[ref[:, 0] == i, 1:])
    assert sum(x.numel() for x, _ in rows) == ids.numel()


def test_padded_linear_shapes_and_derivatives_on_synthetic_rows(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "experiments/inkling-v3")
    )
    probe = import_module("expert_routing")
    rng = torch.Generator().manual_seed(20)
    hidden = torch.randn(6, 10, dtype=torch.float64, requires_grad=True, generator=rng)
    weights = torch.randn(6, 2, dtype=torch.float64, requires_grad=True, generator=rng)
    active, rows = probe.routes_for(
        torch.tensor([[0, 1], [2, 3], [2, 0], [1, 0], [0, 1], [2, 4]]), 5
    )
    gate = torch.randn(len(active), 14, 10, dtype=torch.float64, generator=rng)
    down = torch.randn(len(active), 10, 7, dtype=torch.float64, generator=rng)
    args = hidden, weights, gate, down, rows, lambda a, b: torch.tanh(a) * b
    reference = probe.project(*args)
    candidate = probe.padded(*args)
    torch.testing.assert_close(candidate, reference, rtol=1e-11, atol=1e-11)

    def gradients(outputs):
        return torch.autograd.grad(
            sum(t.square().sum() for t in outputs), (hidden, weights)
        )

    torch.testing.assert_close(
        gradients(candidate), gradients(reference), rtol=1e-11, atol=1e-11
    )
