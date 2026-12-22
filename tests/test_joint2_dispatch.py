"""Synthetic derivative controls on small frozen matrices. No model checkpoint."""

from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F


class Weights:
    def __init__(self, tensor):
        self.data = tensor

    def decode(self, selected, table, dtype):
        assert table is None and self.data.dtype == dtype
        return self.data.index_select(0, selected)


def act(gate, up):
    return (
        torch.tanh(gate.float()) * torch.sigmoid(gate.float()) * torch.tanh(up.float())
    ).to(gate.dtype)


def reference(layer, hidden, indices, weights):
    out = torch.zeros_like(hidden, dtype=torch.float32)
    order = F.one_hot(indices, num_classes=layer.num_experts).permute(2, 1, 0)
    for i, mask in enumerate(order):
        s, t = mask.nonzero(as_tuple=True)
        if len(t):
            a = F.linear(hidden[t], layer.gate_up.data[i])
            h = act(a[:, ::2], a[:, 1::2])
            value = F.linear(h, layer.down.data[i]) * weights[t, s, None]
            out.index_add_(0, t, value.float())
    return out.to(hidden.dtype)


@pytest.mark.parametrize(
    "method",
    ["checkpoint", "vjp", "aggregate", "individual", "scatter", "separate", "resident"],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    "n,k,count,chunk", [(1, 1, 3, 1), (9, 3, 8, 2), (55, 8, 32, 7)]
)
def test_route_and_hidden_first_derivatives(
    monkeypatch, method, dtype, n, k, count, chunk
):
    pytest.importorskip("inkling2_sliders.packed")
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "experiments/inkling-v3")
    )
    if method == "resident":
        from deloop_inkling.expert_dispatch import _dispatch

        def dispatch(layer, hidden, indices, weights, method, chunk):
            return _dispatch(layer, hidden, indices, weights, chunk)
    elif method in ("vjp", "checkpoint"):
        dispatch = import_module("probe_joint2_dispatch").dispatch
    else:
        dispatch = import_module("joint2_route_derivatives").calculate
    r = torch.Generator().manual_seed(180 + n)
    layer = SimpleNamespace(
        gate_up=Weights(torch.randn(count, 24, 16, dtype=dtype, generator=r)),
        down=Weights(torch.randn(count, 16, 12, dtype=dtype, generator=r)),
        num_experts=count,
        fp8_values=None,
        activation=act,
    )
    hidden = torch.randn(n, 16, generator=r, dtype=dtype, requires_grad=True)
    weights = torch.randn(n, k, generator=r, requires_grad=True)
    indices = torch.stack([torch.randperm(count, generator=r)[:k] for _ in range(n)])
    native = reference(layer, hidden, indices, weights)
    trial = dispatch(layer, hidden, indices, weights, method, chunk)
    assert torch.equal(native, trial)
    with torch.no_grad():
        assert torch.equal(
            native, dispatch(layer, hidden, indices, weights, method, chunk)
        )
    for j in range(2):
        dy = torch.randn(n, 16, generator=r, dtype=dtype)

        def grad(y, dy=dy, retain=(j == 0)):
            return torch.autograd.grad(y, (hidden, weights), dy, retain_graph=retain)

        expected = grad(native)
        observed = grad(trial)
        assert torch.equal(expected[1], observed[1])
        assert torch.equal(expected[0], observed[0])


def test_fast_path_is_reversible_and_frozen_only(monkeypatch):
    packed = pytest.importorskip("inkling2_sliders.packed")
    from deloop_inkling.expert_dispatch import ordered_experts

    class Resident(torch.nn.Module):
        resident = True
        num_experts = 128

    monkeypatch.setattr(packed, "PackedExperts", Resident)
    tower = torch.nn.Module()
    tower.layers = torch.nn.ModuleList([torch.nn.Module() for _ in range(24)])
    for layer in tower.layers:
        layer.mlp = torch.nn.Module()
        layer.mlp.experts = Resident()
    tower.eval()
    base = [layer.mlp.experts for layer in tower.layers]
    with pytest.raises(RuntimeError, match="abort"), ordered_experts(tower):
        for j, layer in enumerate(tower.layers):
            assert (layer.mlp.experts is base[j]) == (j < 6 or j >= 18)
        raise RuntimeError("abort")
    assert base == [layer.mlp.experts for layer in tower.layers]
    from deloop_inkling.prefill_dispatch import ordered_prefill

    with pytest.raises(ValueError, match="explicit no-grad"), ordered_prefill(tower):
        pytest.fail("prefill context entered with gradient tracking")
    with torch.no_grad(), ordered_prefill(tower):
        assert all(
            mlp.experts.original is base[i]
            for i, mlp in enumerate(layer.mlp for layer in tower.layers)
        )
    assert base == [layer.mlp.experts for layer in tower.layers]
    base[23].resident = False
    with (
        torch.no_grad(),
        pytest.raises(ValueError, match="layer 23"),
        ordered_prefill(tower),
    ):
        pytest.fail("invalid suffix was accepted")
    assert base == [layer.mlp.experts for layer in tower.layers]
    base[23].resident = True
    base[14].resident = False
    with pytest.raises(ValueError, match="layer 14"), ordered_experts(tower):
        pytest.fail("invalid host entered")
    assert base == [layer.mlp.experts for layer in tower.layers]
    base[14].resident = True
    tower.trainable = torch.nn.Parameter(torch.zeros(1))
    with pytest.raises(ValueError, match="frozen Inkling"), ordered_experts(tower):
        pytest.fail("accepted trainable host")


def test_stage_refuses_changed_qualification(monkeypatch, tmp_path):
    pytest.importorskip("inkling2_sliders.packed")
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "experiments/inkling-v3")
    )
    import json
    from hashlib import sha256

    scoring = import_module("joint2_split_scoring")
    metrics = import_module("fast_joint2_metrics")
    monkeypatch.setattr(metrics, "DEST", tmp_path)
    assert scoring.execution()[0] is scoring.groups.grouped

    def write(folder, name, **data):
        dest = tmp_path / folder / (name + ".json")
        dest.parent.mkdir(exist_ok=True)
        dest.write_text(json.dumps(data))
        return sha256(dest.read_bytes()).hexdigest()

    grad = "ordered-gradients"
    controls = "dispatch-controls"
    host = scoring.digest(Path(scoring.expert_dispatch.__file__))
    h = write(grad, "plan", host=host)
    f = write(grad, "fresh", steps=0)
    g = write(
        grad,
        "report",
        plan=h,
        fresh=f,
        exact=["ordered-16"],
        step=112,
        optimizer_updates=0,
    )
    q = scoring.digest(Path(scoring.__file__).with_name("qualify_joint2_dispatch.py"))
    p = write(controls, "plan", variant="ordered-16", probe=g, source=q)
    write(
        controls,
        "report",
        exact_pairs=878,
        native_and_896_pairs=24,
        timed_pairs=64,
        candidate="ordered-16",
        plan=p,
        optimizer_updates=0,
        paired_ratio={"grouped": 2},
    )
    assert scoring.execution()[0] is scoring.expert_dispatch.ordered_experts
    write(grad, "fresh", steps=1)
    with pytest.raises(ValueError, match="unverified"):
        scoring.execution()
