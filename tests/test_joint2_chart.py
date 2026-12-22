"""Controls for the attention-only comparison in the published pass matrix."""

import sys
from contextlib import contextmanager
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from test_attention_message_slider import MemoryTower

ROOT = Path(__file__).resolve().parents[1] / "mini"


@contextmanager
def set_depth(model, *, passes, strength):
    assert strength == 0
    prior = model.model.config.loop_num_passes
    model.model.config.loop_num_passes = passes
    try:
        yield
    finally:
        model.model.config.loop_num_passes = prior


@pytest.fixture
def chart(tmp_path, monkeypatch):
    (tmp_path / "plora.py").write_text((ROOT / "plora.py").read_text())
    (tmp_path / "plora.json").write_text("{}")
    monkeypatch.syspath_prepend(str(ROOT))
    monkeypatch.syspath_prepend(str(tmp_path))
    calls = []

    def branch(weights, name, x, a):
        assert "mem.history_basis" not in weights and "mem.message_gains" not in weights
        calls.append((name, a))
        return torch.full_like(x, 0.03 * a)

    stub = SimpleNamespace(
        BAND=range(6, 18), MEMORY="mem", configured=set_depth, _branch=branch
    )
    monkeypatch.setitem(sys.modules, "inkling_deloop", stub)
    monkeypatch.setitem(sys.modules, "two_pass", SimpleNamespace())
    for k in ("plora", "attention_only"):
        monkeypatch.delitem(sys.modules, k, raising=False)
    try:
        yield import_module("attention_only"), calls
    finally:
        for k in ("plora", "attention_only"):
            sys.modules.pop(k, None)


def run(tower, x, depth, corrections=None):
    previous = None
    blocks = x.unsqueeze(-2)
    for step in range(depth):
        h = x
        for i in range(6, 18):
            messages = tower.message_input(*previous, i - 6) if previous else None
            layer = tower.layers[i]
            if corrections is None:
                h = layer(h, blocks, messages)
            else:
                # Separate implementation of the arithmetic, with the native gates untouched.
                if messages is not None:
                    for j, role in enumerate(("q", "k", "v", "mlp")):
                        h = getattr(layer, role + "_message_gate")(h, messages[:, :, j])
                delta = 0.03 * corrections[step]
                q = layer.self_attn.q_proj.linear(h) + delta
                h = h + (layer.self_attn.o_proj.linear(q) + delta)
            if i == 11:
                history = h.unsqueeze(-2)
        previous = history, h
    return h


def clean(tower):
    assert tower.config.loop_num_passes == 1
    assert not any(m._forward_pre_hooks or m._forward_hooks for m in tower.modules())


@pytest.mark.parametrize(
    "depth,values", [(1, (0.5,)), (2, (0.0, 0.75)), (3, (0.5,) * 3)]
)
@torch.no_grad()
def test_only_native_messages_and_matched_strengths(chart, depth, values):
    module, calls = chart
    assert module.STRENGTHS[depth] == values
    tower = MemoryTower().eval()
    model = SimpleNamespace(model=tower)
    x = torch.arange(15).view(1, 3, 5).float() / 10
    plain = run(tower, x, depth)
    manual = run(tower, x, depth, values)
    state = {"mem.message_gains": None, "mem.history_basis": None}
    with module.configured(model, state, [0.0] * depth):
        assert torch.equal(run(tower, x, depth), plain)
    assert not calls
    with module.configured(model, state, values) as count:
        for _ in range(2):
            assert torch.equal(run(tower, x, depth), manual)
    assert count["native"] == 24 * (depth - 1)
    assert calls == [
        (f"projections.layer_{i}_{r}_proj", a)
        for _ in range(2)
        for a in values
        if a
        for i in range(6, 18)
        for r in ("q", "o")
    ]
    clean(tower)


@torch.no_grad()
def test_errors_preserve_native_depth_and_hooks(chart):
    module, _ = chart
    tower = MemoryTower().eval()
    model = SimpleNamespace(model=tower)
    x = torch.ones(1, 3, 5)
    with (
        pytest.raises(ValueError, match="Incomplete"),
        module.configured(model, {}, [0.5] * 3),
    ):
        run(tower, x, 2)
    clean(tower)
    with (
        pytest.raises(ValueError, match="native layer order"),
        module.configured(model, {}, [0.5]),
    ):
        tower.layers[6](x, x.unsqueeze(-2), torch.ones(1, 3, 4, 5))
    clean(tower)
    with (
        pytest.raises(RuntimeError, match="abort"),
        module.configured(model, {}, [0, 0.75]),
    ):
        raise RuntimeError("abort")
    clean(tower)


@pytest.fixture
def comparison(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))

    def check(value, message):
        assert value, message

    schedules = {
        "native-one": [0],
        "native-two": [0, 0],
        "native-three": [0, 0, 0],
        "distilled": [0.5],
        "two": [0, 0.75],
        "three-half": [0.5] * 3,
    }
    monkeypatch.setitem(
        sys.modules,
        "evaluate_mini",
        SimpleNamespace(ev=SimpleNamespace(check=check), SCHEDULES=schedules),
    )
    monkeypatch.delitem(sys.modules, "compare_passes", raising=False)
    try:
        yield import_module("compare_passes")
    finally:
        sys.modules.pop("compare_passes", None)


@pytest.mark.parametrize(
    "requested, resolved",
    [
        ("original", "original"),
        ("attention-only", "attention-only"),
        ("full-plora", "full-plora"),
        ("plora", "attention-only"),
        ("distilled", "full-plora"),
    ],
)
def test_cli_selects_the_named_intervention(
    comparison, monkeypatch, capsys, requested, resolved
):
    tool = comparison
    schedules = {1: (0.5,), 2: (0, 0.75), 3: (0.5, 0.5, 0.5)}
    monkeypatch.setattr(tool, "table", lambda *_: ([], [], {}))
    run = Mock()
    monkeypatch.setattr(tool, "replay", run)
    for depth, values in schedules.items():
        monkeypatch.setattr(
            sys,
            "argv",
            ["compare_passes.py", "--model", requested, "--passes", str(depth)],
        )
        tool.main()
        args = run.call_args.args[0]
        assert args.model == resolved and args.passes == depth
        notice = capsys.readouterr().err
        if requested != resolved:
            assert tool.DISPLAY[resolved] in notice and f"--model {resolved}" in notice
        else:
            assert notice == ""
        original, full, attention = Mock(), Mock(), Mock(STRENGTHS=schedules)
        model, weights = object(), object()
        tool.context(original, full, attention, model, weights, args.model, depth)
        if resolved == "original":
            original.configured.assert_called_once_with(model, passes=depth, strength=0)
        elif resolved == "attention-only":
            attention.configured.assert_called_once_with(model, weights, list(values))
        else:
            full.configured.assert_called_once_with(model, weights, list(values))
        assert sum(m.configured.call_count for m in (original, full, attention)) == 1


def test_feedback_changes_use_paired_correctness(comparison):
    tool = comparison
    # Question 4 is wrong in both columns, even though the choice changes.
    rows = [{} for _ in range(4)]
    for d, (a, b) in enumerate(
        [("BBAD", "AAAB"), ("AAAD", "BBAB"), ("BABD", "ABBB")], 1
    ):
        for row, before, after in zip(rows, a, b, strict=True):
            row[tool.label("attention-only", d)] = before
            row[tool.label("full-plora", d)] = after
    assert tool.feedback_changes(rows, list("AAAA")) == {
        "1": {"fixed": 2, "lost": 0, "net": 2},
        "2": {"fixed": 0, "lost": 2, "net": -2},
        "3": {"fixed": 1, "lost": 1, "net": 0},
    }
    with pytest.raises(ValueError):
        tool.feedback_changes(rows, ["A"])
