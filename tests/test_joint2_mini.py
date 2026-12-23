"""Small CPU-only controls for the published PLoRA inference path and study runner."""

import sys
from contextlib import contextmanager
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from test_attention_message_slider import MemoryTower

ROOT = Path(__file__).resolve().parents[1] / "experiments/inkling-v3"
SOURCE = Path(__file__).resolve().parents[1] / "mini"


@contextmanager
def depth(model, *, passes, strength):
    assert strength == 0
    config = model.model.config
    previous = config.loop_num_passes
    config.loop_num_passes = passes
    try:
        yield
    finally:
        config.loop_num_passes = previous


@pytest.fixture
def package(tmp_path, monkeypatch):
    """Import the mini CLI with a synthetic projection and no private weights."""
    for src in ("deloop", "plora", "adaptive"):
        (tmp_path / f"{src}.py").write_text((SOURCE / f"{src}.py").read_text())
    (tmp_path / "plora.json").write_text("{}")
    monkeypatch.syspath_prepend(str(ROOT))
    monkeypatch.syspath_prepend(str(tmp_path))
    fake = SimpleNamespace(
        BAND=range(6, 18),
        MEMORY="mem",
        _branch=lambda _s, _k, x, a: torch.full_like(x, 0.001 * a),
        _predict_memory=lambda _s, h, a: h * (1 + a),
        configured=depth,
    )
    monkeypatch.setitem(sys.modules, "inkling_deloop", fake)
    monkeypatch.setitem(
        sys.modules, "two_pass", SimpleNamespace(_history=lambda _s, h, a: h + a)
    )
    names = ("plora", "adaptive", "deloop", "joint2_three_pass")
    for name in names:
        monkeypatch.delitem(sys.modules, name, raising=False)
    try:
        yield SimpleNamespace(**{k: import_module(k) for k in names})
    finally:
        for name in names:
            sys.modules.pop(name, None)


def test_demo_defaults_and_invalid_settings(package):
    parse = package.deloop.parse
    for flag, strength in [
        ("--original", 0.0),
        ("--plora", 0.5),
        ("--attention-only", 0.5),
        ("--lora", 1.0),
    ]:
        for n in range(1, 4):
            assert parse([flag, "--passes", str(n)]).strengths == (strength,) * n
    assert parse(["--lora"]).strengths == (1.0,)
    assert parse(["--lora", "--passes", "2"]).strengths == (1.0, 1.0)
    assert parse(["--passes", "3", "--lora", "example"]).strengths == (1.0, 1.0, 1.0)
    with pytest.raises(SystemExit):
        parse(["--lora", "--adaptive", "20"])
    with pytest.raises(SystemExit):
        parse(["--lora", "--strengths", "1"])
    assert parse([]).strengths == (0.5,)
    assert parse(["--passes", "2"]).strengths == (0.0, 0.75)
    assert parse(["--passes", "3"]).strengths == (0.0, 0.0, 0.0)
    assert parse(["--adaptive", "20"]).adaptive == 20
    assert parse(["--strengths", "0", "0.75", "0"]).strengths == (0.0, 0.75, 0.0)
    for bad in (
        ["--plora", "--lora"],
        ["--plora", "--adaptive", "20"],
        ["--original", "--plora"],
        ["--original", "--strengths", "0"],
        ["--strengths", "nan"],
        ["--strengths", "inf"],
        ["--strengths", "-1"],
        ["--strengths", "0", "0", "0", "0"],
        ["--strengths", "0", "--passes", "2"],
        ["--question", "missing choices"],
        ["--adaptive", "20", "--prompt", "free"],
        ["--prompt", "free", "--max-new-tokens", "0"],
    ):
        with pytest.raises(SystemExit) as caught:
            parse(bad)
        assert caught.value.code == 2
    for arg in ([True], [], [1.01], [None], "0.5"):
        with pytest.raises(ValueError):
            package.plora.schedule(arg)


def traverse(tower, x, n):
    blocks = x.unsqueeze(-2)
    prior = None
    for _ in range(n):
        h = x
        for i in range(6, 18):
            args = () if prior is None else (tower.message_input(*prior, i - 6),)
            h = tower.layers[i](h, blocks, *args)
            if i == 11:
                history = h.unsqueeze(-2)
        prior = (history, h)
    return h


@pytest.mark.parametrize(
    "schedule",
    [(0,), (0.5,), (0, 0), (0, 0.75), (0, 0, 0), (0.5,) * 3, (0, 0.75, 0), (0, 0, 1)],
)
@torch.no_grad()
def test_study_and_release_match_on_every_traversal(package, schedule):
    model = SimpleNamespace(model=MemoryTower().eval())
    tower = model.model
    x = torch.linspace(-1, 1, 15).view(1, 3, 5)
    state = {"mem.message_gains": torch.linspace(-0.5, 0.5, 12)}
    if schedule[0]:
        state["mem.history_basis"] = True
    n = len(schedule)
    plain = traverse(tower, x, n)
    values = []
    for runner in (package.plora, package.joint2_three_pass):
        with runner.configured(model, state, schedule) as counts:
            assert tower.config.loop_num_passes == n
            first = traverse(tower, x, n)
            assert torch.equal(first, traverse(tower, x, n))
        values.append(first)
        assert torch.equal(first, plain) == (not any(schedule))
        assert counts["layers"] == 24 * n
        assert counts["native"] == 24 * (n - 1)
        assert counts["predictions"] == 2 * bool(schedule[0])
        assert counts["q_o"] == 48 * sum(bool(x) for x in schedule)
        assert tower.config.loop_num_passes == 1
        assert not any(
            m._forward_hooks or m._forward_pre_hooks for m in tower.modules()
        )
    assert torch.equal(*values)


@torch.no_grad()
def test_missing_predictors_and_interruption(package):
    model = SimpleNamespace(model=MemoryTower().eval())
    state = {"mem.message_gains": torch.zeros(12)}
    with (
        pytest.raises(ValueError, match="Both heads"),
        package.plora.configured(model, state, [0.25]),
    ):
        pass
    with (
        pytest.raises(RuntimeError, match="abort"),
        package.plora.configured(model, state, [0, 0.75]),
    ):
        raise RuntimeError("abort")
    with (
        pytest.raises(ValueError, match="Incomplete"),
        package.plora.configured(model, state, [0, 0, 1]),
    ):
        traverse(model.model, torch.ones(1, 3, 5), 2)
    assert model.model.config.loop_num_passes == 1
    assert not any(
        m._forward_hooks or m._forward_pre_hooks for m in model.model.modules()
    )


def test_demo_original_runs_with_no_particle_package(package, monkeypatch, capsys):
    runner = package.deloop
    monkeypatch.setitem(sys.modules, "plora", None)
    monkeypatch.setitem(sys.modules, "standard_lora", None)
    monkeypatch.setattr(sys, "argv", ["deloop.py", "--original", "--passes", "2"])
    base = SimpleNamespace(
        model=SimpleNamespace(config=SimpleNamespace(loop_num_passes=3))
    )
    monkeypatch.setattr(runner.ink, "load_base", lambda *_: (base, None), raising=False)
    monkeypatch.setattr(runner.ink, "LETTERS", "ABCD", raising=False)

    def fake_answer(model, *_):
        assert model is base and model.model.config.loop_num_passes == 2
        return "B", [0, 1, 0, 0]

    monkeypatch.setattr(runner.ink, "answer", fake_answer, raising=False)
    runner.main()
    result = capsys.readouterr().out
    assert "Original" in result and "B. A thermometer" in result
    assert base.model.config.loop_num_passes == 3
