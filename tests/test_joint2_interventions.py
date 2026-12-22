"""Scoring-only checks on synthetic tensors and option counts."""

import importlib
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def interventions(monkeypatch):
    pytest.importorskip("particle_sliders.joint2_game")
    pytest.importorskip("inkling2_sliders.paired_runtime")
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "experiments/inkling-v3")
    )
    return importlib.import_module("probe_joint2_crossover")


def test_receiver_substitution_is_local_and_always_restores(interventions):
    x = torch.arange(28).reshape(1, 14, 2)
    alternate = x + 50
    original = x.clone()
    bounds = (3, 6, 9)
    for name, indices in {
        "content": range(3, 9),
        "template": [0, 1, 2, 9, 10, 11, 12, 13],
        "decision": [13],
    }.items():
        expected = x.clone()
        expected[:, indices] = alternate[:, indices]
        assert torch.equal(interventions.splice(x, alternate, bounds, name), expected)
    assert torch.equal(original, x)
    layer = torch.nn.Identity()
    slider = SimpleNamespace(projections={interventions.MEMORY: layer})
    with interventions.intervention(slider, lambda v: v + 50, bounds, "content"):
        assert torch.equal(
            layer(x), interventions.splice(x, alternate, bounds, "content")
        )
    assert torch.equal(layer(x), x)
    with (
        pytest.raises(RuntimeError, match="interrupted"),
        interventions.intervention(slider, lambda v: v + 50, bounds, "decision"),
    ):
        layer(x)
        raise RuntimeError("interrupted")
    assert torch.equal(layer(x), x)
    with (
        pytest.raises(ValueError, match="one memory"),
        interventions.intervention(slider, layer.forward, bounds, "identity"),
    ):
        layer(x)
        layer(x)
    assert torch.equal(layer(x), x)


def test_strength_uses_only_complete_validation_accuracy(interventions):
    calibration = importlib.import_module("calibrate_joint2_strength")
    counts = dict.fromkeys(calibration.ALPHAS, 178)
    assert calibration.choose_alpha(counts) == 1.0
    counts[1.125] = 184
    assert calibration.choose_alpha(counts) == 1.125
    counts[0.875] = 184
    assert calibration.choose_alpha(counts) == 0.875
    with pytest.raises(ValueError):
        calibration.choose_alpha({0.5: 178, 1.5: 177})
    with pytest.raises(ValueError):
        calibration.choose_alpha({**counts, 1.0: 248})


def test_decision_replaces_one_distinct_option_per_visit(interventions):
    mixed = importlib.import_module("joint2_mixed")
    locations = importlib.import_module("joint2_content").positions_for_content
    for i in range(36):
        bounds = [33, 41, 74, 79]
        spans = locations(bounds, 113 * i)
        result = mixed.substitute(spans, str(i), bounds[-1])
        assert len(result) == 4
        assert len({x for row in result for x in row}) == 13
        missing = []
        for original, row in zip(spans, result, strict=True):
            assert row[0] == original[0] and row[-1] == 78
            assert set(row[1:-1]) < set(original[1:])
            missing.append(next(j for j in range(1, 4) if original[j] not in row))
        assert sorted(missing[:3]) == [1, 2, 3] and missing[0] == missing[3]
        plan = mixed.planned(
            {
                "bounds": {str(i): bounds},
                "tables": [spans],
                "training_ids": [str(i)],
                "sha256": "original",
            }
        )
        assert plan["tables"] == [list(map(list, result))]
        assert plan["source_table"] == "original"


def test_secondary_gain_scales_all_branches_and_releases_activation(interventions):
    from contextlib import contextmanager

    calibration = importlib.import_module("calibrate_joint2_strength")
    branches = {str(i): SimpleNamespace(multiplier=0.0) for i in range(25)}

    @contextmanager
    def active(gain):
        assert 0 <= gain <= 1
        try:
            for branch in branches.values():
                branch.multiplier = gain
            yield SimpleNamespace(strength=gain)
        finally:
            for branch in branches.values():
                branch.multiplier = 0.0

    proxy = calibration.AlphaReplay(
        SimpleNamespace(projections=branches, scaled=active)
    )
    for gain in calibration.ALPHAS:
        with (
            pytest.raises(RuntimeError, match="interruption"),
            proxy.scaled(gain) as state,
        ):
            assert state.strength == gain
            assert all(x.multiplier == gain for x in branches.values())
            raise RuntimeError("interruption")
        assert all(x.multiplier == 0.0 for x in branches.values())
    with pytest.raises(ValueError, match="grid"), proxy.scaled(2.0):
        pass


def test_diagnosis_distinguishes_decision_prefix_and_history(interventions):
    probe = importlib.import_module("probe_joint2_errors")
    x = torch.arange(28, dtype=torch.float32).reshape(1, 14, 2)
    y = x + 89
    projected = torch.nn.Identity()
    bounds = (2, 6, 10)
    for mode, changed in {
        "learned": [],
        "decision": [13],
        "question": range(2, 6),
        "options": range(6, 10),
        "prefix": range(13),
        "all": range(14),
        "history": [],
        "both": range(14),
    }.items():
        old = x.unsqueeze(-2)
        actual = y.unsqueeze(-2)
        state = SimpleNamespace(history=old, strength=1.0)
        slider = SimpleNamespace(
            projections={probe.MEMORY: projected}, _memory_pass=state
        )
        expected = x.clone()
        expected[:, changed] = y[:, changed]
        with probe.replace(slider, (actual, y), bounds, mode):
            assert torch.equal(projected(x), expected)
            assert state.history is (actual if mode in ("history", "both") else old)
        assert torch.equal(projected(x), x)


def test_optional_reference_in_question_report(interventions):
    study = importlib.import_module("score_joint2_content")
    entry = {
        "items": [
            {"id": "sample", "choice": "A", "gold": "A", "logits": [2, 1, 0, -1]}
        ],
        "correct": 1,
        "total": 1,
    }
    q = {"id": "sample", "answerKey": "1", "choices": {"label": list("1234")}}
    no_control = study.report([q], {"t3": entry, "model": entry})
    assert "paired_vs_fixed" not in no_control["model"]
    prior = study.report([q], {"t3": entry, "model": entry, "fixed": entry})
    assert prior["model"]["paired_vs_fixed"] == prior["model"]["paired"]["fixed"]
