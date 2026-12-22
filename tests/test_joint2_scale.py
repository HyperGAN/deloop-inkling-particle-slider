"""Checks for the scale-up protocol and the durable post-step boundary."""

from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def design(monkeypatch):
    pytest.importorskip("particle_sliders.joint2_game")
    pytest.importorskip("inkling2_sliders.paired_runtime")
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "experiments/inkling-v3")
    )
    return import_module("joint2_scale")


def test_locked_shared_alpha_never_uses_a_hidden_diagnostic(design):
    counts = dict.fromkeys(design.ALPHAS, 155)
    assert len(counts) == 18 and min(counts) == 0.0 and max(counts) == 1.5
    assert design.select(counts) == 0.5
    counts[0.0] = 161
    assert design.select(counts) == 0.0
    counts[0.4375] = counts[0.5625] = 164
    assert design.select(counts) == 0.4375
    for bad in (-1, 248, False, 199.1):
        with pytest.raises(ValueError):
            design.select({**counts, 0.5: bad})
    del counts[1.0]
    with pytest.raises(ValueError):
        design.select(counts)


def test_two_complete_visits_and_no_third(design):
    records = [
        {"ids": tuple(range(64)), "offset": i, "question_id": str(i)}
        for i in range(1792)
    ]
    tables = [design.position_table(64, i)[:2] for i in range(1792)]
    table = {
        "ids": [x["question_id"] for x in records],
        "bounds": [[64]] * 1792,
        "tables": tables,
        "sha256": design.table_hash(tables),
    }
    fake = SimpleNamespace(
        device="cpu",
        model=SimpleNamespace(
            model=SimpleNamespace(message_input=SimpleNamespace(norm=None))
        ),
    )
    provider = design.ScaleCorpus(records, "pool", "memory", fake, table)
    assert (
        provider.identity()["visits"] == 2
        and provider.identity()["position_policy"] == design.POLICY
    )
    for step, visit in ((0, 0), (895, 0), (896, 1), (1791, 1)):
        game = SimpleNamespace(
            completed_steps=step, provider=provider, sampling="balanced", batch_size=2
        )
        provider.begin_update(game)
        assert provider._active == (step + 1, visit)
        provider._active = None
    game.completed_steps = 1792
    with pytest.raises(ValueError):
        provider.begin_update(game)
    records[0]["question_id"] = "other"
    with pytest.raises(ValueError):
        design.ScaleCorpus(records, "pool", "memory", fake, table)


class SavedGame:
    def load_state_dict(self, data):
        self.completed_steps = data["completed_steps"]
        self.store = data

    def state_dict(self):
        return self.store


def test_resume_can_finish_an_unread_frame_without_a_new_update(
    design, tmp_path, monkeypatch
):
    job = import_module("train_joint2_scale")
    for field, name in (
        ("PENDING", "pending.pt"),
        ("FULL", "FULL.pt"),
        ("FRAMES", "frames"),
        ("PROOF", "proof"),
        ("FOLDER", ""),
    ):
        monkeypatch.setattr(job, field, tmp_path / name)
    job.FRAMES.mkdir()
    job.PROOF.mkdir()
    state = {"completed_steps": 1, "noise": torch.arange(8)}
    obs = {"step": 1, "seed": 18, "g_loss": 2.1}
    torch.save({**state, "pending_diagnostic": obs}, job.PENDING)
    game = SavedGame()
    assert job.restore(game, 112) == obs and game.completed_steps == 1
    torch.save({**state, "inkling_frame": {**obs, "metrics": {"a": 1}}}, job.FULL)
    assert job.restore(game, 112) is None and game.completed_steps == 1
    assert job.read(job.FRAMES / "1.json")["g_loss"] == obs["g_loss"]
    torch.save(
        {**state, "noise": torch.arange(8) + 1, "pending_diagnostic": obs}, job.PENDING
    )
    with pytest.raises(ValueError, match="exact resume differed"):
        job.restore(game, 112)
    torch.save(
        {**state, "completed_steps": 3, "pending_diagnostic": {**obs, "step": 3}},
        job.PENDING,
    )
    with pytest.raises(ValueError, match="inconsistent"):
        job.restore(game, 112)


def test_layout_comparison_catches_equal_values_with_different_strides(design):
    capture = import_module("capture_joint2_scale")
    a = torch.arange(12).reshape(3, 4).T
    capture.inspect({"state": a}, {"state": a.clone()})
    with pytest.raises(ValueError, match="stride"):
        capture.inspect({"state": a}, {"state": a.contiguous()})


def test_identical_alpha_grid_per_raw_and_zero_reuse(design):
    e = import_module("score_joint2_scale")
    grid = e.points("validation", {})
    assert len(grid) == 3 + 3 * (len(design.ALPHAS) - 1)
    scores = {k: {"correct": 120} for k in grid}
    scores["control-0.53125"]["correct"] = 125
    scores["larger-1"]["correct"] = 130
    scores["longer-0.4375"]["correct"] = 129
    _, winner = e.choose(scores)
    assert winner == {"control": 0.53125, "larger": 1.0, "longer": 0.4375}
    test = e.points("fresh", winner)
    assert len(test) == 11 and all(
        test[name][-1] == 1 for name in test if name not in e.NATIVE
    )
    assert "longer-0.4375" in test and "longer-0.53125" not in test
    scores["t1"]["correct"] = 144
    _, winner = e.choose(scores)
    assert set(winner.values()) == {0.0}
    assert len(e.points("fresh", winner)) == 9


def test_no_unlocked_panel_access(design, monkeypatch, tmp_path):
    e = import_module("score_joint2_scale")
    monkeypatch.setattr(e, "LOCK", tmp_path / "missing.json")
    for name in ("known", "fresh", "historical"):
        with pytest.raises(ValueError, match="committed"):
            e.questions(name)


def test_primary_contrast_is_latest_against_previously_locked_half(design):
    e = import_module("report_joint2_scale")
    w = {"control": 0.53125, "larger": 1.0, "longer": 0.4375}
    pairs = e.contrasts(w)
    assert pairs["latest_vs_locked"] == ("longer-0.4375", "control-0.5")
    assert pairs["time_half"] == ("longer-0.5", "larger-0.5")
    assert pairs["both_calibrated"] == ("longer-0.4375", "control-0.53125")
    w["longer"] = 0
    assert e.contrasts(w)["latest_vs_locked"] == ("t1", "control-0.5")


def test_curve_never_introduces_new_test_strengths_or_new_weights(design):
    replay = import_module("curve_joint2_scale")
    points = replay.configurations()
    assert len(points) == len(set(points)) == 28
    assert all(s in (0.5, 1.0) and t <= r and r in (896, 1792) for r, t, s in points)
    assert {(r, s) for r, t, s in points if t == 112} == {
        (896, 0.5),
        (896, 1.0),
        (1792, 0.5),
        (1792, 1.0),
    }


def test_same_wrong_count_is_separate_from_teacher_only_count(design):
    report = import_module("report_joint2_scale")

    def make(x):
        return [{"id": i, "gold": "A", "choice": v} for i, v in enumerate(x)]

    vals = {
        "control-0.5": make("BBCC"),
        "larger-0.5": make("BCAC"),
        "longer-0.5": make("BBCC"),
        "t3": make("AAAD"),
    }
    assert report.persistent_errors(vals) == {
        "all_wrong": 3,
        "same_wrong": 2,
        "teacher_recovers": 2,
        "teacher_correct_both_ends_wrong": 3,
    }
    vals["t3"].reverse()
    with pytest.raises(ValueError, match="different diagnostic"):
        report.persistent_errors(vals)


def test_each_controller_input_intervention_preserves_the_other_path(design):
    job = import_module("memory_joint2_scale")
    ref = (torch.ones(1, 2, 1, 4), torch.ones(1, 2, 4))
    live = (torch.zeros_like(ref[0]), torch.zeros_like(ref[1]), 7)
    for mode in ("learned", "history", "all", "both"):
        h, x, k = job.inputs(mode, ref, live)
        assert h is (ref[0] if mode in ("history", "both") else live[0])
        assert x is (ref[1] if mode in ("all", "both") else live[1])
        assert k == 7
    with pytest.raises(ValueError, match="controller"):
        job.inputs("both", tuple(reversed(ref)), live)
    with pytest.raises(ValueError, match="controller"):
        job.inputs("invalid", ref, live)


def test_training_and_readout_contract(design):
    job = import_module("train_joint2_scale")
    assert job.REPLIES == tuple(range(200, 1793, 200))
    assert {112, 448, 896, 1344, 1792}.issubset(job.MARKS)
    assert all(job.screen.serial_step(t) for t in job.MEASURE)
    stats = dict.fromkeys(job.FIELDS, 1.0)
    stats["step"] = 4
    assert job.frame_fields(4, stats, {}, 0.1)["g_loss"] == stats["g_loss"]
    with pytest.raises(ValueError, match="nonfinite"):
        job.frame_fields(4, {**stats, "g_loss": float("inf")}, {}, 0.1)
