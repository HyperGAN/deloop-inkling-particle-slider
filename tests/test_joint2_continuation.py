"""Offline checks for a single immutable Joint2 parent and its matched readout."""

import importlib
import json
from pathlib import Path

import pytest
import torch


@pytest.fixture
def scripts(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "experiments/inkling-v3")
    )
    return importlib.import_module


def test_latest_checkpoint_overrides_lower_mse_and_kl(scripts):
    pytest.importorskip("particle_sliders.joint2")
    pytest.importorskip("inkling2_sliders.paired_runtime")
    score = scripts("score_joint2_long")
    report = {
        "checkpoint_policy": "latest completed step at the requested budget",
        "evaluated_step": 896,
        "matched": [
            {
                "step": step,
                score.ARM: {
                    "mean_band_mse": mse,
                    "option_kl": kl,
                    "raw_sha256": str(step),
                },
            }
            for step, mse, kl in ((112, 0.8, 0.01), (400, 0.5, 0.02), (896, 0.6, 0.1))
        ],
    }
    result = score.selection(report)
    assert result["selected_step"] == 896 and result["selected_sha256"] == "896"
    assert not result["mse_used_in_selection"] and not result["arc_used_in_selection"]
    report["matched"].pop()
    with pytest.raises(ValueError, match="missing the latest checkpoint"):
        score.selection(report)


def test_arc_panels_are_disjoint_from_training_and_each_other(scripts):
    pytest.importorskip("particle_sliders.joint2")
    pytest.importorskip("inkling2_sliders.paired_runtime")
    score = scripts("score_joint2_long")
    rows = [{"id": str(i)} for i in range(672)]
    corpus = {"train": rows[:448], "probe": rows[448:480]}
    panels = {"separate96": (rows[480:576], "hash"), "audit96": (rows[576:], "hash")}
    score.check_split(panels, corpus)
    for duplicate in (rows[0], rows[479], rows[480]):
        panels["audit96"][0][0] = duplicate
        with pytest.raises(ValueError, match="overlap"):
            score.check_split(panels, corpus)


@pytest.mark.parametrize("release", ["v20", "v21"])
def test_continuation_is_independent_and_cannot_rewind(scripts, tmp_path, release):
    pytest.importorskip("particle_sliders.joint2")
    pytest.importorskip("inkling2_sliders.paired_runtime")
    extension = scripts("extend_joint2")
    source = tmp_path / f"inkling-joint2-{release}-112"
    out = tmp_path / f"inkling-joint2-{release}-896"
    folder = source / extension.ARM
    (folder / "frames").mkdir(parents=True)
    for path in (
        source / "fidelity-off.json",
        source / "probe-anima-joint2-112.json",
        folder / "frames/112.json",
    ):
        path.write_text("{}")
    raw = folder / "RAW-112.pt"
    raw.write_bytes(b"frozen raw")
    (folder / "fidelity-112.json").write_text(
        json.dumps({"raw_sha256": extension.digest(raw)})
    )
    optimizer = {f"unified_{release}_equil": {}, "state": {0: {"step": 112}}}
    full = {"completed_steps": 112, "opt_g": optimizer, "opt_d": optimizer}
    packet = folder / "FULL-112.pt"
    torch.save(full, packet)
    (folder / "FULL.pt").hardlink_to(packet)
    continuation = extension.Continuation(
        release, extension.digest(raw), extension.digest(packet), tmp_path
    )
    plan = {"schedule_steps": 6000}
    continuation.stage(plan, {"end": 896})
    new = out / extension.ARM
    assert continuation.cursor(new) == 112
    assert not (new / "FULL.pt").samefile(packet)
    assert not (new / "FULL-112.pt").samefile(new / "FULL.pt")
    full["completed_steps"] = 113
    optimizer["state"][0]["step"] = 113
    torch.save(full, new / "FULL.pt")
    # A crash can leave the metric frame one write behind the rolling FULL.
    continuation.stage(plan, {"end": 896})
    assert continuation.cursor(new) == 113
    assert extension.digest(packet) == continuation.full_hash
    wrong = extension.Continuation(
        "v20" if release == "v21" else "v21",
        continuation.raw_hash,
        continuation.full_hash,
        tmp_path,
    )
    with pytest.raises(ValueError, match="optimizer history"):
        wrong.cursor(new)
    with pytest.raises(ValueError, match="unmatched"):
        continuation.stage(plan, {"end": 1000})
    (new / "frames/114.json").write_text("{}")
    with pytest.raises(ValueError, match="more recent"):
        continuation.cursor(new)


def test_history_binds_the_loss_and_layer_mean_to_each_step(
    scripts, tmp_path, monkeypatch
):
    report = scripts("compare_joint2_long")
    monkeypatch.setattr(report, "STEPS", (1, 2))
    frames = tmp_path / "frames"
    frames.mkdir()
    for step in (1, 2):
        row = {
            "step": step,
            "seed": 18,
            "prompts": 16,
            "g_loss": 13.0,
            "metrics": {
                "strength": 1.0,
                "mean_band_mse": 1.5,
                "kl_to_teacher": 0.2,
                "band_exit_mse": 2.0,
                "layer_exit_mse": {str(n): 1 + n % 2 for n in range(6, 18)},
            },
            "optimizer_stats": {
                "step": step,
                "g_adv": 12.99,
                "d_adv": 0.8,
                "g_loss": 13.0,
            },
        }
        (frames / f"{step}.json").write_text(json.dumps(row))
    assert [r["mse16"] for r in report.history(tmp_path)] == [1.5, 1.5]
    row["metrics"]["layer_exit_mse"]["17"] = 3.0
    (frames / "2.json").write_text(json.dumps(row))
    with pytest.raises(ValueError, match="frame at 2"):
        report.history(tmp_path)
    row["metrics"]["layer_exit_mse"]["17"] = 2.0
    row["g_loss"] = 11.0
    (frames / "2.json").write_text(json.dumps(row))
    with pytest.raises(ValueError, match="frame at 2"):
        report.history(tmp_path)
