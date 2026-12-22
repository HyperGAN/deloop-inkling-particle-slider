"""Guard the frozen 32-prompt comparison against stale or reordered measurements."""

import json
from importlib import import_module
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def compare(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).parents[1] / "experiments/inkling-v3")
    )
    return import_module("compare_joint2_v20")


def test_bootstrap_resamples_paired_prompts(compare):
    control = np.arange(1, 33, dtype=float)
    scores = compare.paired_change(control - 0.5, control)
    assert scores["lower_error_prompts"] == 32
    assert scores["paired_bootstrap_95"] == [-0.5, -0.5]
    assert scores["percent_reduction"] == pytest.approx(50 / control.mean())


def test_readout_is_bound_to_ids_checkpoint_and_all_layer_errors(compare, tmp_path):
    probe = {
        "n": 32,
        "bridge_iterations": 1,
        "raw_sha256": "weights",
        "mean_band_mse": 15.5,
        "per_layer": {str(i): 15.5 for i in range(6, 18)},
        "option_kl": 0.5,
        "teacher_choice_agreement": 16,
        "items": [
            {
                "id": f"p{p}",
                "layer_mse": [p] * 12,
                "option_kl": 0.5,
                "agrees": p % 2 == 1,
            }
            for p in range(32)
        ],
    }
    path = tmp_path / "probe.json"
    path.write_text(json.dumps(probe))
    ids, values, _ = compare.read_probe(path, "weights")
    np.testing.assert_array_equal(values, np.arange(32))
    with pytest.raises(ValueError, match="unmatched"):
        compare.read_probe(path, "weights", ids[::-1])
    with pytest.raises(ValueError, match="unmatched"):
        compare.read_probe(path, "other")
    probe["items"][7]["layer_mse"][-1] += 0.1
    path.write_text(json.dumps(probe))
    with pytest.raises(ValueError, match="per-prompt"):
        compare.read_probe(path, "weights", ids)


def test_native_replay_uses_common_prompts_and_explicit_new_scores(compare, tmp_path):
    ids = [f"p{i}" for i in range(32)]

    def write_probe(tag, raw, mse):
        scores = {
            "raw_sha256": raw,
            "mean_band_mse": mse,
            "option_kl": 0.1,
            "teacher_choice_agreement": 32,
        }
        probe = {
            **scores,
            "n": len(ids),
            "bridge_iterations": 1,
            "per_layer": {i: mse for i in range(6, 18)},
            "items": [
                {"id": p, "layer_mse": [mse] * 12, "option_kl": 0.1, "agrees": True}
                for p in ids
            ],
        }
        (tmp_path / f"probe-{tag}.json").write_text(json.dumps(probe))
        return scores

    write_probe("t1", None, 2)
    replay = {
        "updates_taken": 0,
        "full_native_prefix": True,
        "native_passes": 1,
        "teacher_passes": 3,
        "strength": 1,
        "t1_mse": 2,
        "exact_reference_rows": {"target": 31},
        "arms": {},
    }
    reference = {}
    for slug, name in zip(
        ("whole-prefix", "cycle28", "joint2", "joint-memvis"),
        ("Whole prefix", "Cycle28", "joint2", "joint-memvis"),
        strict=True,
    ):
        replay["arms"][slug] = {
            "all_zero_strength_exact": True,
            "checkpoints": {
                i: write_probe(f"{slug}-{i}", f"{slug}-raw-{i}", 112 / i)
                for i in (28, 56, 84, 112)
            },
        }
        reference[name] = {
            "raw_sha256": f"{slug}-raw-112",
            "probe_order_sha256": compare.order_hash(ids),
            "mean_band_mse": 0.96,
        }
    (tmp_path / "replay.json").write_text(json.dumps(replay))
    summary = compare.compare_replay(tmp_path, reference)
    arm = summary["arms"]["joint-memvis"]
    assert arm["runtime_delta"] == pytest.approx(0.04)
    assert arm["since_84"]["percent_reduction"] == pytest.approx(25)
    assert arm["compared_to"]["joint2"]["mse_delta"] == 0
    assert arm["compared_to"]["T1"]["percent_reduction"] == 50
    reference["Whole prefix"]["probe_order_sha256"] = compare.order_hash(ids[::-1])
    with pytest.raises(ValueError, match="mismatched"):
        compare.compare_replay(tmp_path, reference)
