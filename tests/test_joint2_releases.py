"""Check release matching and the fixed-budget ARC score without loading Inkling."""

from importlib import import_module
from pathlib import Path

import pytest
import torch


@pytest.fixture
def releases(monkeypatch):
    pytest.importorskip("particle_sliders.joint2")
    pytest.importorskip("inkling2_sliders.paired_runtime")
    monkeypatch.syspath_prepend(
        str(Path(__file__).parents[1] / "experiments/inkling-v3")
    )
    return import_module("score_joint2_releases")


def test_release_comparison_matches_geometry_data_and_runtime(releases):
    settings = releases.matched_settings
    old = {
        "formulation": {"preset": "unified_v20", "rank": 16},
        "runtime": {"hypergan": "2.7.0", "torch": "2.16.0"},
        "seed": 18,
        "recipe": "unified_v20",
        "corpus_sha256": "abc",
        "effective_lrs": {"generator": 0.0049932},
    }
    new = {
        **old,
        "formulation": {**old["formulation"], "preset": "unified_v21"},
        "runtime": {**old["runtime"], "hypergan": "2.8.0"},
        "recipe": "unified_v21",
        "mse_role": "stability diagnostic only",
    }
    assert settings(old) == settings(new)
    for key, value in (
        ("seed", 22),
        ("corpus_sha256", "other"),
        ("effective_lrs", {"generator": 1e-3}),
        ("formulation", {**new["formulation"], "rank": 8}),
        ("runtime", {**new["runtime"], "torch": "different"}),
    ):
        assert settings(old) != settings({**new, key: value})


def test_latest_requires_all_committed_frames_and_exact_full(
    releases, tmp_path, monkeypatch
):
    frames = tmp_path / "frames"
    frames.mkdir()
    for step in range(1, 897):
        (frames / f"{step}.json").touch()
    for step in (112, 200, 448, 896):
        (tmp_path / f"RAW-{step}.pt").touch()
    for name in ("FULL-896.pt", "FULL.pt"):
        (tmp_path / name).write_bytes(b"terminal")
    # Frame contents have no role in selecting which RAW is scored.
    monkeypatch.setattr(releases, "verified_raw", lambda folder, step: step)
    assert releases.latest(tmp_path) == 896
    (frames / "45.json").unlink()
    with pytest.raises(ValueError, match="last update"):
        releases.latest(tmp_path)
    (frames / "45.json").touch()
    (tmp_path / "FULL.pt").write_bytes(b"different")
    with pytest.raises(ValueError, match="last update"):
        releases.latest(tmp_path)


def test_exact_paired_metrics_and_teacher_divergence(releases):
    def panel(offset, wrong):
        items = [
            {
                "id": str(i),
                "gold": "A",
                "choice": "B" if i in wrong else "A",
                "logits": [1, 2, 0, 0] if i in wrong else [2, 1, 0, 0],
            }
            for i in range(offset, offset + 96)
        ]
        return {
            "items": items,
            "correct": sum(i["choice"] == i["gold"] for i in items),
            "total": 96,
        }

    pairs = [("separate96", 0), ("audit96", 96)]
    inputs = {k: ([(str(i), "A") for i in range(n, n + 96)], k) for k, n in pairs}
    results = {
        label: {k: panel(offset, wrong) for k, offset in pairs}
        for label, wrong in (("t3", ()), ("v20", (1, 2, 100)), ("v21", (2, 97)))
    }
    table = releases.metrics(results, inputs)
    assert table["t3"]["option_kl"] == pytest.approx(0)
    assert table["v21"]["teacher_agreement"] == table["v21"]["correct"] == 190
    assert table["v21"]["by_panel"] == {"separate96": 95, "audit96": 95}
    assert table["v21"]["paired"]["v20"] == {
        "gained": 2,
        "lost": 1,
        "net": 1,
        "exact_paired_two_sided_p": 1.0,
    }
    assert 0 < table["v21"]["option_kl"] < table["v20"]["option_kl"]
    results["v20"]["audit96"]["items"][0]["logits"] = [0, 1, 2, 3]
    with pytest.raises(ValueError, match="invalid ARC logits"):
        releases.metrics(results, inputs)


def test_draw_history_reconstructs_the_four_epochs(releases, tmp_path):
    for step in releases.MATCHED:
        epoch, last = divmod(2 * step - 1, 448)
        packet = {
            key: {} for key in ("row_orders", "row_cursors", "exposures", "streams")
        }
        for i, side in enumerate(("g", "d")):
            order = torch.arange(448).roll(epoch + i)
            packet["row_orders"][side] = order
            packet["row_cursors"][side] = last + 1
            packet["exposures"][side] = (
                torch.bincount(order[: last + 1], minlength=448) + epoch
            )
            packet["streams"][side + "_noise"] = torch.tensor([step, i])
        torch.save(packet, tmp_path / f"FULL-{step}.pt")
    history = releases.training_draws(tmp_path)
    assert len(history["prompt_orders"]["g"]) == len(history["prompt_orders"]["d"]) == 4
    assert len(history["noise_states"]) == 14
    # The last two saves are in the same epoch. Exposures can still be
    # identical at step 896 even if the order was altered on restore.
    packet["row_orders"]["g"] = packet["row_orders"]["g"].flip(0)
    torch.save(packet, tmp_path / "FULL-896.pt")
    with pytest.raises(ValueError, match="prompt order"):
        releases.training_draws(tmp_path)
