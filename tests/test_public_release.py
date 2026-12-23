"""Keep the public documentation and the pinned score evidence in sync, offline."""

import csv
import hashlib
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MINI = ROOT / "mini"
PASSES = MINI / "evaluation/passes"
SCORES = json.loads((PASSES / "scores.json").read_text())
COLUMNS = ("original", "attention-only", "full-plora")
LABELS = ["Original", "Attention-only PLoRA", "Full PLoRA"]


def table(path, heading):
    start = "| " + heading + " |"
    blocks = [s for s in path.read_text().split("\n\n") if s.startswith(start)]
    assert len(blocks) == 1
    lines = blocks[0].splitlines()
    return [[v.strip() for v in line.strip("|").split("|")] for line in lines]


@pytest.mark.parametrize(
    "panel,name,size", [("pooled", "ARC-Challenge", 942), ("easy", "ARC-Easy", 256)]
)
def test_feedback_tables_match_frozen_scores(panel, name, size):
    heading = f"{name} · {size}"
    results = table(ROOT / "docs/feedback.md", heading)
    assert results[0] == [heading, *LABELS]
    assert len(results) == 5
    scores = SCORES["panels"][panel]
    for i, label in enumerate(("1 pass", "2 passes", "3 passes")):
        keys = [SCORES["columns"][mode][i] for mode in COLUMNS]
        hits = [scores[key]["correct"] for key in keys]
        assert all(scores[key]["n"] == size for key in keys)
        assert scores[keys[1]]["strengths"] == scores[keys[2]]["strengths"]
        assert scores[keys[0]]["strengths"] == [0.0] * (i + 1)
        counts = [label]
        for n in hits:
            emphasis = "**" if n == max(hits) else ""
            counts.append(f"{emphasis}{n} / {size}{emphasis}")
        assert results[i + 2] == counts


def test_labels_point_to_the_correct_frozen_answers():
    assert SCORES["column_labels"] == dict(zip(COLUMNS, LABELS, strict=True))
    assert SCORES["columns"] == {
        "original": ["native-one", "native-two", "native-three"],
        "attention-only": ["q-o-1", "q-o-2", "q-o-3"],
        "full-plora": ["plora-one", "two", "three-half"],
    }
    legend = table(MINI / "evaluation/README.md", "Archived setting")[2:]
    for (label, *ids), mode, name in zip(legend, COLUMNS, LABELS, strict=True):
        assert label == name
        assert [k.strip("`") for k in ids] == SCORES["columns"][mode]


def test_gain_and_loss_counts_match_the_report():
    changes = table(ROOT / "docs/feedback.md", "Questions")[2:]
    assert len(changes) == 6
    for row in changes:
        name, depth, fixed, lost, net, points = row
        panel = {"Challenge": "pooled", "Easy": "easy"}[name]
        summary = SCORES["feedback_changes"][panel][depth]
        assert int(fixed) == summary["fixed"] and int(lost) == summary["lost"]
        delta = int(fixed) - int(lost)
        i = int(depth) - 1
        scores = SCORES["panels"][panel]
        full = scores[SCORES["columns"]["full-plora"][i]]
        attention = scores[SCORES["columns"]["attention-only"][i]]
        assert delta == summary["net"] == full["correct"] - attention["correct"]
        assert net.replace("−", "-") == f"{delta:+d}"
        assert points.replace("−", "-") == f"{100 * delta / full['n']:+.2f}"


def test_saved_choices_cover_the_same_questions_for_every_column():
    keys = {k for mode in COLUMNS for k in SCORES["columns"][mode]}
    assert len(keys) == 9
    seen = set()
    for panel, size in (("pooled", 942), ("easy", 256)):
        with (PASSES / f"{panel}.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        ids = {row["id"] for row in rows}
        assert len(ids) == len(rows) == size and not seen.intersection(ids)
        seen.update(ids)
        assert set(rows[0]) == keys | {"id"}
        assert all(row[key] in ("A", "B", "C", "D") for row in rows for key in keys)


def test_bundled_release_files_are_intact():
    entries = (MINI / "SHA256SUMS").read_text().splitlines()
    hashes = {line[66:]: line[:64] for line in entries}
    assert len(hashes) == len(entries)
    assert {p.name for p in MINI.glob("*.py")} <= hashes.keys()
    assert "evaluation/passes/scores.json" in hashes
    assert {
        "evaluation/standard_lora/" + name
        for name in (
            "calibration_ids.json",
            "distillation.json",
            "scores.json",
            "pooled.csv",
            "easy.csv",
            "validation.csv",
        )
    } <= hashes.keys()
    assert "plora.json" in hashes
    for path, expected in hashes.items():
        assert (MINI / path).resolve().is_relative_to(MINI)
        assert hashlib.sha256((MINI / path).read_bytes()).hexdigest() == expected, path
    manifest = json.loads((MINI / "plora.json").read_text())
    assert manifest["sha256"] == SCORES["adapter_sha256"]
