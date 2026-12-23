"""Assemble matched choices and count changes among all four inference settings."""

import argparse
import csv
from pathlib import Path

import answer_changes as changes
import compare_passes as cp

from report import observed
from study_utils import check, load, record, sha


def assemble(panel, parquet, work, out, unique):
    cases, rows, original = cp.table(panel, parquet)
    scores = dict(original)
    ids = [r["id"] for r in rows]
    gold = [c[2] for c in cases]
    depth = "1" if panel == "validation" else "2"
    k = changes.key("attention-only", depth)
    values, digest = observed(work / panel / depth, ids)
    scores[k] = {
        "correct": sum(x == g for x, g in zip(values, gold, strict=True)),
        "n": len(ids),
        "strengths": [0.5] * int(depth),
        "logits_sha256": digest,
    }
    if panel != "validation":
        past = cp.HERE / "evaluation/passes"
        with (past / (panel + ".csv")).open(newline="") as f:
            archive = list(csv.DictReader(f))
        check(ids == [r["id"] for r in archive], "Changed question order")
        proof = load(past / "scores.json")["panels"][panel]
        for stage, col in (("1", "q-o-1"), ("3", "q-o-3"), ("late", "q-o-2")):
            key = changes.key("attention-only", stage)
            scores[key] = proof[col]
            for r, old in zip(rows, archive, strict=True):
                r[key] = old[col]
    for r, value in zip(rows, values, strict=True):
        r[k] = value
    groups = {}
    for d in changes.stages(panel):
        pair = changes.key("full-plora", d)
        attention = changes.key("attention-only", d)
        check(
            scores[pair]["strengths"] == scores[attention]["strengths"],
            "Different PLoRA schedules",
        )
        groups[d] = changes.tally(rows, gold, d)
        print(
            panel,
            d,
            *[scores[changes.key(m, d)]["correct"] for m in changes.MODELS],
            groups[d]["only_right"],
        )
    unique.extend(changes.unique_rows(panel, rows, gold))
    path = out / (panel + ".csv")
    order = list(
        dict.fromkeys(
            changes.key(m, d) for d in changes.stages(panel) for m in changes.MODELS
        )
    )
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id", *order], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return {
        "sha256": sha(path),
        "scores": {k: scores[k] for k in order},
        "changes": groups,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("work", "out", "test", "easy", "validation"):
        p.add_argument("--" + k, required=True, type=Path)
    args = p.parse_args()
    core = load(cp.DATA / "scores.json")
    checked = load(args.work / "checked.json")
    check(
        checked["source"] == core["source_sha256"]
        and checked["script"] == sha(Path(__file__).with_name("attention_control.py")),
        "Unknown source",
    )
    export = changes.ROOT / "training_export.json"
    check(load(export)["plora_sha256"] == checked["source"], "Wrong exported PLoRA")
    args.out.mkdir(parents=True, exist_ok=True)
    record(args.out / "training_export.json", load(export))
    unique = []
    record(
        args.out / "scores.json",
        {
            "labels": changes.NAMES,
            "core_sha256": sha(cp.DATA / "scores.json"),
            "feedback_sha256": sha(cp.HERE / "evaluation/passes/scores.json"),
            "export_sha256": sha(export),
            "control": checked,
            "panels": {
                name: assemble(name, path, args.work, args.out, unique)
                for name, path in (
                    ("pooled", args.test),
                    ("easy", args.easy),
                    ("validation", args.validation),
                )
            },
        },
    )

    with (args.out / "unique.csv").open("x", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=("panel", "passes", "id", "only_correct"), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(unique)


if __name__ == "__main__":
    main()
