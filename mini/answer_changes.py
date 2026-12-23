"""Audit the four settings side by side. A changed letter can still be wrong."""

import csv
import hashlib
import json
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "evaluation/comparison"
MODELS = ("original", "full-plora", "distilled-lora", "attention-only")
LABELS = ("Original", "PLoRA", "Distilled", "Attention-only PLoRA")
NAMES = dict(zip(MODELS, LABELS, strict=True))


def require(ok, error):
    if not ok:
        raise ValueError(error)


def read(file):
    return json.loads(file.read_text())


def file_sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def stages(panel):
    return ("1",) if panel == "validation" else ("1", "2", "3", "late")


def key(method, depth):
    return method + "-" + ("2" if method == "original" and depth == "late" else depth)


def results_for_case(row, gold, depth):
    picks = {m: row[key(m, depth)] for m in MODELS}
    correct = [m for m in MODELS if picks[m] == gold]
    return picks, correct


def tally(rows, answers, depth):
    picks = []
    only_right = {m: 0 for m in MODELS}
    all_right = all_wrong = 0
    for row, gold in zip(rows, answers, strict=True):
        p, correct = results_for_case(row, gold, depth)
        require(
            all(v in ("A", "B", "C", "D") for v in (*p.values(), gold)),
            "Unknown answer letter",
        )
        if len(correct) == 1:
            only_right[correct[0]] += 1
        all_right += len(correct) == len(MODELS)
        all_wrong += not correct
        picks.append((p, gold))
    pairs = {}
    for a, b in combinations(MODELS, 2):
        values = [(p[a], p[b], g) for p, g in picks]
        pairs[a + "/" + b] = {
            "different": sum(x != y for x, y, _ in values),
            "left_only": sum(x == g and y != g for x, y, g in values),
            "right_only": sum(y == g and x != g for x, y, g in values),
            "both_right": sum(x == y == g for x, y, g in values),
            "both_wrong_same": sum(x == y != g for x, y, g in values),
            "both_wrong_different": sum(
                x != y and x != g and y != g for x, y, g in values
            ),
        }
    return {
        "pairs": pairs,
        "only_right": only_right,
        "all_right": all_right,
        "all_wrong": all_wrong,
    }


def verify_export(scores):
    """Cross-check the saved raw-to-PLoRA receipt against published measurements."""
    receipt = read(ROOT / "training_export.json")
    spec = read(ROOT.parent.parent / "plora.json")
    require(
        receipt["checkpoint_sha256"] == spec["raw_sha256"]
        and receipt["plora_sha256"] == spec["sha256"]
        and receipt["matching_tensors"] == 272
        and receipt["different_tensors"] == 0
        and set(receipt["checks"]) == {"full-plora-1", "full-plora-late"},
        "Unexpected training checkpoint or export",
    )
    for name, result in receipt["checks"].items():
        cell = scores[name]
        require(
            result["panel"] == "pooled"
            and result["items"] == cell["n"]
            and result["option_scores"] == 4 * cell["n"]
            and result["option_scores_sha256"] == cell["logits_sha256"]
            and result["strengths"] == cell["strengths"]
            and result["correct"] == cell["correct"]
            and result["different_answers"] == result["different_option_scores"] == 0,
            "The training checkpoint and PLoRA measurements disagree",
        )


def load_panel(panel, subset, cases, scores):
    """Verify the expanded table against the original answers and each control."""
    summary = read(ROOT / "scores.json")
    card = summary["panels"][panel]
    require(
        summary["labels"] == NAMES
        and summary["core_sha256"]
        == file_sha(ROOT.parent / "standard_lora/scores.json")
        and summary["feedback_sha256"] == file_sha(ROOT.parent / "passes/scores.json")
        and summary["export_sha256"] == file_sha(ROOT / "training_export.json"),
        "Unexpected comparison inputs",
    )
    if panel == "pooled":
        verify_export(scores)
    path = ROOT / (panel + ".csv")
    require(file_sha(path) == card["sha256"], "Question table changed")
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    extended = card["scores"]
    require(
        set(rows[0])
        == {"id", *extended}
        == {"id", *[key(m, d) for m in MODELS for d in stages(panel)]}
        and all(scores[k] == extended[k] for k in scores)
        and all(
            all(new[k] == v for k, v in prev.items())
            for prev, new in zip(subset, rows, strict=True)
        ),
        "Existing answers or settings changed",
    )
    gold = [q[2] for q in cases]
    if panel != "validation":
        previous = ROOT.parent / "passes"
        proof = read(previous / "scores.json")["panels"][panel]
        with (previous / (panel + ".csv")).open(newline="") as stream:
            archive = list(csv.DictReader(stream))
        for d, old in (("1", "q-o-1"), ("3", "q-o-3"), ("late", "q-o-2")):
            k = key("attention-only", d)
            require(
                extended[k] == proof[old]
                and all(
                    (a["id"], a[old]) == (b["id"], b[k])
                    for a, b in zip(archive, rows, strict=True)
                ),
                "Different attention-only benchmark",
            )
    for d in stages(panel):
        k = key("attention-only", d)
        meta = extended[k]
        num = sum(r[k] == g for r, g in zip(rows, gold, strict=True))
        require(
            (num, len(rows), meta["strengths"])
            == (
                meta["correct"],
                meta["n"],
                extended[key("full-plora", d)]["strengths"],
            ),
            "Control score or strength changed",
        )
        require(
            card["changes"][d] == tally(rows, gold, d), "Answer-change counts differ"
        )
    with (ROOT / "unique.csv").open(newline="") as stream:
        selected = [r for r in csv.DictReader(stream) if r["panel"] == panel]
    require(
        selected == list(unique_rows(panel, rows, gold)), "Unique-answer report differs"
    )
    return rows, extended, card["changes"]


def unique_rows(panel, rows, answers):
    for d in stages(panel):
        for row, gold in zip(rows, answers, strict=True):
            _, choices = results_for_case(row, gold, d)
            if len(choices) == 1:
                yield {
                    "panel": panel,
                    "passes": d,
                    "id": row["id"],
                    "only_correct": NAMES[choices[0]],
                }


def write_differences(path, panel, rows, cases):
    """Produce a local question-by-question file from the user's ARC copy."""
    with path.open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "id",
                "passes",
                "question",
                "A",
                "B",
                "C",
                "D",
                "key",
                *LABELS,
                "correct_methods",
            ]
        )
        for d in stages(panel):
            for row, case in zip(rows, cases, strict=True):
                question, choices, gold = case[:3]
                p, correct = results_for_case(row, gold, d)
                if len(set(p.values())) > 1:
                    writer.writerow(
                        [
                            row["id"],
                            d,
                            question,
                            *choices,
                            gold,
                            *p.values(),
                            " | ".join(NAMES[m] for m in correct),
                        ]
                    )


def print_differences(changes):
    print("Pairwise counts. A win means only that member of the pair was right.")
    for depth, info in changes.items():
        label = "2 timed" if depth == "late" else depth
        for k, counts in info["pairs"].items():
            a, b = k.split("/")
            if a != "full-plora" and b != "full-plora":
                continue
            print(
                f"{label:8s} {NAMES[a]} {counts['left_only']} vs {NAMES[b]} {counts['right_only']}, {counts['different']} different letters"
            )
        print(
            "Only correct among all four:",
            ", ".join(f"{NAMES[k]} {v}" for k, v in info["only_right"].items()),
        )
