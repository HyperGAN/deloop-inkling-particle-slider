"""Describe where the 896-question rotation model and native teacher disagree."""

import re
from collections import Counter
from pathlib import Path
from statistics import fmean, median

from arc_benchmark import LABELS, encode
from compare_joint2_v20 import require
from report_joint2_content import ARM, NATIVE, ORIGINAL, OUT, ROOTS, evidence, read, sha
from run_empf import MODEL
from run_reasoning_screen import frozen_json
from score_joint2_long import historical_panels
from transformers import AutoTokenizer

MODEL_NAME = "data896"
DEST = OUT / "errors-rotation896"
MODELS = [*NATIVE, "fixed", "rotated", "content", "wide", MODEL_NAME]


def table():
    source = historical_panels()
    source["validation"] = (
        read(ORIGINAL / "transfer/validation.json"),
        sha(ORIGINAL / "transfer/validation.json"),
    )
    rows = [r for s in ("separate96", "audit96", "validation") for r in source[s][0]]
    index = [
        (r["id"], LABELS[r["choices"]["label"].index(r["answerKey"])]) for r in rows
    ]
    require(len(rows) == len({x[0] for x in index}) == 439, "incorrect panels")
    models = {
        k: [r for s in ("separate96", "audit96", "validation") for r in evidence(s, k)]
        for k in MODELS
    }
    require(
        all([(p["id"], p["gold"]) for p in vals] == index for vals in models.values()),
        "incorrect order",
    )
    return rows, models


def margin(row):
    scores = sorted(row["logits"], reverse=True)
    return scores[0] - scores[1]


def probability(row):
    from math import exp

    return 1 / sum(exp(x - max(row["logits"])) for x in row["logits"])


def describe(rows, models, tokenizer):
    teacher = models["t3"]
    student = models[MODEL_NAME]
    failed = {
        k: {i for i, p in enumerate(v) if p["choice"] != p["gold"]}
        for k, v in models.items()
    }
    missed = failed[MODEL_NAME]
    possible = missed - failed["t3"]
    pool = sorted(set(range(len(rows))) - failed["t3"])
    other = ["fixed", "rotated", "content", "wide"]
    common = possible.intersection(*(failed[k] for k in other))
    wrong_confidence = [probability(student[i]) for i in possible]

    def count(indices):
        indices = list(indices)
        return [len(possible.intersection(indices)), len(indices)]

    def quarters(vals):
        order = sorted(pool, key=lambda i: (vals[i], rows[i]["id"]))
        return [
            {
                "misses": count(group)[0],
                "questions": len(group),
                "min": min(vals[i] for i in group),
                "max": max(vals[i] for i in group),
            }
            for j in range(4)
            for group in [order[j * len(order) // 4 : (j + 1) * len(order) // 4]]
        ]

    lengths = [encode(tokenizer, r)[0].shape[1] for r in rows]
    signals = {}
    for kind, pattern in (
        ("negation", r"\b(?:not|except|least|false|incorrect)\b"),
        ("numbers", r"\d"),
        (
            "explain",
            r"\b(?:help explain|why|explanation|because|explains?|cause[sd]?)\b",
        ),
        ("prediction", r"\b(?:predict|likely|will|would|result)\b"),
    ):
        relevant = {
            i for i in pool if re.search(pattern, rows[i]["question"], re.IGNORECASE)
        }
        signals[kind] = {
            "present": count(relevant),
            "absent": count(set(pool) - relevant),
            "pattern": pattern,
        }
    hints = {}
    for k in ("t1", "t2", *other):
        good = {i for i in pool if i not in failed[k]}
        hints[k] = {
            "other_correct": count(good),
            "other_wrong": count(set(pool) - good),
        }
    return {
        "diagnostic_only": True,
        "student": MODEL_NAME,
        "raw": sha(ROOTS[MODEL_NAME] / ARM / "RAW-896.pt"),
        "source": sha(Path(__file__)),
        "total": len(rows),
        "teacher_correct": len(pool),
        "wrong": len(missed),
        "teacher_only": len(possible),
        "student_only": len(failed["t3"] - missed),
        "both_wrong": len(missed & failed["t3"]),
        "same_wrong": sum(
            teacher[i]["choice"] == student[i]["choice"] for i in missed & failed["t3"]
        ),
        "teacher_only_same_five_errors": len(common),
        "same_five_distractor": sum(
            all(models[k][i]["choice"] == student[i]["choice"] for k in other)
            for i in common
        ),
        "p99_on_teacher_only": sum(x >= 0.99 for x in wrong_confidence),
        "mean_max_on_teacher_only": fmean(wrong_confidence),
        "median_max_on_teacher_only": median(wrong_confidence),
        "median_t3_margin_when_student_wrong": median(
            margin(teacher[i]) for i in possible
        ),
        "median_t3_margin_when_student_right": median(
            margin(teacher[i]) for i in set(pool) - possible
        ),
        "teacher_only_distractors": dict(
            Counter(student[i]["choice"] for i in possible)
        ),
        "error_by_gold": {
            k: count(i for i in pool if student[i]["gold"] == k) for k in LABELS
        },
        "length_quartiles": quarters(lengths),
        "teacher_margin_quartiles": quarters([margin(r) for r in teacher]),
        "instruction": "All grouping statistics condition on T3 correct. Each two-element array is [student misses, group size]. Quartile ties use ascending ID. The word groups overlap.",
        "stem_signals": signals,
        "other_correct": hints,
        "teacher_only_ids": [rows[i]["id"] for i in sorted(possible)],
    }


if __name__ == "__main__":
    DEST.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    result = describe(*table(), tokenizer)
    frozen_json(DEST / "profile.json", result)
    for name in (
        "error_by_gold",
        "length_quartiles",
        "teacher_margin_quartiles",
        "stem_signals",
        "other_correct",
    ):
        print(name, result[name], flush=True)
