"""Explain the one-pass transfer gap by restoring the source feedback.

This diagnostic uses BOTH weight files. It never changes the standalone
LoRA or supplies the three-pass model's answers or activations.
"""

import argparse
import csv
from pathlib import Path

import compare_passes as cp
import inkling_deloop as ink
import plora
import standard_lora as regular
import torch

from measure import get_panel, measure
from report import observed
from study_utils import TARGETS, check, load, ordered, record, sha


def only_feedback(state):
    """Keep the full feedback path. Silence the 24 source q/o residuals."""
    names = {k + ".up.weight" for k in TARGETS}
    check(len(names) == 24 and names <= state.keys(), "Missing source projections")
    # Use a separate dictionary. Never change stored weights or PEFT factors.
    reduced = dict(state)
    for key in names:
        check(
            torch.count_nonzero(state[key]).item() > 0,
            "Unexpected empty source projection",
        )
        reduced[key] = torch.zeros_like(state[key])
    return reduced


def check_calls(counts, n):
    expected = {
        "layers": 12 * n,
        "gates": 48 * n,
        "predictions": n,
        "native": 0,
        "q_o": 24 * n,
    }
    check(counts == expected, "Wrong number of feedback calls")


@torch.no_grad()
def run(args):
    proof = load(cp.DATA / "distillation.json")
    check(
        proof["source_sha256"] == plora.DIGEST and proof["source_strength"] == 0.5,
        "Wrong source",
    )
    root = cp.HERE / "evaluation"
    rows = get_panel(root, args.test, "pooled")
    sample = get_panel(root, args.validation, "validation")[0]
    base, tok = ink.load_base(args.base)
    feedback = only_feedback(plora.load_adapter(base))
    peft = regular.attach(base, expected=proof["files"])
    probe = ink.encode_question(tok, *sample[1:])[0]
    with regular.configured(peft, 1):
        single = ink.last_logits(peft, probe)
    with plora.configured(base, feedback, [0.5]) as counts:
        original = ink.last_logits(peft, probe)
    check_calls(counts, 1)
    check(not torch.equal(original, single), "Restored feedback has no effect")
    with ordered(base), plora.configured(base, feedback, [0.5]) as counts:
        check(
            torch.equal(original, ink.last_logits(peft, probe)),
            "Dispatch changed predictions",
        )
    check_calls(counts, 1)
    args.work.mkdir(exist_ok=True, parents=True)
    record(
        args.work / "recipe.json",
        {
            "source": plora.DIGEST,
            "files": proof["files"],
            "base": ink.SPEC["base_sha256"][ink.SHARD],
            "runner": sha(__file__),
            "strengths": {"source_q_o": 0, "source_feedback": 0.5, "peft": 1},
        },
    )
    folder = args.work / "pooled" / "feedback"
    needed = sum(not (folder / f"{i:04d}.json").exists() for i in range(len(rows)))
    if needed:
        with ordered(base), plora.configured(base, feedback, [0.5]) as counts:
            measure(peft, tok, rows, folder)
        check_calls(counts, needed)
    elif not (folder / "sealed.json").exists():
        # All rows were written before an interrupted checksum step.
        measure(peft, tok, rows, folder)
    check((folder / "sealed.json").is_file(), "Incomplete predictions")


def summarize(args):
    ids, _ = cp.archived("pooled")
    choices, digest = observed(args.work / "pooled/feedback", ids)
    cases, rows, _ = cp.table("pooled", args.test)
    gold = [item[2] for item in cases]
    table = [
        {"id": qid, "choice": value} for qid, value in zip(ids, choices, strict=True)
    ]
    gains = {}
    for model in ("full-plora-1", "distilled-lora-1"):
        triples = [
            (r[model], v, g) for r, v, g in zip(rows, choices, gold, strict=True)
        ]
        gains[model] = {
            "fixed": sum(a != g and b == g for a, b, g in triples),
            "lost": sum(a == g and b != g for a, b, g in triples),
            "agreement": sum(a == b for a, b, g in triples),
        }
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    path = out / "feedback_control.csv"
    if not path.exists():
        with path.open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["id", "choice"], lineterminator="\n")
            writer.writeheader()
            writer.writerows(table)
    with path.open(newline="") as f:
        check(list(csv.DictReader(f)) == table, "Inconsistent saved choices")
    result = {
        "diagnostic": "One-pass LoRA with full PLoRA feedback restored. Requires both files.",
        "recipe": load(args.work / "recipe.json"),
        "scores_sha256": sha(cp.DATA / "scores.json"),
        "choices_sha256": sha(path),
        "logits_sha256": digest,
        "n": len(rows),
        "correct": sum(a == g for a, g in zip(choices, gold, strict=True)),
        "changes_from": gains,
    }
    record(out / "feedback_control.json", result)
    print("Diagnostic only", result["correct"], "/", len(rows), gains, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "test", "validation", "work", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    args = p.parse_args()
    run(args)
    summarize(args)


if __name__ == "__main__":
    main()
