"""Compare original Inkling with two settings of the same distilled PLoRA checkpoint."""

import argparse
import csv
import json
import sys
from pathlib import Path

import evaluate_mini as ev

HERE = Path(__file__).resolve().parent
DATA = HERE / "evaluation/passes"
# The archive predates the ablation. Its result IDs are stable across releases.
SOURCE = {
    "original": ("native-one", "native-two", "native-three"),
    "attention-only": ("q-o-1", "q-o-2", "q-o-3"),
    "full-plora": ("distilled", "two", "three-half"),
}
DISPLAY = {
    "original": "Original",
    "attention-only": "Attention-only PLoRA",
    "full-plora": "Full PLoRA",
}
COLUMNS = tuple(SOURCE)
DEPTHS = (1, 2, 3)
check = ev.ev.check


def model_name(value):
    # Preserve old command lines without silently running an ablation.
    aliases = {"plora": "attention-only", "distilled": "full-plora"}
    if value in aliases:
        selected = aliases[value]
        print(
            f"Legacy --model {value} runs {DISPLAY[selected]}. "
            f"Use --model {selected} to reproduce it.",
            file=sys.stderr,
        )
        return selected
    return value


def label(system, depth):
    return SOURCE[system][depth - 1]


def schedule(system, depth):
    # Both adapter settings use the same strengths within a row.
    if system == "attention-only":
        system = "full-plora"
    return ev.SCHEDULES[label(system, depth)]


def feedback_changes(records, gold):
    """Count changes in correctness when the feedback components are enabled."""
    result = {}
    for depth in DEPTHS:
        attention = label("attention-only", depth)
        full = label("full-plora", depth)
        fixed = lost = 0
        for row, key in zip(records, gold, strict=True):
            was_correct = row[attention] == key
            now_correct = row[full] == key
            fixed += now_correct and not was_correct
            lost += was_correct and not now_correct
        result[str(depth)] = {"fixed": fixed, "lost": lost, "net": fixed - lost}
    return result


def table(panel, parquet):
    """Replay every archived choice against the pinned benchmark's answer keys."""
    existing, previous, cases = ev.panel(panel, parquet)
    summary = ev.ev.read(DATA / "scores.json")
    check(
        summary["columns"] == {k: list(v) for k, v in SOURCE.items()}
        and summary["column_labels"] == DISPLAY,
        "Unexpected mapping of adapter settings to saved predictions",
    )
    scores = summary["panels"][panel]
    with (DATA / f"{panel}.csv").open(newline="") as f:
        records = list(csv.DictReader(f))
    check(
        [r["id"] for r in records] == [r["id"] for r in existing],
        "Different question order",
    )
    check(
        set(scores) == {label(k, d) for k in COLUMNS for d in DEPTHS},
        "Expected nine settings",
    )
    for system in COLUMNS:
        for depth in DEPTHS:
            key = label(system, depth)
            chosen = [r[key] for r in records]
            check(all(x in tuple("ABCD") for x in chosen), "Bad answer")
            count = sum(x == c[2] for x, c in zip(chosen, cases, strict=True))
            item = scores[key]
            check(
                item["correct"] == count and item["n"] == len(cases),
                "Wrong score for " + key,
            )
            check(item["strengths"] == schedule(system, depth), "Different schedule")
            if key in previous:
                check(
                    chosen == [r[key] for r in existing]
                    and item["logits_sha256"] == previous[key]["logits_sha256"],
                    "Prior answers changed",
                )
    check(
        feedback_changes(records, [case[2] for case in cases])
        == summary["feedback_changes"][panel],
        "Different paired counts",
    )
    return cases, records, scores


def show(panel, scores):
    print("ARC-Challenge" if panel == "pooled" else "ARC-Easy")
    print("Passes", "".join(f"{DISPLAY[key]:>22}" for key in COLUMNS))
    for depth in DEPTHS:
        cells = []
        for system in COLUMNS:
            r = scores[label(system, depth)]
            value = f"{r['correct']}/{r['n']} {r['correct'] / r['n']:.1%}"
            cells.append(f"{value:>22}")
        print(f"{depth:6d}", "".join(cells))
    print("One distilled checkpoint. Attention-only PLoRA disables learned feedback.")


def context(ink, plora, attn, model, state, system, depth):
    values = schedule(system, depth)
    if system == "original":
        return ink.configured(model, passes=depth, strength=0)
    check(values == list(attn.STRENGTHS[depth]), "Different adapter strengths")
    if system == "attention-only":
        return attn.configured(model, state, values)
    return plora.configured(model, state, values)


def replay(args, cases, records, scores):
    import inkling_deloop as ink
    import plora
    import torch

    import attention_only as attn

    n = args.limit or len(cases)
    model, tok = ink.load_base(args.base, args.device)
    key = label(args.model, args.passes)
    data = []
    with torch.no_grad():
        state = plora.load_adapter(model) if args.model != "original" else None
        with context(ink, plora, attn, model, state, args.model, args.passes):
            for case, ref in zip(cases[:n], records[:n], strict=True):
                choice, logits = ink.answer(model, tok, *case[:2])
                data.append({"id": ref["id"], "choice": choice, "logits": logits})
    correct = sum(r["choice"] == c[2] for r, c in zip(data, cases[:n], strict=True))
    changes = sum(r["choice"] != c[key] for r, c in zip(data, records[:n], strict=True))
    hashed = ev.ev.logit_hash(data)
    print(
        f"{args.panel}  {DISPLAY[args.model]}  {args.passes} pass(es)  {correct}/{n}  {correct / n:.1%}"
    )
    print("Changed answers", changes)
    full = n == len(cases)
    if full:
        print("Exact option scores", hashed == scores[key]["logits_sha256"])
    if args.out:
        with args.out.open("x") as stream:
            json.dump(
                {
                    "panel": args.panel,
                    "model": args.model,
                    "model_label": DISPLAY[args.model],
                    "strengths": schedule(args.model, args.passes),
                    "passes": args.passes,
                    "items": data,
                },
                stream,
                indent=2,
                allow_nan=False,
            )
    if args.strict:
        check(not changes, "Some answers differed")
        if full:
            check(hashed == scores[key]["logits_sha256"], "Option scores differed")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--panel",
        choices=("pooled", "easy"),
        default="pooled",
        help="pooled = 942 four-choice ARC-Challenge questions",
    )
    p.add_argument(
        "--parquet", type=Path, help="Existing copy of the pinned question file"
    )
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--audit",
        action="store_true",
        help="Score all nine saved settings without loading Inkling",
    )
    mode.add_argument(
        "--model",
        type=model_name,
        choices=COLUMNS,
        help="original runs Inkling alone. attention-only disables the learned "
        "feedback components of the same adapter used by full-plora.",
    )
    p.add_argument("--passes", type=int, choices=DEPTHS)
    p.add_argument("--limit", type=int)
    p.add_argument(
        "--strict",
        action="store_true",
        help="Check choices and the full-panel option score hash",
    )
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--base", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.audit and any(
        (
            args.passes is not None,
            args.limit is not None,
            args.strict,
            args.out,
            args.base,
        )
    ):
        p.error("Use --audit with --panel and optionally --parquet only")
    if args.model and args.passes is None:
        p.error("Use --passes with --model")
    if args.out and args.out.exists():
        p.error("The output must be a new file")
    cases, records, scores = table(args.panel, args.parquet)
    if args.audit:
        show(args.panel, scores)
        return
    if args.limit is not None and not 1 <= args.limit <= len(cases):
        p.error(f"Choose a limit from 1 to {len(cases)}")
    replay(args, cases, records, scores)


if __name__ == "__main__":
    main()
