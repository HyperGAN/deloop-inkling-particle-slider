"""Audit the addendum without a GPU or run a fixed system on the same ARC panel."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import evaluate_arc as arc
import numpy as np

ROOT = Path(__file__).resolve().parent
EVIDENCE = ROOT / "evaluation/two_pass"
# Each entry has an adapter name and a fixed list of traversal strengths.
SYSTEMS = {
    "separate": ("separate-896", [0, 0.75]),
    "original-896": ("896", [0, 0.75]),
    "original-1792": ("1792", [0.25, 1]),
    "one-pass": ("separate-896", [0.5]),
    "one-pass-selected": ("separate-896", [0.4375]),
    "separate-constant": ("separate-896", [0.5, 0.5]),
    "separate-full": ("separate-896", [0, 1]),
    "1792-constant": ("1792", [0.5, 0.5]),
    "1792-full": ("1792", [0, 1]),
    "control-0.5": ("896", [0.5]),
    "control-0.5625": ("896", [0.5625]),
    "longer-0.5": ("1792", [0.5]),
    "longer-1": ("1792", [1]),
    "t1": (None, [0]),
    "t2": (None, [0, 0]),
    "t3": (None, [0, 0, 0]),
}
DIAGNOSTIC = "teacher-assisted-1792"
LABELS = [*SYSTEMS, DIAGNOSTIC]


def read(file):
    return json.loads(file.read_text())


def check(ok, message):
    if not ok:
        raise ValueError(message)


def logit_hash(rows):
    # A portable record of the four option scores, in question order.
    data = [[r["id"], *r["logits"]] for r in rows]
    return hashlib.sha256(
        json.dumps(data, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def paired(a, b):
    if len(a) != len(b) or not len(a):
        raise ValueError("Missing paired questions")
    n = len(a)
    gains = sum(x and not y for x, y in zip(a, b, strict=True))
    losses = sum(y and not x for x, y in zip(a, b, strict=True))
    count = gains + losses
    p = min(
        1.0,
        2 * sum(math.comb(count, i) for i in range(min(gains, losses) + 1)) / 2**count,
    )
    draw = np.random.default_rng(18).multinomial(
        n, [gains / n, losses / n, (n - count) / n], 100000
    )
    lo, hi = np.quantile((draw[:, 0] - draw[:, 1]) * 100 / n, [0.025, 0.975])
    return {
        "n": n,
        "gained": gains,
        "lost": losses,
        "net": gains - losses,
        "pp": 100 * (gains - losses) / n,
        "lo": float(lo),
        "hi": float(hi),
        "p": p,
    }


def archived(panel, cases):
    with (EVIDENCE / "predictions.csv").open(newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["panel"] in arc.PANELS[panel]]
    check(len(rows) == len(cases) == arc.SIZES[panel], "Different panel length")
    for r, (_, _, _, meta) in zip(rows, cases, strict=True):
        check(
            (r["id"], r["panel"]) == (meta["id"], meta["panel"])
            and set(r) == {"panel", "id", *LABELS}
            and all(r[k] in tuple("ABCD") for k in LABELS)
            and all(r[k] == meta[k] for k in LABELS if k in meta),
            "Wrong row or different baseline",
        )
    return rows


def audit_grid(cases):
    with (EVIDENCE / "validation_grid.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    check(
        [r["id"] for r in rows] == [r[3]["id"] for r in cases],
        "Validation order mismatch",
    )
    doc = read(EVIDENCE / "schedules.json")
    for name in ("separate", "1792"):
        grid = doc[name]
        totals = {}
        points = [
            (a, b) for a in (0, 0.25, 0.5, 0.75, 1) for b in (0, 0.25, 0.5, 0.75, 1)
        ]
        for a, b in sorted(points, key=lambda p: (p[0] != p[1], *p)):
            key = f"{a:g}-{b:g}"
            col = f"{name}/{key}"
            check(all(r[col] in tuple("ABCD") for r in rows), "Invalid answer")
            totals[key] = sum(
                r[col] == case[2] for r, case in zip(rows, cases, strict=True)
            )
        const = list(totals)[:5]
        check(
            totals == grid["scores"]
            and max(totals, key=totals.get) == grid["selected"]["any"]
            and max(const, key=totals.get) == grid["selected"]["constant"],
            "Selection differs",
        )
        print(name, "verified all 25 settings", grid["selected"])


def audit(panel, cases, rows, table):
    outcomes = {}
    for name in LABELS:
        hits = [r[name] == case[2] for r, case in zip(rows, cases, strict=True)]
        matches = sum(r[name] == r["t3"] for r in rows)
        outcomes[name] = hits
        saved = table[name]
        check(
            (len(rows), sum(hits), matches)
            == (saved["n"], saved["correct"], saved["matches_t3"]),
            f"Wrong totals for {name}",
        )
        print(f"{name:25s} {sum(hits):3d}/{len(rows)}  {sum(hits) / len(rows):.1%}")
    print(
        "The teacher-assisted row uses real second-pass states. It is a diagnostic only."
    )
    if panel == "validation":
        audit_grid(cases)
    if panel == "pooled":
        pairs = read(EVIDENCE / "paired.json")
        for item in pairs:
            check(
                paired(outcomes[item["a"]], outcomes[item["b"]]) == item["result"],
                "Paired results differ",
            )
        print("Verified paired comparisons", len(pairs))


def replay(args, cases, rows, table):
    import inkling_deloop as ink
    import torch

    import two_pass as runner

    n = len(cases) if args.limit is None else args.limit
    adapter, strengths = SYSTEMS[args.system]
    model, tokenizer = ink.load_base(args.base, args.device)
    outputs = []
    with torch.no_grad():
        context = (
            runner.configured(model, adapter, strengths)
            if adapter is not None
            else ink.configured(model, passes=len(strengths), strength=0)
        )
        with context:
            for question, options, _, meta in cases[:n]:
                label, scores = ink.answer(model, tokenizer, question, options)
                outputs.append({"id": meta["id"], "choice": label, "logits": scores})
    correct = sum(r["choice"] == q[2] for r, q in zip(outputs, cases[:n], strict=True))
    changed = sum(
        r["choice"] != ref[args.system]
        for r, ref in zip(outputs, rows[:n], strict=True)
    )
    print(f"{args.panel} {args.system}  {correct}/{n}  {correct / n:.1%}")
    print("Choices different from archive", changed)
    digest = logit_hash(outputs)
    if n == len(cases):
        print(
            "Exact option logit hash match",
            digest == table[args.system]["logits_sha256"],
        )
    if args.out:
        with args.out.open("x") as f:
            json.dump(
                {
                    "panel": args.panel,
                    "system": args.system,
                    "correct": correct,
                    "different": changed,
                    "logits_sha256": digest,
                    "items": outputs,
                },
                f,
                indent=2,
                allow_nan=False,
            )
    if args.strict and (
        changed or (n == len(cases) and digest != table[args.system]["logits_sha256"])
    ):
        raise RuntimeError("Requested exact replay differed from archive")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel", default="pooled", choices=tuple(arc.PANELS))
    p.add_argument(
        "--audit",
        action="store_true",
        help="Verify archived choices against AI2 without loading the model",
    )
    p.add_argument("--system", choices=tuple(SYSTEMS))
    p.add_argument("--base", type=Path, help="Existing Inkling v3 directory")
    p.add_argument("--device", default="cuda:0")
    p.add_argument(
        "--parquet",
        type=Path,
        help="Matching ARC-Challenge split, otherwise downloaded from AI2",
    )
    p.add_argument("--limit", type=int)
    p.add_argument(
        "--strict",
        action="store_true",
        help="Require identical choices and, on a full panel, exact logits",
    )
    p.add_argument("--out", type=Path, help="Write the replay to a new JSON file")
    args = p.parse_args()
    if args.audit and (
        args.limit is not None or args.system or args.out or args.strict
    ):
        p.error("--audit verifies all systems on the full selected panel")
    if args.limit is not None and not 1 <= args.limit <= arc.SIZES[args.panel]:
        p.error("Choose a positive limit up to the size of the panel")
    if args.out and args.out.exists():
        p.error("The output file already exists")
    cases = arc.load_panel(args.panel, args.parquet)
    rows = archived(args.panel, cases)
    table = read(EVIDENCE / "scores.json")[args.panel]
    if args.audit:
        audit(args.panel, cases, rows, table)
    else:
        args.system = args.system or "separate"
        replay(args, cases, rows, table)


if __name__ == "__main__":
    main()
