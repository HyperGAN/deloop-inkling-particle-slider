"""Compare original Inkling, full PLoRA, distilled PEFT LoRA and attention-only PLoRA."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import answer_changes as matrix
import evaluate_mini as ev

HERE = Path(__file__).resolve().parent
DATA = HERE / "evaluation/standard_lora"
COLUMNS = ("original", "full-plora", "distilled-lora")
NAMES = ("Original", "PLoRA", "Distilled LoRA")
DEPTHS = (1, 2, 3)
check = ev.ev.check
read = ev.ev.read


def setting(model, depth, late=False):
    if model not in matrix.MODELS or depth not in DEPTHS or (late and depth != 2):
        raise ValueError("Unknown model or schedule")
    scale = {
        "original": 0.0,
        "full-plora": 0.5,
        "distilled-lora": 1.0,
        "attention-only": 0.5,
    }[model]
    suffix = "late" if late and scale else str(depth)
    values = [0.0, 1.5 * scale] if late else [scale] * depth
    return f"{model}-{suffix}", values


def conditions(panel):
    for d in (1,) if panel == "validation" else DEPTHS:
        for model in COLUMNS:
            yield setting(model, d)
    if panel != "validation":
        for model in COLUMNS[1:]:
            yield setting(model, 2, True)


def paired(rows, answers, depth, late=False):
    """Compare answer changes. A negative gain over the base is valid."""
    ids = [setting(m, depth, late)[0] for m in COLUMNS]
    correct = [
        [row[k] == gold for k in ids] for row, gold in zip(rows, answers, strict=True)
    ]
    counts = [sum(col) for col in zip(*correct, strict=True)]
    return {
        "source_gain": counts[1] - counts[0],
        "lora_gain": counts[2] - counts[0],
        "fixed": sum(b and not a for _, a, b in correct),
        "lost": sum(a and not b for _, a, b in correct),
        "agreement": sum(row[ids[1]] == row[ids[2]] for row in rows),
    }


def gain_check(changes):
    source = changes["source_gain"]
    gap = abs(changes["lora_gain"] - source)
    return bool(source > 0 and 4 * gap <= abs(source))


def archived(panel):
    """Map old IDs to the full PLoRA setting. Earlier two-pass defaults were timed."""

    def rows(f):
        with f.open(newline="") as stream:
            return list(csv.DictReader(stream))

    previous = HERE / "evaluation"
    old = previous / "mini" if panel == "validation" else previous / "passes"
    data = rows(old / (panel + ".csv"))
    lookup = read(old / "scores.json")
    table = lookup["validation"] if panel == "validation" else lookup["panels"][panel]
    results = {}

    def add(label, source, records=data, metrics=table):
        results[label] = (
            [r[source] for r in records],
            metrics[source]["logits_sha256"],
        )

    add("original-1", "native-one")
    add("full-plora-1", "plora-one")
    if panel != "validation":
        add("original-2", "native-two")
        add("original-3", "native-three")
        add("full-plora-3", "three-half")
        add("full-plora-late", "two")
    if panel == "pooled":
        tp = previous / "two_pass"
        constant = [
            r for r in rows(tp / "predictions.csv") if r["panel"] != "validation"
        ]
        check(
            [r["id"] for r in constant] == [r["id"] for r in data],
            "Changed two-pass order",
        )
        add(
            "full-plora-2",
            "separate-constant",
            constant,
            read(tp / "scores.json")["pooled"],
        )
    return [r["id"] for r in data], results


def table(panel, parquet):
    original, _, cases = ev.panel(panel, parquet)
    ids, existing = archived(panel)
    with (DATA / (panel + ".csv")).open(newline="") as f:
        rows = list(csv.DictReader(f))
    check(
        ids == [r["id"] for r in rows] == [r["id"] for r in original], "Different panel"
    )
    manifest = read(DATA / "scores.json")
    recipe = read(DATA / "distillation.json")
    check(
        manifest["column_labels"] == dict(zip(COLUMNS, NAMES, strict=True)),
        "Wrong model labels",
    )
    check(
        manifest["columns"] == {m: [setting(m, d)[0] for d in DEPTHS] for m in COLUMNS},
        "Column mismatch",
    )
    check(
        recipe["source_sha256"]
        == read(HERE / "plora.json")["sha256"]
        == manifest["source_sha256"]
        and manifest["files"] == recipe["files"],
        "Different teacher or student",
    )
    check(
        hashlib.sha256((DATA / "calibration_ids.json").read_bytes()).hexdigest()
        == recipe["calibration_ids_sha256"],
        "Calibration list changed",
    )
    calibration = set(read(DATA / "calibration_ids.json"))
    check(
        len(calibration) == 896 and not calibration.intersection(ids),
        "Calibration leakage",
    )
    known = manifest["panels"][panel]
    scores = known["scores"]
    check(
        set(dict(conditions(panel))) == set(scores) and set(rows[0]) == {"id", *scores},
        "Missing settings",
    )
    gold = [r[2] for r in cases]
    for key, gains in conditions(panel):
        choices = [r[key] for r in rows]
        check(all(v in tuple("ABCD") for v in choices), "Unknown answer")
        n = sum(a == b for a, b in zip(choices, gold, strict=True))
        item = scores[key]
        check(
            (item["n"], item["correct"], item["strengths"]) == (len(ids), n, gains),
            f"Score or strength changed for {key}",
        )
        if key in existing:
            check(
                (choices, item["logits_sha256"]) == existing[key],
                f"Archive changed for {key}",
            )
    for depth in ("1",) if panel == "validation" else ("1", "2", "3", "late"):
        stats = paired(
            rows, gold, 2 if depth == "late" else int(depth), depth == "late"
        )
        check(known["pairs"][depth] == stats, "Different paired counts")
    if panel == "validation":
        check(
            gain_check(known["pairs"]["1"]) == manifest["validation_gain_check"],
            "Wrong gain check",
        )
    return cases, rows, scores


def check_control(rows, gold):
    """Audit the optional one-pass feedback experiment apart from the main run."""
    summary = read(DATA / "feedback_control.json")
    archive = DATA / "feedback_control.csv"
    check(
        summary["choices_sha256"] == hashlib.sha256(archive.read_bytes()).hexdigest()
        and summary["scores_sha256"]
        == hashlib.sha256((DATA / "scores.json").read_bytes()).hexdigest(),
        "Changed control evidence",
    )
    spec = read(DATA / "distillation.json")
    recipe = summary["recipe"]
    check(
        recipe["files"] == spec["files"]
        and recipe["source"] == spec["source_sha256"]
        and recipe["strengths"] == {"source_q_o": 0, "source_feedback": 0.5, "peft": 1},
        "Unexpected feedback control",
    )
    with archive.open(newline="") as stream:
        extra = list(csv.DictReader(stream))
    check(
        [r["id"] for r in rows] == [r["id"] for r in extra]
        and all(r["choice"] in tuple("ABCD") for r in extra),
        "Wrong control questions",
    )
    hits = sum(x["choice"] == g for x, g in zip(extra, gold, strict=True))
    check(
        (hits, len(rows)) == (summary["correct"], summary["n"]), "Control score changed"
    )
    for mode in ("full-plora-1", "distilled-lora-1"):
        changes = [
            (r[mode], x["choice"], g) for r, x, g in zip(rows, extra, gold, strict=True)
        ]
        expected = {
            "fixed": sum(a != g and b == g for a, b, g in changes),
            "lost": sum(a == g and b != g for a, b, g in changes),
            "agreement": sum(a == b for a, b, _ in changes),
        }
        check(summary["changes_from"][mode] == expected, "Changed control counts")
    return hits


def show(panel, scores):
    title = {
        "pooled": "ARC-Challenge",
        "easy": "ARC-Easy",
        "validation": "ARC-Challenge validation",
    }
    models = matrix.MODELS if "attention-only-1" in scores else COLUMNS
    print(title[panel])
    print(f"{'Passes':<10}" + "".join(f"{matrix.NAMES[m]:>23}" for m in models))
    for d in (1,) if panel == "validation" else (*DEPTHS, "late"):
        cells = []
        for model in models:
            key, _ = setting(model, 2 if d == "late" else d, d == "late")
            info = scores[key]
            value = f"{info['correct']}/{info['n']} {info['correct'] / info['n']:.1%}"
            cells.append(f"{value:>23}")
        label = "2 timed" if d == "late" else str(d)
        print(f"{label:<10}" + "".join(cells))
    print(
        "PLoRA uses 0.5 with or without feedback. Distilled uses standard PEFT LoRA at 1."
    )
    if panel != "validation":
        print("2 timed applies PLoRA at 0.75 or Distilled at 1.5 on pass two only.")


def replay(args, cases, rows, scores):
    import inkling_deloop as ink
    import torch

    key, strengths = setting(args.model, args.passes, args.late_only)
    n = args.limit or len(cases)
    model, tok = ink.load_base(args.base, args.device)
    outputs = []
    with torch.no_grad():
        if args.model == "original":
            ctx = ink.configured(model, passes=args.passes, strength=0)
        elif args.model in ("full-plora", "attention-only"):
            import plora

            run = plora.configured
            if args.model == "attention-only":
                import attention_only

                run = attention_only.configured
            ctx = run(model, plora.load_adapter(model), strengths)
        else:
            import standard_lora

            files = read(DATA / "distillation.json")["files"]
            model = standard_lora.attach(
                model, args.adapter or standard_lora.DEFAULT, expected=files
            )
            ctx = (
                standard_lora.second_only(model)
                if args.late_only
                else standard_lora.configured(model, args.passes)
            )
        with ctx:
            for row, case in zip(rows[:n], cases[:n], strict=True):
                answer, scores4 = ink.answer(model, tok, *case[:2])
                outputs.append({"id": row["id"], "choice": answer, "logits": scores4})
    hits = sum(o["choice"] == c[2] for o, c in zip(outputs, cases[:n], strict=True))
    changes = sum(o["choice"] != r[key] for o, r in zip(outputs, rows[:n], strict=True))
    matches = ev.ev.logit_hash(outputs) == scores[key]["logits_sha256"]
    print(f"{args.panel}  {key}  strengths {strengths}  {hits}/{n}  {hits / n:.1%}")
    print("Changed answers", changes)
    if n == len(cases):
        print("Exact option scores", matches)
    if args.out:
        with args.out.open("x") as f:
            json.dump(
                {
                    "panel": args.panel,
                    "model": args.model,
                    "passes": args.passes,
                    "strengths": strengths,
                    "items": outputs,
                },
                f,
                allow_nan=False,
                indent=2,
            )
    if args.strict:
        check(
            changes == 0 and (n != len(cases) or matches),
            "Replay differs from saved predictions",
        )


def model_name(value):
    return {"plora": "full-plora", "distilled": "distilled-lora"}.get(value, value)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--panel", choices=("pooled", "easy", "validation"), default="pooled"
    )
    p.add_argument("--parquet", type=Path, help="Pinned local copy of this ARC split")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--audit",
        action="store_true",
        help="Check saved answers against ARC without loading a model",
    )
    mode.add_argument(
        "--model",
        choices=matrix.MODELS,
        type=model_name,
        help="Choose the column. plora means full-plora. distilled means the standard PEFT LoRA.",
    )
    p.add_argument("--passes", type=int, choices=DEPTHS)
    p.add_argument(
        "--late-only",
        action="store_true",
        help="Separate two-pass schedule with the first pass off",
    )
    p.add_argument("--limit", type=int)
    p.add_argument(
        "--strict",
        action="store_true",
        help="Require identical answers and, on full runs, identical option scores",
    )
    p.add_argument(
        "--adapter", type=Path, help="Folder containing the two standard LoRA files"
    )
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--base", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument(
        "--differences",
        type=Path,
        metavar="CSV",
        help="With --audit, write differing choices and which methods got each right",
    )
    args = p.parse_args()
    if args.differences and (not args.audit or args.differences.exists()):
        p.error("Use --differences with --audit and a new CSV file")
    if args.audit and (
        args.passes
        or args.limit is not None
        or args.strict
        or args.out
        or args.base
        or args.adapter
        or args.late_only
    ):
        p.error("Use --audit only with --panel, --parquet or --differences")
    if args.adapter and args.model != "distilled-lora":
        p.error("Use --adapter only with --model distilled-lora")
    if args.model and (
        not args.passes or (args.panel == "validation" and args.passes != 1)
    ):
        p.error("Supply --passes. Validation supports one pass only.")
    if args.late_only and (args.passes != 2 or args.model == "original"):
        p.error("Use --late-only with two adapter passes")
    if args.out and args.out.exists():
        p.error("Choose a new output file")
    cases, rows, scores = table(args.panel, args.parquet)
    rows, scores, stats = matrix.load_panel(args.panel, rows, cases, scores)
    if args.audit:
        show(args.panel, scores)
        if args.panel == "pooled":
            print(
                "ParticleGAN checkpoint and exported PLoRA matched on all 942 answers "
                "and all 3,768 option scores at one pass and on the late-only schedule."
            )
        matrix.print_differences(stats)
        if args.differences:
            matrix.write_differences(args.differences, args.panel, rows, cases)
        if args.panel == "pooled" and (DATA / "feedback_control.json").is_file():
            correct = check_control(rows, [q[2] for q in cases])
            print(
                f"Separate diagnostic with LoRA and PLoRA feedback: {correct}/{len(rows)}"
            )
        return
    if args.limit is not None and not 1 <= args.limit <= len(rows):
        p.error(f"Choose a limit from 1 to {len(rows)}")
    replay(args, cases, rows, scores)


if __name__ == "__main__":
    main()
