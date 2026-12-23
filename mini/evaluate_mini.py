"""Archived PLoRA schedules and fallback. See compare_passes.py for standard LoRA."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import evaluate_arc as arc
import evaluate_two_pass as ev
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parent
EVIDENCE = ROOT / "evaluation/mini"
EASY_SHA = "4160597d618ae851c7eb04e281574f3f654776216ac6b6641588d64527b47177"
CUTS = {20: 4.249967575073242, 30: 5.299924850463867}
SCHEDULES = {
    "native-one": [0],
    "plora-one": [0.5],
    "native-two": [0, 0],
    "two": [0, 0.75],
    "native-three": [0, 0, 0],
    "three-half": [0.5, 0.5, 0.5],
    "three-continue": [0, 0.75, 0],
    "three-repeat": [0, 0.75, 0.75],
    "three-last": [0, 0, 0.75],
    "three-light": [0, 0, 0.25],
    "three-quarter": [0.25, 0.25, 0.25],
    "three-strong": [0.75, 0.75, 0.75],
    "three-unit-last": [0, 0, 1],
}
# User-facing names for the full adapter. Resolve them to the columns in this archive.
FULL_MODES = {
    "full-plora-1": "plora-one",
    "full-plora-late": "two",
    "full-plora-3": "three-half",
}
MODE_NAMES = {v: k for k, v in FULL_MODES.items()}
MODES = (*(MODE_NAMES.get(k, k) for k in SCHEDULES), "adaptive-20", "adaptive-30")


def panel(name, parquet):
    table = ev.read(EVIDENCE / "scores.json")[name]
    with (EVIDENCE / f"{name}.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    ids = {r["id"] for r in rows}
    n = {"pooled": 942, "validation": 247, "easy": 256}[name]
    ev.check(len(rows) == len(ids) == n, "Unexpected panel size or duplicate ID")
    if name != "easy":
        cases = arc.load_panel(name, parquet)
        for row, (_, _, _, old) in zip(rows, cases, strict=True):
            ev.check(
                row["id"] == old["id"]
                and all(
                    row["native-" + arm] == old[label]
                    for arm, label in (("one", "t1"), ("two", "t2"), ("three", "t3"))
                ),
                "Different question order or baseline",
            )
    else:
        if parquet is None:
            parquet = hf_hub_download(
                "allenai/ai2_arc",
                "ARC-Easy/test-00000-of-00001.parquet",
                revision=arc.SPEC["arc_revision"],
                repo_type="dataset",
                token=False,
            )
        ev.check(
            hashlib.sha256(Path(parquet).read_bytes()).hexdigest() == EASY_SHA,
            "Different ARC-Easy split",
        )
        options = {
            r["id"]: r
            for r in pq.ParquetFile(parquet).read(use_threads=False).to_pylist()
        }
        train = {
            i
            for subset in ev.read(arc.EVIDENCE / "train_ids.json").values()
            for i in subset
        }
        with (arc.EVIDENCE / "predictions.csv").open(newline="") as stream:
            old_ids = {r["id"] for r in csv.DictReader(stream)}
        ev.check(not ids & (train | old_ids), "Easy panel overlaps previous IDs")
        cases = []
        for row in rows:
            q = options[row["id"]]
            choices = q["choices"]
            ev.check(len(choices["text"]) == 4, "Requires four options")
            key = choices["label"].index(q["answerKey"])
            cases.append((q["question"], choices["text"], "ABCD"[key], row))
    return rows, table, cases


def audit(name, rows, table, cases):
    if name == "validation":
        margins = sorted(float(r["two_gap"]) for r in rows)
        for pct, limit in CUTS.items():
            ev.check(
                margins[round(pct * len(rows) / 100) - 1] == limit,
                "Different calibration",
            )
    for system, reference in table.items():
        hits = []
        sent = 0
        for row, case in zip(rows, cases, strict=True):
            answer = row[system]
            ev.check(answer in tuple("ABCD"), "Invalid answer")
            if system.startswith("adaptive-"):
                threshold = CUTS[int(system.split("-")[1])]
                rerun = float(row["two_gap"]) <= threshold
                expected = row["native-three" if rerun else "two"]
                ev.check(answer == expected, "Wrong fallback decision")
                sent += rerun
            hits.append(answer == case[2])
        ev.check(
            (sum(hits), len(hits), sent)
            == (reference["correct"], reference["n"], reference["fallbacks"]),
            "Different score for " + system,
        )
        print(
            f"{MODE_NAMES.get(system, system):21s} {sum(hits):3d}/{len(hits)}  {sum(hits) / len(hits):.1%}",
            f"  {sent} fallbacks" if sent else "",
        )
    if name == "pooled":
        study = ev.read(EVIDENCE / "selection.json")["continuation"]
        extra = study["choices"]
        sent_ids = {r["id"] for r in rows if float(r["two_gap"]) <= CUTS[20]}
        ev.check(
            set(extra) == sent_ids
            and all(v in tuple("ABCD") for v in extra.values())
            and study["strengths"] == SCHEDULES["three-continue"],
            "Different continuation subset",
        )
        hits = [
            extra.get(r["id"], r["two"]) == c[2]
            for r, c in zip(rows, cases, strict=True)
        ]
        ev.check(
            sum(hits) == study["combined_correct"]
            and sum(h for r, h in zip(rows, hits, strict=True) if r["id"] in sent_ids)
            == study["subset_correct"],
            "Different continuation score",
        )
        print(
            f"Continue diagnostic   {sum(hits)}/{len(hits)}  {sum(hits) / len(hits):.1%}   {len(extra)} continuations"
        )


def replay(args, rows, table, cases):
    import inkling_deloop as ink
    import torch

    import adaptive
    import plora

    cfg = SCHEDULES.get(args.mode)
    n = args.limit or len(rows)
    model, tok = ink.load_base(args.base, args.device)
    outputs = []
    with torch.no_grad():
        state = plora.load_adapter(model) if cfg is None or any(cfg) else None
        if cfg is None:
            pct = int(args.mode.split("-")[1])
            ev.check(adaptive.CUTS[pct] == CUTS[pct], "Inconsistent threshold")
            for question, options, _, row in cases[:n]:
                answer = adaptive.score(
                    model,
                    state,
                    *ink.encode_question(tok, question, options),
                    budget=pct,
                )
                outputs.append({"id": row["id"], **answer})
        else:
            ctx = (
                plora.configured(model, state, cfg)
                if state is not None
                else ink.configured(model, passes=len(cfg), strength=0)
            )
            with ctx:
                for question, options, _, row in cases[:n]:
                    letter, scores = ink.answer(model, tok, question, options)
                    outputs.append(
                        {"id": row["id"], "choice": letter, "logits": scores}
                    )
    score = sum(r["choice"] == q[2] for r, q in zip(outputs, cases[:n], strict=True))
    different = sum(
        r["choice"] != ref[args.mode] for r, ref in zip(outputs, rows[:n], strict=True)
    )
    digest = ev.logit_hash(outputs)
    mismatch = n == len(rows) and digest != table[args.mode]["logits_sha256"]
    print(
        f"{args.panel}  {MODE_NAMES.get(args.mode, args.mode)}  {score}/{n}  {score / n:.1%}"
    )
    print("Changed choices", different)
    if cfg is None:
        sent = sum(r["rerun"] for r in outputs)
        print("Native fallbacks", sent)
        mismatch = mismatch or any(
            r["rerun"] != (float(s["two_gap"]) <= CUTS[pct])
            for r, s in zip(outputs, rows[:n], strict=True)
        )
    if n == len(rows):
        print("Exact logit hash match", digest == table[args.mode]["logits_sha256"])
    if args.out:
        with args.out.open("x") as stream:
            json.dump(
                {
                    "system": args.mode,
                    "mode": MODE_NAMES.get(args.mode, args.mode),
                    "panel": args.panel,
                    "correct": score,
                    "logits_sha256": digest,
                    "items": outputs,
                },
                stream,
                indent=2,
                allow_nan=False,
            )
    if args.strict and (different or mismatch):
        raise RuntimeError("Exact replay differed from the archive")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--panel", choices=("pooled", "validation", "easy"), default="pooled"
    )
    p.add_argument(
        "--audit",
        action="store_true",
        help="Rescore all archived systems without the model",
    )
    p.add_argument(
        "--mode",
        type=lambda mode: MODE_NAMES.get(
            "two" if mode == "full-plora-2" else mode, mode
        ),
        choices=MODES,
        help="PLoRA only. One pass on Challenge or a scheduled second pass on Easy by default",
    )
    p.add_argument("--base", type=Path)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--parquet", type=Path, help="Pinned split file for offline use")
    p.add_argument("--limit", type=int)
    p.add_argument(
        "--strict",
        action="store_true",
        help="Check answers, fallback decisions and, on complete panels, all logit hashes",
    )
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.audit and (args.mode or args.limit is not None or args.out or args.strict):
        p.error(
            "Audits use every question and setting. Omit --mode, --limit, --out and --strict."
        )
    if args.out and args.out.exists():
        p.error("Output path must be new")
    rows, table, cases = panel(args.panel, args.parquet)
    if args.audit:
        audit(args.panel, rows, table, cases)
        return
    mode = args.mode or ("full-plora-late" if args.panel == "easy" else "full-plora-1")
    args.mode = FULL_MODES.get(mode, mode)
    if args.mode == "two":
        print(
            "Archived two-pass PLoRA uses strengths 0 then 0.75. For fixed strength 0.5, run compare_passes.py --model full-plora --passes 2."
        )
    if args.mode not in table:
        p.error(
            "Available settings for this panel include "
            + ", ".join(MODE_NAMES.get(k, k) for k in table)
        )
    if args.limit is not None and not 1 <= args.limit <= len(rows):
        p.error(f"Choose a limit between 1 and {len(rows)}")
    replay(args, rows, table, cases)


if __name__ == "__main__":
    main()
