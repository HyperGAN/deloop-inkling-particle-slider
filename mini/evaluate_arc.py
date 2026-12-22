"""Rescore archived predictions or run the released adapter on the exact ARC panels."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).absolute().parent
SPEC = json.loads((ROOT / "joint2.json").read_text())
EVIDENCE = ROOT / "evaluation"
PANELS = {
    "fresh": ("fresh",),
    "prior": ("prior-a", "prior-b"),
    "pooled": ("prior-a", "prior-b", "fresh"),
    "validation": ("validation",),
}
SIZES = {"fresh": 174, "prior": 768, "pooled": 942, "validation": 247}
NAMES = {"1792": "longer", "896": "control"}


def load_panel(panel, parquet=None):
    split = "validation" if panel == "validation" else "test"
    if parquet is None:
        parquet = hf_hub_download(
            repo_id="allenai/ai2_arc",
            repo_type="dataset",
            token=False,
            filename=f"ARC-Challenge/{split}-00000-of-00001.parquet",
            revision=SPEC["arc_revision"],
        )
    if (
        hashlib.sha256(Path(parquet).read_bytes()).hexdigest()
        != SPEC["arc_sha256"][split]
    ):
        raise ValueError("Different ARC source revision or split")
    data = pq.ParquetFile(parquet).read(use_threads=False).to_pylist()
    source = {q["id"]: q for q in data}
    with (EVIDENCE / "predictions.csv").open(newline="") as f:
        records = [r for r in csv.DictReader(f) if r["panel"] in PANELS[panel]]
    train = {
        k
        for values in json.loads((EVIDENCE / "train_ids.json").read_text()).values()
        for k in values
    }
    ids = {r["id"] for r in records}
    if (
        len(ids) != len(records)
        or len(ids) != SIZES[panel]
        or ids & train
        or len(source) != len(data)
    ):
        raise ValueError("Incorrect panel size or duplicate IDs")
    cases = []
    for record in records:
        q = source[record["id"]]
        label = q["choices"]["label"].index(q["answerKey"])
        if len(q["choices"]["text"]) != 4 or not 0 <= label < 4:
            raise ValueError("Expected four options and a valid key")
        cases.append((q["question"], q["choices"]["text"], "ABCD"[label], record))
    return cases


def audit(panel, cases):
    # The prediction archive contains choices only. Recover keys from the public source.
    row_name = {"pooled": "all_test_panels", "prior": "known"}.get(panel, panel)
    with (EVIDENCE / "accuracy.csv").open(newline="") as f:
        table = {
            r["point"]: int(r["correct"])
            for r in csv.DictReader(f)
            if r["panel"] == row_name
        }
    for system in list(cases[0][-1])[2:]:
        n = sum(r[system] == gold for _, _, gold, r in cases)
        if n != table[system]:
            raise RuntimeError(f"{system} differs from the recorded score")
        print(f"{system:18s} {n:3d}/{len(cases)}   {n / len(cases):.1%}")


def replay(args, cases):
    from inkling_deloop import answer, configured, load_base

    a = args.system
    native = a.startswith("t")
    passes = int(a[1:]) if native else 1
    strength = (
        (0.0 if native else SPEC["adapters"][a]["default_strength"])
        if args.strength is None
        else args.strength
    )
    if not 0 <= strength <= 1.5 or (native and strength != 0):
        raise ValueError("Use a strength in [0, 1.5] for one-pass sliders only")
    ref = a if native else (f"{NAMES[a]}-{strength:g}" if strength else "t1")
    if args.limit is not None:
        if not 1 <= args.limit <= len(cases):
            raise ValueError("Use a positive limit up to the panel size")
        cases = cases[: args.limit]
    model, tokenizer = load_base(args.base, args.device)
    correct = 0
    differences = []
    outputs = []
    with configured(model, adapter=a, strength=strength, passes=passes):
        for question, options, gold, r in cases:
            guess, logits = answer(model, tokenizer, question, options)
            correct += guess == gold
            if ref in r and r[ref] != guess:
                differences.append(r["id"])
            outputs.append({"id": r["id"], "choice": guess, "logits": logits})
    print(f"{args.panel} {ref}   {correct}/{len(cases)}   {correct / len(cases):.1%}")
    if ref in cases[0][-1]:
        print(f"Choices differing from the release archive: {len(differences)}")
        if differences:
            print("First differing IDs", differences[:10])
    if args.out:
        with args.out.open("x") as stream:
            json.dump(
                {
                    "system": a,
                    "strength": strength,
                    "panel": args.panel,
                    "correct": correct,
                    "items": outputs,
                },
                stream,
                allow_nan=False,
                indent=2,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", choices=tuple(PANELS), default="fresh")
    parser.add_argument(
        "--audit",
        action="store_true",
        help="Verify all archived choices against the public key without loading the model.",
    )
    parser.add_argument(
        "--system", choices=("t1", "t2", "t3", "896", "1792"), default="1792"
    )
    parser.add_argument(
        "--strength", type=float, help="Default 0.5 on both student models"
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--base",
        type=Path,
        help="Existing v3 directory, otherwise download the pinned weights",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--parquet",
        type=Path,
        help="Existing ARC-Challenge file, otherwise download the pinned split",
    )
    parser.add_argument(
        "--out", type=Path, help="Write per-question logits to a new JSON file"
    )
    args = parser.parse_args()
    if args.audit and any(x is not None for x in (args.strength, args.out, args.limit)):
        parser.error(
            "--audit verifies every archived system on the entire specified panel"
        )
    cases = load_panel(args.panel, args.parquet)
    if args.audit:
        audit(args.panel, cases)
    else:
        replay(args, cases)


if __name__ == "__main__":
    main()
