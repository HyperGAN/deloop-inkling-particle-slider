"""Freeze disjoint ARC training-only items for teacher distillation without answer keys."""

import argparse
import hashlib
import json
import re
from pathlib import Path

import pyarrow.parquet as pq

SOURCE_SHA = "e488c1587ffdcfc8443f916c53488a95cd471c5790e0746c6bfe4cecf20962cb"


def question_key(row):
    return " ".join(re.findall(r"\w+", row["question"].casefold()))


def build(root, benchmarks):
    path = root / "data/arc-train.parquet"
    if hashlib.sha256(path.read_bytes()).hexdigest() != SOURCE_SHA:
        raise ValueError("ARC training source mismatch")
    panels = json.loads(benchmarks.read_text())
    blocked = [r for group in panels.values() for r in group]
    ids = {r["id"] for r in blocked}
    stems = {question_key(r) for r in blocked}
    rows = pq.ParquetFile(path).read(use_threads=False).to_pylist()
    ordered = sorted(
        rows,
        key=lambda r: hashlib.sha256(
            ("inkling-reasoning-448-v1:" + r["id"]).encode()
        ).digest(),
    )
    kept = []
    for r in ordered:
        q = question_key(r)
        if r["id"] in ids or q in stems or len(r["choices"]["text"]) != 4:
            continue
        ids.add(r["id"])
        stems.add(q)
        kept.append({k: r[k] for k in ("id", "question", "choices")})
        if len(kept) == 480:
            break
    if len(kept) != 480:
        raise ValueError("insufficient unique training questions")
    result = dict(
        source="https://huggingface.co/datasets/allenai/ai2_arc/tree/210d026faf9955653af8916fad021475a3f00453/ARC-Challenge",
        split="train",
        source_sha256=SOURCE_SHA,
        protected_evaluation_ids=len(blocked),
        train=kept[:448],
        probe=kept[448:],
    )
    dest = root / "data/teacher-prompts.json"
    content = json.dumps(result, indent=2) + "\n"
    if dest.exists() and dest.read_text() != content:
        raise ValueError("split would change")
    dest.write_text(content)
    print(
        len(kept[:448]),
        len(kept[448:]),
        len(blocked),
        hashlib.sha256(content.encode()).hexdigest(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("benchmarks", type=Path)
    a = p.parse_args()
    build(a.root, a.benchmarks)
