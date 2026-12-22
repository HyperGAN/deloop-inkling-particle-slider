"""Reserve a second ARC test set before the matched candidate screen starts."""

import argparse
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq
from prepare_reasoning_split import question_key


def reserve(
    root,
    destination=None,
    salt="inkling-answer-position-independent-v1:",
    exclude=(),
    count=96,
):
    if count <= 0:
        raise ValueError("audit count must be positive")
    fixed = json.loads(Path(__file__).with_name("arc-challenge-24.json").read_text())
    path = root.parent / "inkling-v3-arc-challenge-24/arc-challenge-test.parquet"
    if hashlib.sha256(path.read_bytes()).hexdigest() != fixed["file_sha256"]:
        raise ValueError("wrong ARC test release")
    archive = json.loads(
        (root.parent / "inkling-v3-empf-loop-shortcuts/panels.json").read_text()
    )
    split = json.loads((root / "data/teacher-prompts.json").read_text())
    blocked = [
        r
        for group in (*archive.values(), split["train"], split["probe"])
        for r in group
    ]
    for extra in exclude:
        blocked.extend(json.loads(extra.read_text()))
    ids = {r["id"] for r in blocked}
    stems = {question_key(r) for r in blocked}
    all_rows = pq.ParquetFile(path).read(use_threads=False).to_pylist()
    order = sorted(
        all_rows,
        key=lambda r: hashlib.sha256((salt + r["id"]).encode()).digest(),
    )
    selected = []
    for r in order:
        stem = question_key(r)
        if (
            r["id"] in ids
            or stem in stems
            or len(r["choices"]["text"]) != 4
            or r["answerKey"] not in r["choices"]["label"]
        ):
            continue
        ids.add(r["id"])
        stems.add(stem)
        selected.append(r)
        if len(selected) == count:
            break
    if len(selected) != count:
        raise ValueError("insufficient separate audit questions")
    data = (json.dumps(selected, indent=2) + "\n").encode()
    out = destination or root / "data/independent96.json"
    if out.exists() and data != out.read_bytes():
        raise ValueError("audit set would change")
    out.write_bytes(data)
    print(f"Audit{count}", hashlib.sha256(data).hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--destination", type=Path)
    p.add_argument("--salt", default="inkling-answer-position-independent-v1:")
    p.add_argument("--exclude", nargs="*", default=(), type=Path)
    p.add_argument("--count", type=int, default=96)
    args = p.parse_args()
    reserve(args.root, args.destination, args.salt, args.exclude, args.count)
