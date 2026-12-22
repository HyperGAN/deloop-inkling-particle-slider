"""Freeze the three ARC panels used by the ParticleGAN search from pinned public Parquet files."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import pyarrow.parquet as pq

VALIDATION = "395a5c88d1580d69855fbaee9450270578df1ad5af6259771cd0a42c20e99f05"
EXPECTED = "16a7c8edc82801217aa7a6f34487f130a2dba30811db4fb06fae7a755d471827"


def prepare(validation, test, destination):
    manifest = json.loads(Path(__file__).with_name("arc-challenge-24.json").read_text())
    fixed = manifest["ids"]
    panels = {}
    for name, path, checksum, size in (
        ("dev48", validation, VALIDATION, 48),
        ("original24", test, manifest["file_sha256"], 24),
        ("new96", test, manifest["file_sha256"], 96),
    ):
        if sha256(path.read_bytes()).hexdigest() != checksum:
            raise ValueError(f"wrong ARC data file: {path}")
        rows = pq.ParquetFile(path).read(use_threads=False).to_pylist()
        eligible = {
            r["id"]: r
            for r in rows
            if len(r["choices"]["text"]) == 4
            and r["answerKey"] in r["choices"]["label"]
        }
        ids = (
            fixed
            if name == "original24"
            else sorted(
                set(eligible) - set(fixed),
                key=lambda i: sha256(
                    ("inkling-empf-v1:" + name + ":" + i).encode()
                ).digest(),
            )[:size]
        )
        panels[name] = [eligible[i] for i in ids]
    payload = (json.dumps(panels, indent=2) + "\n").encode()
    if sha256(payload).hexdigest() != EXPECTED:
        raise ValueError("ARC panel replay mismatch")
    destination.write_bytes(payload)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--validation", type=Path, required=True)
    ap.add_argument("--test", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    prepare(args.validation, args.test, args.out)
