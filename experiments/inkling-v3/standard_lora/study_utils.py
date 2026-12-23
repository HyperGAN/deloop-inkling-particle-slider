"""Shared data and runtime checks for deloop's standard LoRA comparison."""

import csv
import hashlib
import json
import os
import re
from contextlib import ExitStack, contextmanager
from pathlib import Path

import pyarrow.parquet as pq

TRAIN_SHA = "e488c1587ffdcfc8443f916c53488a95cd471c5790e0746c6bfe4cecf20962cb"
CALIBRATION_SHA = "477542648779b778de96d34186118f1d6d1e5b31552c66a4d391deee9ae402e7"
STRENGTH = 0.5
RIDGE = 0.01
ROWS = 16
TARGETS = {
    f"projections.layer_{i}_{kind}_proj": f"model.layers.{i}.self_attn.{kind}_proj.linear"
    for i in range(6, 18)
    for kind in ("q", "o")
}


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return Path(path).read_text(encoding="utf-8")


def load(path):
    return json.loads(read(path))


def record(path, data):
    path = Path(path)
    text = json.dumps(data, indent=2, allow_nan=False) + "\n"
    if path.exists():
        check(read(path) == text, f"Conflicting evidence {path.name}")
        return
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def keys(path):
    return tuple("base_model.model." + path + f".lora_{k}.weight" for k in "AB")


def column(file):
    with Path(file).open(newline="") as f:
        return [x["id"] for x in csv.DictReader(f)]


def questions(file, ids, digest):
    """Read only the prompt and answer choices from the pinned source."""
    check(sha(file) == digest, "Unexpected ARC file")
    rows = (
        pq.ParquetFile(file)
        .read(columns=["id", "question", "choices"], use_threads=False)
        .to_pylist()
    )
    data = {row["id"]: row for row in rows}
    check(len(data) == len(rows) and len(set(ids)) == len(ids), "Duplicate ARC IDs")
    outputs = []
    for qid in ids:
        row = data[qid]
        check(len(row["choices"]["text"]) == 4, "Expected four options")
        outputs.append((qid, row["question"], row["choices"]["text"]))
    return outputs


def stem(s):
    return " ".join(re.findall(r"\w+", s.casefold()))


@contextmanager
def ordered(model):
    """Use the release study's ordered BF16 expert implementation."""
    import expert_dispatch
    from inkling_deloop import PackedExperts

    with ExitStack() as scope:
        for layer in model.model.layers:
            module = layer.mlp
            original = module.experts
            check(
                type(original) is PackedExperts
                and original.resident
                and not original.training
                and original.num_experts == 128
                and all(t.is_cuda and not t.requires_grad for t in original.buffers()),
                "Expected the frozen, resident v3 base",
            )
            scope.callback(setattr, module, "experts", original)
            module.experts = expert_dispatch._Experts(original, 16)
        yield
