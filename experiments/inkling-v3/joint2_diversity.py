"""Prepare a matched two-visit training pool without touching any new answer labels."""

from collections import Counter
from hashlib import sha256

import pyarrow.parquet as pq
import torch
from anima_joint2 import Joint2Corpus
from arc_benchmark import encode
from compare_joint2_v20 import require
from freeze_joint2_confirmation import key
from joint2_content import positions_for_content, table_hash
from joint2_positions import RotatingJoint2Corpus, position_table
from prepare_reasoning_split import SOURCE_SHA
from run_anima_joint2 import ARCHIVE, SOURCE
from run_empf import MODEL, read
from run_joint2_content import ROOT as CONTENT
from run_joint2_rotation import ROOT as ROTATION
from run_reasoning_screen import digest, frozen_json
from score_joint2_long import historical_panels
from teacher_message_check import split_regions
from transformers import AutoTokenizer

ROOT = CONTENT.with_name("inkling-joint2-v21-data896-896")
SALT = "inkling-reasoning-448-v1:"
N = 448
POLICIES = ("fixed", "rotated", "content", "wide")


def development_leader(scores):
    """Rank current one-pass RAWs on the same 439 items before any confirmation."""
    require(
        set(scores) == set(POLICIES)
        and all(
            type(t) == int and 0 <= t <= 192 and type(v) == int and 0 <= v <= 247
            for t, v in scores.values()
        ),
        "wrong development counts",
    )
    # Tie precedence is fixed in advance. No trace or panel subset is used.
    return max(POLICIES, key=lambda name: sum(scores[name]))


def extend_pool(rows, blocked, extra=N):
    ids = {row["id"] for row in blocked}
    stems = {key(row) for row in blocked}
    selected = []
    for q in sorted(rows, key=lambda r: sha256((SALT + r["id"]).encode()).digest()):
        if q["id"] in ids or key(q) in stems:
            continue
        if len(q["choices"]["label"]) != 4 or len(q["choices"]["text"]) != 4:
            continue
        ids.add(q["id"])
        stems.add(key(q))
        selected.append({k: q[k] for k in ("id", "question", "choices")})
        if len(selected) == extra:
            return selected
    raise ValueError("insufficient additional four-option training rows")


def two_visits(parent, bounds, offset):
    if parent == "fixed":
        return position_table(bounds[-1], offset)[:1] * 2
    if parent == "rotated":
        return position_table(bounds[-1], offset)[:2]
    if parent in ("content", "wide"):
        return positions_for_content(bounds, offset)[:2]
    raise ValueError("unrecognized sampling policy")


def offset_of(ids):
    return int.from_bytes(
        sha256(torch.tensor(ids, dtype=torch.long).numpy().tobytes()).digest()[:8],
        "little",
    )


def pool():
    train = SOURCE / "data/teacher-prompts.json"
    parquet = SOURCE / "data/arc-train.parquet"
    protected = CONTENT / "confirmation/panel.json"
    expected = read(CONTENT / "plan.json")
    require(
        digest(train) == expected["corpus_sha256"]
        and digest(parquet) == SOURCE_SHA
        and digest(protected) == read(CONTENT / "confirmation/protocol.json")["panel"]
        and digest(ROTATION / "transfer/validation.json")
        == expected["validation_sha256"],
        "frozen input changed",
    )
    heritage = read(ARCHIVE / "inkling-v3-empf-loop-shortcuts/panels.json")
    original = read(train)
    old = historical_panels()
    blocked = (
        original["train"]
        + original["probe"]
        + heritage["original24"]
        + heritage["dev48"]
        + old["separate96"][0]
        + old["audit96"][0]
        + read(ROTATION / "transfer/validation.json")
        + read(protected)
    )
    require(
        len(blocked)
        == len({q["id"] for q in blocked})
        == len({key(q) for q in blocked})
        == 1375,
        "prior splits disagree",
    )
    available = (
        pq.ParquetFile(parquet)
        .read(columns=["id", "question", "choices"], use_threads=False)
        .to_pylist()
    )
    rows = original["train"] + extend_pool(available, blocked)
    require(
        len(rows) == 2 * N
        and all(set(q) == {"id", "question", "choices"} for q in rows),
        "unexpected training labels",
    )
    return {
        "train": rows,
        "probe": original["probe"],
        "training_source": SOURCE_SHA,
        "original": digest(train),
        "salt": SALT,
        "blocked_ids_and_stems": len(blocked),
        "confirmation_hash": digest(protected),
    }


def stage():
    root = ROOT
    root.mkdir(exist_ok=True)
    for folder in ("proof", "data", "source"):
        (root / folder).mkdir(exist_ok=True)
    inputs = pool()
    frozen_json(root / "data/teacher-prompts.json", inputs)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    indexed = {}
    for q in inputs["train"]:
        tokens, _ = encode(tokenizer, q)
        ids = tokens[0].tolist()
        a, b, c = split_regions(tokenizer, q, ids)
        bounds = (a, b, c, len(ids))
        off = offset_of(ids)
        require(
            a == 33 and len(ids) - c == 5 and min(b - a, (c - b) // 3) >= 4,
            "template or span changed",
        )
        indexed[q["id"]] = {"bounds": list(bounds), "offset": off}
    require(len(indexed) == 896, "duplicate training keys")
    frozen_json(root / "data/spans.json", indexed)
    prior = read(CONTENT / "positions.json")
    older = read(ROTATION / "positions.json")
    for i, q in enumerate(inputs["train"][:N]):
        info = indexed[q["id"]]
        for label, reference in (("rotated", older), ("content", prior)):
            t = two_visits(label, **info)
            require(
                list(map(list, t)) == reference["tables"][i][:2],
                "original policy changed",
            )
    pre = {
        "hypothesis": "More unique teacher problems may reduce the transfer gap. Hold total optimizer updates, batch size, schedule, terminal strength and architecture constant.",
        "selection": "If capacity permits, take the highest number correct on the 192 + 247 prior questions among the four terminal step-896 RAWs at strength 1. Tie order is fixed, rotated, content, wide. Exclude all 384 confirmation questions.",
        "criterion": "Correct A-D choices on the disjoint 384 compared to the parent. Report paired gains and losses.",
        "data_sha256": digest(root / "data/teacher-prompts.json"),
        "spans_sha256": digest(root / "data/spans.json"),
        "training_rows": 896,
        "added": 448,
        "original_probes": 32,
        "visits": 2,
        "updates": 896,
        "seed": 18,
        "no_answer_keys": True,
        "preparation": "Original order extended with 448 additional ARC Challenge training items. Exclude IDs and normalized stems of 1375 earlier or reserved rows.",
        "selector": "Terminal RAW only. No diagnostics, replies or confirmation results used for selection.",
    }
    frozen_json(root / "data/design.json", pre)
    sizes = [v["bounds"][-1] for v in list(indexed.values())[N:]]
    print(
        "Verified unlabeled extension",
        len(sizes),
        sum(sizes),
        max(sizes),
        pre["data_sha256"],
        flush=True,
    )


def get_table(parent):
    span = read(ROOT / "data/spans.json")
    rows = read(ROOT / "data/teacher-prompts.json")["train"]
    tables = [list(map(list, two_visits(parent, **span[q["id"]]))) for q in rows]
    return {
        "parent": parent,
        "sha256": table_hash(tables),
        "tables": tables,
        "visits": 2,
        "ids": [q["id"] for q in rows],
        "bounds": [span[q["id"]]["bounds"] for q in rows],
    }


class SelectedStates:
    """A gather-only view of the saved teacher tensors at the precommitted sites."""

    def __init__(self, locations, values):
        self.index = {p: i for i, p in enumerate(locations)}
        if len(self.index) != len(locations) or len(values) != len(locations):
            raise ValueError("sparse cache locations differ")
        self.values = values

    def __getitem__(self, positions):
        return self.values[[self.index[p] for p in positions]]


class TwoVisitCorpus(RotatingJoint2Corpus):
    """Identical row and condition construction with two balanced visits of 896."""

    def __init__(self, records, corpus_sha, memory_sha, rt, table, *, checking=False):
        Joint2Corpus.__init__(self, records, corpus_sha, memory_sha, rt)
        self.position_policy = f"data896-{table['parent']}-first-two-visits-v1"
        self.tables = tuple(tuple(map(tuple, rows)) for rows in table["tables"])
        require(
            len(records) == len(self.tables) == (2 if checking else 896)
            and all(
                r["question_id"] == table["ids"][i]
                and len(r["ids"]) == table["bounds"][i][-1]
                and self.tables[i]
                == two_visits(table["parent"], table["bounds"][i], r["offset"])
                for i, r in enumerate(records)
            ),
            "invalid paired training positions",
        )
        self.table_sha = table_hash(self.tables)
        require(self.table_sha == table["sha256"], "changed two-visit table")
        self._active = None
        self._reads = Counter()

    def identity(self):
        return {**super().identity(), "visits": 2}

    def begin_update(self, game):
        require(game.completed_steps < 896, "two-visit table exhausted")
        super().begin_update(game)


if __name__ == "__main__":
    stage()
