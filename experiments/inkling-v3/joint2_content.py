"""Four distinct context slots per question per visit. No answer keys or chat tokens."""

import itertools
import json
from collections import Counter
from hashlib import sha256

from anima_joint2 import Joint2Corpus
from joint2_positions import VISITS, RotatingJoint2Corpus

POLICY = "question1-options3-no-template-v1"


def positions_for_content(bounds, offset):
    """Select one question token and one token from each third of the answer text.

    Divide each span into four bins and cycle over them in a deterministic
    order. A hashed offset per span makes every visit reproducible without
    advancing the generator or discriminator RNG. All indices are zero based.
    """
    q, first, end, n = bounds
    if not (
        0 <= q < first < end < n and first - q >= VISITS and end - first >= 3 * VISITS
    ):
        raise ValueError("four visits require four question and twelve option tokens")
    cuts = [q] + [first + (end - first) * i // 3 for i in range(4)]
    slots = []
    for slot, (start, stop) in enumerate(itertools.pairwise(cuts)):
        index = int.from_bytes(
            sha256(f"content4:{offset}:{slot}".encode()).digest()[:8], "little"
        )
        size = stop - start
        slots.append(
            [start + (index + size * t // VISITS) % size for t in (0, 2, 1, 3)]
        )
    result = tuple(zip(*slots, strict=True))
    if len({j for row in result for j in row}) != 4 * VISITS:
        raise ValueError("earlier positions unexpectedly repeated")
    return result


def table_hash(tables):
    return sha256(json.dumps(tables, separators=(",", ":")).encode()).hexdigest()


class ContentCorpus(RotatingJoint2Corpus):
    """Reuse the audited step cursor and actual-read trace, changing only the position table."""

    position_policy = POLICY

    def __init__(self, records, corpus_sha, memory_sha, rt, spans):
        Joint2Corpus.__init__(self, records, corpus_sha, memory_sha, rt)
        self.tables = tuple(
            positions_for_content(spans[row["question_id"]], row["offset"])
            for row in records
        )
        if any(len(row["ids"]) != spans[row["question_id"]][-1] for row in records):
            raise ValueError("saved token count changed")
        self.table_sha = table_hash(self.tables)
        self._active = None
        self._reads = Counter()

    def identity(self):
        return {**super().identity(), "position_policy": self.position_policy}


def compile_tables(tokenizer, source, corpus_sha):
    """Compute the spans from training-only questions and cached token IDs."""
    import torch
    from arc_benchmark import encode
    from run_empf import read
    from run_reasoning_screen import digest
    from teacher_message_check import split_regions

    path = source / "data/teacher-prompts.json"
    if digest(path) != corpus_sha:
        raise ValueError("expected the original training pool")
    prompts = read(path)["train"]
    tables = []
    spans = {}
    for i, row in enumerate(prompts):
        if "answerKey" in row:
            raise ValueError("no training labels allowed")
        packet = torch.load(
            source / f"data/native-pairs/{i:03}.pt",
            weights_only=True,
            map_location="cpu",
            mmap=True,
        )
        ids = packet["ids"]
        tokens, _ = encode(tokenizer, row)
        if packet["question_id"] != row["id"] or tokens[0].tolist() != ids:
            raise ValueError("wrong cached training sequence")
        offset = int.from_bytes(
            sha256(tokens[0].long().numpy().tobytes()).digest()[:8], "little"
        )
        a, b, c = split_regions(tokenizer, row, ids)
        if a != 33 or len(ids) - c != 5:
            raise ValueError("unexpected chat template")
        bounds = [a, b, c, len(ids)]
        spans[row["id"]] = bounds
        tables.append([list(t) for t in positions_for_content(bounds, offset)])
    if len(spans) != len(prompts) or len(tables) != 448:
        raise ValueError("require 448 distinct training inputs")
    return {
        "policy": POLICY,
        "sha256": table_hash(tables),
        "bounds": spans,
        "tables": tables,
        "training_ids": [q["id"] for q in prompts],
        "eligible": sum(c - a for a, b, c, n in spans.values()),
        "distinct_per_epoch": len(tables) * 4,
    }
