"""Four balanced visits per prompt, with fresh context and fixed decision slots."""

import json
from collections import Counter
from hashlib import sha256

from anima_joint2 import Joint2Corpus
from empf_tokens import positions

VISITS = 4
POLICY = "decision-rotate-prefix-v1"


def position_table(length, offset):
    """Keep the exact control on visit zero, then fill gaps in the sampled prefix.

    The two context slots are opposite each other in the control. Quarter
    and eighth turns of the same starting point cover the intervening arcs.
    Resolve collisions deterministically without touching any model RNG.
    """
    last = length - 1
    if last < 2 * VISITS:
        raise ValueError("need eight pre-answer tokens for four visits")
    original = positions(length, 0, offset)
    first = (original[0], original[2], last, last)
    table = [first]
    used = set(first)
    for eighths in (2, 1, 3):
        pair = []
        for p in first[:2]:
            candidate = (p + length * eighths // 8) % length
            while candidate in used:
                candidate = (candidate + 1) % length
            pair.append(candidate)
            used.add(candidate)
        table.append((*pair, last, last))
    return tuple(table)


def coverage(tables, visits):
    """Count distinct (prompt, position) pairs, excluding every answer slot."""
    if not 1 <= visits <= VISITS:
        raise ValueError("invalid number of visits")
    return sum(
        len({p for row in t[:visits] for p in row[:2]} - {t[0][-1]}) for t in tables
    )


class RotatingJoint2Corpus(Joint2Corpus):
    """Use the engine's checkpointed step, never a Python lookup counter.

    Balanced G and D permutations each draw every row once per epoch. Both
    phases therefore have the same visit number, even in different orders.
    Core looks up each selected row again while building its condition.
    """

    position_policy = POLICY

    def __init__(self, records, corpus_sha, memory_sha, rt):
        super().__init__(records, corpus_sha, memory_sha, rt)
        self.tables = tuple(position_table(len(r["ids"]), r["offset"]) for r in records)
        self.table_sha = sha256(
            json.dumps(self.tables, separators=(",", ":")).encode()
        ).hexdigest()
        self._active = None
        self._reads = Counter()

    def identity(self):
        return {
            **super().identity(),
            "position_policy": POLICY,
            "position_table_sha256": self.table_sha,
            "visits": VISITS,
        }

    def indices(self, i, visit):
        return self.tables[i][visit]

    def __getitem__(self, i):
        if self._active is None:
            # Initialization and diagnostics must not consume a visit.
            return self.sample(i, 0)
        _, visit = self._active
        row = self.sample(i, visit)
        self._reads[(int(i), row.indices)] += 1
        return row

    def begin_update(self, game):
        if (
            self._active is not None
            or game.provider is not self
            or game.sampling != "balanced"
            or len(self) % game.batch_size
        ):
            raise ValueError("requires balanced whole epochs on this exact provider")
        visit = game.completed_steps * game.batch_size // len(self)
        if not 0 <= visit < VISITS:
            raise ValueError("position table exhausted")
        self._active = (game.completed_steps + 1, visit)
        self._reads.clear()

    def end_update(self, stats):
        tick, visit = self._active
        self._active = None
        if tick != stats["step"]:
            raise ValueError("position trace and optimizer step disagree")
        expected = Counter()
        result = {"visit": visit}
        for phase in ("g", "d"):
            draws = []
            for i in stats[phase + "_rows"]:
                indices = self.tables[i][visit]
                # One lookup for target and live response, one for condition.
                expected[(i, indices)] += 2
                draws.append([i, *indices])
            result[phase] = draws
        if self._reads != expected:
            raise ValueError("observed row positions differ from the matched batch")
        return result
