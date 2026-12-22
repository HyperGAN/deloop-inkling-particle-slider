"""Replace one option token by the decision token, leaving all other content slots unchanged."""

from hashlib import sha256

from joint2_content import ContentCorpus, table_hash

POLICY = "question1-options2-decision1-v1"


def substitute(table, identifier, length):
    start = (
        int.from_bytes(sha256(("omit:" + identifier).encode()).digest()[:8], "little")
        % 3
    )
    mixed = []
    for visit, (q, *options) in enumerate(table):
        if len(options) != 3 or max(options) >= length - 1:
            raise ValueError("expected three option positions before the decision")
        del options[(start + visit) % 3]
        mixed.append((q, *options, length - 1))
    if len(mixed) != 4 or len({v for row in mixed for v in row}) != 13:
        raise ValueError(
            "expected twelve distinct content positions and a repeated final position"
        )
    return tuple(mixed)


def planned(original):
    tables = [
        list(map(list, substitute(t, k, original["bounds"][k][-1])))
        for k, t in zip(original["training_ids"], original["tables"], strict=True)
    ]
    return {
        **original,
        "policy": POLICY,
        "tables": tables,
        "sha256": table_hash(tables),
        "source_table": original["sha256"],
    }


class MixedCorpus(ContentCorpus):
    position_policy = POLICY

    def __init__(self, records, corpus_sha, memory_sha, rt, spans):
        super().__init__(records, corpus_sha, memory_sha, rt, spans)
        self.tables = tuple(
            substitute(t, row["question_id"], len(row["ids"]))
            for row, t in zip(records, self.tables, strict=True)
        )
        self.table_sha = table_hash(self.tables)
