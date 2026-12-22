"""Reserve a disjoint ARC Challenge panel before starting the next ablations."""

import json
import re
from hashlib import sha256

import pyarrow.parquet as pq
from compare_joint2_v20 import require
from run_anima_joint2 import ARCHIVE, SOURCE
from run_empf import read
from run_joint2_content import ROOT, ROTATION
from run_reasoning_screen import digest, frozen_json
from score_joint2_long import historical_panels

SALT = "inkling-joint2-content-memory-confirmation-v1:"
TEST_SHA = "62f03257e737aed263f55c6abf87c7bb0028a44a6bdd2a26eb1279eb42c1d1e9"


def key(q):
    return re.sub("[^a-z0-9]", "", q["question"].casefold())


def disjoint(rows, excluded, n):
    blocked_ids = {x["id"] for x in excluded}
    blocked_stems = {key(x) for x in excluded}
    selected = []
    for q in sorted(rows, key=lambda q: sha256((SALT + q["id"]).encode()).digest()):
        if q["id"] in blocked_ids or key(q) in blocked_stems:
            continue
        if (
            len(q["choices"]["label"]) != 4
            or len(q["choices"]["text"]) != 4
            or q["answerKey"] not in q["choices"]["label"]
        ):
            continue
        blocked_ids.add(q["id"])
        blocked_stems.add(key(q))
        selected.append(q)
        if len(selected) == n:
            return selected
    raise ValueError("too few unused questions")


def main():
    train = SOURCE / "data/teacher-prompts.json"
    source = ARCHIVE / "inkling-v3-arc-challenge-24/arc-challenge-test.parquet"
    heritage = read(ARCHIVE / "inkling-v3-empf-loop-shortcuts/panels.json")
    validation = ROTATION / "transfer/validation.json"
    plan = read(ROOT / "plan.json")
    require(
        digest(train) == plan["corpus_sha256"]
        and digest(source) == TEST_SHA
        and digest(validation) == plan["validation_sha256"],
        "different source",
    )
    old = historical_panels()
    exclude = (
        read(train)["train"]
        + read(train)["probe"]
        + heritage["original24"]
        + heritage["dev48"]
        + old["separate96"][0]
        + old["audit96"][0]
        + read(validation)
    )
    require(len({q["id"] for q in exclude}) == len(exclude) == 991, "invalid prior set")
    rows = pq.ParquetFile(source).read(use_threads=False).to_pylist()
    fresh = disjoint(rows, exclude, 384)
    out = ROOT / "confirmation"
    out.mkdir(exist_ok=True)
    frozen_json(out / "panel.json", fresh)
    settings = {
        "role": "supplementary confirmation only after configurations and terminal RAWs are frozen",
        "measure": "A–D argmax accuracy in 384 previously unused ARC Challenge test questions",
        "other": "agreements with T3 and KL from its four answer probabilities",
        "seed": 18,
        "strength": 1.0,
        "student_passes": 1,
        "salt": SALT,
        "excluded": len(exclude),
        "n": len(fresh),
        "source": TEST_SHA,
        "panel": digest(out / "panel.json"),
        "no_training": True,
        "exclusions": "Match by ID or normalized alphanumeric question, including all known splits.",
    }
    frozen_json(out / "protocol.json", settings)
    print(json.dumps(settings))


if __name__ == "__main__":
    main()
