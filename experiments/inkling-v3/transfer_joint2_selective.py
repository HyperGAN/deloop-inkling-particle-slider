"""One blind transfer check of the locked ARC-Challenge margin on ARC-Easy.

The setup and inference stages do not read answerKey. Score only after all
predictions exist. Use the same isolated inference environment as the main run.
"""

import argparse
import csv
import hashlib
import json
import os
import re
from pathlib import Path

import evaluate_arc as arc
import evaluate_two_pass as ev
import pyarrow.parquet as pq

import audit_joint2_selective as audit
from report_joint2_selective import paired_seconds

ROOT = audit.OUT / "transfer"
FILE = ROOT / "data/test-00000-of-00001.parquet"
PLAN = ROOT / "plan.json"
REV = "210d026faf9955653af8916fad021475a3f00453"
EXPECTED = "4160597d618ae851c7eb04e281574f3f654776216ac6b6641588d64527b47177"
SALT = "inkling-joint2-selective-arc-easy-20261222-v1"
N = 256
CHECKS = {
    "challenge_train": (
        Path(os.environ["RUNS"])
        / "inkling-v3-arc-train-answer-position-seed18/data/arc-train.parquet",
        "e488c1587ffdcfc8443f916c53488a95cd471c5790e0746c6bfe4cecf20962cb",
    ),
    "challenge_validation": (
        Path(os.environ["VALFILE"]),
        arc.SPEC["arc_sha256"]["validation"],
    ),
    "challenge_test": (Path(os.environ["TESTFILE"]), arc.SPEC["arc_sha256"]["test"]),
    "easy_train": (
        audit.LARGE / "data/arc-easy-train.parquet",
        "b315db8a4be597dc7daa50a4e70d48dd7c990c32085629e6ccd8c926beaa80b5",
    ),
    "historical_prompts": (
        audit.LARGE / "data/teacher-prompts.json",
        "37dee6ee7b8e2a13de1103e3950e57b181e1aa8dfdb5c1f081e01da4160bdb7d",
    ),
}


def read_fields(file, *columns):
    return (
        pq.ParquetFile(file).read(columns=list(columns), use_threads=False).to_pylist()
    )


def stem(r):
    return re.sub("[^a-z0-9]", "", r["question"].casefold())


def selection():
    ev.check(
        audit.sha(FILE) == EXPECTED and arc.SPEC["arc_revision"] == REV,
        "Unexpected transfer source",
    )
    ev.check(
        audit.sha(audit.OUT / "routing.json")
        == "065759d84a0d7d5037aaf234eb2d893e8acb1360c8daeec628206c6f437aa43b",
        "Policy changed",
    )
    blocked = []
    for label, (path, fingerprint) in CHECKS.items():
        ev.check(audit.sha(path) == fingerprint, "Source changed " + label)
        if label == "historical_prompts":
            doc = audit.read(path)
            blocked.extend(doc["train"] + doc["probe"])
        else:
            blocked.extend(read_fields(path, "id", "question"))
    ids = {r["id"] for r in blocked}
    text = {stem(r) for r in blocked}
    choices = []
    all_rows = read_fields(FILE, "id", "question", "choices")
    ev.check(len(all_rows) == len({r["id"] for r in all_rows}), "Duplicate source IDs")

    def rank(r):
        return hashlib.sha256((SALT + "|" + r["id"]).encode()).hexdigest()

    for row in sorted(all_rows, key=rank):
        c = row["choices"]
        if not (len(c["text"]) == len(set(c["label"])) == len(c["label"]) == 4):
            continue
        if row["id"] in ids or stem(row) in text or not stem(row):
            continue
        ids.add(row["id"])
        text.add(stem(row))
        choices.append(row)
    ev.check(len(choices) >= N, "Not enough independent rows")
    batch = choices[:N]
    here = Path(__file__).parent
    manifest = {
        "data": "https://huggingface.co/datasets/allenai/ai2_arc/blob/"
        + REV
        + "/ARC-Easy/"
        + FILE.name,
        "data_sha256": EXPECTED,
        "source_n": len(all_rows),
        "eligible": len(choices),
        "excluded": {k: digest for k, (_, digest) in CHECKS.items()},
        "selection": "First 256 by SHA256(salt + | + question ID), four options, original order. Exclude duplicate ID or normalized stem across all Challenge splits, Easy training, historical prompts or selected rows.",
        "salt": SALT,
        "ids": [r["id"] for r in batch],
        "lock": audit.sha(audit.OUT / "routing.json"),
        "source": {
            k: audit.sha(here / k)
            for k in (
                "joint2_selective.py",
                "late_controller.py",
                "transfer_joint2_selective.py",
                "report_joint2_selective.py",
                "verify_joint2_selective.py",
                "audit_joint2_selective.py",
            )
        },
        "release": audit.RELEASE_SHA,
        "threshold": 4.249967575073242,
        "targets": "One frozen two-pass-to-native policy. Compare fixed two-pass, selected fallback and native three-pass. No fitting or selection. The same v3 weights, strengths and labeling protocol. Save all predictions before reading any answer keys.",
        "timing": "All 256 paired, rotating fixed order, alternating route and native. Synchronize on both sides and include transfer, hooks, routing and logits. Excludes model load and tokenization. One prompt at a time. Warm up both branches on previous validation inputs.",
    }
    return batch, manifest


def lock():
    _, manifest = selection()
    audit.save(PLAN, manifest)
    print(
        "Locked",
        audit.sha(PLAN),
        manifest["source_n"],
        manifest["eligible"],
        len(manifest["ids"]),
    )


def verify_plan():
    batch, manifest = selection()
    ev.check(
        audit.read(PLAN) == manifest
        and audit.calibrate() == audit.read(audit.OUT / "routing.json"),
        "Plan differs",
    )
    return batch, manifest


def live():
    import torch

    import verify_joint2_selective as bench

    batch, manifest = verify_plan()
    bench.check(
        not bench.get_token()
        and all(
            bench.find_spec(k) is None
            for k in ("particle_sliders", "particlegan", "deloop_inkling")
        ),
        "Use clean inference environment",
    )
    bench.check(bench.route.CUTS[20] == manifest["threshold"], "Threshold changed")
    with torch.no_grad():
        model, tok = bench.ink.load_base(Path(os.environ["BASE"]))
        state = bench.route.load(model)
        warm = read_fields(Path(os.environ["VALFILE"]), "id", "question", "choices")
        index = {q["id"]: q for q in warm}
        with (ev.EVIDENCE / "predictions.csv").open(newline="") as stream:
            previous = [
                r["id"] for r in csv.DictReader(stream) if r["panel"] == "validation"
            ]
        for i in (51, 54):
            row = index[previous[i]]
            ids, letters = bench.ink.encode_question(
                tok, row["question"], row["choices"]["text"]
            )
            for arm in ("native", "fixed", "route"):
                bench.measure(model, state, ids, letters, arm)
        phash = audit.sha(PLAN)
        print(
            "No calibration. Transfer", phash, torch.cuda.get_device_name(0), flush=True
        )
        for i, row in enumerate(batch):
            path = ROOT / f"{i:03d}.json"
            if not path.exists():
                ids, letters = bench.ink.encode_question(
                    tok, row["question"], row["choices"]["text"]
                )
                events = {
                    k: bench.measure(model, state, ids, letters, k)
                    for k in bench.order(i)
                }
                bench.commit_row(
                    path,
                    {
                        "plan": phash,
                        "index": i,
                        "id": row["id"],
                        "tokens": len(ids),
                        "events": events,
                    },
                )
            answers = audit.read(path)
            ev.check(
                answers["id"] == row["id"] and answers["plan"] == phash,
                "Question mismatch",
            )
            if (i + 1) % (N // 4) == 0:
                print("Recorded", i + 1, flush=True)
        audit.save(
            ROOT / "closed.json",
            {f"{i:03d}.json": audit.sha(ROOT / f"{i:03d}.json") for i in range(N)},
        )


def score():
    batch, manifest = verify_plan()
    phash = audit.sha(PLAN)
    frozen = audit.read(ROOT / "closed.json")
    ev.check(
        frozen
        == {f"{i:03d}.json": audit.sha(ROOT / f"{i:03d}.json") for i in range(N)},
        "Not all answers frozen",
    )
    live_rows = [audit.read(ROOT / f"{i:03d}.json") for i in range(N)]
    outcomes = {k: [] for k in ("route", "native", "fixed")}
    predicted = {k: [] for k in outcomes}
    n = 0
    for i, (q, r) in enumerate(zip(batch, live_rows, strict=True)):
        ev.check(
            r["id"] == q["id"] and r["index"] == i and r["plan"] == phash,
            "Receipt mismatch",
        )
        events = r["events"]
        ev.check(
            set(events) == set(outcomes)
            and (list(events).index("native") < list(events).index("route"))
            == bool(i % 2),
            "Invalid order",
        )
        original = events["fixed"]["result"]["logits"]
        native = events["native"]["result"]["logits"]
        answer = events["route"]["result"]
        v = sorted(original, reverse=True)
        trigger = v[0] - v[1] <= manifest["threshold"]
        ev.check(
            answer["gap"] == v[0] - v[1]
            and original == answer["first"]
            and trigger == answer["rerun"],
            "Gate discrepancy",
        )
        ev.check(
            answer["logits"] == (native if trigger else original)
            and answer["blocks"] == (66 if trigger else 36),
            "Final score mismatch",
        )
        n += trigger
        for key, packet in events.items():
            logits = packet["result"]["logits"]
            ev.check(len(logits) == 4, "Expected four logits")
            predicted[key].append(logits.index(max(logits)))
        ev.check(answer["choice"] == "ABCD"[predicted["route"][-1]], "Choice mismatch")
    # Only now obtain the Easy keys.
    keys = {q["id"]: q["answerKey"] for q in read_fields(FILE, "id", "answerKey")}
    target = [q["choices"]["label"].index(keys[q["id"]]) for q in batch]
    for arm, letters in predicted.items():
        outcomes[arm] = [a == b for a, b in zip(letters, target, strict=True)]
    report = {
        "plan": phash,
        "closed": audit.sha(ROOT / "closed.json"),
        "n": N,
        "routed": n,
        "correct": {k: sum(hit) for k, hit in outcomes.items()},
        "vs_fixed": ev.paired(outcomes["route"], outcomes["fixed"]),
        "vs_native": ev.paired(outcomes["route"], outcomes["native"]),
        "agreement": sum(
            a == b for a, b in zip(predicted["route"], predicted["native"], strict=True)
        ),
        "exact_fixed_logits": 4 * N,
        "exact_fallback_logits": 4 * n,
        "timing": paired_seconds(live_rows),
    }
    audit.save(ROOT / "results.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("lock", "live", "score"))
    args = p.parse_args()
    {"lock": lock, "live": live, "score": score}[args.stage]()
