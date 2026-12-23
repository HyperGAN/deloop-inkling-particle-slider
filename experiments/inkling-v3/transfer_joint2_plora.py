"""Supplement the locked Easy transfer with the same student's fixed one-pass default.

These arms were fixed separately, before Easy inference or access to answer
keys. This is an accuracy comparison. It makes no timing comparison with the
primary three arms, which use the unmodified reference dispatch.
"""

import argparse
import os
from pathlib import Path

import torch

import audit_joint2_selective as a
import bench_joint2_three_pass as bench
import transfer_joint2_selective as study

ROOT = a.OUT / "easy-fixed"
PLAN = ROOT / "plan.json"
ARMS = {"native-one": [0], "plora-one": [0.5], "native-two": [0, 0]}
check = bench.ev.check


def protocol():
    rows, doc = study.verify_plan()
    check(
        a.sha(study.PLAN)
        == "13e643a6564e7cadc0edbe7d239893ea378a18e0f857c1736df85a22c9bec4ab",
        "Different transfer cohort",
    )
    return rows, {
        "transfer": a.sha(study.PLAN),
        "source": {
            p.name: a.sha(p)
            for p in [
                Path(__file__),
                Path(bench.__file__),
                Path(bench.driver.__file__),
                Path(bench.dispatch.__file__),
            ]
        },
        "release": a.RELEASE_SHA,
        "question_count": len(doc["ids"]),
        "arms": ARMS,
        "probes": [0, 127, 255],
        "policy": "Fixed separate-896 RAW student at half strength vs native one and two passes. Same 256 held-out Easy questions. No tuning. Accuracy only. Seal all six arms before reading answers.",
    }


@torch.no_grad()
def live():
    rows, doc = protocol()
    check(
        doc == a.read(PLAN) and not bench.get_token(), "Protocol or environment changed"
    )
    check(
        a.sha(Path(os.environ["ANON"]) / "SHA256SUMS") == doc["release"],
        "Changed public files",
    )
    model, tok = bench.ink.load_base(Path(os.environ["BASE"]))
    state = bench.tp.read_state(bench.tp.NEW, next(model.parameters()).device, True)
    prompts = [
        bench.ink.encode_question(tok, r["question"], r["choices"]["text"])
        for r in rows
    ]
    before = bench.hooks(model)
    expected = {}
    for i in doc["probes"]:
        ids, letters = prompts[i]
        for mode, values in ARMS.items():
            with bench.tp.configured(model, strengths=values):
                expected[i, mode] = bench.ink.last_logits(model, ids)[letters].tolist()
    fingerprint = a.sha(PLAN)
    with bench.ordered(model):
        for (i, mode), scores in expected.items():
            check(
                bench.infer(model, state, prompts[i], ARMS[mode])["logits"] == scores,
                "Different reference predictions",
            )
        for i, row in enumerate(rows):
            p = ROOT / f"{i:03d}.json"
            if not p.exists():
                answers = {
                    k: bench.infer(model, state, prompts[i], v) for k, v in ARMS.items()
                }
                a.save(
                    p,
                    {
                        "plan": fingerprint,
                        "index": i,
                        "id": row["id"],
                        "answers": answers,
                    },
                )
            saved = a.read(p)
            check(
                (saved["plan"], saved["index"], saved["id"])
                == (fingerprint, i, row["id"]),
                "Changed row",
            )
            if (i + 1) % 64 == 0:
                print("Recorded", i + 1, flush=True)
    check(
        bench.hooks(model) == before and model.model.config.loop_num_passes == 3,
        "Hooks leaked",
    )
    a.save(
        ROOT / "closed.json",
        {p.name: a.sha(p) for p in [ROOT / f"{i:03d}.json" for i in range(256)]},
    )
    print("Sealed three extra arms on 256 questions. 36 reference logits matched.")


def score():
    rows, doc = protocol()
    check(doc == a.read(PLAN), "Different protocol")
    for folder in (study.ROOT, ROOT):
        check(
            a.read(folder / "closed.json")
            == {f"{i:03d}.json": a.sha(folder / f"{i:03d}.json") for i in range(256)},
            "Missing responses",
        )
    answers = {k: [] for k in ARMS}
    for i, row in enumerate(rows):
        r = a.read(ROOT / f"{i:03d}.json")
        check(r["id"] == row["id"] and r["plan"] == a.sha(PLAN), "Different question")
        for k, v in ARMS.items():
            s = r["answers"][k]
            check(
                s["calls"]["layers"] == 12 * len(v)
                and s["choice"] == "ABCD"[s["logits"].index(max(s["logits"]))],
                "Different path",
            )
            answers[k].append({"id": r["id"], **s})
    keys = {
        r["id"]: r["answerKey"]
        for r in study.read_fields(study.FILE, "id", "answerKey")
    }
    gold = ["ABCD"[r["choices"]["label"].index(keys[r["id"]])] for r in rows]
    correct = {
        k: [r["choice"] == y for r, y in zip(series, gold, strict=True)]
        for k, series in answers.items()
    }
    counts = {k: sum(a) for k, a in correct.items()}
    report = {
        "plan": a.sha(PLAN),
        "closed": a.sha(ROOT / "closed.json"),
        "correct": counts,
        "hash": {k: bench.ev.logit_hash(series) for k, series in answers.items()},
        "paired": bench.ev.paired(correct["plora-one"], correct["native-one"]),
    }
    a.save(ROOT / "results.json", report)
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["lock", "live", "score"])
    opts = p.parse_args()
    if opts.action == "lock":
        check(
            not list(study.ROOT.glob("[0-9]*.json")),
            "Must lock before the first Easy prediction",
        )
        ROOT.mkdir(exist_ok=True)
        a.save(PLAN, protocol()[1])
        print(a.sha(PLAN))
    elif opts.action == "live":
        live()
    else:
        score()
