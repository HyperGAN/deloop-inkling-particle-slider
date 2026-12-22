"""Lock strengths on validation, then run the predefined 942-question replication."""

import argparse
from pathlib import Path

import torch
from deloop_inkling.native_inkling import set_passes

import audit_controller as audit
import controller_trial as trial
import score_controller as score
import score_joint2_scale as old
from compare_joint2_v20 import require
from controller_trial import ALPHAS, CONTROLS, END, ROOT, SCREEN, VAL, raw
from freeze_joint2_confirmation import key as stem
from probe_joint2_transfer import outcome
from report_joint2_content import paired_interval
from run_empf import read
from run_reasoning_screen import digest, frozen_json
from search_checkpoint_alpha import encoded

SPLITS = ("known", "fresh")
ARCHIVE = (
    "t1",
    "t2",
    "t3",
    "control-0.5",
    "control-0.5625",
    "longer-0.4375",
    "longer-0.5",
)


def checked():
    require((ROOT / "decision.json").exists(), "finish validation before testing")
    return audit.decision()


def spec(name, step, alpha, rows, lock):
    return {
        "source": digest(Path(__file__)),
        "scoring": digest(Path(score.__file__)),
        "runtime": digest(Path(old.__file__)),
        "master": old.MASTER,
        "panel": old.answer_digest(rows),
        "n": len(rows),
        "raw": digest(raw(name, step)),
        "name": name,
        "step": step,
        "strength": alpha,
        "selection": digest(lock),
        "passes": 1,
        "dispatch": old.stage.execution()[1],
    }


def serial(rt, queries, slider, name, step, alpha, dest, rows, lock):
    contract = spec(name, step, alpha, rows, lock)
    score.run_point(rt, queries, slider, alpha, dest, contract)
    return audit.check_point(dest, rows, contract)


@torch.no_grad()
def final_validation():
    choice = checked()
    require(choice["promote"], "cannot tune on an unpromoted entrant")
    name = choice["winner"]
    proof = audit.check_training(name, END)
    rows = read(VAL)
    dest = ROOT / "final-validation"
    dest.mkdir(exist_ok=True)
    rt, queries = old.layout.open_panel(rows, old.OUT / "validation/prefix")
    set_passes(rt.model, 1)
    observed = {}
    with old.ordered(rt):
        slider, meta = score.load(name, raw(name, END), rt.model.model)
        try:
            require(meta["steps"] == END, "incorrect end checkpoint")
            for a in ALPHAS:
                observed[a] = serial(
                    rt,
                    queries,
                    slider,
                    name,
                    END,
                    a,
                    dest / f"{a:g}",
                    rows,
                    ROOT / "decision.json",
                )
        finally:
            slider.close()
    require(
        observed[0.0] == read(old.OUT / "validation/t1/answer.json"),
        "trained bypass drift",
    )
    counts = {a: v["correct"] for a, v in observed.items()}
    a = trial.best(counts, ALPHAS)
    doc = {
        "name": name,
        "step": END,
        "raw": proof["raw"],
        "audit": proof,
        "screen": digest(ROOT / "decision.json"),
        "n": len(rows),
        "selection": a,
        "correct": counts[a],
        "scores": {f"{k:g}": v for k, v in counts.items()},
        "answers": {
            f"{k:g}": digest(dest / f"{k:g}" / "answer.json") for k in observed
        },
    }
    frozen_json(ROOT / "final-decision.json", doc)
    print("Latest validation", name, a, counts[a], flush=True)


def final_choice(choice):
    require(choice["promote"], "missing promotion")
    doc = read(ROOT / "final-decision.json")
    name = choice["winner"]
    require(
        doc["screen"] == digest(ROOT / "decision.json")
        and doc["name"] == name
        and doc["step"] == END
        and doc["raw"] == digest(raw(name, END)),
        "changed final checkpoint",
    )
    scores = {}
    rows = read(VAL)
    for a in ALPHAS:
        dest = ROOT / "final-validation" / f"{a:g}"
        require(
            doc["answers"][f"{a:g}"] == digest(dest / "answer.json"),
            "changed validation outcomes",
        )
        scores[a] = audit.check_point(
            dest, rows, spec(name, END, a, rows, ROOT / "decision.json")
        )["correct"]
    require(
        doc["selection"] == trial.best(scores, ALPHAS)
        and doc["correct"] == scores[doc["selection"]],
        "wrong validation winner",
    )
    return doc


def split_check(rows):
    pool = read(trial.OLD / "data/teacher-prompts.json")["train"]
    val = read(VAL)
    test = [row for side in SPLITS for row in rows[side]]
    total = pool + val + test
    require(
        [len(pool), len(val), len(test)] == [896, 247, 942]
        and [r["id"] for r in pool] == read(trial.OLD / "positions.json")["ids"]
        and all(set(row) == {"id", "question", "choices"} for row in pool)
        and len({r["id"] for r in total})
        == len({stem(r) for r in total})
        == len(total),
        "label leakage or duplicated prompt across panels",
    )
    return {
        "training": len(pool),
        "validation": len(val),
        "test": len(test),
        "distinct_ids": len(total),
        "distinct_normalized_stems": len(total),
        "training_answer_keys": 0,
        "rows_sha256": old.answer_digest(total),
    }


def references(rows):
    require(
        old.locked() == {"control": 0.5625, "larger": 0.46875, "longer": 0.4375},
        "changed archive",
    )
    prior = {k: [] for k in ARCHIVE}
    for split in SPLITS:
        folder = old.OUT / split
        plan = read(folder / "plan.json")
        require(
            plan["raw"] == old.sources()
            and plan["master"] == old.MASTER
            and plan["panel"] == old.answer_digest(rows[split]),
            "prior panel differs",
        )
        outcomes = read(folder / "outcomes.json")
        for k in ARCHIVE:
            record = read(folder / k / "answer.json")
            require(
                audit.verify_items(record["items"], rows[split])
                == record
                == outcomes[k],
                "prior answer mismatch",
            )
            prior[k].extend(record["items"])
    expected = [247, 558, 894, 762, 760, 753, 765]
    require(
        [outcome(prior[k])["correct"] for k in ARCHIVE] == expected,
        "changed prior counts",
    )
    return prior


def open_test(rows):
    rt = old.layout.dense(21)
    queries = []
    entries = {}
    for split in SPLITS:
        q = encoded(rt, rows[split])
        prefix = old.OUT / split / "prefix"
        require((prefix / "manifest.json").exists(), "missing prior prefix manifest")
        entries.update(old.layout.collect(rt, prefix, [x[2] for x in q]))
        queries.extend(q)
    require(len(queries) == len(entries) == 942, "duplicate prompt")
    rt.release_prefix(entries)
    rt.load_experts(range(6, 24))
    set_passes(rt.model, 1)
    return rt, queries


def systems(choice, step):
    if step == SCREEN:
        return {
            k: (k, choice["selected"][k]) for k in (*CONTROLS, choice["winner"])
        }, ROOT / "decision.json"
    doc = final_choice(choice)
    return {
        f"latest-{a:g}": (doc["name"], a)
        for a in dict.fromkeys((doc["selection"], 0.5))
    }, ROOT / "final-decision.json"


def summary(step, choice, results, primary, lock):
    rows = {}
    teachers = results["t3"]
    for key, items in results.items():
        require(
            len(items) == 942 and len({r["id"] for r in items}) == 942,
            "incomplete panel",
        )
        rows[key] = {
            "correct": outcome(items)["correct"],
            "agreement": sum(
                s["choice"] == t["choice"] for s, t in zip(items, teachers, strict=True)
            ),
            "first768": outcome(items[:768])["correct"],
            "last174": outcome(items[768:])["correct"],
            "predictions": old.answer_digest(items),
        }
    pairs = {
        f"{k} vs {other}": paired_interval(results[k], results[other])
        for k in primary
        for other in results
        if k != other
    }
    doc = {
        "step": step,
        "n": 942,
        "winner": choice["winner"],
        "selection": digest(lock),
        "settings": {k: {"model": m, "strength": a} for k, (m, a) in primary.items()},
        "results": rows,
        "pairs": pairs,
        "note": "Previously seen ARC-Challenge test questions. Reporting only. Selection locked using 247 validation questions.",
    }
    frozen_json(ROOT / f"replication-{step}/summary.json", doc)
    print("Replication", step, {k: v["correct"] for k, v in rows.items()}, flush=True)
    return doc


@torch.no_grad()
def confirm(step):
    choice = checked()
    primary, lock = systems(choice, step)
    rows = {s: old.questions(s) for s in SPLITS}
    combined = [r for s in SPLITS for r in rows[s]]
    require(
        [len(rows[s]) for s in SPLITS] == [768, 174]
        and len({r["id"] for r in combined}) == 942
        and not {r["id"] for r in combined}.intersection(r["id"] for r in read(VAL)),
        "missing or overlapping ARC questions",
    )
    frozen_json(ROOT / "proof/disjoint.json", split_check(rows))
    results = references(rows)
    root = ROOT / f"replication-{step}"
    root.mkdir(exist_ok=True)
    frozen_json(
        root / "plan.json",
        {k: spec(m, step, a, combined, lock) for k, (m, a) in primary.items()},
    )
    rt, queries = open_test(rows)
    with old.ordered(rt):
        for k, (m, a) in primary.items():
            slider, meta = score.load(m, raw(m, step), rt.model.model)
            try:
                require(
                    meta["steps"] == step and meta["ema_decay"] is None, "different RAW"
                )
                results[k] = serial(
                    rt, queries, slider, m, step, a, root / k, combined, lock
                )["items"]
            finally:
                slider.close()
    return summary(step, choice, results, primary, lock)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "which", choices=("screen", "final-validation", "final-replication")
    )
    a = parser.parse_args()
    with trial.lease():
        if a.which == "final-validation":
            final_validation()
        else:
            confirm(SCREEN if a.which == "screen" else END)
