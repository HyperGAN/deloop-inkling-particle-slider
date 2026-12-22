"""Post-hoc fixed-strength learning curves using only validation and existing RAWs.

No new checkpoint or alpha choice. Never evaluate the intermediate states on
the reserved test questions. Reuse the previous serial controls by question ID.
"""

import fcntl
from pathlib import Path

import score_joint2_scale as scoring
import torch
from compare_joint2_v20 import require
from continue_memory_screen import verified_raw
from joint2_scale import ARM, FOLDER, OLD, ROOT, VAL
from probe_joint2_errors import final_logits, record
from probe_joint2_transfer import outcome
from report_joint2_content import paired_interval
from run_empf import guard, read
from run_reasoning_screen import digest, frozen_json

from deloop_inkling.joint2_slider import load_joint2_checkpoint
from deloop_inkling.native_inkling import set_passes

OUT = ROOT / "validation-curve"
EARLIER = scoring.earlier.OUT / "throughput/serial"
STEPS = (112, 224, 448, 672, 896, 1120, 1344, 1568, 1792)
ALPHAS = (0.5, 1.0)


def configurations():
    return [
        (rows, t, s) for rows in (896, 1792) for t in STEPS if t <= rows for s in ALPHAS
    ]


def name(rows, t, s):
    return f"{rows}-{t}-{s:g}"


def path(rows, t):
    return verified_raw(OLD / ARM if rows == 896 else FOLDER, t)


def prior(rows, t, s, raw, questions, baseline):
    if rows == 896 and t in (112, 448) and s == 1:
        archive = read(EARLIER / str(t) / "data896.json")
        lookup = {x["id"]: x for x in archive["outcome"]["items"]}
        require(
            archive["raw"] == digest(raw) and len(lookup) == 439,
            "changed early reference",
        )
        return [lookup[q["id"]] for q in questions]
    if t in (896, 1792):
        arm = "control" if rows == 896 else ("larger" if t == 896 else "longer")
        require(
            read(scoring.LOCK)["raw"][arm] == digest(raw),
            "different terminal validation state",
        )
        return baseline[scoring.key(arm, s)]["items"]
    return None


def protocol():
    scoring.locked()
    require(
        (scoring.OUT / "fresh/outcomes.json").is_file()
        and (scoring.OUT / "known/outcomes.json").is_file(),
        "complete the locked comparisons first",
    )
    return {
        "role": "Exploratory after the primary result, validation only, no selection or optimizer calls",
        "validation": digest(VAL),
        "size": 247,
        "strengths": list(ALPHAS),
        "steps": list(STEPS),
        "source": digest(Path(__file__)),
        "score": digest(Path(scoring.__file__)),
        "decision": digest(scoring.LOCK),
        "prior_validation": digest(scoring.OUT / "validation/outcomes.json"),
        "benchmark": scoring.benchmark_check(),
        "raw": {name(r, t, s): digest(path(r, t)) for r, t, s in configurations()},
    }


@torch.no_grad()
def run():
    plan = protocol()
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT / "plan.json", plan)
    queries = read(VAL)
    reference = read(scoring.OUT / "validation/outcomes.json")
    rt, trace = scoring.layout.open_panel(queries, scoring.OUT / "validation/prefix")
    require(len(trace) == 247, "wrong validation")
    records = {}
    results = {}
    set_passes(rt.model, 1)
    with scoring.ordered(rt):
        for rows, t, s in configurations():
            k = name(rows, t, s)
            folder = OUT / k
            folder.mkdir(exist_ok=True)
            raw = path(rows, t)
            older = prior(rows, t, s, raw, queries, reference)
            indices = range(247) if older is None else (0, 123, 246)
            items = list(older) if older is not None else [None] * 247
            slider, meta = load_joint2_checkpoint(raw, rt.model.model)
            try:
                require(
                    meta["ema_decay"] is None
                    and meta["steps"] == t
                    and digest(raw) == plan["raw"][k],
                    "wrong RAW",
                )
                with slider.scaled(s):
                    for i in indices:
                        file = folder / f"{i}.json"
                        qid, gold, ids, letters = trace[i]
                        if not file.exists():
                            guard(rt.device)
                            vals = final_logits(rt, ids.to(rt.device), letters, 1)
                            frozen_json(file, record(qid, gold, vals))
                        value = read(file)
                        if older is not None:
                            require(value == older[i], "changed validation logits")
                        items[i] = value
            finally:
                slider.close()
            require(
                [(x["id"], x["gold"]) for x in items] == [row[:2] for row in trace],
                "different validation ids",
            )
            score = outcome(items)
            frozen_json(folder / "outcomes.json", score)
            records[(rows, t, s)] = items
            end = records[(rows, 112, s)]
            result = {
                "questions": rows,
                "step": t,
                "alpha": s,
                "correct": score["correct"],
                "vs112": paired_interval(items, end),
                "sha256": digest(folder / "outcomes.json"),
            }
            if t > 112:
                result["vs_previous"] = paired_interval(
                    items, records[(rows, STEPS[STEPS.index(t) - 1], s)]
                )
            results[k] = result
            print(k, score["correct"], flush=True)
    require(plan == protocol(), "inputs changed")
    frozen_json(OUT / "summary.json", results)


if __name__ == "__main__":
    with (ROOT.parent / f".{ROOT.name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run()
