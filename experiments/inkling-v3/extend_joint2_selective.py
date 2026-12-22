"""Check the secondary 30% validation threshold without repeating identical work.

Timing is a new matched sample on the same 64 anchors. For accuracy, re-run
every changed path and verify all other calls from the main live replay. These
are research comparisons on an already used panel. No new threshold fitting.
"""

import argparse
import os
from pathlib import Path

import evaluate_arc as arc
import evaluate_two_pass as ev
import numpy as np

import audit_joint2_selective as audit

BASE = audit.OUT
ROOT = BASE / "secondary"
PLAN = ROOT / "plan.json"
SHA = "065759d84a0d7d5037aaf234eb2d893e8acb1360c8daeec628206c6f437aa43b"


def protocol():
    ev.check(audit.sha(BASE / "routing.json") == SHA, "Policy changed")
    original = audit.read(BASE / "routing.json")
    cuts = original["thresholds"]["separate"]
    primary = audit.read(BASE / "pooled.json")
    ev.check(primary["lock"] == SHA, "Rule mismatch")
    changed = [
        i
        for i, r in enumerate(primary["primary"])
        if cuts["20"] < r["gap"] <= cuts["30"]
    ]
    anchors = original["timing_indices"]
    ev.check(len(changed) == 84 and len(anchors) == 64, "Unexpected overlap")
    source = audit.read(BASE / "live/plan.json")["source"]
    source[Path(__file__).name] = audit.sha(Path(__file__))
    ev.check(
        all(audit.sha(Path(__file__).parent / k) == v for k, v in source.items()),
        "Changed inference",
    )
    return {
        "explanation": "Secondary check after archived results. Validate all changed paths at the already calibrated 30% cut, plus the same 64 evenly spaced anchors against native T3, alternating order. Reuse the exact live full prompt for identical paths. Timing covers only the new 64 paired calls.",
        "lock": SHA,
        "archived": audit.sha(BASE / "pooled.json"),
        "source": source,
        "cut": cuts["30"],
        "changed": changed,
        "indices": anchors,
        "run": anchors + [i for i in changed if i not in set(anchors)],
    }


def live():
    import torch

    import verify_joint2_selective as bench

    plan = protocol()
    ev.check(
        plan == audit.read(PLAN) and (BASE / "recount.json").is_file(),
        "Require primary recount",
    )
    ev.check(
        not bench.get_token()
        and all(
            bench.find_spec(k) is None
            for k in ("particle_sliders", "particlegan", "deloop_inkling")
        ),
        "Use the isolated environment",
    )
    ev.check(bench.route.CUTS[30] == plan["cut"], "Threshold mismatch")
    phash = audit.sha(PLAN)

    def perform(key, ids, letters):
        if key == "native":
            return bench.measure(model, state, ids, letters, key)
        torch.cuda.synchronize()
        start = bench.perf_counter()
        r = bench.route.score(model, state, ids, letters, budget=30)
        torch.cuda.synchronize()
        return {"result": r, "seconds": bench.perf_counter() - start}

    with torch.no_grad():
        model, tok = bench.ink.load_base(Path(os.environ["BASE"]))
        state = bench.route.load(model)
        examples = arc.load_panel("pooled", Path(os.environ["TESTFILE"]))
        val = arc.load_panel("validation", Path(os.environ["VALFILE"]))
        for i in (51, 54):
            ids, letters = bench.ink.encode_question(tok, *val[i][:2])
            for key in ("native", "route"):
                perform(key, ids, letters)
        print("New replay", len(plan["run"]), phash, flush=True)
        for j, i in enumerate(plan["run"]):
            path = ROOT / f"{i:03d}.json"
            if path.exists():
                ev.check(audit.read(path)["plan"] == phash, "Other settings")
                continue
            ids, letters = bench.ink.encode_question(tok, *examples[i][:2])
            arms = (
                (["native", "route"] if j % 2 else ["route", "native"])
                if i in plan["indices"]
                else ["route"]
            )
            events = {key: perform(key, ids, letters) for key in arms}
            bench.commit_row(
                path,
                {
                    "plan": phash,
                    "index": i,
                    "id": examples[i][3]["id"],
                    "events": events,
                },
            )
    print("Completed secondary replay", len(plan["run"]), flush=True)


def score():
    plan = protocol()
    ev.check(plan == audit.read(PLAN), "Invalid plan")
    phash = audit.sha(PLAN)
    basehash = audit.sha(BASE / "live/plan.json")
    first = audit.archive("pooled", "separate")
    native = audit.archive("pooled", "t3")
    cases = arc.load_panel("pooled", Path(os.environ["TESTFILE"]))
    primary = audit.read(BASE / "pooled.json")
    cutoff = plan["cut"]
    candidate = []
    streams = []
    flags = []
    for i, (_, _, g, meta) in enumerate(cases):
        original = audit.read(BASE / f"live/{i:03d}.json")
        ev.check(
            original["plan"] == basehash and original["id"] == meta["id"],
            "Missing base record",
        )
        if i in plan["run"]:
            packet = audit.read(ROOT / f"{i:03d}.json")
            ev.check(
                packet["plan"] == phash
                and packet["id"] == meta["id"]
                and packet["index"] == i,
                "Missing secondary record",
            )
        else:
            packet = original
        result = packet["events"]["route"]["result"]
        triggered = audit.gap(first[i]["logits"]) <= cutoff
        prior = original["events"]["route"]["result"]
        ev.check(
            (triggered != prior["rerun"]) == (i in plan["changed"]),
            "Changed path coverage",
        )
        ev.check(
            result["first"] == first[i]["logits"]
            and result["rerun"] == triggered
            and result["blocks"] == (66 if triggered else 36),
            "Gate differs",
        )
        ref = (native if triggered else first)[i]
        ev.check(
            result["logits"] == ref["logits"] and result["choice"] == ref["choice"],
            "Different decisions",
        )
        if i in plan["indices"]:
            events = packet["events"]
            ev.check(
                events["native"]["result"]["logits"] == native[i]["logits"]
                and list(events).index("native") == 1 - plan["indices"].index(i) % 2,
                "Control or timing order differs",
            )
            streams.append(
                (events["route"]["seconds"], events["native"]["seconds"], triggered)
            )
        candidate.append(result["choice"] == g)
        flags.append(triggered)
    old = [r["choice"] == c[2] for r, c in zip(primary["primary"], cases, strict=True)]
    public = [r["choice"] == c[2] for r, c in zip(first, cases, strict=True)]
    reference = [r["choice"] == c[2] for r, c in zip(native, cases, strict=True)]
    (control,) = [
        r for r in primary["scores"] if r["first"] == "separate" and r["budget"] == 30
    ]
    ev.check(
        sum(candidate) == control["correct"]
        and ev.paired(candidate, public) == control["paired"]
        and sum(flags) == control["routed"],
        "Changed recount",
    )
    times = np.array(streams)
    ev.check(len(times) == 64 and (times[:, :2] > 0).all(), "Timing mismatch")
    adaptive, base, h = times.sum(axis=0)
    result = {
        "n": len(cases),
        "routed": sum(flags),
        "correct": sum(candidate),
        "paired": ev.paired(candidate, public),
        "vs_primary": ev.paired(candidate, old),
        "vs_t3": ev.paired(candidate, reference),
        "new_calls": len(plan["run"]),
        "reused_calls": len(cases) - len(plan["run"]),
        "matched_prompts": len(times),
        "matched_routes": int(h),
        "adaptive_seconds": float(adaptive),
        "native_seconds": float(base),
        "time_saved": float(1 - adaptive / base),
        "matched_route_p95": float(np.quantile(times[:, 0], 0.95)),
        "matched_native_p95": float(np.quantile(times[:, 1], 0.95)),
        "mean_blocks": 36 + 30 * sum(flags) / len(cases),
    }
    audit.save(ROOT / "results.json", result)
    print(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("lock", "live", "score"))
    mode = p.parse_args().mode
    if mode == "lock":
        ROOT.mkdir(exist_ok=True)
        audit.save(PLAN, protocol())
        print(audit.sha(PLAN))
    elif mode == "live":
        live()
    else:
        score()
