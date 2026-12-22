"""Independently recount Joint2 selective inference, timing and failure cases."""

import argparse
import math
import os
from collections import Counter
from pathlib import Path

import evaluate_two_pass as ev
import numpy as np

import audit_joint2_selective as audit

OUT = audit.OUT
LIVE = OUT / "live"
PLANS = OUT / "routing.json"
VANILLA = "t3"
ADAPTED = "separate"
SETTINGS = (
    "separate-constant",
    "separate-full",
    "original-896",
    "original-1792",
    "1792-constant",
    "1792-full",
)


def summaries(values):
    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "p95": float(np.quantile(values, 0.95)),
        "total": float(sum(values)),
    }


def paired_seconds(answers):
    flags = np.array([r["events"]["route"]["result"]["rerun"] for r in answers])
    vectors = {
        name: np.array([row["events"][name]["seconds"] for row in answers])
        for name in ("fixed", "route", "native")
    }
    for v in vectors.values():
        ev.check(np.all(np.isfinite(v)) and np.all(v > 0), "Invalid timing")
    new, base = vectors["route"], vectors["native"]
    ev.check(0 < sum(flags) < len(flags), "need both branches")
    # Resample complete paired questions. This describes this prompt sample, not other hardware.
    rng = np.random.default_rng(18)
    samples = []
    for _ in range(100):
        w = rng.multinomial(len(flags), np.full(len(flags), 1 / len(flags)), size=1000)
        samples.extend(1 - (w @ new) / (w @ base))
    return {
        "n": len(flags),
        "routed": int(sum(flags)),
        "seconds": {k: summaries(v) for k, v in vectors.items()},
        "time_saved": float(1 - new.sum() / base.sum()),
        "time_saved_interval": [float(x) for x in np.quantile(samples, [0.025, 0.975])],
        "route_vs_fixed": float(new.sum() / vectors["fixed"].sum() - 1),
        "time_saved_by_branch": {
            k: float(1 - new[sub].sum() / base[sub].sum())
            for k, sub in [("kept", ~flags), ("escalated", flags)]
        },
    }


def read_record(index, identity, plan_hash, first, native, threshold):
    row = audit.read(LIVE / f"{index:03d}.json")
    ev.check(
        row["index"] == index
        and row["plan"] == plan_hash
        and row["id"] == identity == first["id"] == native["id"],
        "Plan or question changed",
    )
    r = row["events"]["route"]["result"]
    ev.check(
        first["logits"] == r["first"] and len(r["first"]) == 4, "Changed initial logits"
    )
    ranked = sorted(r["first"])
    gap = ranked[-1] - ranked[-2]
    route = gap <= threshold
    expected = native if route else first
    ev.check(
        r["rerun"] == route
        and r["gap"] == gap
        and r["blocks"] == (66 if route else 36),
        "Unexpected path",
    )
    ev.check(
        r["logits"] == expected["logits"]
        and r["choice"] == expected["choice"]
        and math.isfinite(row["events"]["route"]["seconds"]),
        "Unexpected final logits",
    )
    return row


def failure_slice(rows, first, refs, ids):
    count = len(ids)
    rank = Counter(
        1
        + sorted(first[i]["logits"], reverse=True).index(
            first[i]["logits"]["ABCD".index(refs[i])]
        )
        for i in ids
    )
    return {
        "n": count,
        "gold_rank": {str(k): rank[k] for k in range(1, 5)},
        "correct_by_setting": {
            k: sum(rows[i][k] == refs[i] for i in ids) for k in SETTINGS
        },
        "same_adapter_any_other_schedule": sum(
            any(rows[i][k] == refs[i] for k in SETTINGS[:2]) for i in ids
        ),
        "correct_any_other_setting": sum(
            any(rows[i][k] == refs[i] for k in SETTINGS) for i in ids
        ),
        "same_wrong_in_all_seven": sum(
            all(rows[i][k] == rows[i][ADAPTED] for k in SETTINGS) for i in ids
        ),
        "ids": [rows[i]["id"] for i in ids],
    }


def report(partial=False):
    plan = audit.read(LIVE / "plan.json")
    protocol = audit.read(PLANS)
    ev.check(
        protocol == audit.calibrate()
        and audit.sha(PLANS) == plan["lock"] == audit.read(OUT / "pooled.json")["lock"],
        "Plans differ",
    )
    ev.check(
        all(
            audit.sha(Path(__file__).parent / path) == h
            for path, h in plan["source"].items()
        ),
        "Live code changed",
    )
    indices = plan["indices"]
    ev.check(
        indices == protocol["timing_indices"] and len(set(indices)) == 64,
        "Unexpected timing set",
    )
    first = audit.archive("pooled", ADAPTED)
    native = audit.archive("pooled", VANILLA)
    threshold = protocol["thresholds"][ADAPTED]["20"]
    panel = ev.arc.load_panel("pooled", Path(os.environ["TESTFILE"]))
    rows = ev.archived("pooled", panel)
    gold = [r[2] for r in panel]
    record = {
        i: read_record(
            i,
            rows[i]["id"],
            audit.sha(LIVE / "plan.json"),
            first[i],
            native[i],
            threshold,
        )
        for i in (indices if partial else range(len(panel)))
    }
    for j, i in enumerate(indices):
        events = record[i]["events"]
        ev.check(
            events["fixed"]["result"]["logits"] == first[i]["logits"]
            and events["native"]["result"]["logits"] == native[i]["logits"],
            "Changed control",
        )
        ev.check(
            (list(events).index("native") < list(events).index("route")) == bool(j % 2),
            "Timing order changed",
        )
    timing = paired_seconds([record[i] for i in indices])
    receipt = audit.read(LIVE / "timing.json")
    ev.check(
        receipt["routed"] == timing["routed"]
        and all(
            math.isclose(v["total"], receipt["total_seconds"][k])
            for k, v in timing["seconds"].items()
        ),
        "Timing recount mismatch",
    )
    audit.save(OUT / "timing-recount.json", timing)
    print("Paired timing", timing)
    if partial:
        return
    raw = audit.read(LIVE / "summary.json")
    candidate = [record[i]["events"]["route"]["result"] for i in range(len(panel))]
    bits = [r["rerun"] for r in candidate]
    hit = [r["choice"] == y for r, y in zip(candidate, gold, strict=True)]
    original = [r[ADAPTED] == y for r, y in zip(rows, gold, strict=True)]
    target = [r[VANILLA] == y for r, y in zip(rows, gold, strict=True)]
    (primary,) = [r for r in audit.read(OUT / "pooled.json")["scores"] if r["primary"]]
    changes = ev.paired(hit, original)
    vs_teacher = ev.paired(hit, target)
    seconds = [record[i]["events"]["route"]["seconds"] for i in range(len(panel))]
    ev.check(
        primary["correct"] == raw["correct"] == sum(hit)
        and primary["routed"] == raw["routed"] == sum(bits)
        and raw["n"] == len(panel),
        "Wrong totals",
    )
    ev.check(
        changes == primary["paired"] and vs_teacher == primary["vs_t3"],
        "Different paired outcomes",
    )
    ev.check(
        raw["blocks"]
        == sum(r["blocks"] for r in candidate)
        == 36 * len(panel) + 30 * sum(bits)
        and math.isclose(raw["total_seconds"], sum(seconds)),
        "Cost mismatch",
    )
    ev.check(
        raw["exact_fallback_logits"] == sum(bits) * 4
        and raw["exact_initial_logits"] == 4 * len(rows),
        "Logit mismatch",
    )
    before = [i for i in record if target[i] and not original[i]]
    after = [i for i in record if target[i] and not hit[i]]
    risk = {
        key: {
            "n": len(ids),
            "base_correct": sum(original[i] for i in ids),
            "final_correct": sum(hit[i] for i in ids),
            "seconds": summaries([seconds[i] for i in ids]),
        }
        for key, ids in (
            ("routed", [i for i, x in enumerate(bits) if x]),
            ("retained", [i for i, x in enumerate(bits) if not x]),
        )
    }
    panel_result = {
        "n": len(panel),
        "correct": sum(hit),
        "agreement": sum(
            r["choice"] == t["choice"] for r, t in zip(candidate, native, strict=True)
        ),
        "prior_correct": sum(hit[:768]),
        "last_correct": sum(hit[768:]),
        "recorded_vs_base": changes,
        "recorded_vs_teacher": vs_teacher,
        "timing_full": summaries(seconds),
        "branch": risk,
        "mean_blocks": raw["blocks"] / len(panel),
        "missed_before": failure_slice(rows, first, gold, before),
        "missed_after": failure_slice(rows, first, gold, after),
        "route_logits_sha256": ev.logit_hash(
            [
                {"id": rows[i]["id"], "logits": r["logits"]}
                for i, r in enumerate(candidate)
            ]
        ),
    }
    audit.save(OUT / "recount.json", panel_result)
    print(
        "Recount",
        panel_result["correct"],
        panel_result["agreement"],
        panel_result["mean_blocks"],
        panel_result["timing_full"],
        risk,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--timing-only", action="store_true")
    report(parser.parse_args().timing_only)
