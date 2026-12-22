"""Validate a five-logit uncertainty band on other frozen models before cheap screening."""

import argparse
import math
from pathlib import Path

import screen_joint2_arc as pilot
import torch
from compare_joint2_v20 import require
from continue_memory_screen import verified_raw
from diagnose_joint2_errors import table
from probe_joint2_transfer import outcome
from report_joint2_content import ARM, ROOTS, evidence
from run_empf import read
from run_reasoning_screen import digest, frozen_json
from score_joint2_content import get_runtime
from search_checkpoint_alpha import encoded

DEST = pilot.PILOT / "wider"
CONTROLS = ("rotated", "content", "wide", "mixed")
THRESHOLD = 5.0


def original(k):
    return outcome(
        [
            row
            for split in ("separate96", "audit96", "validation")
            for row in evidence(split, k)
        ]
    )


def archive_recheck(quick, serial):
    require(
        len(quick["items"]) == len(serial["items"])
        and all(
            (a["id"], a["gold"]) == (b["id"], b["gold"])
            for a, b in zip(quick["items"], serial["items"], strict=True)
        ),
        "mismatched validation inputs",
    )
    flagged = 0
    picked = []
    for fast, exact in zip(quick["items"], serial["items"], strict=True):
        if pilot.margin(fast) <= THRESHOLD:
            flagged += 1
            picked.append(exact)
        else:
            picked.append(fast)
    result = pilot.discrepancy(outcome(picked), serial)
    return {
        "before": pilot.discrepancy(quick, serial),
        "after": result,
        "serial_needed": flagged,
    }


def plan(rows):
    path = pilot.PILOT / "data896-896.json"
    prior = read(path)
    require(
        prior["config"]["source"] == digest(Path(pilot.__file__))
        and prior["config"]["raw"] == digest(verified_raw(ROOTS["data896"] / ARM, 896))
        and math.ceil(prior["serial_comparison"]["max_change"] * 2) == THRESHOLD
        and read(pilot.PILOT / "plan.json")["ids"] == [q["id"] for q in rows],
        "pilot calibration mismatch",
    )
    DEST.mkdir(exist_ok=True)
    frozen_json(
        DEST / "plan.json",
        {
            "calibration": digest(path),
            "validation_models": list(CONTROLS),
            "gap": THRESHOLD,
            "threshold_origin": "Twice the largest absolute change to an option logit in the pilot, rounded up. This is an empirical screen, not a guaranteed bound on new cases.",
            "recheck": "At gaps of five or less, replace the four logits by the ordinary serial evaluation. Check against archived serial controls at step 896. Require zero changed choices on all four controls before screening.",
            "early_readout": "Step 112 on the previously used 439 development questions, paired with each 896 endpoint. Descriptive only. No confirmation decisions, checkpoint selection or optimizer steps.",
            "source": digest(Path(__file__)),
        },
    )
    return prior


def controls(rt, examples, prior):
    result = {"data896": archive_recheck(prior["batched"], original("data896"))}
    for key in CONTROLS:
        raw = verified_raw(ROOTS[key] / ARM, 896)
        path = DEST / f"control-{key}.json"
        if not path.exists():
            loader = (
                pilot.load_wide_checkpoint
                if key == "wide"
                else pilot.load_joint2_checkpoint
            )
            slider, meta = loader(raw, rt.model.model)
            try:
                require(
                    meta["steps"] == 896 and meta["ema_decay"] is None, "wrong control"
                )
                q, seconds = pilot.timed(
                    rt, lambda slider=slider: pilot.quick(rt, slider, examples)
                )
                frozen_json(
                    path, {"raw": digest(raw), "seconds": seconds, "outcome": q}
                )
            finally:
                slider.close()
        data = read(path)
        require(data["raw"] == digest(raw), "control changed")
        result[key] = archive_recheck(data["outcome"], original(key))
        print(
            "Verified control",
            key,
            round(data["seconds"], 2),
            "s, recheck",
            result[key]["serial_needed"],
            "flips",
            len(result[key]["before"]["flips"]),
            len(result[key]["after"]["flips"]),
            flush=True,
        )
    frozen_json(DEST / "validation.json", result)
    return result


def selection_stability(early, late):
    counts = {"same_order": 0, "disagree": 0, "either_tied": 0}
    for j, a in enumerate(early):
        for b in list(early)[j + 1 :]:
            product = (early[a] - early[b]) * (late[a] - late[b])
            counts[
                "same_order"
                if product > 0
                else "disagree"
                if product < 0
                else "either_tied"
            ] += 1
    return counts


@torch.no_grad()
def run(mode):
    rows, _ = table()
    prior = plan(rows)
    rt = get_runtime()
    inputs = encoded(rt, rows)
    validation = controls(rt, inputs, prior)
    if mode == "control":
        return
    require(
        all(not row["after"]["flips"] for row in validation.values()),
        "use serial ARC for early measurements",
    )
    results = {}
    for name in pilot.TRIALS if mode == "previous" else ["combined"]:
        rec = pilot.evaluate(rt, name, 112, inputs, None, THRESHOLD)
        results[name] = {
            "correct": rec["refined"]["correct"],
            "rechecked": rec["serial_items"],
            "s": rec["batched_seconds"] + rec["extra_seconds"],
        }
        if mode == "previous":
            results[name]["last"] = original(name)["correct"]
    if mode == "previous":
        # These two policies make identical draws on visit zero. Do not score
        # the same tensor set twice or pretend to distinguish them at 112.
        states = [
            torch.load(
                verified_raw(ROOTS[k] / ARM, 112),
                map_location="cpu",
                weights_only=True,
                mmap=True,
            )["slider"]
            for k in ("fixed", "rotated")
        ]
        require(
            states[0].keys() == states[1].keys()
            and all(torch.equal(states[0][k], states[1][k]) for k in states[0]),
            "fixed and rotation differ at step 112",
        )
        results["fixed"] = {
            "correct": results["rotated"]["correct"],
            "last": original("fixed")["correct"],
            "same_as": "rotated",
        }
        rank = selection_stability(
            {k: r["correct"] for k, r in results.items()},
            {k: r["last"] for k, r in results.items()},
        )
        frozen_json(DEST / "ranking.json", rank)
    frozen_json(DEST / f"{mode}.json", results)
    print("Verified early comparison", results, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("control", "previous", "combined"))
    run(parser.parse_args().mode)
