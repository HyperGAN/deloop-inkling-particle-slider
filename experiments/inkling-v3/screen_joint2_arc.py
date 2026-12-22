"""Measure low-cost ARC screening against frozen serial scores. No training or confirmation."""

import argparse
from pathlib import Path
from statistics import median

import torch
from arc_benchmark import LABELS
from compare_joint2_v20 import require
from continue_memory_screen import verified_raw
from diagnose_joint2_errors import table
from fast_joint2_metrics import DEST, groups, timed
from probe_joint2_transfer import outcome
from report_joint2_content import ARM, ROOTS, evidence
from run_empf import guard, read
from run_reasoning_screen import digest, frozen_json
from score_joint2_content import get_runtime
from search_checkpoint_alpha import encoded, score

from deloop_inkling.joint2_slider import load_joint2_checkpoint
from deloop_inkling.native_inkling import set_passes
from deloop_inkling.wide_joint2 import load_wide_checkpoint

TRIALS = ("rotated", "content", "wide", "data896", "mixed")
PILOT = DEST / "arc"
CAP = 768


def batches(lengths, cap=CAP, width=16):
    stream = [j for order in groups(lengths, width) for j in order]
    group = []
    for ix in stream:
        if group and (len(group) >= width or (len(group) + 1) * lengths[ix] > cap):
            yield group
            group = []
        group.append(ix)
    if group:
        yield group


@torch.no_grad()
def quick(rt, slider, inputs):
    set_passes(rt.model, 1)
    sizes = [r[2].size(1) for r in inputs]
    records = [None] * len(sizes)
    with slider.scaled(1.0):
        for order in batches(sizes):
            guard(rt.device)
            length = max(sizes[j] for j in order)
            batch = torch.cat(
                [
                    torch.nn.functional.pad(inputs[j][2], (0, length - sizes[j]))
                    for j in order
                ]
            ).to(rt.device)
            h = rt.model.model(input_ids=batch, use_cache=False).last_hidden_state
            # Pick the actual last token, never the padded batch boundary.
            x = h[
                torch.arange(len(order), device=rt.device),
                torch.tensor([sizes[j] - 1 for j in order], device=rt.device),
            ]
            logits = rt.model.logit_softcap(rt.model.lm_head(x[:, None]).float())[:, 0]
            columns = torch.tensor([inputs[j][3] for j in order], device=rt.device)
            pred = logits.gather(1, columns)
            require(
                pred.shape == (len(order), 4) and torch.isfinite(pred).all(),
                "non-finite scores",
            )
            for ix, values in zip(order, pred.tolist(), strict=True):
                records[ix] = {
                    "id": inputs[ix][0],
                    "gold": inputs[ix][1],
                    "choice": LABELS[values.index(max(values))],
                    "logits": values,
                }
            del h, logits, x, pred
    return outcome(records)


def margin(row):
    scores = sorted(row["logits"], reverse=True)
    return scores[0] - scores[1]


def discrepancy(a, b):
    changed = []
    gaps = []
    for x, y in zip(a["items"], b["items"], strict=True):
        require(
            (x["id"], x["gold"]) == (y["id"], y["gold"]), "question ID or key mismatch"
        )
        if x["choice"] != y["choice"]:
            changed.append({"id": x["id"], "margin": margin(x)})
        gaps.append(
            max(abs(i - j) for i, j in zip(x["logits"], y["logits"], strict=True))
        )
    return {
        "batch_correct": a["correct"],
        "serial_correct": b["correct"],
        "flips": changed,
        "max_change": max(gaps),
        "median_change": median(gaps),
    }


def replay_near_ties(rt, slider, examples, approx, threshold):
    require(threshold > 0, "require a positive margin")
    items = list(approx["items"])
    indices = [j for j, row in enumerate(items) if margin(row) <= threshold]
    if indices:
        exact = score(rt, slider, 1.0, [examples[j] for j in indices], 1)
        for j, row in zip(indices, exact["items"], strict=True):
            require(row["id"] == items[j]["id"], "wrong near-tie order")
            items[j] = row
    return outcome(items), len(indices)


def evaluate(rt, label, t, inputs, original, threshold):
    path = verified_raw(ROOTS[label] / ARM, t)
    cfg = {
        "name": label,
        "step": t,
        "raw": digest(path),
        "source": digest(Path(__file__)),
        "cap": CAP,
        "threshold": threshold,
    }
    dest = PILOT / f"{label}-{t}.json"
    if dest.exists():
        row = read(dest)
        require(row["config"] == cfg, "screen changed")
        return row
    load = load_wide_checkpoint if label == "wide" else load_joint2_checkpoint
    slider, meta = load(path, rt.model.model)
    try:
        require(meta["steps"] == t and meta["ema_decay"] is None, "wrong RAW")
        if original is not None:
            probe = inputs[::18]
            matched, secs = timed(rt, lambda: score(rt, slider, 1.0, probe, 1))
            require(
                matched["items"] == original["items"][::18], "archived logits changed"
            )
        result, elapsed = timed(rt, lambda: quick(rt, slider, inputs))
        cfg_data = {"config": cfg, "batched_seconds": elapsed, "batched": result}
        if original is not None:
            delta = discrepancy(result, original)
            cfg_data.update(
                {
                    "control_questions": len(probe),
                    "control_seconds": secs,
                    "serial_comparison": delta,
                }
            )
        if threshold:
            (refined, n), time_extra = timed(
                rt, lambda: replay_near_ties(rt, slider, inputs, result, threshold)
            )
            cfg_data.update(
                {"refined": refined, "serial_items": n, "extra_seconds": time_extra}
            )
            if original is not None:
                cfg_data["after_recheck"] = discrepancy(refined, original)
        frozen_json(dest, cfg_data)
        print(
            "Verified ARC time",
            label,
            t,
            round(elapsed, 1),
            "s",
            result["correct"],
            "refined",
            cfg_data.get("refined", result)["correct"],
            "rechecked",
            cfg_data.get("serial_items", 0),
            flush=True,
        )
        return cfg_data
    finally:
        slider.close()


@torch.no_grad()
def run(mode):
    rows, models = table()
    PILOT.mkdir(parents=True, exist_ok=True)
    frozen_json(
        PILOT / "plan.json",
        {
            "ids": [q["id"] for q in rows],
            "pilot": "Measure all 439 decisions with the archived rotation-896 training pool model. Recheck top-two gaps of at most one logit serially.",
            "study": "Compare saved step 112 with final 896 among the earlier one-bank trials. Fixed and rotation train identically at 112. No early promotion from this analysis and no use of the new panel.",
            "source": digest(Path(__file__)),
            "training_updates": 0,
            "right_pad_token_cap": CAP,
            "one_pass": True,
        },
    )
    rt = get_runtime()
    inputs = encoded(rt, rows)
    control = evaluate(rt, "data896", 896, inputs, outcome(models["data896"]), 1.0)
    if mode == "pilot":
        return
    require(
        len(control["after_recheck"]["flips"]) <= 2, "batch too different for screening"
    )
    trial_set = TRIALS if mode == "previous" else ("combined",)
    summary = {}
    for k in trial_set:
        rec = evaluate(rt, k, 112, inputs, None, 1.0)
        summary[k] = {
            "screen_correct": rec["refined"]["correct"],
            "seconds": rec["batched_seconds"] + rec["extra_seconds"],
            "rechecked": rec["serial_items"],
        }
        if k in TRIALS:
            exact = [
                p
                for split in ("separate96", "audit96", "validation")
                for p in evidence(split, k)
            ]
            summary[k]["latest_serial_correct"] = outcome(exact)["correct"]
    frozen_json(PILOT / f"{mode}-scores.json", summary)
    print("Verified screen comparison", summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("pilot", "previous", "combined"))
    run(parser.parse_args().mode)
