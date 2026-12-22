"""Replay run 1 on the frozen confirmation split and time matched native prefills."""

import argparse
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import torch
from calibrate_joint2_strength import DEST, closed_predictions
from compare_joint2_v20 import require
from probe_joint2_transfer import OUT
from run_empf import guard, read
from run_joint2_content import ROOT, ROTATION
from run_reasoning_screen import digest, frozen_json
from score_joint2_content import CONFIRM, PANEL_SHA, ROOTS, case, get_runtime, report
from score_joint2_long import BareModel
from search_checkpoint_alpha import encoded, score

from deloop_inkling.native_inkling import MASTER, attach_exit_baseline, set_passes

BASE = ROOT.with_name("inkling-unbound-v3-deloop")
PATH = OUT / "exit-comparison"
RAW = "b026d7a4d765af878bff5ff03c535fcee495e85605c429b159fe3807f7ee8687"
N = 20


def freeze():
    PATH.mkdir(parents=True, exist_ok=True)
    validation = ROTATION / "transfer/validation.json"
    require(
        digest(BASE / "deloop-slider.pt") == RAW
        and digest(validation) == read(ROOT / "plan.json")["validation_sha256"],
        "changed exit or timing inputs",
    )
    examples = sorted(
        read(validation),
        key=lambda q: sha256(("v21-timing:" + q["id"]).encode()).digest(),
    )[:N]
    plan = {
        "master": MASTER,
        "exit_hash": RAW,
        "panel": PANEL_SHA,
        "native_passes": 1,
        "exit_gains": [1.0, 0.5],
        "selector": "Compare the preselected one-bank development leader at public strength 1. Run 1 receives 1 for the matched comparison and 0.5 for its historical KL setting.",
        "timing_ids": [q["id"] for q in examples],
        "timing_split": digest(validation),
        "timing": "Five cyclic orders, one timed prefill on each of 20 validation questions in every round after warmup. CUDA synchronized wall time from device-resident prompt to final logits, batch size one. No sampling or selection from times.",
        "source": digest(Path(__file__)),
    }
    frozen_json(PATH / "plan.json", plan)
    return examples, plan


def leader():
    selection = read(DEST / "frozen.json")
    main = read(CONFIRM / "frozen.json")
    name = selection["model"]
    if name not in ROOTS:
        ROOTS[name] = {
            "data896": ROOT.with_name("inkling-joint2-v21-data896-896"),
            "mixed": ROOT.with_name("inkling-joint2-v21-content3last-896"),
            "combined": ROOT.with_name("inkling-joint2-v21-content3last-data896-896"),
        }[name]
    require(
        digest(case(name)[1]) == selection["raw"] == main["checkpoints"][name]
        and (CONFIRM / "scores.json").exists()
        and digest(CONFIRM / "panel.json") == main["panel"] == PANEL_SHA,
        "selection not locked",
    )
    return name


@torch.no_grad()
def baseline():
    _, plan = freeze()
    name = leader()
    rows = read(CONFIRM / "panel.json")
    models = read(CONFIRM / "frozen.json")["checkpoints"]
    outcomes = {
        k: read(CONFIRM / f"{k}-confirmation.json")["outcome"]
        for k in ("t1", "t2", "t3", *models)
    }
    rt = get_runtime()
    examples = encoded(rt, rows)
    set_passes(rt.model, 1)
    probe = examples[0][2].to(rt.device)

    def logits():
        return rt.model(input_ids=probe, use_cache=False, logits_to_keep=0).logits

    original = logits()
    legacy = attach_exit_baseline(rt.model, BASE)
    try:
        with legacy.scaled(0.0):
            require(torch.equal(original, logits()), "legacy bypass changed")
        del original
        for strength in plan["exit_gains"]:
            label = f"exit-{strength:g}"
            path = PATH / f"{label}-confirmation.json"
            guard(rt.device)
            config = {
                "master": MASTER,
                "checkpoint_sha256": RAW,
                "native_passes": 1,
                "panel_sha256": PANEL_SHA,
                "strength": strength,
            }
            if not path.exists():
                frozen_json(
                    path,
                    {
                        "config": config,
                        "outcome": score(rt, legacy, strength, examples, 1),
                    },
                )
            packet = read(path)
            require(packet["config"] == config, "exit baseline changed")
            outcomes[label] = packet["outcome"]
    finally:
        legacy.close()
    summary = report(rows, outcomes)
    frozen_json(PATH / "scores.json", summary)
    print(
        "Verified exit comparison",
        {k: summary[k]["correct"] for k in ("t1", "exit-1", "exit-0.5", name, "t3")},
        flush=True,
    )


@contextmanager
def setting(rt, key):
    depth = int(key[1]) if key in ("t1", "t2", "t3") else 1
    set_passes(rt.model, depth)
    if key in ("t1", "t2", "t3"):
        slider, gain = BareModel(), 0.0
    elif key == "exit-1":
        slider, gain = attach_exit_baseline(rt.model, BASE), 1.0
    else:
        _, raw, _, gain, _, _, load = case(key)
        slider, _ = load(raw, rt.model.model)
    try:
        with slider.scaled(gain):
            yield
    finally:
        if not isinstance(slider, BareModel):
            slider.close()


@torch.no_grad()
def timing():
    rows, _ = freeze()
    name = leader()
    rt = get_runtime()
    keys = ["t1", name, "t3", "t2", "exit-1"]
    inputs = [
        (qid, ids.to(rt.device), labels) for qid, _, ids, labels in encoded(rt, rows)
    ]
    known = {
        key: {
            x["id"]: x["logits"] for x in closed_predictions(key, "validation")["items"]
        }
        for key in keys
        if key != "exit-1"
    }
    values = {k: [] for k in keys}

    def prefill(ids):
        return rt.model(input_ids=ids, use_cache=False, logits_to_keep=1).logits

    for r in range(len(keys)):
        for key in keys[r:] + keys[:r]:
            guard(rt.device)
            with setting(rt, key):
                for _, ids, _ in inputs[:2]:
                    prefill(ids)
                times = []
                for qid, ids, letters in inputs:
                    torch.cuda.synchronize(rt.device)
                    start = perf_counter_ns()
                    result = prefill(ids)
                    torch.cuda.synchronize(rt.device)
                    elapsed = perf_counter_ns() - start
                    times.append(elapsed / 1e6)
                    predicted = result[0, -1, letters].float().tolist()
                    if key in known:
                        require(
                            predicted == known[key][qid], "timed answer logits changed"
                        )
                    del result
            values[key].append(times)
    typical = {
        key: [median(col) for col in zip(*times, strict=True)]
        for key, times in values.items()
    }
    summary = {
        "median_ms": {key: median(x) for key, x in typical.items()},
        "median_t3_over_adapter": median(
            t / s for t, s in zip(typical["t3"], typical[name], strict=True)
        ),
        "median_adapter_over_t1": median(
            s / t for s, t in zip(typical[name], typical["t1"], strict=True)
        ),
        "tokens": [x[1].shape[1] for x in inputs],
        "model": name,
        "device": torch.cuda.get_device_name(rt.device),
        "shared": True,
        "ms": values,
    }
    frozen_json(PATH / "timing.json", summary)
    print(
        "Verified timings",
        summary["median_ms"],
        summary["median_t3_over_adapter"],
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "score", "timing"))
    args = parser.parse_args()
    if args.action == "freeze":
        print("Verified baseline protocol", freeze()[1]["exit_gains"])
    elif args.action == "score":
        baseline()
    else:
        timing()
