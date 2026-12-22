"""Check an optimized frozen MoE on the two original serial 112-step comparisons.

Use only previously scored development examples. Require the same question IDs,
verified checkpoints, shapes, original strides and all hidden values feeding
the frozen suffix. Reuse the native calibration and frozen prefix. Never update
weights, select a slider, inspect answers or consult the confirmation split.
"""

import fcntl
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter

import bench_joint2_gradients as bench
import split_joint2_panel as panel
import torch
import verify_joint2_dispatch as qualified
from compare_joint2_v20 import require
from run_empf import guard, read
from run_reasoning_screen import digest, frozen_json

from deloop_inkling import expert_dispatch

ROOT = bench.ROOT.parent / "dispatch-controls"
CASES = ("control", "history")
TIMED = 32


@contextmanager
def expert_path(tower, name):
    if name == qualified.FAST:
        with expert_dispatch.ordered_experts(tower):
            yield
    elif name in ("stock", "grouped"):
        with bench.candidates.variant(tower, name):
            yield
    else:
        raise ValueError("expected a qualified method")


def pairs(rows):
    return sorted(
        range(len(rows)),
        key=lambda j: sha256(("dispatch-112:" + rows[j]["id"]).encode()).digest(),
    )[:TIMED]


def protocol(rows):
    require(
        len({q["id"] for q in rows}) == len(rows) == 439,
        "expected development comparisons",
    )
    report = read(qualified.ROOT / "report.json")
    require(
        read(qualified.ROOT / "plan.json") == qualified.plan()
        and report["plan"] == digest(qualified.ROOT / "plan.json")
        and report["fresh"] == digest(qualified.ROOT / "fresh.json")
        and report["optimizer_updates"] == 0
        and report["full"] == digest(bench.FULL),
        "unverified gradient probe",
    )
    candidates = [k for k in report["exact"] if k not in ("stock", "grouped")]
    require(candidates, "no further exact variants")
    name = min(candidates, key=report["median_seconds"].get)
    require(
        report["median_seconds"][name] < report["median_seconds"]["grouped"],
        "no improvement over grouped activation",
    )
    sources = {}
    for task in (*CASES, "check"):
        folder = panel.setup(rows, task)
        sources[task] = {
            "plan": digest(folder / "plan.json"),
            "manifest": digest(folder / "manifest.json"),
        }
    return {
        "source": digest(Path(__file__)),
        "probe": digest(qualified.ROOT / "report.json"),
        "variant": name,
        "rule": "Fixed 16-expert dispatch after exact paired responses, losses, gradients and sampling in all five PG probes. Reject if no gain over grouped activation. No confirmation data.",
        "order": "First two paired warmups per model excluded. Time each variant once on a fixed 32-question subset of 439. Rotate the three paths. Synchronize before and after each band. Include native boundary capture, exclude adapter setup and packet comparison.",
        "timed_ids": pairs(rows),
        "inputs": sources,
        "optimizer_updates": 0,
    }


def expected(folder, task, key, i, q, manifest):
    loc = folder / f"{key}-{i:03d}.pt"
    require(digest(loc) == manifest[loc.name], "development evidence changed")
    return panel.frozen_record(folder, task, key, i, q)[key]


def same(goal, observed):
    require(len(goal) == len(observed) == 2, "both layers required")
    for a, b in zip(goal, observed, strict=True):
        for tag in ("stride", "offset"):
            require(a[tag] == b[tag], "boundary layout changed")
        x, y = a["values"], b["values"]
        require(
            x.dtype == y.dtype == torch.bfloat16
            and torch.equal(x.view(torch.int16), y.view(torch.int16)),
            "boundary bits differ",
        )


def measure(rt, ids, goal, name):
    guard(rt.device)
    with expert_path(rt.model.model, name):
        torch.cuda.synchronize(rt.device)
        before = perf_counter()
        observed = panel.split.boundary(rt, ids, 1)
        torch.cuda.synchronize(rt.device)
        elapsed = perf_counter() - before
    same(goal, observed)
    guard(rt.device)
    return elapsed


def check_reference(rt, queries, rows, best):
    task = "check"
    folder = panel.NATIVE / task
    source = read(folder / "manifest.json")["sha256"]
    tested = 0
    with expert_path(rt.model.model, best):
        for key in panel.names(task):
            label, tick = panel.spec(key)
            slider, meta = panel.loader(label)(panel.path_to(key), rt.model.model)
            try:
                require(
                    tick == meta["steps"] == 896 and meta["ema_decay"] is None,
                    "incorrect control",
                )
                for i in panel.ids(task):
                    guard(rt.device)
                    expected_pair = expected(folder, task, key, i, queries[i], source)
                    got = panel.packet(rt, slider, queries[i], i, rows[i], task, key)[
                        key
                    ]
                    same(expected_pair, got)
                    tested += 1
            finally:
                slider.close()
    require(tested == 24, "incomplete native control")
    return tested


@torch.no_grad()
def run():
    ROOT.mkdir(exist_ok=True, parents=True)
    rows, _ = panel.table()
    design = protocol(rows)
    frozen_json(ROOT / "plan.json", design)
    best = design["variant"]
    methods = ["stock", "grouped", best]
    rt, cache = panel.split.band_runtime()
    queries = panel.inputs(rt, cache, rows)
    controls = check_reference(rt, queries, rows, best)
    chosen = design["timed_ids"]
    times = {k: [] for k in methods}
    samples = 0
    for run_index, task in enumerate(CASES):
        folder = panel.NATIVE / task
        exports = ROOT / task
        exports.mkdir(exist_ok=True)
        source = read(folder / "manifest.json")["sha256"]
        (key,) = panel.names(task)
        label, step = panel.spec(key)
        slider, meta = panel.loader(label)(panel.path_to(key), rt.model.model)
        try:
            require(
                meta["steps"] == step == 112 and meta["ema_decay"] is None,
                "unexpected RAW",
            )
            with slider.scaled(1):
                for i in (0, 1):
                    q = queries[i]
                    ids = q[2].to(rt.device)
                    goal = expected(folder, task, key, i, q, source)
                    for mode in methods:
                        measure(rt, ids, goal, mode)
                for i, q in enumerate(queries):
                    dest = exports / f"{i:03d}.json"
                    if not dest.exists():
                        ids = q[2].to(rt.device)
                        goal = expected(folder, task, key, i, q, source)
                        if i in chosen:
                            start = (run_index * TIMED + chosen.index(i)) % len(methods)
                            order = methods[start:] + methods[:start]
                        else:
                            order = [best]
                        timings = {k: measure(rt, ids, goal, k) for k in order}
                        frozen_json(
                            dest,
                            {
                                "id": q[0],
                                "source": source[f"{key}-{i:03d}.pt"],
                                "times": timings,
                            },
                        )
                    saved = read(dest)
                    require(
                        saved["id"] == q[0]
                        and saved["source"] == source[f"{key}-{i:03d}.pt"]
                        and set(saved["times"])
                        == (set(methods) if i in chosen else {best}),
                        "wrong measurement",
                    )
                    if i in chosen:
                        for mode in methods:
                            times[mode].append(saved["times"][mode])
                    samples += 1
        finally:
            slider.close()
        print(
            "Checked all layer-11 and layer-17 activations",
            task,
            len(queries),
            flush=True,
        )
    require(
        samples == 878
        and min(map(len, times.values())) == TIMED * len(CASES)
        and protocol(rows) == design,
        "incomplete paired replay",
    )
    results = {
        "exact_pairs": samples,
        "native_and_896_pairs": controls,
        "plan": digest(ROOT / "plan.json"),
        "timed_pairs": len(times[best]),
        "candidate": best,
        "median_seconds": {k: median(t) for k, t in times.items()},
        "paired_ratio": {
            k: median(a / b for a, b in zip(t, times[best], strict=True))
            for k, t in times.items()
        },
        "optimizer_updates": 0,
    }
    frozen_json(ROOT / "report.json", results)
    print("Verified fixed-prompt dispatch", results, flush=True)


if __name__ == "__main__":
    with (panel.full.DEST / ".serial_lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run()
