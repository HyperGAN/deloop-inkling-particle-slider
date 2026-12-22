"""Decode the held-out captures, verify every frame and finish the staged screen."""

import fcntl
import os
from statistics import median
from time import perf_counter

import run_joint2_history as job
import split_joint2_training as staged
import torch
from compare_joint2_v20 import require
from run_empf import guard, read
from run_joint2_history import FOLDER, ROOT, SCREEN
from run_reasoning_screen import digest, frozen_json
from split_joint2_training import LATEST, PROMPTS, RAW, STORE, file_at, split, telemetry

from deloop_inkling.native_inkling import save


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def link(source, dest):
    if not dest.exists():
        os.link(source, dest)
    require(dest.samefile(source), "different frozen file")


def observation(tick, expected):
    path = STORE / f"observed-{tick}.json"
    require(digest(path) == expected, "different capture record")
    rec = read(path)
    require(
        rec["packet"] == digest(file_at(tick)) and rec["event"]["step"] == tick,
        "changed diagnostic capture",
    )
    packet = load(file_at(tick))
    require(
        rec["event"] == packet["record"] and packet["diagnostic"]["step"] == tick,
        "wrong update",
    )
    return rec, packet


def fuse(rt, ids, targets, tick, expected):
    rec, packet = observation(tick, expected)
    dest = FOLDER / f"frames/{tick}.json"
    record = rec["event"].copy()
    update = record.pop("update_seconds")
    if not dest.exists():
        start = perf_counter()
        rows = telemetry.replay_metrics(rt, ids, targets, packet["diagnostic"])
        duration = perf_counter() - start
        if rec["raw"]:
            name = f"RAW-{tick}.pt"
            require(
                telemetry.serial_step(tick) and digest(RAW / name) == rec["raw"],
                "different saved slider",
            )
            link(RAW / name, FOLDER / name)
            frozen_json(
                FOLDER / f"fidelity-{tick}.json",
                {
                    "step": tick,
                    "raw_sha256": rec["raw"],
                    "prompt_sha256": digest(PROMPTS),
                    "prompts": len(ids),
                    "kl_direction": "KL(teacher T3 || student T1)",
                    "selector": "latest completed update at the requested budget",
                    "metrics": rows[-1],
                    "strength_sweep": rows,
                },
            )
        frozen_json(
            dest,
            {
                **record,
                "metrics": rows[-1],
                "staged_seconds": {
                    "update": update,
                    "band_diagnostic": packet["diagnostic"]["band_seconds"],
                    "suffix": duration,
                },
            },
        )
    frame = read(dest)
    require(
        {k: frame[k] for k in record} == record
        and bool(rec["raw"]) == telemetry.serial_step(tick),
        "inconsistent PG frame",
    )
    return frame


def timing(frames):
    timed = [
        t for t in range(2, SCREEN + 1) if not telemetry.serial_step(t) and t != 75
    ]
    times = [frames[t - 1]["staged_seconds"] for t in timed]
    captures = [
        (STORE / f"observed-{t}.json").stat().st_mtime_ns for t in range(1, SCREEN + 1)
    ]
    decoded = [
        (FOLDER / f"frames/{t}.json").stat().st_mtime_ns for t in range(1, SCREEN + 1)
    ]

    def intervals(t):
        return (
            (captures[t - 1] - captures[t - 2]) + (decoded[t - 1] - decoded[t - 2])
        ) / 1e9

    return {
        "ordinary_steps": len(timed),
        "median_seconds": median(intervals(t) for t in timed),
        "wall_1_to_112_seconds": sum(intervals(t) for t in range(2, SCREEN + 1)),
        "median_seconds_by_component": {
            key: median(r[key] for r in times) for key in times[0]
        },
        "scope": "Sum of the two observed intervals for each step. Includes checkpointing and interruptions within each phase. Excludes loading, first step, the gap between phases and verification.",
    }


@torch.no_grad()
def run():
    _, table = staged.plan()
    meta = read(STORE / "captured.json")
    require(
        meta["latest"] == digest(LATEST)
        and meta["zero_packet"] == digest(STORE / "post-zero.pt")
        and read(STORE / "teacher.json")["sha256"] == digest(STORE / "teacher.pt")
        and len(meta["observed"]) == meta["steps"] == SCREEN,
        "invalid screen receipt",
    )
    cache = load(STORE / "teacher.pt")
    ctx = split.suffix_runtime()
    ids = telemetry.prompts(ctx.rt, PROMPTS)
    entries = job.compact.prefix.collect(
        ctx.rt, ROOT / "diagnostic-prefix", [x.cpu() for x in ids]
    )
    row = job.compact.stream.original(0)
    first = ctx.rt.tensor(row["ids"])
    require(torch.equal(cache["prompt"], first.cpu()), "wrong trained identity prompt")
    entries[tuple(row["ids"])] = row["entry"][0]
    ctx.prefix.entries.update(entries)
    plain = ctx.logits(first, cache["plain"], keep=0)
    require(
        torch.isfinite(plain).all()
        and torch.equal(plain, ctx.logits(first, load(STORE / "post-zero.pt"), keep=0)),
        "trained strength-zero changed logits",
    )
    del plain
    targets = telemetry.targets(ctx, ids, cache["layers"])
    off = telemetry.replay_metrics(ctx, ids, targets, cache["off"])[0]
    require(
        off == read(job.data.ROOT / "fidelity-off.json"),
        "split T1 diagnostics differ from reference",
    )
    frozen_json(ROOT / "fidelity-off.json", off)
    (FOLDER / "frames").mkdir(exist_ok=True)
    frames = []
    for tick, receipt in enumerate(meta["observed"], 1):
        guard(ctx.rt.device)
        frames.append(fuse(ctx, ids, targets, tick, receipt))
    frozen_json(STORE / "timing-112.json", timing(frames))
    frozen_json(FOLDER / "curve.json", [f["optimizer_stats"] for f in frames])
    path = FOLDER / f"FULL-{SCREEN}.pt"
    state = load(LATEST)
    require(
        state.pop("pending_diagnostic")
        == read(STORE / f"observed-{SCREEN}.json")["event"],
        "wrong state for the final frame",
    )
    state["inkling_frame"] = frames[-1]
    if not path.exists():
        save(path, state)
    job.verifier.compare(load(path), state)
    link(path, FOLDER / "FULL.pt")
    frozen_json(
        FOLDER / f"verification-{SCREEN}.json",
        {
            **{
                k: meta[k]
                for k in (
                    "steps",
                    "changed_branches",
                    "bank_changed",
                    "base_frozen",
                    "critic_changed",
                    "pg_version",
                )
            },
            "exact_zero": True,
            "source": digest(STORE / "captured.json"),
            "suffix_peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(
                ctx.rt.device
            ),
        },
    )
    result = job.screen_proof(table)
    print("Verified completed staged screen", result, flush=True)


if __name__ == "__main__":
    with (ROOT.parent / f".{ROOT.name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run()
