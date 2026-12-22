"""Run the released v21 game, committing every completed update before observing it.

The only optimizer call is game.step(). An interrupted readout can be repeated
without repeating the update. A FULL contains the exact game and matching frame.
"""

import argparse
import fcntl
import json
import math
import os
import shutil
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter

import run_empf as runner
import run_joint2_scale as job
import screen_joint2_combined as screen
import torch
from compare_joint2_v20 import require
from continue_memory_screen import verified_raw
from joint2_scale import ARM, BASE, END, FOLDER, OLD, ROOT, SCREEN
from run_anima_joint2 import BUDGET, SEED
from run_empf import guard, read, up_weight
from run_reasoning_screen import digest, frozen_json
from split_joint2_training import FIELDS, describe
from verify_value_resume import compare

from deloop_inkling.native_inkling import STRENGTHS, interim_metrics, save, set_passes

PENDING = FOLDER / "pending.pt"
FULL = FOLDER / "FULL.pt"
FRAMES = FOLDER / "frames"
MILESTONES = (SCREEN, 448, 840, BASE, 1260, 1344, 1680, END)
REPLIES = tuple(range(200, END + 1, 200))
MARKS = set(REPLIES) | set(MILESTONES)
MEASURE = MARKS | set(range(28, END + 1, 28))
PROOF = ROOT / "proof"
AUDIT = ROOT / "training.json"


def ordinary(s):
    return json.loads(json.dumps(s, allow_nan=False))


def contract():
    job.checked()
    require(
        REPLIES == tuple(read(ROOT / "plan.json")["reply_steps"]),
        "reply cadence changed",
    )
    require(all(screen.serial_step(t) for t in MEASURE), "serial marks mismatch")
    files = [
        Path(__file__),
        Path(screen.__file__),
        Path(screen.metrics.__file__),
        Path(__file__).with_name("split_joint2_training.py"),
        Path(runner.__file__),
        Path(__file__).parents[2] / "src/deloop_inkling/native_inkling.py",
    ]
    frozen_json(
        AUDIT,
        {
            "qualification": digest(job.CHECK),
            "plan": digest(ROOT / "plan.json"),
            "source": {p.name: digest(p) for p in files},
            "raw": sorted(MEASURE),
            "full": sorted(MARKS),
            "sweeps": sorted(MARKS),
            "reply_steps": list(REPLIES),
            "optimizer": "Unmodified ParticleGAN game.step once per update",
            "diagnostics": "Same 16 prompts. Batched at ordinary frames, serial on every RAW. Never consumed by game.step. Reply replay is independent of the trainer.",
        },
    )


def protect(tick):
    path = FOLDER / f"FULL-{tick}.pt"
    if not path.exists():
        os.link(FULL, path)
    require(
        path.samefile(FULL) or digest(path) == digest(FULL),
        "would change immutable FULL",
    )


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def current_tick():
    if not FULL.exists():
        return 0
    full = load(FULL)
    tick = full["completed_steps"]
    frame = full["inkling_frame"]
    require(tick == frame["step"] and frame["seed"] == SEED, "FULL boundary differs")
    frozen_json(FRAMES / f"{tick}.json", ordinary(frame))
    if tick in MARKS:
        protect(tick)
    return tick


def restore(game, limit):
    tick = current_tick()
    if PENDING.exists():
        pending = load(PENDING)
        step = pending["completed_steps"]
        require(
            step in (tick, tick + 1)
            and step == pending["pending_diagnostic"]["step"]
            and step <= limit,
            "inconsistent pending state",
        )
    else:
        require(tick == 0, "missing durable game state")
        return None
    if step == tick:
        packet = load(FULL)
        frame = packet.pop("inkling_frame")
        event = pending.pop("pending_diagnostic")
        require(
            ordinary({k: frame[k] for k in event}) == ordinary(event),
            "observed event differs",
        )
        compare(packet, pending)
        event = None
    else:
        packet = pending
        event = packet.pop("pending_diagnostic")
    game.load_state_dict(packet)
    n = compare(game.state_dict(), packet)
    require(game.completed_steps == step, "restore moved the cursor")
    frozen_json(
        PROOF / f"restore-at-{step}-{'pending' if event else 'full'}.json",
        {
            "step": step,
            "exact_tensors": n,
            "state": digest(PENDING if event else FULL),
            "unread": event is not None,
        },
    )
    print(
        "Restored step",
        step,
        "with",
        n,
        "identical tensors. Pending diagnostic",
        bool(event),
        flush=True,
    )
    return event


def frame_fields(tick, stats, trace, seconds):
    require(
        stats["step"] == tick and all(math.isfinite(stats[k]) for k in FIELDS),
        "unexpected counter or nonfinite PG update",
    )
    return {
        "step": tick,
        "seed": SEED,
        "g_loss": stats["g_loss"],
        "prompts": 16,
        "optimizer_stats": {k: stats[k] for k in FIELDS},
        "position_draws": trace,
        "update_seconds": seconds,
    }


def observe(rt, native, game, diagnostic, event):
    tick = event["step"]
    require(
        tick == game.completed_steps and current_tick() == tick - 1,
        "out-of-order readout",
    )
    guard(rt.device)
    before = torch.cuda.get_rng_state(rt.device)
    cpu = torch.random.get_rng_state()
    started = perf_counter()
    if tick in MEASURE:
        raw = FOLDER / f"RAW-{tick}.pt"
        if not raw.exists():
            runner.raw(rt, FOLDER, tick, native, game, SEED)
        compare(native.slider.state_dict(), load(raw)["slider"])
        fidelity = FOLDER / f"fidelity-{tick}.json"
        if not fidelity.exists():
            runner.record_latents(
                rt,
                native.slider,
                diagnostic,
                FOLDER,
                ARM,
                tick,
                strengths=STRENGTHS if tick in MARKS else (1.0,),
                selector="latest completed update at the requested budget",
            )
        verified_raw(FOLDER, tick)
        metrics = read(fidelity)["metrics"]
    else:
        metrics = runner.sweep(rt.model, native.slider, *diagnostic, strengths=(1.0,))[
            0
        ]
    require(
        metrics["strength"] == 1
        and len(metrics["layer_exit_mse"]) == 12
        and torch.equal(before, torch.cuda.get_rng_state(rt.device))
        and torch.equal(cpu, torch.random.get_rng_state()),
        "missing measurement or random stream changed",
    )
    frame = ordinary(
        {**event, "metrics": metrics, "readout_seconds": perf_counter() - started}
    )
    state = game.state_dict()
    state["inkling_frame"] = frame
    save(FULL, state)
    if tick in MARKS:
        protect(tick)
    frozen_json(FRAMES / f"{tick}.json", frame)
    if tick in MARKS:
        print(
            "Committed",
            tick,
            "G",
            frame["g_loss"],
            "mean MSE",
            metrics["mean_band_mse"],
            "KL",
            metrics["kl_to_teacher"],
            flush=True,
        )


@torch.no_grad()
def logits(rt, probe):
    set_passes(rt.model, 1)
    output = rt.model(input_ids=probe, use_cache=False, logits_to_keep=0).logits
    require(
        output.shape[:2] == probe.shape and torch.isfinite(output).all(),
        "native logits invalid",
    )
    return output


def train(rt, ds, make, limit):
    probe = rt.tensor(ds.rows.records[0]["ids"])
    plain = logits(rt, probe)
    native, game = make(rt, ds, ARM, SEED, "stock", schedule_steps=BUDGET)
    slider = native.slider
    try:
        require(
            game.signature["objective"] == "g_adv+public_prior;d_adv+public_penalty"
            and game.loss.loss == "non_saturating"
            and game.signature["pg_patch_sha256"] is None
            and not any(
                torch.count_nonzero(up_weight(p)) for p in slider.projections.values()
            ),
            "changed loss or initialization",
        )
        for strength in (0, 1):
            with slider.scaled(strength):
                require(torch.equal(plain, logits(rt, probe)), "fresh logits changed")
        initial = {
            k: runner.render_hash(module.state_dict())
            for k, module in (("slider", slider), ("critic", game.critic))
        }
        require(
            initial == read(OLD / ARM / "initial.json") == read(job.CHECK)["initial"],
            "unexpected initial weights",
        )
        frozen_json(FOLDER / "initial.json", initial)
        frozen_json(FOLDER / "signature.json", ordinary(game.signature))
        bank = native.particles.detach().clone()
        pending = restore(game, limit)
        live = screen.LiveReadout()
        live.game, live.slider = game, slider
        diagnostic = runner.heldout_targets(rt, slider)
        off = runner.sweep(rt.model, slider, *diagnostic, strengths=(0.0,))[0]
        frozen_json(ROOT / "fidelity-off.json", ordinary(off))
        require(
            ordinary(off) == read(OLD / "fidelity-off.json"),
            "native plain diagnostic drift",
        )
        with interim_metrics(live):
            if pending:
                observe(rt, native, game, diagnostic, pending)
            for tick in range(game.completed_steps + 1, limit + 1):
                guard(rt.device)
                require(
                    shutil.disk_usage(ROOT).free > 8 * 2**30
                    and not next(runner.blocking_stops(FOLDER), None),
                    "guard or operator stop",
                )
                started = perf_counter()
                ds.rows.begin_update(game)
                with (
                    runner.count_blocks(rt.model)
                    if tick == 1
                    else nullcontext() as calls
                ):
                    stats = game.step()
                trace = ds.rows.end_update(stats)
                require(game.completed_steps == tick, "wrong step")
                torch.cuda.synchronize(rt.device)
                event = frame_fields(tick, stats, trace, perf_counter() - started)
                committed = game.state_dict()
                committed["pending_diagnostic"] = event
                save(PENDING, committed)
                del committed
                if tick == 1:
                    frozen_json(FOLDER / "execution.json", describe(rt, game, calls))
                observe(rt, native, game, diagnostic, event)
        with slider.scaled(0):
            require(
                torch.equal(plain, logits(rt, probe)), "trained zero altered logits"
            )
        changed = sum(
            bool(torch.count_nonzero(up_weight(p))) for p in slider.projections.values()
        )
        require(
            changed == len(slider.names) == 25
            and not torch.equal(bank, native.particles)
            and all(
                not p.requires_grad and p.grad is None for p in rt.model.parameters()
            )
            and initial["critic"] != runner.render_hash(game.critic.state_dict())
            and game.completed_steps == limit == current_tick(),
            "post-training checks",
        )
        curve = [
            read(FRAMES / f"{t}.json")["optimizer_stats"] for t in range(1, limit + 1)
        ]
        runner.write_json(FOLDER / "curve.json", curve)
        frozen_json(
            FOLDER / f"verification-{limit}.json",
            {
                "steps": limit,
                "exact_zero": True,
                "changed_branches": changed,
                "bank_changed": True,
                "critic_changed": True,
                "base_frozen": True,
                "pg_version": game.signature["pg_version"],
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(rt.device),
                "full": digest(FULL),
                "raw": digest(verified_raw(FOLDER, limit)),
            },
        )
        print("Verified through", limit, flush=True)
    finally:
        slider.close()


def run(limit):
    FRAMES.mkdir(exist_ok=True, parents=True)
    require(not (FOLDER / f"verification-{limit}.json").exists(), "completed stage")
    if limit == END:
        screen_path = FOLDER / f"verification-{SCREEN}.json"
        require(
            read(PROOF / "screen.json")["receipt"] == digest(screen_path)
            and read(screen_path)["full"] == digest(FOLDER / f"FULL-{SCREEN}.pt"),
            "unverified 112-step boundary",
        )
    contract()
    rt, ds, make, dispatch = job.setup()
    with dispatch(rt.model.model):
        train(rt, ds, make, limit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("limit", type=int, choices=(SCREEN, END))
    args = parser.parse_args()
    with (ROOT.parent / f".{ROOT.name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.limit)
