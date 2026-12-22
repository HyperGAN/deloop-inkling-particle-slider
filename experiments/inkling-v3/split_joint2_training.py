"""Run the unchanged PG game on the loop layers; materialize exact suffix inputs.

This is an alternative producer for the 112-step screen when the full scoring
tower would crowd another tenant. It cannot consume or overwrite an existing
screen. The per-step optimizer state commits before diagnostics so even a guard
interrupting the readout can resume without repeating a completed update.
"""

import fcntl
import json
import shutil
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter

import run_empf as runner
import run_joint2_history as job
import split_joint2_forward as split
import split_joint2_readout as telemetry
import torch
from compare_joint2_v20 import require
from run_anima_joint2 import PROMPTS
from run_empf import guard, read
from run_joint2_history import ARM, BUDGET, FOLDER, ROOT, SCREEN, SEED
from run_reasoning_screen import digest, frozen_json

from deloop_inkling.native_inkling import BAND, save

STORE = ROOT / "split-training"
LATEST = STORE / "current.pt"
RAW = STORE / "exports"
FIELDS = ("step", "d_adv", "d_pen", "g_loss", "g_adv", "prior_regularization")


def plan():
    settings, table = job.stage()
    receipt = read(job.VERIFY)
    checks = receipt["verification"]
    require(
        receipt["plan"] == digest(ROOT / "plan.json")
        and checks["optimizer_updates"] == 0
        and checks["grouped_pg_gradients_exact"]
        and checks["fresh_identity"]
        and checks["zero_bypass"]
        and checks["teacher_cache_exact"]
        and checks["diagnostics"]["serial_exact"]
        and checks["diagnostics"]["bypass_exact"]
        and checks["diagnostics"]["batched_drift_exact"]
        and not checks["direct_logits_pending"]
        and receipt["table_sha256"] == table["sha256"]
        and settings["history_cache"] == digest(job.CACHE),
        "no eligible game qualification",
    )
    STORE.mkdir(exist_ok=True)
    RAW.mkdir(exist_ok=True)
    FOLDER.mkdir(exist_ok=True)
    frozen_json(
        STORE / "plan.json",
        {
            "run": digest(ROOT / "plan.json"),
            "qualification": digest(job.VERIFY),
            "screen": SCREEN,
            "seed": SEED,
            "budget": BUDGET,
            "receipt": "Store the updated PG state before each diagnostic. Save all 16 band measurements and both exact suffix inputs per update. Publish the complete frames including KL only after serial and batched GPU suffix replay.",
            "source": {
                p.name: digest(p)
                for p in (
                    Path(__file__),
                    Path(telemetry.__file__),
                    Path(split.__file__),
                    Path(__file__).with_name("finish_split_training.py"),
                    Path(__file__).with_name("narrow_joint2_targets.py"),
                )
            },
            "diagnostic_set": digest(PROMPTS),
        },
    )
    return settings, table


def describe(rt, game, counts):
    require(
        counts == [4 if i in BAND else 0 for i in range(24)], "unexpected gradient path"
    )
    return {
        "first_step_native_block_calls": counts,
        "frozen_prefix_replayed": list(rt.frozen_prefix_layers),
        "critic_architecture": type(game.critic).__name__,
        "critic_parameters": sum(p.numel() for p in game.critic.parameters()),
        "generator": type(game.opt_g).__name__,
        "critic": type(game.opt_d).__name__,
        "generator_class": type(game.loss).__module__,
        "penalty": type(game.penalty).__name__,
        "prior": type(game.spread).__name__,
        "base_frozen": all(not p.requires_grad for p in rt.model.parameters()),
    }


def file_at(step):
    return STORE / f"band-{step:03d}.pt"


def commit_observation(rt, native, game, ids, targets, event):
    tick = event["step"]
    require(game.completed_steps == tick, "stale readout")
    packet_path = file_at(tick)
    measurement = STORE / f"observed-{tick}.json"
    if telemetry.serial_step(tick):
        path = RAW / f"RAW-{tick}.pt"
        if not path.exists():
            runner.raw(rt, RAW, tick, native, game, SEED)
    if not packet_path.exists():
        metrics = telemetry.collect(rt, native.slider, ids, targets, tick)
        save(packet_path, {"record": event, "diagnostic": metrics})
    frozen_json(
        measurement,
        {
            "packet": digest(packet_path),
            "event": event,
            "raw": digest(path) if telemetry.serial_step(tick) else None,
        },
    )


def screen(rt, ds, make):
    ids = telemetry.prompts(rt, PROMPTS)
    prompt = rt.tensor(ds.rows.records[0]["ids"])
    plain = split.boundary(rt, prompt, 1)
    native, game = make(rt, ds, ARM, SEED, "stock", schedule_steps=BUDGET)
    slider = native.slider
    try:
        require(
            game.signature["objective"] == "g_adv+public_prior;d_adv+public_penalty"
            and game.loss.loss == "non_saturating"
            and not any(
                torch.count_nonzero(runner.up_weight(p))
                for p in slider.projections.values()
            ),
            "unmatched objective or fresh weights",
        )
        for alpha in (0.0, 1.0):
            with slider.scaled(alpha):
                eq = split.boundary(rt, prompt, 1)
            require(
                all(
                    torch.equal(x["values"], y["values"])
                    for x, y in zip(plain, eq, strict=True)
                ),
                "fresh band changed",
            )
        initial = {
            name: runner.render_hash(module.state_dict())
            for name, module in (("slider", slider), ("critic", game.critic))
        }
        frozen_json(FOLDER / "initial.json", initial)
        frozen_json(FOLDER / "signature.json", json.loads(json.dumps(game.signature)))
        bank = native.particles.detach().clone()
        if LATEST.exists():
            state = torch.load(LATEST, map_location="cpu", weights_only=True)
            event = state.pop("pending_diagnostic")
            game.load_state_dict(state)
            require(
                event["step"] == game.completed_steps and event["seed"] == SEED,
                "wrong resume boundary",
            )
            del state
        teacher = STORE / "teacher.pt"
        if not teacher.exists():
            with slider.scaled(0.0):
                cached = telemetry.teacher(rt, ids)
            baseline = telemetry.collect(rt, slider, ids, cached, 0)
            save(
                teacher,
                {
                    "layers": cached,
                    "off": baseline,
                    "prompt": prompt.cpu(),
                    "plain": plain,
                },
            )
        frozen_json(STORE / "teacher.json", {"sha256": digest(teacher)})
        targets = torch.load(teacher, map_location="cpu", weights_only=True, mmap=True)[
            "layers"
        ]
        if game.completed_steps:
            commit_observation(rt, native, game, ids, targets, event)
        for tick in range(game.completed_steps + 1, SCREEN + 1):
            guard(rt.device)
            require(shutil.disk_usage(STORE).free > 6 * 2**30, "disk guard")
            start = perf_counter()
            ds.rows.begin_update(game)
            with (
                runner.count_blocks(rt.model) if tick == 1 else nullcontext() as counts
            ):
                stats = game.step()
            sampled = ds.rows.end_update(stats)
            require(
                stats["step"] == game.completed_steps == tick
                and sampled
                == read(job.CONTROL / f"frames/{tick}.json")["position_draws"],
                "sampling or counter mismatch",
            )
            if tick == 1:
                frozen_json(FOLDER / "execution.json", describe(rt, game, counts))
            torch.cuda.synchronize(rt.device)
            event = {
                "step": tick,
                "seed": SEED,
                "g_loss": stats["g_loss"],
                "prompts": 16,
                "optimizer_stats": {k: stats[k] for k in FIELDS},
                "position_draws": sampled,
                "update_seconds": perf_counter() - start,
            }
            state = game.state_dict()
            state["pending_diagnostic"] = event
            save(LATEST, state)
            del state
            commit_observation(rt, native, game, ids, targets, event)
        with slider.scaled(0.0):
            off = split.boundary(rt, prompt, 1)
        require(
            all(
                torch.equal(x["values"], y["values"])
                for x, y in zip(plain, off, strict=True)
            ),
            "trained zero differs",
        )
        changed = sum(
            bool(torch.count_nonzero(runner.up_weight(p)))
            for p in slider.projections.values()
        )
        require(
            changed == len(slider.names) == 25
            and not torch.equal(bank, native.particles)
            and all(
                not p.requires_grad and p.grad is None for p in rt.model.parameters()
            )
            and initial["critic"] != runner.render_hash(game.critic.state_dict()),
            "missing update or unfrozen base",
        )
        save(STORE / "post-zero.pt", off)
        frozen_json(
            STORE / "captured.json",
            {
                "steps": SCREEN,
                "changed_branches": changed,
                "bank_changed": True,
                "base_frozen": True,
                "critic_changed": True,
                "pg_version": game.signature["pg_version"],
                "band_only": True,
                "zero_packet": digest(STORE / "post-zero.pt"),
                "latest": digest(LATEST),
                "observed": [
                    digest(STORE / f"observed-{s}.json") for s in range(1, SCREEN + 1)
                ],
                "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(rt.device),
            },
        )
        print(
            "Verified staged PG updates",
            game.completed_steps,
            "awaiting suffix readouts",
            flush=True,
        )
    finally:
        slider.close()


def run():
    require(
        not (FOLDER / "FULL.pt").exists()
        and not (STORE / "captured.json").exists()
        and not next(runner.blocking_stops(FOLDER), None),
        "a screen already exists or was stopped",
    )
    settings, table = plan()
    rt, original, _, old = job.compact.matched(
        read(job.data.ROOT / "plan.json"), table, band_only=True
    )
    rt.identity["expert_activation"] = settings["expert_activation_proof"]
    ds = job.paired(rt, original, table)
    with job.groups.grouped(rt.model.model):
        screen(rt, ds, job.factory(old))


if __name__ == "__main__":
    with (ROOT.parent / f".{ROOT.name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run()
