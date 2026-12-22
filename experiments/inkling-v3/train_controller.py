"""Train only the three 112-step entrants or the one validation-selected continuation."""

import argparse
import gc
import os
import shutil
import subprocess
from contextlib import contextmanager, nullcontext
from pathlib import Path
from time import perf_counter

import torch
from deloop_inkling import controller_joint2 as model
from deloop_inkling.native_inkling import interim_metrics, save
from deloop_inkling.train import load_checkpoint

import controller_job as job
import run_empf as runner
import train_joint2_scale as commit
from compare_joint2_v20 import require
from controller_trial import (
    ARM,
    END,
    LABELS,
    MODELS,
    OLD,
    ROOT,
    SCREEN,
    lease,
    raw,
    register,
)
from run_anima_joint2 import BUDGET, SEED
from run_empf import guard, read
from run_reasoning_screen import digest, frozen_json
from split_joint2_training import describe
from verify_value_resume import compare

MARKS = {SCREEN, 224, 448, 672, END, *LABELS}
MEASURE = MARKS | set(range(28, END + 1, 28))


def bind(name):
    """Use the existing durable-commit helpers in a private output directory."""
    root = ROOT / name
    folder = root / ARM
    commit.ROOT, commit.FOLDER, commit.PROOF = root, folder, root / "proof"
    commit.PENDING, commit.FULL, commit.FRAMES = (
        folder / "pending.pt",
        folder / "FULL.pt",
        folder / "frames",
    )
    commit.MARKS, commit.MEASURE = MARKS, MEASURE
    runner.OUT = root
    commit.FRAMES.mkdir(exist_ok=True, parents=True)
    commit.PROOF.mkdir(exist_ok=True, parents=True)
    return root, folder


def lock_source():
    require(
        all(commit.screen.serial_step(t) for t in MEASURE), "wrong checkpoint cadence"
    )
    modules = (
        job,
        model,
        job.controller_game,
        job.check_controller,
        job.trial,
        job.paired,
        job.compact,
        job.scoring,
        job.paired.history,
        commit,
        commit.screen,
        commit.screen.metrics,
        runner,
    )
    files = [Path(__file__), *(Path(m.__file__) for m in modules)]
    files.extend(
        Path(model.__file__).with_name(s)
        for s in (
            "train.py",
            "joint2_slider.py",
            "history_joint2.py",
            "native_inkling.py",
            "expert_dispatch.py",
        )
    )
    sources = {p.name: digest(p) for p in files}
    for p in files:
        dest = ROOT / "source" / p.name
        if not dest.exists():
            shutil.copyfile(p, dest)
        require(digest(dest) == sources[p.name], "changed training source " + p.name)
    frozen_json(
        ROOT / "training.json",
        {
            "source": sources,
            "protocol": digest(ROOT / "protocol.json"),
            "measure": sorted(MEASURE),
            "sweeps": sorted(MARKS),
            "replies": list(LABELS),
            "optimizer": "one stock ParticleGAN Joint2Game.step() per update",
            "frames": "16 held out. Serial at saved RAWs, right-padded batch otherwise. Diagnostics only.",
            "signals": "trained only with the PG game. Online telemetry does not affect RNG, losses or selection.",
        },
    )


@contextmanager
def graph(root, name, limit):
    rid = f"inkling-v21-controller-{name}-{limit}"
    program = Path(__file__).with_name("hypergan_mse.py")
    plan = root / f"graph-{limit}.json"
    frozen_json(
        plan,
        {
            "winner": ARM,
            "run_id": rid,
            "name": f"Inkling · independent controllers · {name} · {limit}",
            "budget": limit,
            "seed": SEED,
            "measurement_interval": 1,
        },
    )
    destination = Path(os.environ["LIVE"]) / rid
    with (root / f"graph-{limit}.log").open("a") as log:
        reporter = subprocess.Popen(
            [
                os.environ["METRICS"],
                "-u",
                str(program),
                "--runs",
                str(root),
                "--out",
                str(destination),
                "--selection",
                str(plan),
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            yield
            require(reporter.wait(timeout=120) == 0, "dashboard writer failed")
            status = read(destination / "manifest.json")
            require(
                status["steps"] == limit and status["status"] == "completed",
                "missing graph",
            )
        finally:
            if reporter.poll() is None:
                reporter.terminate()
                reporter.wait(timeout=30)


def run_steps(name, bundle, limit):
    root, folder = bind(name)
    rt, ds, factories, *_ = bundle
    qualification = read(root / "proof/qualification.json")
    probe = rt.tensor(ds.rows.records[0]["ids"])
    plain = commit.logits(rt, probe)
    native, game = factories[name](rt, ds, ARM, SEED, "stock", schedule_steps=BUDGET)
    slider = native.slider
    branches = job.branches(slider)
    memory = slider.projections[model.MEMORY]
    try:
        initial = {
            k: runner.render_hash(m.state_dict())
            for k, m in (("slider", slider), ("critic", game.critic))
        }
        require(
            qualification["initial"] == initial
            and qualification["protocol"] == digest(ROOT / "protocol.json")
            and len(branches) == 26
            and all(not b.up.weight.count_nonzero() for b in branches),
            "changed game or initialization",
        )
        frozen_json(folder / "initial.json", initial)
        frozen_json(folder / "signature.json", commit.ordinary(game.signature))
        for strength in (0, 1):
            with slider.scaled(strength):
                require(
                    torch.equal(plain, commit.logits(rt, probe)), "fresh logits changed"
                )
        bank = native.particles.detach().clone()
        contexts = {k: v.clone() for k, v in memory.context.state_dict().items()}
        pending = commit.restore(game, limit)
        require(
            game.completed_steps <= limit
            and (limit == SCREEN or game.completed_steps >= SCREEN),
            "unqualified step or missing screen",
        )
        live = commit.screen.LiveReadout()
        live.game, live.slider = game, slider
        diagnostic = runner.heldout_targets(rt, slider)
        off = runner.sweep(rt.model, slider, *diagnostic, strengths=(0.0,))[0]
        frozen_json(root / "fidelity-off.json", commit.ordinary(off))
        require(
            commit.ordinary(off) == read(OLD / "fidelity-off.json"),
            "plain diagnostic drift",
        )
        with interim_metrics(live):
            if pending:
                commit.observe(rt, native, game, diagnostic, pending)
            for tick in range(game.completed_steps + 1, limit + 1):
                guard(rt.device)
                require(
                    shutil.disk_usage(ROOT).free > 8 * 2**30
                    and not next(runner.blocking_stops(folder), None),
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
                event = commit.frame_fields(
                    tick, stats, trace, perf_counter() - started
                )
                packet = game.state_dict()
                packet["pending_diagnostic"] = event
                save(commit.PENDING, packet)
                del packet
                if tick == 1:
                    frozen_json(folder / "execution.json", describe(rt, game, calls))
                require(
                    commit.ordinary(trace)
                    == read(OLD / ARM / f"frames/{tick}.json")["position_draws"],
                    "reference sampling drift",
                )
                commit.observe(rt, native, game, diagnostic, event)
        with slider.scaled(0):
            require(
                torch.equal(plain, commit.logits(rt, probe)), "trained zero changed T1"
            )
        changed = sum(bool(torch.count_nonzero(b.up.weight)) for b in branches)
        context_count = sum(
            not torch.equal(contexts[k], v)
            for k, v in memory.context.state_dict().items()
        )
        require(
            changed == 26
            and context_count == len(contexts)
            and not torch.equal(bank, native.particles)
            and all(
                not p.requires_grad and p.grad is None for p in rt.model.parameters()
            )
            and initial["critic"] != runner.render_hash(game.critic.state_dict())
            and game.completed_steps == limit == commit.current_tick(),
            "post-training checks",
        )
        inputs = ds.rows.records[0]["entry"][0].to(rt.device)
        require(job.causality(slider, inputs) == 2, "prediction causality")
        with slider.scaled(1):
            trained = commit.logits(rt, probe)
        require(not torch.equal(plain, trained), "no active effect")
        source = raw(name, limit)
        reload_state = commit.load(commit.FULL)
        reload_state.pop("inkling_frame")
        game.load_state_dict(reload_state)
        n_full = compare(game.state_dict(), reload_state)
        with slider.scaled(1):
            require(
                torch.equal(trained, commit.logits(rt, probe)), "FULL changed logits"
            )
        slider.close()
        loaded, metadata = load_checkpoint(source, tower=rt.model.model)
        try:
            n_raw = compare(loaded.state_dict(), slider.state_dict())
            for a, expected in ((0, plain), (1, trained)):
                with loaded.scaled(a):
                    require(
                        torch.equal(expected, commit.logits(rt, probe)),
                        "RAW logits changed",
                    )
        finally:
            loaded.close()
        curve = [
            read(commit.FRAMES / f"{t}.json")["optimizer_stats"]
            for t in range(1, limit + 1)
        ]
        frozen_json(folder / f"curve-{limit}.json", curve)
        frozen_json(
            folder / f"verification-{limit}.json",
            {
                "steps": limit,
                "exact_zero": True,
                "changed_branches": changed,
                "bank_changed": True,
                "critic_changed": True,
                "base_frozen": True,
                "pg_version": metadata["pg_version"],
                "full_tensors": n_full,
                "raw_tensors": n_raw,
                "raw_logits_exact": True,
                "full_logits_exact": True,
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(rt.device),
                "full": digest(commit.FULL),
                "raw": digest(source),
                "causal_heads": 2,
                "changed_context_tensors": context_count,
                "training": digest(ROOT / "training.json"),
                "qualification": digest(root / "proof/qualification.json"),
            },
        )
        print("Verified", name, "through", limit, flush=True)
    finally:
        slider.close()


def run(names, limit):
    register()
    lock_source()
    require(
        len(set(names)) == len(names) and set(names) <= set(MODELS), "invalid trial"
    )
    if limit == END:
        decision = read(ROOT / "decision.json")
        require(
            decision["promote"]
            and names == [decision["winner"]]
            and decision["protocol"] == digest(ROOT / "protocol.json")
            and decision["raw"][names[0]] == digest(raw(names[0]))
            and read(ROOT / names[0] / ARM / f"verification-{SCREEN}.json")["full"]
            == digest(ROOT / names[0] / ARM / f"FULL-{SCREEN}.pt"),
            "no screen promotion",
        )
    for name in names:
        _, folder = bind(name)
        require(not (folder / f"verification-{limit}.json").exists(), "completed stage")
    bundle = job.setup()
    for name in names:
        bind(name)
        job.qualify(name, bundle)
        gc.collect()
        torch.cuda.empty_cache()
    rt, _, _, dispatch, *_ = bundle
    with dispatch(rt.model.model):
        for name in names:
            print("Starting", name, "through", limit, flush=True)
            with graph(ROOT / name, name, limit):
                run_steps(name, bundle, limit)
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("names", nargs="+", choices=MODELS)
    p.add_argument("--through", type=int, choices=(SCREEN, END), default=SCREEN)
    a = p.parse_args()
    with lease():
        run(a.names, a.through)
