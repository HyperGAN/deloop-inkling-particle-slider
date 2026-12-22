"""Check the optional production operator on trained weights and on a fresh engine.

Load the original grouped game without changing its signature. Compare execution
under the alternative context for these fixed inputs only. Separately check that
a fresh engine constructed with ordered_experts has a distinct restorable
identity. Never step a training optimizer or migrate an existing checkpoint.
"""

import fcntl
import gc
from contextlib import nullcontext
from pathlib import Path
from statistics import median
from time import perf_counter

import bench_joint2_gradients as bench
import run_empf as runner
import torch
from compare_joint2_v20 import require
from run_empf import guard, read
from run_reasoning_screen import digest, frozen_json
from verify_value_resume import compare

from deloop_inkling import expert_dispatch
from deloop_inkling.native_inkling import BAND

ROOT = bench.ROOT.parent / "ordered-gradients"
FAST = "ordered-16"


def plan():
    prior = read(bench.ROOT / "report.json")
    require(
        bench.signature() == read(bench.ROOT / "plan.json")
        and prior["optimizer_updates"] == 0
        and prior["full"] == digest(bench.FULL),
        "invalid baseline",
    )
    return {
        "host": digest(Path(expert_dispatch.__file__)),
        "source": digest(Path(__file__)),
        "model": prior["full"],
        "engine": digest(bench.ROOT / "report.json"),
        "controls": {
            i: digest(bench.ROOT / f"draw-{i}-stock.json")
            for i in map(str, range(1 + bench.TRIALS))
        },
        "variants": ["stock", "grouped", FAST],
        "proposals": [FAST],
        "design": "Same immutable PG draws and timing window. Warm up each path once, alternate order and check all exact reference hashes. Stop at the first mismatch. The untrained engine gets a separate source identity and round trip.",
        "optimizer_updates": 0,
    }


def check_fresh(rt, ds, make):
    job = bench.job

    def build():
        return make(rt, ds, job.ARM, job.SEED, "stock", schedule_steps=job.BUDGET)

    original, _ = bench.load_full(bench.FULL, 112)
    before = rt.identity["expert_activation"]
    rt.identity["expert_activation"] = {
        "mode": FAST,
        "implementation": digest(Path(expert_dispatch.__file__)),
    }
    try:
        with expert_dispatch.ordered_experts(rt.model.model):
            first, game = build()
            try:
                cfg = game.signature
                require(
                    cfg != original["config"]
                    and cfg["implementation_sources"][expert_dispatch.__name__]
                    == digest(Path(expert_dispatch.__file__))
                    and game.completed_steps == 0
                    and not any(
                        torch.count_nonzero(runner.up_weight(branch))
                        for branch in first.slider.projections.values()
                    ),
                    "unexpected engine identity or initialization",
                )
                state = game.state_dict()
            finally:
                first.slider.close()
            second, new = build()
            try:
                new.load_state_dict(state)
                proof = compare(new.state_dict(), state)
                require(new.completed_steps == 0, "unexpected update")
            finally:
                second.slider.close()
    finally:
        rt.identity["expert_activation"] = before
    frozen_json(
        ROOT / "fresh.json",
        {
            "steps": 0,
            "restored_tensors": proof,
            "source": digest(Path(expert_dispatch.__file__)),
            "distinct_from_trained": True,
            "zero_up": True,
        },
    )


def sample(rt, ds, make, j):
    job = bench.job
    guard(rt.device)
    state, frame = bench.load_full(bench.FULL, 112)
    native = None
    try:
        with job.groups.grouped(rt.model.model):
            native, game = make(
                rt, ds, job.ARM, job.SEED, "stock", schedule_steps=job.BUDGET
            )
            game.load_state_dict(state)
            restored = compare(game.state_dict(), state)
            require(
                frame == read(job.FOLDER / "frames/112.json"), "wrong training frame"
            )
        raw = torch.load(
            bench.verified_raw(job.FOLDER, 112),
            map_location="cpu",
            mmap=True,
            weights_only=True,
        )
        exported = compare(native.slider.state_dict(), raw["slider"])
        with game._model_stream(), expert_dispatch.ordered_experts(rt.model.model):
            for _ in range(j):
                game._batch("g")
                game._batch("d")
            ds.rows.begin_update(game)
            torch.cuda.reset_peak_memory_stats(rt.device)
            with runner.count_blocks(rt.model) if j == 0 else nullcontext() as counts:
                torch.cuda.synchronize(rt.device)
                t0 = perf_counter()
                out = bench.draw(game)
                torch.cuda.synchronize(rt.device)
                elapsed = perf_counter() - t0
            if j == 0:
                require(
                    counts == [4 if i in BAND else 0 for i in range(24)],
                    "incomplete native graph",
                )
            positions = ds.rows.end_update(
                {"step": 113, "g_rows": out["g"].tolist(), "d_rows": out["d"].tolist()}
            )
        require(
            game.completed_steps == 112
            and all(
                not p.requires_grad and p.grad is None for p in rt.model.parameters()
            ),
            "unexpected training",
        )
        for key in ("network", "critic", "prior"):
            compare(getattr(game, key).state_dict(), state[key])
        result = {
            "g_hash": job.verifier.grad_hash(game.network),
            "d_hash": job.verifier.grad_hash(game.critic),
            "responses": runner.render_hash(
                dict(zip(("g", "d"), out["responses"], strict=True))
            ),
            "losses": [v.item() for v in out["losses"]],
            "positions": positions,
            "step": game.completed_steps,
        }
        guard(rt.device)
        return {
            "seconds": elapsed,
            "proof": result,
            "full_tensors": restored,
            "raw_tensors": exported,
            "peak_bytes": torch.cuda.max_memory_allocated(rt.device),
        }
    finally:
        if native is not None:
            native.slider.close()


def run():
    ROOT.mkdir(parents=True, exist_ok=True)
    design = plan()
    frozen_json(ROOT / "plan.json", design)
    rt, ds, make = bench.setup()
    data = []
    for j in range(1 + bench.TRIALS):
        ref = read(bench.ROOT / f"draw-{j}-stock.json")
        order = design["variants"][::-1] if j % 2 else list(design["variants"])
        times = {}
        for key in order:
            dest = ROOT / f"draw-{j}-{key}.json"
            if not dest.exists():
                gc.collect()
                torch.cuda.empty_cache()
                trial = (
                    sample(rt, ds, make, j)
                    if key == FAST
                    else bench.sample(rt, ds, make, j, key)
                )
                frozen_json(dest, trial)
            item = read(dest)
            errors = [k for k, v in ref["proof"].items() if item["proof"].get(k) != v]
            require(
                not errors
                and item["full_tensors"] == ref["full_tensors"]
                and item["raw_tensors"] == ref["raw_tensors"],
                f"{key} failed comparison {j} in {errors}",
            )
            times[key] = item["seconds"]
        data.append({"order": order, "time": times})
        print("Verified trained graph", j, flush=True)
    check_fresh(rt, ds, make)
    medians = {
        k: median(row["time"][k] for row in data[1:]) for k in design["variants"]
    }
    require(design == plan(), "changed trial")
    frozen_json(
        ROOT / "report.json",
        {
            "plan": digest(ROOT / "plan.json"),
            "fresh": digest(ROOT / "fresh.json"),
            "timings": data,
            "median_seconds": medians,
            "exact": design["variants"],
            "step": 112,
            "speedup": {k: medians["stock"] / v for k, v in medians.items()},
            "full": design["model"],
            "optimizer_updates": 0,
        },
    )
    print(
        "Verified trained-state equivalence and fresh round trip", medians, flush=True
    )


if __name__ == "__main__":
    with (bench.job.ROOT.parent / f".{bench.job.ROOT.name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run()
