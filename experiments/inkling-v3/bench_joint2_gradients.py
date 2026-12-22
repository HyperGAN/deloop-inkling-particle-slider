"""Paired latency and bitwise tests on a fully trained, immutable step-112 state.

The probe executes the PG graph check and both losses. Neither the critic nor
generator optimizer is stepped. Generator feedback uses the frozen critic.
No data from this diagnostic chooses checkpoints, rates or training duration.
"""

import fcntl
from contextlib import nullcontext
from pathlib import Path
from statistics import median
from time import perf_counter

import probe_joint2_dispatch as ordered
import probe_joint2_groups as candidates
import run_empf as runner
import run_joint2_history as job
import split_joint2_forward as split
import torch
from compare_joint2_v20 import require
from continue_memory_screen import load_full, verified_raw
from run_empf import guard, read
from run_reasoning_screen import digest, frozen_json
from verify_value_resume import compare

from deloop_inkling.native_inkling import BAND

MODES = (
    "stock",
    "grouped",
    "linear-8",
    "linear-16",
    "linear-32",
    "padded-16",
    "checkpoint-16",
    "vjp-8",
    "vjp-16",
    "vjp-32",
)
TRIALS = 4
ROOT = job.fast.metrics.DEST / "trained-gradients"
FULL = job.FOLDER / "FULL-112.pt"


def signature():
    record = read(job.ROOT / "proof/screen.json")
    require(
        record["frames"] == 112
        and record["raw_sha256"] == digest(verified_raw(job.FOLDER, 112)),
        "uncertified trained state",
    )
    return {
        "model": record["raw_sha256"],
        "full": digest(FULL),
        "reference": digest(job.ROOT / "plan.json"),
        "variants": list(MODES),
        "trials": TRIALS,
        "rejected_if": "Any different G or D response, loss or parameter gradient hash relative to stock. Exclude the first warm-up comparison from times.",
        "timed": "One paired G and D minibatch at step-112 weights, including graph connectivity, PG critic penalty and both backwards. No weight updates, no telemetry, no checkpoint I/O in timings.",
        "order": "Stock followed by every variant in warm-up. Drop nonidentical variants. Alternate forward and reverse orders across four further distinct paired draws, restoring the checkpoint for every measurement.",
        "sources": {
            p.name: digest(p)
            for p in (
                Path(__file__),
                Path(candidates.__file__),
                Path(ordered.__file__),
                Path(job.groups.__file__),
                Path(job.compact.__file__),
                Path(split.__file__),
            )
        },
        "optimizer_updates": 0,
    }


def setup():
    plan, table = job.stage()
    rt, base, _, old = job.compact.matched(
        read(job.data.ROOT / "plan.json"), table, band_only=True
    )
    rt.identity["expert_activation"] = plan["expert_activation_proof"]
    data = job.paired(rt, base, table)
    # The saved engine was built *after* the plain T1 calibration forward.
    # The native snapshot constructs T3, which gives a different model config.
    with job.groups.grouped(rt.model.model):
        split.boundary(rt, rt.tensor(data.rows.records[0]["ids"]), 1)
    return rt, data, job.factory(old)


def draw(game):
    gi, r, c, t, rows = game._batch("g")
    generated = game._generated(gi, rows)
    parameters = [p for p in game.network.parameters() if p.requires_grad]
    connected = torch.autograd.grad(
        generated.sum(), parameters, retain_graph=True, allow_unused=True
    )
    require(all(g is not None for g in connected), "detached training branch")
    di, d_real, d_context, d_target, selected = game._batch("d")
    game.opt_d.zero_grad(set_to_none=True)
    game.opt_g.zero_grad(set_to_none=True)
    with torch.no_grad():
        live = game._generated(di, selected)
        d_fake = d_real + (live - d_target) / game.response_scale
    d = game.critic
    record = game.opt_d.record
    try:
        record.prepare_step_etc(d_real)
        d_adv = game.loss.d_loss(d(d_real, d_context), d(d_fake, d_context))
    finally:
        record.clear_step_etc()
    penalty = game.penalty(d, d_real, d_fake, d_context)
    (d_adv + penalty).backward()
    game._require_finite_gradients(d)
    d.requires_grad_(False)
    try:
        fake = r + (generated - t) / game.response_scale
        game.opt_g.bind_origin_sample(fake)
        g_adv = game.loss.g_loss(d(fake, c), d(r, c))
        prior = game.spread(game.prior.z)
        game.opt_g.set_sampled_rows(
            game.prior.z, torch.arange(len(game.prior.z), device=game.device)
        )
        game.opt_g.backward_with_protected(g_adv, prior)
    finally:
        d.requires_grad_(True)
    game._require_finite_gradients(game.network)
    return {
        "g": gi,
        "d": di,
        "responses": (generated, live),
        "losses": (g_adv, prior, d_adv, penalty),
    }


def sample(rt, data, make, index, mode):
    guard(rt.device)
    state, frame = load_full(FULL, 112)
    # The engine fingerprints the live classes of *all* submodules at
    # construction. Reconstruct the trained architecture and restore FULL
    # before changing expert execution for a bounded, read-only timing.
    native = None
    try:
        with job.groups.grouped(rt.model.model):
            native, game = make(
                rt, data, job.ARM, job.SEED, "stock", schedule_steps=job.BUDGET
            )
            changed = [
                k for k, v in state["config"].items() if v != game.signature.get(k)
            ]
            if "architectures" in changed:
                now = game.signature["architectures"]
                for key, bundle in state["config"]["architectures"].items():
                    for field, expected in bundle.items():
                        if expected != now.get(key, {}).get(field):
                            print("Different architecture", key, field, flush=True)
            require(not changed, f"restore signature mismatch in {changed}")
            game.load_state_dict(state)
            tensors = compare(game.state_dict(), state)
        require(
            frame == read(job.FOLDER / "frames/112.json"), "wrong saved measurement"
        )
        packet = torch.load(
            verified_raw(job.FOLDER, 112),
            weights_only=True,
            map_location="cpu",
            mmap=True,
        )
        exported = compare(native.slider.state_dict(), packet["slider"])
        scope = (
            ordered.variant
            if mode.startswith(("checkpoint-", "vjp-"))
            else candidates.variant
        )
        with game._model_stream(), scope(rt.model.model, mode):
            for _ in range(index):
                game._batch("g")
                game._batch("d")
            data.rows.begin_update(game)
            torch.cuda.reset_peak_memory_stats(rt.device)
            with (
                runner.count_blocks(rt.model) if index == 0 else nullcontext() as counts
            ):
                torch.cuda.synchronize(rt.device)
                t0 = perf_counter()
                results = draw(game)
                torch.cuda.synchronize(rt.device)
                seconds = perf_counter() - t0
            if index == 0:
                require(
                    counts == [4 if j in BAND else 0 for j in range(24)],
                    "incorrect native block calls",
                )
            trace = data.rows.end_update(
                {
                    "step": 113,
                    "g_rows": results["g"].tolist(),
                    "d_rows": results["d"].tolist(),
                }
            )
        require(
            game.completed_steps == 112
            and all(
                p.grad is None and not p.requires_grad for p in rt.model.parameters()
            ),
            "base gradient or unexpected update",
        )
        for key, module in (
            ("network", game.network),
            ("critic", game.critic),
            ("prior", game.prior),
        ):
            compare(module.state_dict(), state[key])
        require(all(torch.isfinite(x) for x in results["losses"]), "nonfinite loss")
        proof = {
            "g_hash": job.verifier.grad_hash(game.network),
            "d_hash": job.verifier.grad_hash(game.critic),
            "responses": runner.render_hash(
                dict(zip(("g", "d"), results["responses"], strict=True))
            ),
            "losses": [x.item() for x in results["losses"]],
            "positions": trace,
            "step": game.completed_steps,
        }
        guard(rt.device)
        return {
            "seconds": seconds,
            "proof": proof,
            "full_tensors": tensors,
            "raw_tensors": exported,
            "peak_bytes": torch.cuda.max_memory_allocated(rt.device),
        }
    finally:
        if native is not None:
            native.slider.close()


def run():
    ROOT.mkdir(exist_ok=True)
    frozen_json(ROOT / "plan.json", signature())
    rt, ds, factory = setup()
    results = []
    valid = list(MODES)
    for j in range(TRIALS + 1):
        order = valid[::-1] if j % 2 else list(valid)
        records = {}
        for mode in order:
            file = ROOT / f"draw-{j}-{mode}.json"
            if not file.exists():
                frozen_json(file, sample(rt, ds, factory, j, mode))
            records[mode] = read(file)
        source = records["stock"]["proof"]
        dropped = {
            mode: [k for k in source if source[k] != v["proof"][k]]
            for mode, v in records.items()
            if v["proof"] != source
        }
        valid = [v for v in valid if v not in dropped]
        results.append(
            {
                "order": order,
                "mismatched": dropped,
                "time": {k: v["seconds"] for k, v in records.items()},
            }
        )
        print("Verified no-update paired probe", j, "mismatch", dropped, flush=True)
        require(
            "grouped" in valid, "the deployed grouping differed from native gradients"
        )
    times = {k: median(r["time"][k] for r in results[1:]) for k in valid}
    require(signature() == read(ROOT / "plan.json"), "checkpoint or experiment changed")
    report = {
        "timings": results,
        "median_seconds": times,
        "speedup": {k: times["stock"] / v for k, v in times.items()},
        "exact": valid,
        "optimizer_updates": 0,
        "step": 112,
        "full": digest(FULL),
    }
    frozen_json(ROOT / "report.json", report)
    print("Verified trained-state PG forward and backward", times, flush=True)


if __name__ == "__main__":
    with (job.ROOT.parent / f".{job.ROOT.name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run()
