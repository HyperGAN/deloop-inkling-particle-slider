"""Keep serial checkpoint evidence and batch only the intervening 16-prompt readouts."""

import argparse
import fcntl
import json
from itertools import pairwise
from pathlib import Path
from statistics import median
from time import perf_counter

import fast_joint2_metrics as metrics
import run_empf as runner
import run_joint2_combined as combined
import run_joint2_diversity as data
import torch
from compare_joint2_rotation import read_packet
from compare_joint2_v20 import require
from continue_memory_screen import verified_raw
from extend_joint2 import ARM, END
from run_anima_joint2 import BUDGET, SCREEN, SEED
from run_empf import read
from run_reasoning_screen import digest, frozen_json, measure

from deloop_inkling import native_inkling

ROOT = combined.ROOT
FOLDER = ROOT / ARM


def serial_step(t):
    return t % 28 == 0 or t % 200 == 0


def stage():
    plan, table = combined.stage()
    proof = metrics.DEST / "timed-telemetry.json"
    qualification = read(proof)
    require(
        qualification["no_rng_draws"]
        and qualification["optimizer_updates"] == 0
        and set(qualification["results"]) == {"896", "112", "448"}
        and qualification["source"] == digest(Path(metrics.__file__)),
        "timing test missing or stale",
    )
    frozen_json(
        ROOT / "screen-plan.json",
        {
            "stage_1": SCREEN,
            "stage_2_if_selected": END,
            "schedule": BUDGET,
            "plan": digest(ROOT / "plan.json"),
            "telemetry_qualification": digest(proof),
            "readouts": "Native serial at the bypass, every 28th update, every 200th update and each saved RAW. At other updates all 16 prompts are right padded in a single batch. Compare only live stability. Never use these estimates to rank.",
            "optimizer": "Stock Joint2Game and ParticleGAN. Identical inputs and optimizer state at the stage boundary. No extra draws. No training examples are batched by the diagnostics.",
            "sources": {
                p.name: digest(p)
                for p in (
                    Path(__file__),
                    Path(native_inkling.__file__),
                    Path(metrics.__file__),
                    Path(runner.__file__),
                )
            },
        },
    )
    frozen_json(
        ROOT / "graph-screen.json",
        {
            **read(ROOT / "graph.json"),
            "name": "Inkling · v21 · 896 mixed prompts · 112-step screen",
            "run_id": ROOT.name + "-screen",
            "budget": SCREEN,
        },
    )
    return plan, table


class LiveReadout:
    def __init__(self):
        self.game = None
        self.slider = None

    def setup(self, plan, table):
        rt, ds, probes, factory = combined.setup(plan, table)

        def start(*args, **kwargs):
            native, game = factory(*args, **kwargs)
            self.game = game
            self.slider = native.slider
            return native, game

        return rt, ds, probes, start

    def __call__(self, model, slider, ids, targets):
        require(
            slider is self.slider
            and not torch.is_grad_enabled()
            and len(ids) == len(targets) == 16,
            "telemetry used outside its training process",
        )
        tick = self.game.completed_steps
        if serial_step(tick):
            return None
        device = ids[0].device
        rng = torch.cuda.get_rng_state(device)
        cpu_rng = torch.random.get_rng_state()
        start = perf_counter()
        result = metrics.batch_metrics(model, slider, ids, targets, 16)
        require(
            torch.equal(rng, torch.cuda.get_rng_state(device))
            and torch.equal(cpu_rng, torch.random.get_rng_state())
            and self.game.completed_steps == tick,
            "measurement changed random streams or training step",
        )
        return {
            **result,
            "diagnostic_batch_size": 16,
            "diagnostic_seconds": perf_counter() - start,
        }


def check():
    plan, table = stage()
    raw = verified_raw(FOLDER, SCREEN)
    packet = read_packet(FOLDER, SCREEN)
    old = read_packet(data.ROOT / ARM, SCREEN)
    export = torch.load(raw, weights_only=True, map_location="cpu", mmap=True)
    names = packet["config"]["backend"]["adapter_names"]
    verification = read(FOLDER / f"verification-{SCREEN}.json")
    require(
        packet["completed_steps"]
        == export["run"]["steps"]
        == verification["steps"]
        == SCREEN
        and export["run"]["ema_decay"] is None
        and export["run"]["pg_version"] == "0.19.0"
        and export["run"]["recipe"] == "unified_v21"
        and packet["config"]["recipe"]["total_steps"] == BUDGET
        and verification["changed_branches"] == 25
        and all(
            verification[k]
            for k in ("base_frozen", "exact_zero", "bank_changed", "critic_changed")
        )
        and len(names) == 260
        and all(
            torch.equal(export["slider"][k], packet["network"][f"weights.{j}"])
            for j, k in enumerate(names)
        )
        and torch.equal(export["slider"]["particles"], packet["prior"]["z"])
        and json.loads(json.dumps(packet["inkling_frame"]))
        == read(FOLDER / f"frames/{SCREEN}.json"),
        "incomplete screen state",
    )
    for f in ("execution.json", "initial.json", "../fidelity-off.json"):
        require(read(FOLDER / f) == read(data.ROOT / ARM / f), "unmatched control")
    for side, n in (("g", 260), ("d", 6)):
        states = packet[f"opt_{side}"]["state"]
        require(
            torch.equal(packet["row_orders"][side], old["row_orders"][side])
            and torch.equal(
                packet["streams"][side + "_noise"], old["streams"][side + "_noise"]
            )
            and torch.equal(packet["exposures"][side], old["exposures"][side])
            and len(states) == n
            and all(int(v["step"]) == SCREEN for v in states.values()),
            "unmatched screen samples or PG step",
        )
    obs = []
    for step in range(1, SCREEN + 1):
        frame = read(FOLDER / f"frames/{step}.json")
        m = frame["metrics"]
        require(
            frame["step"] == step
            and frame["prompts"] == 16
            and m.get("diagnostic_batch_size", 1) == (1 if serial_step(step) else 16),
            "incorrect measurement method",
        )
        if serial_step(step):
            require(
                m == read(FOLDER / f"fidelity-{step}.json")["metrics"],
                "checkpoint was not serial",
            )
        else:
            obs.append(m["diagnostic_seconds"])
        for side in ("g", "d"):
            drawn = packet["row_orders"][side][2 * (step - 1) : 2 * step].tolist()
            require(
                frame["position_draws"][side]
                == [[j, *table["tables"][j][0]] for j in drawn],
                "unexpected optimizer inputs",
            )
    periods = {}
    for tag, folder in (("batched", FOLDER), ("serial", data.ROOT / ARM)):
        stamps = [
            (folder / f"frames/{s}.json").stat().st_mtime_ns
            for s in range(1, SCREEN + 1)
        ]
        dt = [(b - a) / 1e9 for a, b in pairwise(stamps)]
        # The control paused at 74 for GPU sharing. The interval straddling
        # that interruption cannot measure the cost of an optimizer update.
        ordinary = [
            v for i, v in enumerate(dt, start=2) if not serial_step(i) and i != 75
        ]
        periods[tag] = {
            "ordinary_steps": len(ordinary),
            "median_seconds": median(ordinary),
            "wall_1_to_112_seconds": (stamps[-1] - stamps[0]) / 1e9,
        }
    proof = {
        "step": SCREEN,
        "frames": SCREEN,
        "batched": len(obs),
        "timing": periods,
        "median_diagnostic_seconds": median(obs),
        "raw_sha256": digest(raw),
        "base": plan["base_sha256"],
        "matched_pg_streams": True,
    }
    frozen_json(ROOT / "proof/screen.json", proof)
    print("Verified 112-step screen", proof, flush=True)


def train(through):
    plan, table = stage()
    live = LiveReadout()
    require(
        not (FOLDER / f"verification-{through}.json").exists(),
        "already completed this stage",
    )
    with native_inkling.interim_metrics(live):
        if through == END:
            check()
            data.train(plan, table, root=ROOT, setup=live.setup, loader_name="content")
            return
        rt, ds, probes, factory = live.setup(plan, table)
        runner.OUT = ROOT
        runner.train(
            rt,
            ds,
            ARM,
            SCREEN,
            SEED,
            per_update=True,
            schedule_steps=BUDGET,
            game_factory=factory,
            position_sampler=ds.rows,
            observation_steps=[],
        )
    check()
    measure(
        rt,
        ROOT,
        f"{ARM}-{SCREEN}",
        probes,
        verified_raw(FOLDER, SCREEN),
        loader=data.loader("content"),
    )
    print("Verified serial screen replay", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("stage", "screen", "train", "check"))
    args = parser.parse_args()
    with (ROOT.parent / f".{ROOT.name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.mode == "stage":
            stage()
        elif args.mode == "check":
            check()
        else:
            train(SCREEN if args.mode == "screen" else END)
