"""Isolate prefix-position rotation in the frozen v21 experiment."""

import argparse
import fcntl
import json
import os
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("USE_HUB_KERNELS", "NO")

import run_empf as runner
import torch
from continue_memory_screen import verified_raw
from extend_joint2 import ARM, END, MATCHED, V21
from joint2_positions import POLICY, VISITS, RotatingJoint2Corpus, coverage
from run_anima_joint2 import BUDGET, SEED, prepare, protocol
from run_reasoning_screen import digest, frozen_json, measure

from deloop_inkling.joint2_slider import load_joint2_checkpoint

CONTROL = V21.output
ROOT = CONTROL.with_name(f"inkling-joint2-v21-rotate-{END}")
CONTROL_SHA = "24f2104b6e153b3071b9d0498d7eae04441b1a5ddac460a2c3061d95bee79013"
EPOCH = END // VISITS


def plan():
    base = protocol("joint2")
    if (
        base != runner.read(CONTROL / "parent-protocol.json")
        or digest(verified_raw(CONTROL / ARM, END)) != CONTROL_SHA
        or base["batch_size"] * EPOCH != base["training_rows"]
        or base["ema_decay"] is not None
    ):
        raise ValueError("fixed v21 control or rotation budget changed")
    return {
        **base,
        "updates": END,
        "control": CONTROL.name,
        "control_raw_sha256": CONTROL_SHA,
        "position_policy": POLICY,
        "source": {
            name: digest(Path(__file__).with_name(name))
            for name in (
                "joint2_positions.py",
                "reasoning_teacher.py",
                "run_empf.py",
                "run_joint2_rotation.py",
                "anima_joint2.py",
                "run_loop_exit_memory_screen.py",
            )
        },
        "visit_steps": EPOCH,
        "first_rotation": EPOCH + 1,
        "milestones": list(range(EPOCH, END + 1, EPOCH)),
        "primary": "paired change in number correct on separate96 plus audit96 at update 896, strength 1",
        "secondary": "teacher choice agreement and four-option KL on the same 192 prompts",
        "arc": runner.read(CONTROL / "arc/protocol.json"),
        "matched_probes": list(MATCHED),
        "reply_steps": list(range(200, END + 1, 200)),
    }


def stage(settings):
    ROOT.mkdir(exist_ok=True)
    frozen_json(ROOT / "plan.json", settings)
    frozen_json(
        ROOT / "graph.json",
        {
            "winner": ARM,
            "run_id": ROOT.name,
            "name": "Inkling · Joint2 v21 · rotating prefix positions",
            "budget": END,
            "seed": SEED,
            "measurement_interval": 1,
        },
    )


def verify_prefix(folder, steps):
    """Before the first rotation, every measured quantity must match the control."""
    for tick in range(1, steps + 1):
        frame = runner.read(folder / "frames" / f"{tick}.json")
        trace = frame.pop("position_draws")
        if trace["visit"] or frame != runner.read(
            CONTROL / ARM / "frames" / f"{tick}.json"
        ):
            raise ValueError(f"first-visit control changed at {tick}")
    if steps == EPOCH:

        def weights(directory):
            raw = verified_raw(directory, EPOCH)
            return torch.load(raw, map_location="cpu", weights_only=True, mmap=True)[
                "slider"
            ]

        before, after = weights(CONTROL / ARM), weights(folder)
        if before.keys() != after.keys() or not all(
            torch.equal(before[k], after[k]) for k in before
        ):
            raise ValueError("rotation influenced the initial epoch")
        frozen_json(
            ROOT / "common-epoch.json",
            {
                "identical_frames": EPOCH,
                "identical_tensors": len(before),
                "first_rotation": EPOCH + 1,
            },
        )


def train(settings):
    folder = ROOT / ARM
    if (folder / f"verification-{END}.json").exists():
        raise ValueError("rotation already finished")
    rt, data, probes, factory = prepare(settings, checking=False, storage="resident")
    orig = data.rows
    rows = RotatingJoint2Corpus(orig.records, orig.digest, orig.memory_sha, rt)
    if len(rows) != 448 or any(
        orig.indices(i, 0) != rows.indices(i, 0) for i in range(len(rows))
    ):
        raise ValueError("could not reproduce fixed first visit")
    data = replace(data, rows=rows)
    frozen_json(
        ROOT / "positions.json",
        {
            "identity": rows.identity(),
            "tables": [list(map(list, t)) for t in rows.tables],
            "prefix_total": sum(len(r["ids"]) - 1 for r in rows.records),
            "prefix_distinct": [coverage(rows.tables, n) for n in range(1, VISITS + 1)],
        },
    )
    if (folder / "FULL.pt").exists():
        saved = torch.load(
            folder / "FULL.pt", mmap=True, map_location="cpu", weights_only=True
        )
        step = saved["completed_steps"]
        latest = max(
            (int(p.stem) for p in (folder / "frames").glob("*.json")), default=0
        )
        if not 1 <= step <= END or latest not in (step, step - 1):
            raise ValueError("resume cursor and observations disagree")
        if step > EPOCH:
            verify_prefix(folder, EPOCH)
        del saved

    def observe(runtime, slider, directory, tick):
        if tick == EPOCH:
            verify_prefix(directory, tick)
            print("Verified common first epoch before rotation", flush=True)
            return
        if tick not in settings["reply_steps"]:
            raise ValueError("unexpected matched checkpoint")
        with torch.random.fork_rng(devices=[runtime.device]):
            measure(
                runtime,
                ROOT,
                f"{ARM}-{tick}",
                probes,
                verified_raw(directory, tick),
                attached_slider=slider,
            )

    runner.OUT = ROOT
    runner.train(
        rt,
        data,
        ARM,
        END,
        SEED,
        per_update=True,
        schedule_steps=BUDGET,
        game_factory=factory,
        checkpoint_observer=observe,
        position_sampler=rows,
        observation_steps=[*settings["reply_steps"], EPOCH],
    )
    proof = runner.read(folder / f"verification-{END}.json")
    if (
        proof["steps"] != END
        or proof["changed_branches"] != 25
        or not all(
            proof[name]
            for name in ("base_frozen", "exact_zero", "critic_changed", "bank_changed")
        )
    ):
        raise ValueError("unverified rotating adapter")
    final = folder / f"FULL-{END}.pt"
    if not final.exists():
        os.link(folder / "FULL.pt", final)
    verify_prefix(folder, EPOCH)
    for tick in MATCHED:
        measure(
            rt,
            ROOT,
            f"{ARM}-{tick}",
            probes,
            verified_raw(folder, tick),
            loader=load_joint2_checkpoint,
        )
    print(f"Verified training through {END}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("stage", "train"))
    args = parser.parse_args()
    with (ROOT.parent / f".{ROOT.name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        settings = plan()
        stage(settings)
        if args.action == "train":
            train(settings)
        else:
            print(json.dumps(settings, indent=2))


if __name__ == "__main__":
    main()
