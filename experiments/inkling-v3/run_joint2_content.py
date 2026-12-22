"""One controlled 896-update run with all four slots in actual ARC content."""

import argparse
import fcntl
import json
import os
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("USE_HUB_KERNELS", "NO")
import run_empf as runner
import torch
from compare_joint2_v20 import require
from continue_memory_screen import load_full, verified_raw
from extend_joint2 import ARM, END, MATCHED
from joint2_content import POLICY, ContentCorpus, compile_tables, table_hash
from run_anima_joint2 import BUDGET, SEED, SOURCE, prepare, verify
from run_joint2_rotation import CONTROL, EPOCH
from run_joint2_rotation import ROOT as ROTATION
from run_joint2_rotation import plan as existing
from run_reasoning_screen import digest, frozen_json, measure
from transformers import AutoTokenizer

from deloop_inkling.joint2_slider import load_joint2_checkpoint

ROOT = CONTROL.with_name("inkling-joint2-v21-content4-896")
ROTATED_SHA = "af66020aa058ffe52cd342ea2705762e93f3b58f0de2393e5eee654bb1a943fd"


def protocol():
    fixed = existing()
    require(
        fixed == runner.read(ROTATION / "plan.json")
        and digest(verified_raw(ROTATION / ARM, END)) == ROTATED_SHA,
        "prior comparison changed",
    )
    fixed.pop("first_rotation")
    source = {
        **fixed["source"],
        **{
            name: digest(Path(__file__).with_name(name))
            for name in (
                "joint2_content.py",
                "run_joint2_content.py",
                "teacher_message_check.py",
                "verify_anima_joint2.py",
            )
        },
    }
    return {
        **fixed,
        "source": source,
        "position_policy": POLICY,
        "rotated_sha256": ROTATED_SHA,
        "slot_allocation": "one question token, three option tokens, no template, 16 distinct per example",
        "primary": "ARC Challenge correct at the latest 896 step RAW, 1 pass strength 1 on 192 and 247, compared with fixed and rotating",
        "secondary": "teacher choice agreement and four-option KL, never used for checkpoint selection",
        "validation_sha256": digest(ROTATION / "transfer/validation.json"),
    }


def stage(root, settings, name):
    root.mkdir(exist_ok=True)
    (root / "proof").mkdir(exist_ok=True)
    frozen_json(root / "plan.json", settings)
    frozen_json(
        root / "graph.json",
        {
            "winner": ARM,
            "run_id": root.name,
            "name": name,
            "budget": settings["updates"],
            "seed": SEED,
            "measurement_interval": 1,
        },
    )
    tokenizer = AutoTokenizer.from_pretrained(runner.MODEL, local_files_only=True)
    table = compile_tables(tokenizer, SOURCE, settings["corpus_sha256"])
    frozen_json(root / "positions.json", table)
    print(
        "Verified training-only spans",
        len(table["tables"]),
        table["eligible"],
        table["sha256"],
        flush=True,
    )
    return table


def dataset(rt, data, table):
    old = data.rows
    rows = ContentCorpus(old.records, old.digest, old.memory_sha, rt, table["bounds"])
    require(
        table["policy"] == POLICY
        and table_hash(table["tables"]) == table["sha256"]
        and all(
            rows.tables[i] == tuple(map(tuple, table["tables"][i]))
            and r["question_id"] == table["training_ids"][i]
            for i, r in enumerate(rows.records)
        ),
        "provider disagrees with training-only content table",
    )
    return replace(data, rows=rows)


def qualify(root, settings, table):
    rt, data, _, factory = prepare(settings, checking=True, storage="resident")
    data = dataset(rt, data, table)
    proof = verify(rt, data, factory, ARM, SEED, BUDGET)
    frozen_json(
        root / "proof/qualification.json",
        {"table_sha256": table["sha256"], "verification": proof},
    )
    print("Verified no-update gradients", proof, flush=True)


def train(root, settings, table, *, make_factory=None, loader=load_joint2_checkpoint):
    folder = root / ARM
    end = settings["updates"]
    require(
        not (folder / f"verification-{end}.json").exists(), "trial already completed"
    )
    proof = runner.read(root / "proof/qualification.json")
    require(
        proof["table_sha256"] == table["sha256"]
        and proof["verification"]["optimizer_updates"] == 0,
        "wrong qualification",
    )
    rt, data, probes, factory = prepare(settings, checking=False, storage="resident")
    data = dataset(rt, data, table)
    if make_factory is not None:
        factory = make_factory(factory)
    if (folder / "FULL.pt").exists():
        packet = torch.load(
            folder / "FULL.pt", map_location="cpu", weights_only=True, mmap=True
        )
        tick = packet["completed_steps"]
        latest = max(
            (int(p.stem) for p in (folder / "frames").glob("*.json")), default=0
        )
        require(
            0 < tick <= end and tick - 1 <= latest <= tick,
            "resume disagrees with frames",
        )
        del packet
        state, frame = load_full(folder / "FULL.pt", tick)
        if latest == tick:
            require(
                json.loads(json.dumps(frame))
                == runner.read(folder / f"frames/{tick}.json"),
                "wrong FULL",
            )
        del state, frame

    def observe(runtime, slider, directory, tick):
        with torch.random.fork_rng(devices=[runtime.device]):
            measure(
                runtime,
                root,
                f"{ARM}-{tick}",
                probes,
                verified_raw(directory, tick),
                attached_slider=slider,
            )

    runner.OUT = root
    runner.train(
        rt,
        data,
        ARM,
        end,
        SEED,
        per_update=True,
        schedule_steps=BUDGET,
        game_factory=factory,
        checkpoint_observer=observe,
        position_sampler=data.rows,
        observation_steps=[t for t in settings["reply_steps"] if t <= end],
    )
    final = runner.read(folder / f"verification-{end}.json")
    require(
        final["steps"] == end
        and final["changed_branches"] == 25
        and all(
            final[k]
            for k in ("base_frozen", "exact_zero", "bank_changed", "critic_changed")
        ),
        "training verification failed",
    )
    if not (folder / f"FULL-{end}.pt").exists():
        os.link(folder / "FULL.pt", folder / f"FULL-{end}.pt")
    for tick in MATCHED:
        if tick <= end:
            measure(
                rt,
                root,
                f"{ARM}-{tick}",
                probes,
                verified_raw(folder, tick),
                loader=loader,
            )
    print("Verified training through", end, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("stage", "qualify", "train"))
    args = parser.parse_args()
    with (ROOT.parent / f".{ROOT.name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        settings = protocol()
        require(settings["updates"] == 4 * EPOCH == END, "wrong budget")
        table = stage(ROOT, settings, "Inkling · v21 · four content positions")
        if args.action == "qualify":
            qualify(ROOT, settings, table)
        if args.action == "train":
            train(ROOT, settings, table)


if __name__ == "__main__":
    main()
