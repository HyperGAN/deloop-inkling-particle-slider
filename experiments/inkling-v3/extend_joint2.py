"""Resume the verified Joint2 run without changing its 6,000-step optimizer horizon."""

import argparse
import fcntl
import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ.setdefault("USE_HUB_KERNELS", "NO")

import run_empf as runner
import torch
from checkpoint_replies import observe_replies
from compare_joint2_v20 import (
    CONTROL_ROOT,
    CYCLE_ROOT,
    read_probe,
    verify_training_state,
)
from continue_memory_screen import load_full, verified_raw
from reasoning_teacher import records_from_cache
from run_anima_joint2 import (
    ARCHIVE,
    BUDGET,
    SCREEN,
    SEED,
    SOURCE,
    Runtime,
    prepare,
    protocol,
)
from run_reasoning_screen import digest, frozen_json, measure
from verify_value_resume import compare

from deloop_inkling.joint2_slider import load_joint2_checkpoint
from deloop_inkling.native_inkling import MASTER, set_passes

ARM = "anima-joint2"
END = 896
MATCHED = (112, 200, 400, 448, 600, 800, END)
QUARTERS = tuple(SCREEN + (END - SCREEN) * i // 4 for i in range(1, 5))


def references(ids):
    """Only compare to the same question order and pre-existing verified weights."""
    cycle = ARCHIVE / CYCLE_ROOT / "continuation-896"
    folders = {
        "anima-cycle28": cycle / "anima-paired-cycle28",
        "inkling-control": ARCHIVE / CONTROL_ROOT / "whole-prefix128-unified-v17",
    }
    hashes = {}
    for name, root in folders.items():
        for step in MATCHED:
            path = cycle / f"probe-{name}-{step}.json"
            raw = digest(verified_raw(root, step))
            read_probe(path, raw, ids)
            hashes[path.name] = digest(path)
    return hashes


@dataclass(frozen=True)
class Continuation:
    release: str
    raw_hash: str
    full_hash: str
    archive: Path = ARCHIVE

    @property
    def run_id(self):
        return f"inkling-joint2-{self.release}-{END}"

    @property
    def origin(self):
        return self.archive / f"inkling-joint2-{self.release}-{SCREEN}"

    @property
    def output(self):
        return self.archive / self.run_id

    def inputs(self):
        plan = protocol("joint2")
        original = self.origin / ARM
        if (
            plan["recipe"] != f"unified_{self.release}"
            or plan != runner.read(self.origin / "protocol.json")
            or digest(verified_raw(original, SCREEN)) != self.raw_hash
            or digest(original / "FULL-112.pt") != self.full_hash
            or plan["schedule_steps"] != BUDGET
            or plan["ema_decay"] is not None
        ):
            raise ValueError(
                "Joint2 seed, release, rates, corpus or checkpoint changed"
            )
        verify_training_state(original, plan)
        ids, _, _ = read_probe(
            self.origin / "probe-anima-joint2-112.json", self.raw_hash
        )
        return plan, {
            "parent": self.origin.name,
            "arm": ARM,
            "origin": "FULL continuation",
            "start": SCREEN,
            "end": END,
            "new_updates": END - SCREEN,
            "progress": list(QUARTERS),
            "matched": list(MATCHED),
            "reply_steps": list(range(200, END + 1, 200)),
            "raw_sha256": self.raw_hash,
            "full_sha256": self.full_hash,
            "reference_probes": references(ids),
            "original_protocol_sha256": digest(self.origin / "protocol.json"),
            "selector": plan["selector"],
            "mse_role": "stability diagnostic only",
            "test_step": END,
            "schedule_steps": BUDGET,
            "seed": SEED,
        }

    def stage(self, plan, extension):
        """The rolling FULL and history are independent copies, even on the first step."""
        if not self.output.exists():
            with TemporaryDirectory(dir=self.archive, prefix=".stage-joint2-") as tmp:
                root = Path(tmp) / self.run_id
                folder = root / ARM
                shutil.copytree(self.origin / ARM, folder)
                if digest(folder / "FULL.pt") != self.full_hash:
                    raise ValueError(
                        "the original rolling checkpoint differs from FULL112"
                    )
                for name in ("fidelity-off.json", "probe-anima-joint2-112.json"):
                    shutil.copyfile(self.origin / name, root / name)
                frozen_json(root / "parent-protocol.json", plan)
                frozen_json(root / "plan.json", extension)
                frozen_json(
                    root / "graph.json",
                    {
                        "winner": ARM,
                        "run_id": self.run_id,
                        "budget": END,
                        "seed": SEED,
                        "measurement_interval": 1,
                        "name": f"Inkling · Joint2 · Unified {self.release} · continuation to {END}",
                    },
                )
                root.rename(self.output)
        if (
            runner.read(self.output / "plan.json") != extension
            or runner.read(self.output / "parent-protocol.json") != plan
            or digest(self.output / ARM / "FULL-112.pt") != self.full_hash
            or digest(verified_raw(self.output / ARM, SCREEN)) != self.raw_hash
            or (self.output / ARM / "FULL.pt").samefile(self.origin / ARM / "FULL.pt")
        ):
            raise ValueError("unmatched or shared continuation directory")

    def cursor(self, folder):
        packet = folder / "FULL.pt"
        state = torch.load(packet, map_location="cpu", weights_only=True, mmap=True)
        step = state["completed_steps"]
        if not SCREEN <= step <= END or (
            step == SCREEN and digest(packet) != self.full_hash
        ):
            raise ValueError("invalid continuation cursor")
        latest = max(int(f.stem) for f in (folder / "frames").glob("*.json"))
        if latest not in (step, step - 1):
            raise ValueError(
                "a more recent update exists or frame history is incomplete"
            )
        for side in ("opt_g", "opt_d"):
            opt = state[side]
            if f"unified_{self.release}_equil" not in opt or {
                int(v["step"]) for v in opt["state"].values()
            } != {step}:
                raise ValueError("optimizer history is not at the same update")
        if list(folder.glob("STOP-*.json")):
            raise ValueError("preserved stopped run")
        return step

    def restore(self, rt, data, probes, factory, step):
        """Prove exact reconstruction before the unmodified training driver takes over."""
        folder = self.output / ARM
        packet = folder / "FULL.pt"
        full, frame = load_full(packet, step)
        path = folder / "frames" / f"{step}.json"
        if path.exists() and json.loads(json.dumps(frame)) != runner.read(path):
            raise ValueError("FULL and recorded metrics disagree")
        set_passes(rt.model, 1)
        native, game = factory(rt, data, ARM, SEED, "stock", schedule_steps=BUDGET)
        try:
            game.load_state_dict(full)
            count = compare(game.state_dict(), full)
            if step == SCREEN:
                with torch.random.fork_rng(devices=[rt.device]):
                    replay = measure(
                        rt,
                        self.output,
                        "restored-112",
                        probes,
                        verified_raw(folder, SCREEN),
                        attached_slider=native.slider,
                    )
                if replay != runner.read(self.origin / "probe-anima-joint2-112.json"):
                    raise ValueError(
                        "restored adapter did not reproduce the 32 prompts"
                    )
            compare(game.state_dict(), full)
            frozen_json(
                self.output / f"restore-{step}.json",
                {
                    "step": step,
                    "exact_tensors": count,
                    "full_sha256": digest(packet),
                    "optimizer_steps_taken": 0,
                    "next_update": step + 1,
                    "matches_parent_probe": True if step == SCREEN else None,
                },
            )
            print(
                f"Verified restore at {step}, {count} exact tensors. Next update {step + 1}.",
                flush=True,
            )
        finally:
            native.slider.close()

    def train(self, plan):
        folder = self.output / ARM
        step = self.cursor(folder)
        if step == END and (folder / f"verification-{END}.json").exists():
            raise ValueError("training already finished")
        rt, data, probes, factory = prepare(plan, checking=False, storage="resident")
        runner.OUT = self.output
        self.restore(rt, data, probes, factory, step)
        runner.guard(rt.device)

        def observation(runtime, slider, directory, tick):
            if tick not in MATCHED:
                raise ValueError("unexpected matched checkpoint")
            with torch.random.fork_rng(devices=[runtime.device]):
                measure(
                    runtime,
                    self.output,
                    f"{ARM}-{tick}",
                    probes,
                    verified_raw(directory, tick),
                    attached_slider=slider,
                )

        runner.train(
            rt,
            data,
            ARM,
            END,
            SEED,
            per_update=True,
            schedule_steps=BUDGET,
            game_factory=factory,
            checkpoint_observer=observation,
        )
        proof = runner.read(folder / f"verification-{END}.json")
        if (
            self.cursor(folder) != END
            or proof["steps"] != END
            or proof["changed_branches"] != 25
            or not all(
                proof[k]
                for k in ("base_frozen", "exact_zero", "critic_changed", "bank_changed")
            )
        ):
            raise ValueError("invalid final verification")
        final = folder / f"FULL-{END}.pt"
        if not final.exists():
            os.link(folder / "FULL.pt", final)
        for tick in MATCHED:
            measure(
                rt,
                self.output,
                f"{ARM}-{tick}",
                probes,
                verified_raw(folder, tick),
                loader=load_joint2_checkpoint,
            )
        print("Verified training through 896", flush=True)

    @torch.no_grad()
    def review(self, plan):
        """Read-only full-tower replay. Replies are observed on 200-step RAWs only."""
        folder = self.output / ARM
        if (
            self.cursor(folder) != END
            or not (folder / "verification-896.json").is_file()
        ):
            raise ValueError("training has not finished")
        rt = runner.runtime(runtime_class=Runtime)
        if rt.identity["files"]["model-00001-of-00001.safetensors"] != MASTER:
            raise ValueError("wrong Inkling master")
        records, corpus = records_from_cache(SOURCE)
        if corpus != plan["corpus_sha256"] or len(records) != 480:
            raise ValueError("unexpected selection probes")
        probes = records[448:]
        del records
        out = self.output / "native-replay"
        out.mkdir(exist_ok=True)
        set_passes(rt.model, 1)
        tokens = rt.tensor(probes[0]["ids"])

        def logits():
            return rt.model(input_ids=tokens, use_cache=False, logits_to_keep=0).logits

        plain = logits()
        for step in MATCHED:
            runner.guard(rt.device)
            raw = verified_raw(folder, step)
            slider, meta = load_joint2_checkpoint(raw, tower=rt.model.model)
            try:
                if meta["steps"] != step or meta["ema_decay"] is not None:
                    raise ValueError("wrong evaluation adapter")
                with slider.scaled(0.0):
                    if not torch.equal(plain, logits()):
                        raise ValueError("post-training zero-strength logits changed")
                replay = measure(
                    rt, out, f"{ARM}-{step}", probes, raw, attached_slider=slider
                )
                if replay != runner.read(self.output / f"probe-{ARM}-{step}.json"):
                    raise ValueError(f"native replay disagrees at {step}")
                if step % 200 == 0:
                    observe_replies(rt, slider, folder, step)
            finally:
                slider.close()
        frozen_json(
            out / "checks.json",
            {
                "same_native_probes": list(MATCHED),
                "exact_zero": True,
                "updates": 0,
                "reply_selection": False,
                "arc_test_used": False,
            },
        )


V20 = Continuation(
    "v20",
    "d536e5fd32ade394f89b332d269a85d8a5e9ced8bc98d23d03450e0310f73ef9",
    "f6c6d94e7101981d26c0be7badb43a99f326fb58abe191f2e1d1011c39c1b100",
)
V21 = Continuation(
    "v21",
    "c96dd30bdd51a5e5a7d2081ab4f7700f59fad2a6637a3c0306f04cebf2d91de5",
    "0e413f15a07c65293f9103a203231ec8098e50400d67a1fb1cb76c3fa498e68b",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    releases = {r.release: r for r in (V20, V21)}
    parser.add_argument("release", choices=releases)
    parser.add_argument("action", choices=("stage", "train", "review"))
    args = parser.parse_args()
    cohort = releases[args.release]
    with (cohort.archive / f".{cohort.run_id}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan, extension = cohort.inputs()
        cohort.stage(plan, extension)
        if args.action == "stage":
            print(
                f"Staged {cohort.cursor(cohort.output / ARM)} for continuation through {END}."
            )
        elif args.action == "train":
            cohort.train(plan)
        else:
            cohort.review(plan)


if __name__ == "__main__":
    main()
