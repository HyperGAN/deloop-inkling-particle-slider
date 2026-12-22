"""Replay a committed value-path update on the other A6000 without changing the run."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import torch
from attention_message_slider import make_attention_message_game
from run_attention_message_screen import prepare
from run_empf import guard, read
from run_paired_campaign import BUDGET, SCREEN, SEED
from run_token_screen import RATE

from deloop_inkling.native_inkling import set_passes, write_json

ARM = "query-output-value--" + RATE
ITERATION_STATS = ("g_loss", "g_adv", "d_adv", "d_pen", "prior_regularization")


def hashfile(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def snapshot_pair(folder, output):
    paths = sorted(
        output.glob("FULL-[0-9]*.pt"), key=lambda p: int(p.stem.split("-")[1])
    )
    for first, second in zip(paths, paths[1:]):
        if int(first.stem.split("-")[1]) + 1 == int(second.stem.split("-")[1]):
            return first, second
    pending = output / "current.tmp"
    deadline = time.monotonic() + 180
    captured = {}
    while time.monotonic() < deadline:
        os.link(folder / "FULL.pt", pending)
        try:
            packet = torch.load(pending, weights_only=True, map_location="cpu")
            step = packet["completed_steps"]
            if step >= SCREEN:
                raise ValueError("resume qualification requires two screened updates")
            if step in captured or not (folder / "frames" / f"{step}.json").exists():
                time.sleep(1)
                continue
            saved_frame = json.loads(json.dumps(packet["inkling_frame"]))
            if saved_frame != read(folder / "frames" / f"{step}.json"):
                raise ValueError("rolling state did not match its committed frame")
            path = output / f"FULL-{step}.pt"
            pending.replace(path)
            captured[step] = path
            if step - 1 in captured:
                return captured[step - 1], path
        finally:
            pending.unlink(missing_ok=True)
        time.sleep(1)
    raise TimeoutError("no consecutive FULL checkpoints committed during observation")


def compare(actual, expected):
    pending = [(actual, expected, "state")]
    tensors = 0
    while pending:
        a, b, name = pending.pop()
        if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
            if (
                a.shape != b.shape
                or a.dtype != b.dtype
                or not torch.equal(a.cpu(), b.cpu())
            ):
                raise ValueError(f"exact resume differed at {name}")
            tensors += 1
        elif isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys():
            pending.extend((a[k], b[k], f"{name}.{k}") for k in sorted(a, key=str))
        elif isinstance(a, (tuple, list)) and type(a) is type(b) and len(a) == len(b):
            pending.extend((x, y, f"{name}.{i}") for i, (x, y) in enumerate(zip(a, b)))
        elif type(a) is not type(b) or a != b:
            raise ValueError(f"exact resume differed at {name}")
    return tensors


def run(root, source, original):
    folder = root / ARM
    dest = root / "resume-evidence"
    dest.mkdir(exist_ok=True)
    first, second = snapshot_pair(folder, dest)
    print(f"Preserved consecutive commits {first.stem}, {second.stem}", flush=True)
    saved = torch.load(first, map_location="cpu", weights_only=True)
    saved.pop("inkling_frame")
    reference = torch.load(second, map_location="cpu", weights_only=True)
    frame = reference.pop("inkling_frame")
    before, after = saved["completed_steps"], reference["completed_steps"]
    if after != before + 1 or frame["step"] != after:
        raise ValueError("resume evidence has the wrong update interval")
    rt, _, data, _ = prepare(root, source, original, screen_only=True)
    guard(rt.device)
    set_passes(rt.model, 1)
    native, game = make_attention_message_game(
        rt, data, ARM, SEED, "stock", schedule_steps=BUDGET
    )
    try:
        game.load_state_dict(saved)
        stats = game.step()
        for key in ITERATION_STATS:
            if stats[key] != frame["optimizer_stats"][key]:
                raise ValueError(f"update {after} changed {key} on resume")
        tensors = compare(game.state_dict(), reference)
        result = dict(
            first_step=before,
            restored_step=after,
            tensor_values_bit_exact=tensors,
            comparison="full network, discriminator, optimizers, prior and RNG; exact optimizer statistics",
            input_sha256=hashfile(first),
            reference_sha256=hashfile(second),
            physical_gpu=os.environ.get("CUDA_VISIBLE_DEVICES"),
            training_source_gpu="0",
            production_checkpoints_modified=False,
        )
        write_json(dest / "result.json", result)
        print(result, flush=True)
    finally:
        native.slider.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "source", "original"):
        p.add_argument(arg, type=Path)
    args = p.parse_args()
    run(args.root, args.source, args.original)
