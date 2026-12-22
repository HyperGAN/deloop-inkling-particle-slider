"""Train the memory correction in frozen principal directions from the training split."""

import argparse
from functools import partial
from pathlib import Path

import torch
from aligned_loop_memory_slider import (
    ALIGNED_FAMILY,
    AlignedLoopMemorySlider,
    load_aligned_memory_checkpoint,
)
from empf_shortcut import WIDTH
from loop_exit_memory_slider import MEMORY_RANK
from run_loop_exit_memory_screen import make_game, run
from run_reasoning_screen import digest
from run_token_screen import RATE

from deloop_inkling.native_inkling import MASTER

ARM = "decision-native-layer17-aligned--" + RATE


def training_directions(path, source):
    packet = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    directions = packet["directions"]
    if (
        packet["model"] != MASTER
        or packet["corpus_sha256"] != digest(source / "data/teacher-prompts.json")
        or packet["training_rows"] != 448
        or packet["source_pass"] != 2
        or packet["memory_layer"] != 17
        or directions.shape != (WIDTH, MEMORY_RANK)
        or directions.dtype != torch.float32
        or not torch.isfinite(directions).all()
    ):
        raise ValueError("wrong frozen training-only layer-17 directions")
    if not torch.allclose(directions.T @ directions, torch.eye(MEMORY_RANK), atol=1e-5):
        raise ValueError("layer-17 directions must be orthonormal")
    return directions


def aligned_game_factory(root, source):
    path = root / "layer17-basis.pt"
    directions = training_directions(path, source)
    configuration = {
        "fixed_memory_basis_sha256": digest(path),
        "memory_output": "zero-start routed coefficients in 64 frozen training-only directions",
    }
    return partial(
        make_game,
        expected_arm=ARM,
        slider_factory=partial(AlignedLoopMemorySlider, directions=directions),
        family=ALIGNED_FAMILY,
        memory_metadata=configuration,
    ), configuration


def screen(root, source, roles, original, memory, *, qualify_only):
    factory, configuration = aligned_game_factory(root, source)
    run(
        root,
        source,
        roles,
        original,
        qualify_only=qualify_only,
        memory_root=memory,
        arm=ARM,
        game_factory=factory,
        loader=load_aligned_memory_checkpoint,
        memory_metadata=configuration,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "source", "roles", "original", "memory"):
        p.add_argument(name, type=Path)
    p.add_argument("--qualify-only", action="store_true")
    args = p.parse_args()
    screen(
        args.root,
        args.source,
        args.roles,
        args.original,
        args.memory,
        qualify_only=args.qualify_only,
    )
