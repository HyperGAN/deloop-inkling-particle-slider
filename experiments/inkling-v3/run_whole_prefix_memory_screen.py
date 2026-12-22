"""Compare whole-prefix layer-17 memory under released ParticleGAN EMPF."""

import argparse
from functools import partial
from pathlib import Path

import run_loop_exit_memory_screen as memory
import torch
from inkling2_sliders.slider import _initialize
from particle_sliders.field_critic import seed_initialization_rng
from prepare_pg016_core import PG_VERSION, PG_WHEEL_SHA
from run_aligned_loop_memory_screen import ARM as ALIGNED_ARM
from run_empf import read
from run_paired_campaign import SCREEN, SEED
from run_pg016_memory_screen import ReleaseMemoryGame, selection_and_arc
from run_reasoning_screen import digest, frozen_json
from run_token_screen import RATE
from whole_prefix_memory_slider import (
    FAMILY,
    RANK,
    WholePrefixMemorySlider,
    load_whole_prefix_checkpoint,
)

from deloop_inkling.native_inkling import MASTER

ARM = "decision-whole-prefix-layer17--" + RATE


def make_game(
    rt, data, arm, seed, critic_kind, *, schedule_steps, slider, rates, metadata
):
    if arm != ARM or critic_kind != "stock":
        raise ValueError("expected the matched whole-prefix memory game")
    seed_initialization_rng(seed, [rt.device.index])
    native = memory.MemoryResponse(
        rt, data.entries, slider_factory=slider, family=FAMILY, memory_metadata=metadata
    )
    try:
        critic = memory.MemoryCritic().to(rt.device)
        native.initialization = _initialize(
            native, critic, seed, "inkling-v3-deloop-band-empf-common-start"
        )
        game = ReleaseMemoryGame(
            native,
            data.rows,
            critic,
            preset="empf",
            particles=native.particles,
            optimizer_dense_profile="recipe",
            response_domain="continuous_vector",
            penalty_input_domain="continuous",
            total_steps=schedule_steps,
            seed=seed,
            batch_size=2,
            recipe_overrides=rates,
        )
        if (
            game.signature["pg_version"] != PG_VERSION
            or game.signature["pg_release_wheel_sha256"] != PG_WHEEL_SHA
            or game.recipe.effective_critic_formulation != "empf"
            or game.recipe.ema_decay != 0.0
            or game.recipe.serve_average != 0.0
            or game.prior.z is not native.particles
        ):
            raise ValueError(
                "the published EMPF recipe or single-bank contract changed"
            )
        game._signature["whole_prefix_game_sha256"] = digest(Path(__file__))
        return native, game
    except BaseException:
        native.slider.close()
        raise


def run(root, source, roles, diagnostics, original, aligned, basis_path, qualify_only):
    chosen = read(aligned / "selection.json")
    reference = aligned / ALIGNED_ARM / "RAW-112.pt"
    basis = torch.load(basis_path, map_location="cpu", weights_only=True)
    directions = basis["absolute128"]
    if (
        chosen["checkpoint_sha256"] != digest(reference)
        or (chosen["update"], chosen["depth"], chosen["strength"]) != (SCREEN, 1, 1.0)
        or basis["model"] != MASTER
        or basis["corpus_sha256"] != digest(source / "data/teacher-prompts.json")
        or (
            basis["training_rows"],
            basis["positions_per_row"],
            basis["source_pass"],
            basis["memory_layer"],
        )
        != (448, 6, 2, 17)
        or directions.shape != (2304, RANK)
        or directions.dtype != torch.float32
        or not torch.allclose(directions.T @ directions, torch.eye(RANK), atol=1e-5)
    ):
        raise ValueError("wrong frozen comparator or whole-prefix basis")
    old_recipe = read(reference.with_name("signature.json"))["recipe"]
    rates = {key: old_recipe[key] for key in ("lr", "d_lr_mult", "prior_lr_mult")}
    metadata = {
        "memory_rank": RANK,
        "memory_alpha": RANK,
        "memory_output": "absolute directions from six tokens per training question plus routed entry residual retention",
        "fixed_memory_basis_sha256": digest(basis_path),
        "released_optimizer_recipe": "empf",
    }
    frozen_json(
        root / "comparison.json",
        {
            "architecture": ARM,
            "reference_checkpoint_sha256": digest(reference),
            "reference_latent_mse": chosen["matched_probe_mse"],
            "particlegan": PG_VERSION,
            "wheel_sha256": PG_WHEEL_SHA,
            "recipe": "empf",
            "rates": rates,
            "updates": SCREEN,
            "seed": SEED,
            "fresh_start": True,
            "basis_sha256": digest(basis_path),
        },
    )
    frozen_json(
        root / "graph.json",
        {
            "winner": ARM,
            "run_id": "inkling-memory-whole-prefix-empf-112",
            "name": "Inkling · whole-prefix memory · EMPF 112 updates",
            "budget": SCREEN,
            "seed": SEED,
            "measurement_interval": 1,
        },
    )
    memory.run(
        root,
        source,
        roles,
        diagnostics,
        qualify_only=qualify_only,
        memory_root=original,
        arm=ARM,
        game_factory=partial(
            make_game,
            slider=partial(WholePrefixMemorySlider, directions=directions),
            rates=rates,
            metadata=metadata,
        ),
        loader=load_whole_prefix_checkpoint,
        memory_metadata=metadata,
    )
    if not qualify_only:
        selection_and_arc(
            root, source, aligned, ARM, load_whole_prefix_checkpoint, chosen
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in (
        "root",
        "source",
        "roles",
        "diagnostics",
        "original",
        "aligned",
        "basis",
    ):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--qualify-only", action="store_true")
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    run(
        args.root,
        args.source,
        args.roles,
        args.diagnostics,
        args.original,
        args.aligned,
        args.basis,
        args.qualify_only,
    )
