"""Retrain Inkling's whole-prefix memory adapter with released Unified-v17."""

import argparse
import fcntl
from functools import partial
from importlib.metadata import version
from math import isclose
from pathlib import Path

import run_empf as runner
import run_loop_exit_memory_screen as memory
import torch
from experiment_paths import RUNS
from inkling2_sliders.slider import _initialize
from loop_exit_memory_slider import MEMORY
from particle_sliders.field_critic import seed_initialization_rng
from particlegan import ConditionalTransportInputs, get_recipe
from prepare_pg016_core import RELEASES
from run_paired_campaign import BUDGET as SCHEDULE_STEPS
from run_paired_campaign import SEED
from run_pg016_memory_screen import ReleaseMemoryGame
from run_reasoning_screen import digest, frozen_json
from run_token_screen import RATE
from whole_prefix_memory_slider import FAMILY, RANK, WholePrefixMemorySlider

from deloop_inkling.native_inkling import MASTER

UPDATES = 1680
ARM = "whole-prefix128-unified-v17"
RUN_ID = "inkling-memory-whole-prefix-pg0162-1680"
PG_VERSION = "0.16.2"
PG_COMMIT, PG_WHEEL_SHA, CORE_VERSION = RELEASES[PG_VERSION]
CONTEXT_WIDTH = 32
ARCHIVE = RUNS
SOURCE = ARCHIVE / "inkling-v3-arc-train-answer-position-seed18"
MEMORY_CACHE = ARCHIVE / "inkling-v3-native-layer17-memory-pg012-seed18"
PREFIX = ARCHIVE / "inkling-v3-value-path-pg012-seed18"
DIAGNOSTICS = ARCHIVE / "inkling-v3-empf-paired-448x6000-seed18"
PRIOR = ARCHIVE / "inkling-v3-native-layer17-whole-prefix128-pg016-empf-seed18"
RATES = ARCHIVE / "inkling-v3-native-comparison-unified-v17-seed18/leaderboard.json"
BASIS = PRIOR / "full-token-bases.pt"


class PromptTransportGame(ReleaseMemoryGame):
    def _generator_loss(self, fake, real, condition, row_ids, examples):
        with torch.no_grad():
            prompt_means = torch.stack(
                [
                    self.backend.entries[examples[i].row.neutral_ids][0][0]
                    .float()
                    .mean(dim=0)
                    for i in row_ids.tolist()
                ]
            ).to(fake.device)
            directions = self.backend.slider.projections[MEMORY].directions
            context = prompt_means @ directions[:, :CONTEXT_WIDTH]
        return self.loss.g_loss(
            self.critic(fake, condition),
            self.critic(real, condition),
            transport_inputs=ConditionalTransportInputs(fake, real.detach(), context),
        )


def create_game(
    rt, data, arm, seed, critic_kind, *, schedule_steps, slider, rates, metadata
):
    recipe = get_recipe()
    if (arm, critic_kind, recipe.name) != (ARM, "stock", "unified_v17"):
        raise ValueError("expected the published Unified-v17 whole-prefix game")
    seed_initialization_rng(seed, [rt.device.index])
    native = memory.MemoryResponse(
        rt, data.entries, slider_factory=slider, family=FAMILY, memory_metadata=metadata
    )
    try:
        critic = memory.MemoryCritic().to(rt.device)
        native.initialization = _initialize(
            native, critic, seed, "inkling-v3-deloop-band-empf-common-start"
        )
        game = PromptTransportGame(
            native,
            data.rows,
            critic,
            preset=recipe.name,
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
            or version("particle-sliders-core") != CORE_VERSION
            or game.signature["pg_release_wheel_sha256"] != PG_WHEEL_SHA
            or game.signature["pg_source_commit"] != PG_COMMIT
            or game.signature["pg_patch_sha256"] is not None
            or game.recipe.effective_critic_formulation != recipe.name
            or game.recipe.ema_decay != 0.0
            or game.recipe.serve_average != 0.0
            or game.recipe.joint_reconstruction_weight != 0.0
            or game.recipe.conditional_energy_weight != 0.0
            or game.loss.cond_ot_weight != recipe.rhbi_cond_ot_weight
            or game.loss.cond_ot_weight != 1.5
            or game.prior.z is not native.particles
            or game.completed_steps != 0
        ):
            raise ValueError(
                "the released adversarial game or fresh one-bank contract changed"
            )
        game._signature["fresh_whole_prefix_game_sha256"] = digest(Path(__file__))
        return native, game
    except BaseException:
        native.slider.close()
        raise


def configuration(root):
    manifest = MEMORY_CACHE / "data/complete.json"
    cache = runner.read(manifest)
    corpus_sha = digest(SOURCE / "data/teacher-prompts.json")
    basis_sha = digest(BASIS)
    basis = torch.load(BASIS, map_location="cpu", weights_only=True)
    directions = basis["absolute128"]
    if (
        (cache["model"], cache["corpus_sha256"]) != (MASTER, corpus_sha)
        or tuple(
            cache[k]
            for k in ("training_rows", "heldout_rows", "source_pass", "memory_layer")
        )
        != (448, 32, 2, 17)
        or (basis["model"], basis["corpus_sha256"]) != (MASTER, corpus_sha)
        or basis_sha != runner.read(PRIOR / "comparison.json")["basis_sha256"]
        or tuple(
            basis[k]
            for k in (
                "training_rows",
                "positions_per_row",
                "source_pass",
                "memory_layer",
            )
        )
        != (448, 6, 2, 17)
        or directions.shape != (2304, RANK)
        or directions.dtype != torch.float32
        or not torch.allclose(directions.T @ directions, torch.eye(RANK), atol=1e-5)
    ):
        raise ValueError(
            "the matched data or frozen training-only memory basis changed"
        )

    board = runner.read(RATES)
    found = next(row for row in board["trials"] if row["name"] == board["winner"])
    g, d, bank = found["rates"]
    if found["updates"] != 112 or any(
        not isclose(rate, expected, rel_tol=0.0, abs_tol=1e-12)
        for rate, expected in zip(
            (g, d, bank), (0.0049932, 0.01098, 0.0411), strict=True
        )
    ):
        raise ValueError("the measured Unified-v17 winning rates changed")
    rates = {
        "lr": g,
        "d_lr_mult": d / g,
        "prior_lr_mult": bank / g,
    }
    metadata = {
        "memory_rank": RANK,
        "memory_alpha": RANK,
        "memory_output": "absolute training-only directions and routed entry residual retention",
        "fixed_memory_basis_sha256": basis_sha,
        "released_optimizer_recipe": "unified_v17",
        "transport_weight": get_recipe().rhbi_cond_ot_weight,
        "transport_response_width": memory.HIDDEN + memory.MEMORY_SIZE,
        "transport_context_width": CONTEXT_WIDTH,
        "transport_context": "mean frozen loop-entry state projected into the first 32 training-only memory directions",
    }
    frozen_json(
        root / "protocol.json",
        {
            "architecture": FAMILY,
            "origin": "fresh",
            "seed": SEED,
            "updates": UPDATES,
            "schedule_steps": SCHEDULE_STEPS,
            "teacher_passes": 3,
            "student_passes": 1,
            "training_rows": 448,
            "heldout_rows": 32,
            "base_sha256": MASTER,
            "corpus_sha256": corpus_sha,
            "memory_manifest_sha256": digest(manifest),
            "rate_search_winner": found["name"],
            "rate_search_sha256": digest(RATES),
            "effective_lrs": {"generator": g, "critic": d, "bank": bank},
            "recipe_overrides": rates,
            "particlegan": PG_VERSION,
            "source_commit": PG_COMMIT,
            "wheel_sha256": PG_WHEEL_SHA,
            "core": CORE_VERSION,
            "ema_decay": None,
            **metadata,
        },
    )
    frozen_json(
        root / "graph.json",
        {
            "winner": ARM,
            "run_id": RUN_ID,
            "name": "Inkling · whole-prefix memory · ParticleGAN 0.16.2",
            "budget": UPDATES,
            "seed": SEED,
            "measurement_interval": 1,
        },
    )
    factory = partial(
        create_game,
        slider=partial(WholePrefixMemorySlider, directions=directions),
        rates=rates,
        metadata=metadata,
    )
    return corpus_sha, manifest, factory


def defer_replies(runtime, slider, directory, step):
    print(f"Saved update {step} for frozen reply sampling", flush=True)


def train(root):
    folder = root / ARM
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".training.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if any(path.name != ".training.lock" for path in folder.iterdir()):
            raise ValueError("fresh training requires an unused checkpoint directory")
        corpus_sha, manifest, factory = configuration(root)
        print("Loading the verified Inkling base and frozen prompt pairs", flush=True)
        rt, records, _, _ = memory.prepare(
            PREFIX, SOURCE, DIAGNOSTICS, screen_only=True
        )
        runner.OUT = root
        population = records[:448]
        memory.attach_memories(MEMORY_CACHE, population)
        data = memory.BandPairs(
            {row["row"].neutral_ids: row["entry"] for row in population},
            memory.MemoryCorpus(population, corpus_sha, digest(manifest), rt),
            None,
        )
        control = SOURCE / ("decision--" + RATE)
        memory.qualify(
            rt,
            data,
            control,
            root / "training-qualification.json",
            arm=ARM,
            game_factory=factory,
        )
        torch.cuda.empty_cache()
        print("Fresh optimizer and native bypass qualified", flush=True)
        runner.train(
            rt,
            data,
            ARM,
            UPDATES,
            SEED,
            per_update=True,
            schedule_steps=SCHEDULE_STEPS,
            game_factory=factory,
            checkpoint_observer=defer_replies,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    train(parser.parse_args().root)
