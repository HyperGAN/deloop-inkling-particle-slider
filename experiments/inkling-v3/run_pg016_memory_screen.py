"""Compare released ParticleGAN 0.16 on the same native Inkling memory hosts."""

import argparse
from functools import partial
from pathlib import Path

import run_empf as runner
import run_loop_exit_memory_screen as memory
import torch
from aligned_loop_memory_slider import (
    ALIGNED_FAMILY,
    AlignedLoopMemorySlider,
    load_aligned_memory_checkpoint,
)
from confirm_hidden_value import MEMORY_AUDIT_SHA, confirm_final_arc
from continue_memory_screen import choose
from empf_shortcut import count_blocks
from empf_teacher_critic import TeacherPairGame
from inkling2_sliders.slider import _initialize
from loop_exit_memory_slider import (
    MEMORY_FAMILY,
    LoopExitMemorySlider,
    load_loop_exit_memory_checkpoint,
)
from particle_sliders.field_critic import seed_initialization_rng
from particlegan import record_unified_v17_generator_probe
from prepare_pg016_core import PG_VERSION, PG_WHEEL_SHA
from reasoning_benchmark import paired
from replay_arc_checkpoint import PANEL_SHA
from run_aligned_loop_memory_screen import ARM as ALIGNED_ARM
from run_aligned_loop_memory_screen import training_directions
from run_paired_campaign import SCREEN
from run_reasoning_screen import digest, frozen_json
from search_checkpoint_alpha import encoded
from torch import nn
from value_path_benchmark import verify

from deloop_inkling.native_inkling import BAND, write_json


class PairedGeneratorReplay(nn.Module):
    """Replay a prompt-conditioned response for the release's generator probe."""

    def __init__(self, network, response):
        super().__init__()
        self.network = network
        self.response = response

    def forward(self, ids, examples):
        return self.response(ids, examples)


class ReleaseMemoryGame(TeacherPairGame):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.replay = PairedGeneratorReplay(self.network, super()._generated)
        self._signature["conditional_binding_sha256"] = digest(Path(__file__))

    def _generated(self, ids, selected):
        generated = super()._generated(ids, selected)
        if (
            torch.is_grad_enabled()
            and self.recipe.effective_critic_formulation == "unified_v17"
        ):
            record_unified_v17_generator_probe(
                self.replay, (ids, selected), {}, generated, self.opt_d.record
            )
        return generated

    def step(self):
        if self.completed_steps:
            return super().step()
        with count_blocks(self.backend.runtime.model) as calls:
            stats = super().step()
        band_calls = calls[BAND.start]
        if band_calls < 4 or calls != [
            band_calls if i in BAND else 0 for i in range(24)
        ]:
            raise ValueError("upgraded training must use only the native loop band")
        self.backend.optimizer_layer_calls = band_calls
        return stats


def release_game(
    rt, data, arm, seed, critic_kind, *, schedule_steps, recipe, rates, slider, family
):
    if critic_kind != "stock":
        raise ValueError(
            "the release comparison uses the matched layer-17 discriminator"
        )
    seed_initialization_rng(seed, [rt.device.index])
    native = memory.MemoryResponse(
        rt,
        data.entries,
        slider_factory=slider,
        family=family,
        memory_metadata={"released_optimizer_recipe": recipe},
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
            preset=recipe,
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
            or game.recipe.name != recipe
            or game.recipe.ema_decay != 0.0
            or game.recipe.serve_average != 0.0
            or game.prior.z is not native.particles
        ):
            raise ValueError(
                "the upgraded release, one-bank or no-EMA contract differs"
            )
        return native, game
    except BaseException:
        native.slider.close()
        raise


def selection_and_arc(root, source, baseline, arm, loader, reference):
    probe = runner.read(root / "probe-112.json")
    raw = root / arm / "RAW-112.pt"
    if probe["raw_sha256"] != digest(raw):
        raise ValueError("new release checkpoint differs from the frozen selection")
    admitted = probe["mean_band_mse"] < reference["matched_probe_mse"]
    frozen_json(
        root / "selection.json",
        {
            "raw_sha256": probe["raw_sha256"],
            "release_mse": probe["mean_band_mse"],
            "pg012_mse": reference["matched_probe_mse"],
            "pg012_raw_sha256": reference["checkpoint_sha256"],
            "arc_admitted": admitted,
        },
    )
    print(
        "Matched release selection",
        (probe["mean_band_mse"], reference["matched_probe_mse"]),
        flush=True,
    )
    if not admitted:
        return
    fixed = source.parent / "inkling-v3-empf-loop-shortcuts/panels.json"
    audit = baseline / "independent96.json"
    if digest(fixed) != PANEL_SHA or digest(audit) != MEMORY_AUDIT_SHA:
        raise ValueError("matched release ARC panels changed")
    rt = runner.runtime()
    inputs = {
        "separate96": (encoded(rt, runner.read(fixed)["new96"]), PANEL_SHA),
        "audit96": (encoded(rt, runner.read(audit)), MEMORY_AUDIT_SHA),
    }
    out = root / "confirmation"
    out.mkdir(exist_ok=True)
    outcomes = verify(rt, ("pg016", raw, SCREEN, 1.0, 1, 1, loader), inputs, out)
    report, teacher = {}, {}
    for panel, (_, panel_sha) in inputs.items():
        refs = {}
        for name, gain, depth in (("selected_value112", 1.0, 1), ("teacher", 0.0, 3)):
            stored = runner.read(baseline / "confirmation" / f"{name}-{panel}.json")
            cfg = stored["config"]
            if (
                cfg["panel_sha256"] != panel_sha
                or cfg["native_passes"] != depth
                or cfg["strength"] != gain
                or cfg["bridge_iterations"] != 1
                or (
                    depth == 1
                    and cfg["checkpoint_sha256"] != reference["checkpoint_sha256"]
                )
            ):
                raise ValueError("the original release control changed")
            refs[name] = stored["outcome"]
        teacher[panel] = refs["teacher"]
        report[panel] = {
            "pg016": outcomes[panel]["correct"],
            "pg012": refs["selected_value112"]["correct"],
            "teacher": teacher[panel]["correct"],
            "paired_pg012": paired(outcomes[panel], refs["selected_value112"]),
            "paired_teacher": paired(outcomes[panel], teacher[panel]),
        }
    write_json(out / "paired.json", report)
    confirm_final_arc(
        rt,
        root,
        source / "goal-audit/independent81.json",
        raw,
        loader,
        {"selected_value112": outcomes, "teacher": teacher},
    )


def run(root, source, roles, diagnostics, original, aligned, *, recipe, qualify_only):
    baseline, arm, reference = choose(original, aligned)
    parent = runner.read(baseline / arm / "signature.json")["recipe"]
    rates = {key: parent[key] for key in ("lr", "d_lr_mult", "prior_lr_mult")}
    overrides = dict(rates)
    if recipe == "unified_v17":
        # Released conditional transport materializes 119808-square CPU matrices
        # for this response. Keep the native states and use the public zero weight.
        overrides["rhbi_cond_ot_weight"] = 0.0
    metadata = {}
    if arm == ALIGNED_ARM:
        basis = aligned / "layer17-basis.pt"
        slider = partial(
            AlignedLoopMemorySlider, directions=training_directions(basis, source)
        )
        family, loader = ALIGNED_FAMILY, load_aligned_memory_checkpoint
        metadata = {
            "fixed_memory_basis_sha256": digest(basis),
            "memory_output": "zero-start routed coefficients in 64 frozen training-only directions",
        }
    else:
        slider, family, loader = (
            LoopExitMemorySlider,
            MEMORY_FAMILY,
            load_loop_exit_memory_checkpoint,
        )
    frozen_json(
        root / "release-comparison.json",
        {
            "baseline": str(baseline),
            "baseline_raw_sha256": reference["checkpoint_sha256"],
            "particlegan": PG_VERSION,
            "wheel_sha256": PG_WHEEL_SHA,
            "recipe": recipe,
            "matched_rates": rates,
            "recipe_overrides": overrides,
            "architecture": arm,
            "fresh_start": True,
            "screen_updates": SCREEN,
        },
    )
    frozen_json(
        root / "graph.json",
        {
            "winner": arm,
            "run_id": f"inkling-memory-pg016-{recipe}-wide-112",
            "name": f"Inkling · ParticleGAN 0.16 {recipe} · 112 updates",
            "budget": SCREEN,
            "seed": 18,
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
        arm=arm,
        game_factory=partial(
            release_game, recipe=recipe, rates=overrides, slider=slider, family=family
        ),
        loader=loader,
        memory_metadata=metadata,
    )
    if not qualify_only:
        selection_and_arc(root, source, baseline, arm, loader, reference)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "source", "roles", "diagnostics", "original", "aligned"):
        parser.add_argument(name, type=Path)
    parser.add_argument(
        "--recipe", choices=("unified_v17", "empf"), default="unified_v17"
    )
    parser.add_argument("--qualify-only", action="store_true")
    args = parser.parse_args()
    run(
        args.root,
        args.source,
        args.roles,
        args.diagnostics,
        args.original,
        args.aligned,
        recipe=args.recipe,
        qualify_only=args.qualify_only,
    )
