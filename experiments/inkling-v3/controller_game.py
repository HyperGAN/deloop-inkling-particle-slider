"""Independent G heads with unchanged paired real, fake and conditioning inputs."""

from functools import partial
from pathlib import Path

from deloop_inkling import controller_joint2 as dual
from deloop_inkling.joint2_slider import MEMORY
from particle_sliders import joint2

import anima_joint2 as stock
from compare_joint2_v20 import require
from joint2_history_game import SITES, HistoryCritic, HistoryResponse
from run_reasoning_screen import digest


class ControllerResponse(HistoryResponse):
    family = dual.FAMILY


def validate_game(game, form, variant):
    """Check native optimizer ownership and the real PG recipe on the wider response."""
    slider, signature = game.backend.slider, game.signature
    modules = list(slider.projections.values())
    memory = slider.projections[MEMORY]
    branches = [*modules, memory.history]
    depth = dual.VARIANTS[variant]
    expected = {id(p) for m in [*modules, slider.net] for p in m.parameters()}
    expected.update((id(slider.message_gains), id(slider.particles)))
    require(
        len(modules) == 25
        and all(
            m.rank == 16 and m.net is slider.net and m._particles is slider.particles
            for m in branches
        )
        and len({id(b.down) for b in branches}) == 26
        and len({id(b.router) for b in branches}) == 26
        and len({id(b.up) for b in branches}) == 26
        and all(b.up.out_features == dual.HEAD for b in (memory, memory.history))
        and len(memory.context) == (2 if depth else 0)
        and all(len(m.blocks) == depth for m in memory.context.values())
        and expected == {id(p) for p in game.network.parameters()}
        and game.prior.z is slider.particles
        and game.critic.encoder.form == form
        and game.response_shape == (1, SITES * stock.WIDTH)
        and game.recipe.name
        == game.recipe.effective_critic_formulation
        == joint2.PRESET
        and not game.recipe.ema_decay
        and not game.recipe.serve_average
        and not game.recipe.joint_reconstruction_weight
        and not game.recipe.conditional_energy_weight
        and game.loss.cond_ot_weight
        == stock.training_backend.recipe(joint2.PRESET).rhbi_cond_ot_weight
        and game.completed_steps == 0
        and game.boundary_mode == "strict"
        and signature["formulation"] == joint2.geometry(form)
        and signature["pg_source_commit"] == stock.PG_SOURCE
        and signature["pg_release_wheel_sha256"] == stock.PG_WHEEL_SHA
        and signature["pg_version"] == stock.PG_VERSION
        and signature["pg_sources_sha256"] == stock.PG_SOURCES_SHA
        and signature["pg_patch_sha256"] is None,
        "unexpected two-memory architecture, optimizer or PG recipe",
    )


def create_game(
    rt,
    data,
    arm,
    seed,
    critic_kind,
    *,
    variant,
    schedule_steps,
    directions,
    history_basis,
    rates,
    form,
):
    stock.check_release()
    require(
        arm == f"anima-{form}"
        and form == joint2.PLAIN_FORM
        and critic_kind == "stock"
        and set(rates) == {"lr", "d_lr_mult", "prior_lr_mult"},
        "incorrect arm or optimizer overrides",
    )
    sha = dual.joint_hash(directions, history_basis)
    with stock.seeded(seed, [rt.device.index] if rt.device.type == "cuda" else []):
        slider = dual.ControllerSlider(
            rt.model.model, directions, history_basis, variant
        )
        try:
            native = ControllerResponse(rt, data.entries, slider)
            encoder = joint2.critic(stock.WIDTH, channel_axis=-1, memory=False).to(
                rt.device
            )
            native.initialization = joint2.initialize_fresh(
                slider,
                encoder,
                particles=slider.particles,
                seed=seed,
                cohort_id=arm,
                source_identity={
                    "model": stock.MASTER,
                    "anima": stock.ANIMA_SOURCE,
                    "core": stock.CORE_SOURCE,
                    "particlegan": stock.PG_VERSION,
                    "binding": digest(Path(__file__)),
                    "basis_sha256": sha,
                    "decoder": digest(Path(dual.__file__)),
                    "variant": variant,
                },
            )
            game = stock.Joint2Game(
                native,
                data.rows,
                HistoryCritic(encoder),
                particles=slider.particles,
                preset=joint2.PRESET,
                sigma=joint2.SIGMA,
                response_scale=joint2.RESPONSE_SCALE,
                pg_source_profile=stock.PG_PROFILE,
                optimizer_dense_profile="recipe",
                response_domain="continuous_vector",
                penalty_input_domain="continuous",
                total_steps=schedule_steps,
                seed=seed,
                batch_size=2,
                recipe_overrides=rates,
                ema_decay=None,
                boundary_mode="strict",
            )
            validate_game(game, form, variant)
            game._signature.update(
                formulation=dual.geometry(variant),
                inkling_source=stock.INKLING_SOURCE,
                hypergan_source=stock.HYPERGAN_SOURCE,
                anima_source=stock.ANIMA_SOURCE,
                core_source=stock.CORE_SOURCE,
                inkling_binding=dual.FAMILY,
                basis_sha256=sha,
            )
            return native, game
        except BaseException:
            slider.close()
            raise


def make_factory(base, history_basis, variant):
    require(
        base.func is stock.create_game and not base.args, "unexpected paired factory"
    )
    return partial(
        create_game, variant=variant, history_basis=history_basis, **base.keywords
    )
