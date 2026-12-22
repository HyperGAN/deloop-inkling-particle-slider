"""One-pass Joint2 with paired supervision of both native controller inputs."""

from dataclasses import replace
from functools import partial
from pathlib import Path

import anima_joint2 as stock
import torch
from compare_joint2_v20 import require
from joint2_diversity import TwoVisitCorpus
from particle_sliders import joint2
from run_reasoning_screen import digest

from deloop_inkling import history_joint2 as dual
from deloop_inkling.joint2_slider import MEMORY

SITES = stock.SITES + stock.POSITIONS


class HistoryCorpus(TwoVisitCorpus):
    """Append four layer-11 memory sites after the existing 52 sites."""

    def __init__(
        self, records, corpus_sha, memory_sha, rt, table, *, history_sha, checking=False
    ):
        super().__init__(records, corpus_sha, memory_sha, rt, table, checking=checking)
        self.history_sha = history_sha
        self.response_shape = (1, SITES * stock.WIDTH)

    def identity(self):
        return {
            **super().identity(),
            "sites": SITES,
            "position_policy": self.position_policy,
            "previous_pass_layer11": self.history_sha,
        }

    def sample(self, i, visit):
        sample = super().sample(i, visit)
        record = self.records[i]

        def append(values, states):
            hidden = states[list(sample.indices)].to(self.device, torch.float32)
            return torch.cat((values, self.norm(hidden).reshape(1, -1)), dim=1)

        return replace(
            sample,
            neutral=append(sample.neutral, record["entry"][0][0]),
            target=append(sample.target, record["history11"]),
        )


class HistoryResponse(stock.Joint2Response):
    family = dual.FAMILY

    def metadata(self):
        return {
            **super().metadata(),
            "response_width": SITES * stock.WIDTH,
            "response_coordinates": "4 positions x 12 raw layer exits, then 4 memory-17 and 4 history-11 inputs",
            "target_convention": "native T3 final exits, normalized pass-2 layer 17 and layer 11",
        }

    def generated(self, sample):
        entry = stock.memory.to_device(
            self.entries[sample.row.neutral_ids], self.runtime.device
        )
        with (
            self.slider.scaled(sample.row.scale) as memory,
            stock.memory.capture(self.runtime.model) as (states, counts),
        ):
            stock.memory.band_response(self.runtime, entry)
        require(
            counts == dict.fromkeys(stock.BAND, 1), "expected a single native band pass"
        )
        ix = list(sample.indices)
        live = torch.stack([states[i][0, ix] for i in stock.BAND], dim=1)
        h17 = entry[0] if memory.prediction is None else memory.prediction
        h11 = entry[0] if memory.history is None else memory.history.squeeze(-2)
        features = [
            self.slider.memory_coordinates(estimate[0, ix]).reshape(1, -1)
            for estimate in (h17, h11)
        ]
        return torch.cat((live.reshape(1, -1).float(), *features), dim=1)


class HistoryCritic(stock.SiteCritic):
    def forward(self, response, condition):
        return self.encoder(response.unflatten(1, (SITES, stock.WIDTH)), condition)


def validate_game(game, form):
    """Check native optimizer ownership and the real PG recipe on the wider response."""
    slider, signature = game.backend.slider, game.signature
    modules = list(slider.projections.values())
    expected = {id(p) for m in [*modules, slider.net] for p in m.parameters()}
    expected.update((id(slider.message_gains), id(slider.particles)))
    require(
        len(modules) == 25
        and all(
            m.rank == 16 and m.net is slider.net and m._particles is slider.particles
            for m in modules
        )
        and slider.projections[MEMORY].up.out_features == dual.HEAD * 2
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
        slider = dual.HistorySlider(rt.model.model, directions, history_basis)
        try:
            native = HistoryResponse(rt, data.entries, slider)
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
            validate_game(game, form)
            game._signature.update(
                formulation=dual.geometry(),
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


def make_factory(base, history_basis):
    require(
        base.func is stock.create_game and not base.args, "unexpected paired factory"
    )
    return partial(create_game, history_basis=history_basis, **base.keywords)
