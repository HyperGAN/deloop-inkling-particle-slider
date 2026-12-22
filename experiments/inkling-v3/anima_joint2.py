"""Anima Joint2 on Inkling's native one-pass Q/O and whole-prefix memory."""

from importlib.metadata import version
from pathlib import Path

import run_loop_exit_memory_screen as memory
from empf_shortcut import WIDTH
from empf_tokens import POSITIONS
from hypergan import backend as training_backend
from inkling2_sliders import paired_runtime
from particle_sliders import engine, joint2
from particle_sliders.audio import ARLastHiddenResponseAdapter
from particle_sliders.joint2_game import Joint2Game
from particle_sliders.paired_profiles import seeded
from run_reasoning_screen import digest
from torch import nn

from deloop_inkling import attention
from deloop_inkling.joint2_slider import (
    ANIMA_SOURCE,
    BASIS_WIDTH,
    CORE_SOURCE,
    CORE_VERSION,
    FAMILY,
    FORMS,
    HYPERGAN_SOURCE,
    INKLING_SOURCE,
    PG_PROFILE,
    PG_SOURCE,
    PG_SOURCES_SHA,
    PG_VERSION,
    PG_WHEEL_SHA,
    Joint2Slider,
    basis_hash,
)
from deloop_inkling.native_inkling import BAND, MASTER

SITES = POSITIONS * (len(BAND) + 1)
RESPONSE_WIDTH = SITES * WIDTH
CORE_FILES = {
    "joint2.py": "317bb7db61e86908b444e64489a38fa3ea3c973d7ca7d3026d379b0ad3d05df6",
    "joint2_game.py": "d6b86e6b6dd09315c64b90eb1182680fd236ca41770b927b2857a834d3a2f404",
    "_release.py": "1f5c64a645cddf7dc9e04298c7170c8a6499f0ab19201b900f70869474f55d57",
    "engine.py": "294af3e84396de40d4b719c56f609c89d1478c2caffe25fac646f53dae492fdc",
    "reference.py": "0c97a61475520cfe7ef52fd7380939b1f875e9e54cdaf774da1d2f914ff9e8e0",
    "anima_v2.py": "3703ae150863defbc11c048956300c83647c338bb6774145262bd89553581508",
    "initialization.py": "f52e57ce90031568bbdda474056783d616f187fd5c1ab33aeb852baeba1af7f9",
    "paired_profiles.py": "8ff411ff9617db4a935e5ed749f360d5109f46a29f7f36468d295a8086ba2333",
    "audio.py": "9621c7969eb52fd6dd05c4c384477f53830d810e12ca14130b532cce267f2cfd",
}
INKLING_FILES = {
    "attention.py": "6f3d03f02ab49b44d737a6e56fbe7240d0e0058aefd204dfea51044da04f0fa7",
    "paired_runtime.py": "8c4b7a93fc1a31c9b142563b7b79dd06c491cba254b1feeb020c7352e53683dc",
    "slider.py": "6393af6d61ba67c48102129925b8dda31784f323fba8dbc6c5af1f66723a88c1",
    "native.py": "e425ec280522d34017a87e9e1c56ec6c9b49065a3daad470743dd690275531db",
    "packed.py": "69ace416f3a554c2f8e7e30e2c10015032ae7f3e1a92ccf66f914e458f08267b",
}
BACKEND_SHA = "6920c6321449b7e8255fd0a3f0e1dcbaeb40e120d94e5eb8e6fe8f56e81252f9"


def check_release():
    core = Path(joint2.__file__).parent
    for name, expected in CORE_FILES.items():
        if digest(core / name) != expected:
            raise ValueError(f"Core file {name} differs from {CORE_SOURCE}")
    host = Path(paired_runtime.__file__).parent
    for name, expected in INKLING_FILES.items():
        # The q/o integration was an extra file next to the original host.
        # Verify its exact bytes from the copy shipped with this project.
        source = Path(attention.__file__) if name == "attention.py" else host / name
        if digest(source) != expected:
            raise ValueError(
                f"Inkling host file {name} differs from the qualified source"
            )
    if (
        digest(Path(training_backend.__file__)) != BACKEND_SHA
        or version("particle-sliders-core") != CORE_VERSION
        or version("particlegan") != PG_VERSION
        or joint2.PROFILE != "particle-joint2-r16-v1"
        or joint2.PRESET != "unified_v21"
        or engine.validate_engine_domain(
            (1, RESPONSE_WIDTH),
            response_domain="continuous_vector",
            penalty_input_domain="continuous",
            pg_source_profile=PG_PROFILE,
        )["pg_sources_sha256"]
        != PG_SOURCES_SHA
    ):
        raise ValueError(
            "expected the locked Joint2 sources and unmodified ParticleGAN 0.19.0"
        )


class Joint2Corpus(memory.MemoryCorpus):
    def condition(self, sample):
        return joint2.pair_condition(sample.target, sample.neutral)

    def identity(self):
        return {
            **super().identity(),
            "condition": "target-then-neutral",
            "sites": SITES,
        }


class Joint2Response(memory.MemoryResponse):
    """Reuse MemoryResponse.generated with an explicit release and no legacy critic metadata."""

    family = FAMILY
    binding = "residual"
    optimizer_blocks = BAND

    def __init__(self, rt, entries, slider):
        self.runtime, self.entries = rt, entries
        ARLastHiddenResponseAdapter.__init__(
            self,
            rt.model.model,
            slider,
            model_identity=rt.identity,
            pg_source_profile=PG_PROFILE,
            penalty_input_domain="continuous",
        )

    def metadata(self):
        return {
            **ARLastHiddenResponseAdapter.metadata(self),
            "targets": self.slider.names,
            "optimizer_blocks": list(BAND),
            "response_width": RESPONSE_WIDTH,
            "response_coordinates": "4 positions x 12 raw layer exits, then 4 native memory positions",
            "target_convention": "native T3 final exits and normalized pass-2 layer 17 memory",
            "condition": "matching frozen target then neutral, including memory",
            "memory_basis_width": BASIS_WIDTH,
            "fresh_initialization": self.initialization,
        }


def create_game(
    rt, data, arm, seed, critic_kind, *, schedule_steps, directions, rates, form
):
    check_release()
    if arm != f"anima-{form}" or form not in FORMS or critic_kind != "stock":
        raise ValueError("incorrect Joint2 arm")
    if set(rates) != {"lr", "d_lr_mult", "prior_lr_mult"}:
        raise ValueError(
            "only the three matched Inkling learning rates may be supplied"
        )
    with seeded(seed, [rt.device.index] if rt.device.type == "cuda" else []):
        slider = Joint2Slider(rt.model.model, directions)
        try:
            native = Joint2Response(rt, data.entries, slider)
            encoder = joint2.critic(
                WIDTH, channel_axis=-1, memory=form == joint2.MEMORY_FORM
            ).to(rt.device)
            native.initialization = joint2.initialize_fresh(
                slider,
                encoder,
                particles=slider.particles,
                seed=seed,
                cohort_id=arm,
                source_identity={
                    "model": MASTER,
                    "anima": ANIMA_SOURCE,
                    "core": CORE_SOURCE,
                    "particlegan": PG_VERSION,
                    "binding": digest(Path(__file__)),
                    "basis_sha256": basis_hash(directions),
                },
            )
            # PG sees a native continuous vector. Only the encoder needs the
            # token/layer site boundaries. No feature averaging before J.
            critic = SiteCritic(encoder)
            game = Joint2Game(
                native,
                data.rows,
                critic,
                particles=slider.particles,
                preset=joint2.PRESET,
                sigma=joint2.SIGMA,
                response_scale=joint2.RESPONSE_SCALE,
                pg_source_profile=PG_PROFILE,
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
                inkling_source=INKLING_SOURCE,
                hypergan_source=HYPERGAN_SOURCE,
                anima_source=ANIMA_SOURCE,
                core_source=CORE_SOURCE,
                inkling_binding=FAMILY,
                basis_sha256=basis_hash(directions),
            )
            return native, game
        except BaseException:
            slider.close()
            raise


class SiteCritic(nn.Module):
    score_bound = 0

    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, response, condition):
        return self.encoder(response.unflatten(1, (SITES, WIDTH)), condition)


def validate_game(game, form):
    """Check ownership including the extra twelve native message gains."""
    slider, signature = game.backend.slider, game.signature
    branches = list(slider.projections.values())
    expected = {id(p) for m in [*branches, slider.net] for p in m.parameters()}
    expected.update((id(slider.message_gains), id(slider.particles)))
    if (
        len(branches) != 25
        or any(
            b.net is not slider.net or b._particles is not slider.particles
            for b in branches
        )
        or expected != {id(p) for p in game.network.parameters()}
        or game.prior.z is not slider.particles
        or game.critic.encoder.form != form
        or game.response_shape != (1, RESPONSE_WIDTH)
        or game.recipe.name != joint2.PRESET
        or game.recipe.effective_critic_formulation != joint2.PRESET
        or game.recipe.ema_decay
        or game.recipe.serve_average
        or game.recipe.joint_reconstruction_weight
        or game.recipe.conditional_energy_weight
        or game.loss.cond_ot_weight
        != training_backend.recipe(joint2.PRESET).rhbi_cond_ot_weight
        or game.completed_steps != 0
        or game.boundary_mode != "strict"
        or signature["formulation"] != joint2.geometry(form)
        or signature["pg_source_commit"] != PG_SOURCE
        or signature["pg_release_wheel_sha256"] != PG_WHEEL_SHA
        or signature["pg_version"] != PG_VERSION
        or signature["pg_sources_sha256"] != PG_SOURCES_SHA
        or signature["pg_patch_sha256"] is not None
    ):
        raise ValueError("Joint2 generator, optimizer, loss or release mismatch")
