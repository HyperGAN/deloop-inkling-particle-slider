"""Continuous generator, critic and bank rates for the original Inkling EMPF game."""

import math
import re
from importlib.metadata import version

from empf_band import BandPairs, PairedBandResponse
from empf_critic import ResponseSkipCritic
from empf_shortcut import BAND, SEED, STEPS, WIDTH, ShortcutResponse, build_game
from inkling2_sliders.slider import _initialize
from particle_sliders.audio import AudioResponseCritic
from particle_sliders.engine import ConditionalParticleGAN
from particle_sliders.field_critic import seed_initialization_rng
from particlegan import get_recipe

from deloop_inkling.latent_selection import ARMS

STOCK_FACTORS = dict(
    zip(
        ARMS,
        (
            (1.0, 1.0, 1.0),
            (0.5, 1.0, 1.0),
            (2.0, 1.0, 1.0),
            (1.0, 0.5, 1.0),
            (1.0, 2.0, 1.0),
            (1.0, 1.0, 0.5),
            (1.0, 1.0, 2.0),
        ),
        strict=True,
    )
)


def factors(arm):
    if arm in STOCK_FACTORS:
        return STOCK_FACTORS[arm]
    m = re.fullmatch(r"g(\d+(?:p\d+)?)_c(\d+(?:p\d+)?)_b(\d+(?:p\d+)?)", arm)
    if not m:
        raise ValueError(f"invalid generator, critic and bank multipliers: {arm}")
    values = tuple(float(v.replace("p", ".")) for v in m.groups())
    if not all(math.isfinite(v) and v > 0 for v in values):
        raise ValueError("all rate multipliers must be finite and positive")
    return values


def label(values):
    values = tuple(round(x, 6) for x in values)
    for key, v in STOCK_FACTORS.items():
        if v == values:
            return key
    return "_".join(
        k + f"{v:.6f}".rstrip("0").rstrip(".").replace(".", "p")
        for k, v in zip("gcb", values, strict=True)
    )


def rate_options(recipe, values):
    generator, critic, bank = values
    lr = recipe.lr * generator
    return {
        "lr": lr,
        "d_lr_mult": recipe.lr * recipe.d_lr_mult * critic / lr,
        "prior_lr_mult": recipe.lr * recipe.prior_lr_mult * bank / lr,
    }


def make_game(
    runtime, data, arm, seed=SEED, critic_kind="stock", *, schedule_steps=STEPS
):
    # Retain the original factory and its exact source identity for prior FULLs.
    # New combinations use the same response class, product initializer and stock game.
    critic_type = {"stock": AudioResponseCritic, "response-skip": ResponseSkipCritic}[
        critic_kind
    ]
    paired = isinstance(data, BandPairs)
    if not paired and schedule_steps != STEPS:
        raise ValueError(
            "historical shortcut checkpoints require their original schedule"
        )
    if paired and critic_kind != "stock":
        raise ValueError("Inkling prompt-paired training uses the product critic")
    if not paired and arm in STOCK_FACTORS and seed == SEED and critic_kind == "stock":
        return build_game(runtime, data, arm)
    if (
        version("particlegan") != "0.12.0"
        or version("particle-sliders-core") != "0.15.3"
    ):
        raise RuntimeError("requires the Inkling product PG 0.12.0 and Core 0.15.3")
    options = rate_options(
        get_recipe("empf", batch_size=2, total_steps=schedule_steps), factors(arm)
    )
    seed_initialization_rng(seed, [runtime.device.index])
    if paired:
        rows, conditions = data.rows, data.conditions
        native = PairedBandResponse(runtime, data.entries)
    else:
        entries, rows, rms, conditions = data
        native = ShortcutResponse(runtime, entries, rms)
    try:
        critic = critic_type(WIDTH * len(BAND), conditions.shape[1]).to(runtime.device)
        native.initialization = _initialize(
            native, critic, seed, "inkling-v3-deloop-band-empf-common-start"
        )
        game = ConditionalParticleGAN(
            native,
            rows,
            critic,
            conditions=conditions,
            particles=native.particles,
            preset="empf",
            optimizer_dense_profile="recipe",
            response_domain="continuous_vector",
            penalty_input_domain="continuous",
            total_steps=schedule_steps,
            seed=seed,
            batch_size=2,
            recipe_overrides=options,
        )
        if (
            game.recipe.effective_critic_formulation != "empf"
            or game.recipe.ema_decay != 0.0
            or game.prior.z is not native.particles
        ):
            raise RuntimeError("unexpected game, EMA or particle prior")
        return native, game
    except BaseException:
        native.slider.close()
        raise
