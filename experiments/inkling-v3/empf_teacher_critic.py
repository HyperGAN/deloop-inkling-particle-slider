"""Conditional ParticleGAN critic with a unique maximum at each matched teacher state."""

import math

import torch
from empf_rates import factors, rate_options
from empf_shortcut import BAND, WIDTH
from empf_tokens import POSITIONS, TokenGame, TokenResponse
from inkling2_sliders.slider import _initialize
from particle_sliders.field_critic import seed_initialization_rng
from particlegan import get_recipe
from torch import nn
from torch.nn import functional as F


class TeacherPairCritic(nn.Module):
    """Learn the feature directions and their conditional importance through the GAN game.

    The invertible channel transforms cover every hidden coordinate. Averaging the
    two signs of a softplus makes an exact teacher match the highest scoring pair.
    """

    def __init__(self, layers=len(BAND), width=WIDTH, tile=32):
        super().__init__()
        if width % tile:
            raise ValueError("channel tiles must cover all hidden coordinates")
        self.layers, self.width, self.tile = layers, width, tile
        self.transforms = nn.ModuleList(
            nn.Linear(tile, tile, bias=False) for _ in range(layers)
        )
        self.gates = nn.ModuleList(nn.Linear(tile, tile) for _ in range(layers))
        self.bias = nn.Parameter(torch.zeros(layers))

    def forward(self, response, condition):
        batch = response.shape[0]
        block = self.layers * self.width
        base, teacher = condition.split(
            (POSITIONS * (block + 4), POSITIONS * block), dim=1
        )
        neutral = base.reshape(batch, POSITIONS, block + 4)[:, :, :block]
        shape = (batch, POSITIONS, self.layers, self.width // self.tile, self.tile)
        neutral = neutral.reshape(shape)
        delta = (response - teacher).reshape(shape)
        scores = []
        for i, (transform, gate) in enumerate(
            zip(self.transforms, self.gates, strict=True)
        ):
            w = transform.weight
            # Positive diagonal makes the learned triangular feature map invertible.
            matrix = w.tril(-1) / math.sqrt(self.tile) + torch.diag(
                F.softplus(w.diagonal()) + 0.05
            )
            features = F.linear(delta[:, :, i], matrix)
            # log(cosh) with its minimum at zero. Stable for both signed tails.
            energy = 0.5 * (
                F.softplus(2 * features) + F.softplus(-2 * features)
            ) - math.log(2.0)
            importance = F.softplus(gate(neutral[:, :, i])) + 0.05
            scores.append(self.bias[i] - (importance * energy).mean((1, 2, 3)))
        return torch.stack(scores, dim=1).mean(1)


class TeacherPairGame(TokenGame):
    def _batch(self, phase):
        ids, real, condition, target, selected = super()._batch(phase)
        if self.backend.binding != "native":
            raise ValueError(
                "teacher-paired critic requires actual native real/fake states"
            )
        return ids, real, torch.cat((condition, target), dim=1), target, selected


class TeacherPairResponse(TokenResponse):
    family = "inkling-deloop-native-teacher-pair-critic"

    def metadata(self):
        return {
            **super().metadata(),
            "condition": "matched frozen T1 and T3 states at each native token/layer",
            "critic_score": "conditioned learned invertible channel transforms; symmetric softplus feature energy",
            "teacher_anchor": "teacher has the highest critic score at every matched position",
        }


def make_teacher_game(rt, data, arm, seed, critic_kind, *, schedule_steps):
    kind, rate = arm.split("--")
    if kind != "teacher-pair" or critic_kind != "stock":
        raise ValueError("invalid teacher-paired configuration")
    recipe = get_recipe("empf", batch_size=2, total_steps=schedule_steps)
    seed_initialization_rng(seed, [rt.device.index])
    native = TeacherPairResponse(rt, data.entries, "native")
    try:
        critic = TeacherPairCritic().to(rt.device)
        native.initialization = _initialize(
            native, critic, seed, "inkling-v3-deloop-band-empf-common-start"
        )
        game = TeacherPairGame(
            native,
            data.rows,
            critic,
            conditions=None,
            particles=native.particles,
            preset="empf",
            optimizer_dense_profile="recipe",
            response_domain="continuous_vector",
            penalty_input_domain="continuous",
            total_steps=schedule_steps,
            seed=seed,
            batch_size=2,
            recipe_overrides=rate_options(recipe, factors(rate)),
        )
        if game.recipe.ema_decay != 0 or game.prior.z is not native.particles:
            raise RuntimeError("invalid bank or EMA")
        return native, game
    except BaseException:
        native.slider.close()
        raise
