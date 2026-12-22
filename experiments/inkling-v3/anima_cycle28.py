"""Port Anima's paired cycle28 formulation to the native Inkling loop band."""

from functools import partial
from importlib.metadata import version
from pathlib import Path

import run_loop_exit_memory_screen as memory
import torch
from empf_shortcut import WIDTH
from empf_tokens import TokenGame
from deloop_inkling.attention import attention_targets
from inkling2_sliders.slider import _initialize
from particle_sliders.adapter_attachment import atomic_attachment
from particle_sliders.field_critic import seed_initialization_rng
from particle_sliders.reference import RoutedMLP
from particle_sliders.routed_projection import TinyParticleProjection
from particlegan import get_recipe
from run_fresh_whole_prefix_v17 import (
    CORE_VERSION,
    PG_VERSION,
    PG_WHEEL_SHA,
    PromptTransportGame,
)
from run_reasoning_screen import digest
from torch import nn
from whole_prefix_memory_slider import RANK, TARGET, WholePrefixMemorySlider

from deloop_inkling.native_inkling import BAND, MASTER

ARM = "anima-paired-cycle28"
FAMILY = "inkling-deloop-whole-prefix-anima-cycle28"
ANIMA_SOURCE = "0d449f0250c75b23c32d6e69929ff96c4844d099"
ATTENTION_RANK = 16
ATTENTION_ALPHA = 8.0
PARTICLES = 256
PARTICLE_DIM = 4
BRANCH_WIDTH = 96
CRITIC_WIDTH = 128
SIGMA = 0.15


class Cycle28Projection(TinyParticleProjection):
    def __init__(self, name, host, particles):
        nn.Module.__init__(self)
        self.lora_name = name
        self.rank = ATTENTION_RANK
        self.scale = ATTENTION_ALPHA / ATTENTION_RANK
        self.multiplier = 0.0
        self.lora_down = nn.Linear(host.in_features, self.rank, bias=False)
        self.lora_up = nn.Linear(self.rank, host.out_features, bias=False)
        nn.init.zeros_(self.lora_up.weight)
        self.bridge = RoutedMLP(
            self.rank, self.rank, z_dim=PARTICLE_DIM, width=BRANCH_WIDTH
        )
        self.to(device=host.weight.device, dtype=torch.float32)
        object.__setattr__(self, "_particles", particles)
        self.org_forward = host.forward
        host.forward = self.forward


class Cycle28MemorySlider(WholePrefixMemorySlider):
    @atomic_attachment("model")
    def __init__(self, model, directions):
        nn.Module.__init__(self)
        self.names = attention_targets(model, BAND)
        modules = dict(model.named_modules())
        hosts = [modules[name] for name in self.names]
        device = hosts[0].weight.device
        if any(
            type(host) is not nn.Linear
            or host.weight.device != device
            or getattr(host, "_inkling_slider", None) is not None
            for host in hosts
        ):
            raise ValueError("expected free native Q/O hosts on one GPU")
        self.particles = nn.Parameter(
            torch.randn(PARTICLES, PARTICLE_DIM, device=device)
        )
        self.projections = nn.ModuleDict()
        self._attached = []
        for name, host in zip(self.names, hosts, strict=True):
            _, layer, _, projection_name, _ = name.split(".")
            key = f"layer_{layer}_{projection_name}"
            projection = Cycle28Projection(key, host, self.particles)
            self.projections[key] = projection
            object.__setattr__(host, "_inkling_slider", self)
            self._attached.append((host, projection))
        self._attach_memory(model, directions)


def load_cycle28_checkpoint(path, tower):
    packet = torch.load(path, map_location="cpu", weights_only=True)
    meta, state = packet["run"], packet["slider"]
    if (
        meta["weights_sha256"] != MASTER
        or meta["response_binding"] != FAMILY
        or meta["targets"] != attention_targets(tower, BAND) + [TARGET]
        or (meta["rank"], meta["alpha"], meta["n_particles"], meta["particle_dim"])
        != (ATTENTION_RANK, ATTENTION_ALPHA, PARTICLES, PARTICLE_DIM)
    ):
        raise ValueError("wrong paired cycle28 Inkling checkpoint")
    slider = Cycle28MemorySlider(
        tower, state["projections.loop_exit_memory.directions"]
    )
    try:
        slider.load_state_dict(state)
    except BaseException:
        slider.close()
        raise
    return slider.eval(), meta


class PairedFormCritic(nn.Module):
    """Anima's shared absolute-coordinate MLP over Inkling token/layer sites."""

    score_bound = 0

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(2 * WIDTH, CRITIC_WIDTH),
            nn.GELU(),
            nn.Linear(CRITIC_WIDTH, CRITIC_WIDTH),
            nn.GELU(),
            nn.Linear(CRITIC_WIDTH, 1),
        )

    def enable_spectral_normalization(self):
        for layer in self.encoder:
            if isinstance(layer, nn.Linear):
                nn.utils.spectral_norm(layer)

    def score_pair(self, response, neutral):
        pair = torch.cat(
            (response.unflatten(-1, (-1, WIDTH)), neutral.unflatten(-1, (-1, WIDTH))),
            dim=-1,
        )
        return self.encoder(pair).mean(dim=(1, 2))

    def forward(self, response, condition):
        reference, neutral = condition.chunk(2, dim=1)
        return self.score_pair(reference + response, neutral) - self.score_pair(
            reference, neutral
        )


class Cycle28MemoryCorpus(memory.MemoryCorpus):
    def condition(self, sample):
        return sample.neutral


class Cycle28MemoryGame(PromptTransportGame):
    def _batch(self, phase):
        ids, noise, neutral, target, examples = TokenGame._batch(self, phase)
        return ids, noise, torch.cat((target, neutral), dim=1), target, examples


def create_game(rt, data, arm, seed, critic_kind, *, schedule_steps, directions, rates):
    recipe = get_recipe()
    if (arm, critic_kind, recipe.name) != (ARM, "stock", "unified_v17"):
        raise ValueError("invalid paired cycle28 game")
    seed_initialization_rng(seed, [rt.device.index])
    native = memory.MemoryResponse(
        rt,
        data.entries,
        slider_factory=partial(Cycle28MemorySlider, directions=directions),
        family=FAMILY,
        memory_metadata={
            "memory_rank": RANK,
            "memory_alpha": RANK,
            "anima_source": ANIMA_SOURCE,
        },
    )
    native.binding = "residual"
    try:
        critic = PairedFormCritic().to(rt.device)
        native.initialization = _initialize(native, critic, seed, FAMILY)
        critic.enable_spectral_normalization()
        game = Cycle28MemoryGame(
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
            sigma=SIGMA,
            response_scale=1.0,
        )
        signature = game.signature
        if (
            signature["pg_version"] != PG_VERSION
            or version("particle-sliders-core") != CORE_VERSION
            or signature["pg_release_wheel_sha256"] != PG_WHEEL_SHA
            or signature["pg_patch_sha256"] is not None
            or game.loss.cond_ot_weight != recipe.rhbi_cond_ot_weight
            or game.recipe.ema_decay != 0.0
            or game.recipe.serve_average != 0.0
            or game.prior.z is not native.particles
            or game.completed_steps != 0
        ):
            raise ValueError(
                "paired cycle28 requires the fresh released one-bank recipe"
            )
        game._signature["anima_cycle28_binding_sha256"] = digest(Path(__file__))
        return native, game
    except BaseException:
        native.slider.close()
        raise
