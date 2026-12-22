"""Experimental ParticleGAN projections at Inkling's native key and value hosts."""

from importlib.metadata import version

import torch
from empf_rates import factors, rate_options
from empf_teacher_critic import TeacherPairGame
from deloop_inkling.attention import Slider, attention_targets
from inkling2_sliders.slider import _initialize
from particle_sliders.adapter_attachment import atomic_attachment
from particle_sliders.audio import ARLastHiddenResponseAdapter
from particle_sliders.field_critic import seed_initialization_rng
from particle_sliders.routed_projection import TinyParticleProjection
from particlegan import get_recipe
from reasoning_teacher import DecisionResponse, MarginCritic
from torch import nn

from deloop_inkling.native_inkling import BAND, MASTER

EXTRA_ROLES = {
    "query-output-key": ("k",),
    "query-output-value": ("v",),
    "query-output-key-value": ("k", "v"),
}


def targets(tower, roles):
    base = attention_targets(tower, BAND)
    return base + [
        f"layers.{i}.self_attn.{role}_proj.linear" for i in BAND for role in roles
    ]


class AttentionMessageSlider(Slider):
    @atomic_attachment("model")
    def __init__(self, model, roles):
        if roles not in EXTRA_ROLES.values():
            raise ValueError("select native key/value projection roles")
        super().__init__(model, BAND)
        devices = sorted({p.device.index for p in self.parameters() if p.is_cuda})
        # Additional hosts must preserve the matched q/o, bank and critic initialization.
        with torch.random.fork_rng(devices=devices):
            for i in BAND:
                for role in roles:
                    name = f"layer_{i}_{role}_proj"
                    host = getattr(model.layers[i].self_attn, role + "_proj").linear
                    if (
                        type(host) is not nn.Linear
                        or getattr(host, "_inkling_slider", None) is not None
                    ):
                        raise ValueError(
                            f"expected an unbound native linear for {name}"
                        )
                    if host.weight.device != self.particles.device:
                        raise ValueError(
                            "experimental hosts must share the resident bank device"
                        )
                    projection = TinyParticleProjection(
                        name, host, self.particles, 8, 8.0
                    )
                    self.projections[name] = projection.to(
                        device=host.weight.device, dtype=torch.float32
                    )
                    object.__setattr__(host, "_inkling_slider", self)
                    self._attached.append((host, projection))
        self.names = targets(model, roles)


class AttentionMessageResponse(DecisionResponse):
    family = "inkling-deloop-native-key-value-projections"

    def __init__(self, rt, roles):
        self.runtime, self.entries, self.initialization = rt, {}, None
        self.mode, self.binding, self.roles = "decision-margin", "native", roles
        self.with_margins = True
        self.optimizer_blocks = tuple(range(24))
        slider = AttentionMessageSlider(rt.model.model, roles)
        try:
            ARLastHiddenResponseAdapter.__init__(
                self,
                rt.model.model,
                slider,
                model_identity=rt.identity,
                penalty_input_domain="continuous",
            )
        except BaseException:
            slider.close()
            raise

    def metadata(self):
        return {
            **super().metadata(),
            "additional_native_attention_roles": list(self.roles),
        }


def make_attention_message_game(rt, data, arm, seed, critic_kind, *, schedule_steps):
    name, rate = arm.split("--")
    if critic_kind != "stock" or data.rows.mode != "decision-margin":
        raise ValueError("expected the matched decision-position logit discriminator")
    if (
        version("particlegan") != "0.12.0"
        or version("particle-sliders-core") != "0.15.3"
    ):
        raise RuntimeError("expected the pinned Inkling ParticleGAN runtime")
    recipe = get_recipe("empf", batch_size=2, total_steps=schedule_steps)
    seed_initialization_rng(seed, [rt.device.index])
    native = AttentionMessageResponse(rt, EXTRA_ROLES[name])
    try:
        critic = MarginCritic().to(rt.device)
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
            raise ValueError("unexpected bank or EMA")
        return native, game
    except BaseException:
        native.slider.close()
        raise


def load_attention_message_checkpoint(raw, tower):
    packet = torch.load(raw, map_location="cpu", weights_only=True)
    meta = packet["run"]
    if (
        meta.get("weights_sha256") != MASTER
        or meta.get("response_binding") != AttentionMessageResponse.family
    ):
        raise ValueError("requires a verified native key/value Inkling checkpoint")
    matches = [r for r in EXTRA_ROLES.values() if meta["targets"] == targets(tower, r)]
    if len(matches) != 1:
        raise ValueError("unexpected native attention checkpoint targets")
    slider = AttentionMessageSlider(tower, matches[0])
    try:
        slider.load_state_dict(packet["slider"])
    except BaseException:
        slider.close()
        raise
    return slider.eval(), meta
