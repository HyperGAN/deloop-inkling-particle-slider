"""Route a causal absolute layer-17 memory through the shared particle bank."""

from math import sqrt

import torch
from aligned_loop_memory_slider import ZeroCoordinates
from deloop_inkling.attention import Slider, attention_targets
from loop_exit_memory_slider import MEMORY, LoopExitMemorySlider
from particle_sliders.adapter_attachment import atomic_attachment
from particle_sliders.routed_projection import TinyParticleProjection
from torch import nn

from deloop_inkling.native_inkling import BAND, MASTER

RANK = 128
FAMILY = "inkling-deloop-whole-prefix-layer17"
TARGET = f"loop_memory.layer17.absolute_directions{RANK}"


class WholePrefixMemoryProjection(TinyParticleProjection):
    """Predict in the teacher span and learn how much entry residual to retain."""

    def __init__(self, host, particles, directions):
        super().__init__(MEMORY, host, particles, RANK, float(RANK))
        self.register_buffer("directions", directions)

    def forward(self, hidden):
        if self.multiplier == 0:
            return hidden
        coordinates, discard = super().forward(hidden).split((RANK, 1), dim=-1)
        inside = (hidden @ self.directions) @ self.directions.T
        outside = hidden - inside
        correction = coordinates @ self.directions.T
        scale = (hidden.square().mean(-1, keepdim=True) + 1e-6).sqrt()
        return (
            hidden
            + correction * (scale * sqrt(hidden.shape[-1]))
            - discard.tanh() * outside
        )


class WholePrefixMemorySlider(LoopExitMemorySlider):
    @atomic_attachment("model")
    def __init__(self, model, directions):
        Slider.__init__(self, model, BAND)
        self._attach_memory(model, directions)

    def _attach_memory(self, model, directions):
        width = model.config.hidden_size
        if (
            directions.shape != (width, RANK)
            or directions.dtype != torch.float32
            or not torch.isfinite(directions).all()
        ):
            raise ValueError("invalid whole-prefix memory directions")
        object.__setattr__(self, "_tower", model)
        host = ZeroCoordinates(width, RANK + 1)
        device = self.particles.device
        devices = [device.index] if device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            projection = WholePrefixMemoryProjection(
                host, self.particles, directions
            ).to(device)
        self.projections[MEMORY] = projection
        object.__setattr__(host, "_inkling_slider", self)
        self._attached.append((host, projection))
        self.names.append(TARGET)
        self.message_gains = nn.Parameter(torch.zeros(len(BAND), device=device))
        self._memory_pass = None


def load_whole_prefix_checkpoint(raw, tower):
    packet = torch.load(raw, map_location="cpu", weights_only=True)
    meta, state = packet["run"], packet["slider"]
    if (
        meta["weights_sha256"] != MASTER
        or meta["response_binding"] != FAMILY
        or meta["targets"] != attention_targets(tower, BAND) + [TARGET]
    ):
        raise ValueError("wrong whole-prefix memory checkpoint")
    slider = WholePrefixMemorySlider(tower, state[f"projections.{MEMORY}.directions"])
    try:
        slider.load_state_dict(state)
    except BaseException:
        slider.close()
        raise
    return slider.eval(), meta
