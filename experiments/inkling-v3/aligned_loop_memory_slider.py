"""Use frozen training-only directions for the routed layer-17 correction."""

from math import sqrt

import torch
from deloop_inkling.attention import Slider, attention_targets
from loop_exit_memory_slider import MEMORY, MEMORY_RANK, LoopExitMemorySlider
from particle_sliders.adapter_attachment import atomic_attachment
from particle_sliders.routed_projection import TinyParticleProjection
from torch import nn
from torch.nn import functional as F

from deloop_inkling.native_inkling import BAND, MASTER

ALIGNED_FAMILY = "inkling-deloop-aligned-layer17-memory"
ALIGNED_TARGET = f"loop_memory.layer17.fixed_directions{MEMORY_RANK}"


class ZeroCoordinates(nn.Module):
    def __init__(self, width, count):
        super().__init__()
        self.in_features, self.out_features = width, count

    def forward(self, x):
        return x.new_zeros((*x.shape[:-1], self.out_features))


class AlignedMemoryProjection(TinyParticleProjection):
    def __init__(self, host, particles, directions):
        super().__init__(MEMORY, host, particles, MEMORY_RANK, float(MEMORY_RANK))
        self.register_buffer("directions", directions)

    def forward(self, hidden):
        if self.multiplier == 0:
            return hidden
        coordinates = super().forward(hidden)
        correction = F.linear(coordinates, self.directions)
        rms = (hidden.square().mean(-1, keepdim=True) + 1e-6).sqrt()
        return hidden + correction * (rms * sqrt(hidden.shape[-1]))


class AlignedLoopMemorySlider(LoopExitMemorySlider):
    """Reuse the native message gates and q/o bank with a frozen decoding basis."""

    @atomic_attachment("model")
    def __init__(self, model, directions):
        width = model.config.hidden_size
        if (
            directions.shape != (width, MEMORY_RANK)
            or directions.dtype != torch.float32
            or not torch.isfinite(directions).all()
        ):
            raise ValueError("invalid layer-17 correction directions")
        Slider.__init__(self, model, BAND)
        object.__setattr__(self, "_tower", model)
        host = ZeroCoordinates(width, MEMORY_RANK)
        device = self.particles.device
        devices = [device.index] if device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            projection = AlignedMemoryProjection(host, self.particles, directions).to(
                device
            )
        self.projections[MEMORY] = projection
        object.__setattr__(host, "_inkling_slider", self)
        self._attached.append((host, projection))
        self.names.append(ALIGNED_TARGET)
        self.message_gains = nn.Parameter(torch.zeros(len(BAND), device=device))
        self._memory_pass = None


def load_aligned_memory_checkpoint(raw, tower):
    packet = torch.load(raw, map_location="cpu", weights_only=True)
    meta, state = packet["run"], packet["slider"]
    if (
        meta["weights_sha256"] != MASTER
        or meta["response_binding"] != ALIGNED_FAMILY
        or meta["targets"] != attention_targets(tower, BAND) + [ALIGNED_TARGET]
    ):
        raise ValueError("wrong aligned layer-17 memory checkpoint")
    slider = AlignedLoopMemorySlider(tower, state[f"projections.{MEMORY}.directions"])
    try:
        slider.load_state_dict(state)
    except BaseException:
        slider.close()
        raise
    return slider.eval(), meta
