"""Shared Inkling q/o particle LoRA targets for native, Studio and deloop."""
from contextlib import contextmanager
from math import isfinite

import torch
from torch import nn
from particle_sliders.adapter_activation import push_activation, restore_activation
from particle_sliders.adapter_attachment import atomic_attachment
from particle_sliders.routed_projection import TinyParticleProjection


def attention_targets(tower, layers=None):
    indices = tuple(range(len(tower.layers)) if layers is None else layers)
    if not indices or len(set(indices)) != len(indices) or any(
        type(i) is not int or not 0 <= i < len(tower.layers) for i in indices
    ):
        raise ValueError("invalid Inkling layer selection")
    return [f"layers.{i}.self_attn.{kind}.linear" for i in indices for kind in ("q_proj", "o_proj")]


def _place_bank(module, inputs):
    features, particles = inputs
    return features, particles.to(features.device)


class Slider(nn.Module):
    @atomic_attachment("model")
    def __init__(self, model, layers=None):
        super().__init__()
        self.names = attention_targets(model, layers)
        targets = []
        for path in self.names:
            _, index, _, kind, _ = path.split(".")
            host = getattr(model.layers[int(index)].self_attn, kind).linear
            key = f"layer_{index}_{kind}"
            if type(host) is not nn.Linear or getattr(host, "_inkling_slider", None) is not None:
                raise ValueError(f"expected an unbound Inkling attention linear at {path}")
            targets.append((key, host))
        self.particles = nn.Parameter(torch.randn(128, 4, device=targets[0][1].weight.device))
        self.projections = nn.ModuleDict()
        self._attached = []
        for name, host in targets:
            projection = TinyParticleProjection(name, host, self.particles, 8, 8.0)
            self.projections[name] = projection.to(device=host.weight.device, dtype=torch.float32)
            if host.weight.device != self.particles.device:
                # Only a differentiable view/copy crosses devices. AdamW owns one bank.
                projection.bridge.register_forward_pre_hook(_place_bank)
            object.__setattr__(host, "_inkling_slider", self)
            self._attached.append((host, projection))

    @contextmanager
    def scaled(self, strength):
        if type(strength) not in (int, float) or not isfinite(strength) or not 0 <= strength <= 1:
            raise ValueError("Inkling slider strength must be in [0, 1]")
        if not self._attached:
            raise RuntimeError("slider is detached")
        push_activation(self, self.projections.values(), ("multiplier",))
        try:
            for projection in self.projections.values():
                projection.multiplier = float(strength)
            yield
        finally:
            restore_activation(self)

    def close(self):
        if getattr(self, "_activation_stack", None):
            raise RuntimeError("cannot detach active Inkling slider")
        for host, projection in self._attached:
            if host._inkling_slider is not self or host.forward != projection.forward:
                raise RuntimeError("Inkling adapter no longer owns its host projection")
        for host, projection in reversed(self._attached):
            host.forward = projection.org_forward
            projection.org_forward = None
            del host._inkling_slider
        self._attached.clear()
