"""Predict the native controller's layer-17 memory within a single Inkling pass."""

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from functools import partial

import torch
from deloop_inkling.attention import Slider, attention_targets
from particle_sliders.adapter_attachment import atomic_attachment
from particle_sliders.routed_projection import TinyParticleProjection
from torch import nn

from deloop_inkling.native_inkling import BAND, MASTER

MEMORY = "loop_exit_memory"
MEMORY_RANK = 64
MEMORY_FAMILY = "inkling-deloop-native-layer17-memory"
MEMORY_TARGET = f"loop_memory.layer17.routed_rank{MEMORY_RANK}"
MESSAGE_ROLES = ("q", "k", "v", "mlp")


@dataclass
class MemoryPass:
    strength: float
    prediction: torch.Tensor | None = None
    history: torch.Tensor | None = None


class LoopExitMemorySlider(Slider):
    """Keep the product q/o hosts and share their bank with a rank-64 memory branch."""

    @atomic_attachment("model")
    def __init__(self, model):
        super().__init__(model, BAND)
        object.__setattr__(self, "_tower", model)
        width = model.config.hidden_size
        host = nn.Identity()
        host.in_features = host.out_features = width
        device = self.particles.device
        devices = [device.index] if device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            projection = TinyParticleProjection(
                MEMORY, host, self.particles, MEMORY_RANK, float(MEMORY_RANK)
            ).to(device=device, dtype=torch.float32)
        self.projections[MEMORY] = projection
        object.__setattr__(host, "_inkling_slider", self)
        self._attached.append((host, projection))
        self.names.append(MEMORY_TARGET)
        self.message_gains = nn.Parameter(torch.zeros(len(BAND), device=device))
        self._memory_pass = None

    def memory_coordinates(self, hidden):
        return self._tower.message_input.norm(hidden.float())

    def _receive(self, _layer, args, kwargs, *, index):
        state = self._memory_pass
        if not state.strength:
            return None
        if len(args) != 2 or kwargs.get("messages") is not None:
            raise ValueError("the memory shortcut requires the native one-pass band")
        if index == BAND.start:
            if self._tower.config.loop_num_passes != 1:
                raise ValueError("active loop memory requires one transformer pass")
            hidden, blocks = args
            if blocks.shape[-2] != 1:
                raise ValueError("expected one pre-loop residual-history slot")
            prior = hidden.unsqueeze(-2)
            history = torch.cat((blocks, prior, prior), dim=-2)
            state.history = history[..., -1:, :]
            state.prediction = self.projections[MEMORY](hidden.float()).to(hidden.dtype)
        messages = self._tower.message_input(
            state.history, state.prediction, index - BAND.start
        )
        return args, {**kwargs, "messages": messages}

    def _blend(self, _gate, args, result, *, index):
        if not self._memory_pass.strength:
            return None
        original = args[0]
        gain = (
            self.message_gains[index - BAND.start].tanh() * self._memory_pass.strength
        )
        return torch.lerp(original.float(), result.float(), gain).to(original.dtype)

    @contextmanager
    def scaled(self, strength):
        state = MemoryPass(strength)
        previous = self._memory_pass
        with super().scaled(strength), ExitStack() as hooks:
            if previous is None:
                for i in BAND:
                    layer = self._tower.layers[i]
                    hooks.enter_context(
                        layer.register_forward_pre_hook(
                            partial(self._receive, index=i), with_kwargs=True
                        )
                    )
                    for role in MESSAGE_ROLES:
                        gate = getattr(layer, role + "_message_gate")
                        hooks.enter_context(
                            gate.register_forward_hook(partial(self._blend, index=i))
                        )
            self._memory_pass = state
            try:
                yield state
            finally:
                self._memory_pass = previous


def load_loop_exit_memory_checkpoint(raw, tower):
    packet = torch.load(raw, map_location="cpu", weights_only=True)
    meta = packet["run"]
    if (
        meta["weights_sha256"] != MASTER
        or meta["response_binding"] != MEMORY_FAMILY
        or meta["targets"] != attention_targets(tower, BAND) + [MEMORY_TARGET]
    ):
        raise ValueError("wrong one-pass Inkling loop-memory checkpoint")
    slider = LoopExitMemorySlider(tower)
    try:
        slider.load_state_dict(packet["slider"])
    except BaseException:
        slider.close()
        raise
    return slider.eval(), meta
