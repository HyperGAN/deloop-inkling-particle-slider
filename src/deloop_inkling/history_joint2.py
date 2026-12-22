"""Predict both native pass-two inputs from a single Joint2 memory projection."""

import torch
from deloop_inkling.attention import attention_targets
from particle_sliders import engine, joint2
from torch import nn

from .joint2_slider import (
    ANIMA_SOURCE,
    BASIS_WIDTH,
    INKLING_SOURCE,
    MEMORY,
    PG_VERSION,
    RAW_RELEASES,
    Joint2Slider,
    MemoryProjection,
    basis_hash,
)
from .native_inkling import BAND, MASTER

PROFILE = "inkling-joint2-r16-history11-exit17-v1"
FAMILY = "inkling-deloop-joint2-history11-exit17-v21-pg0190"
TARGET = "loop_memory.layer17_and_layer11.absolute_directions128.shared_rank16"
HEAD = BASIS_WIDTH + 1


def geometry():
    return {
        **joint2.geometry(joint2.PLAIN_FORM),
        "formulation": PROFILE,
        "incoming_memory_layers": [17, 11],
        "scale_per_projection": joint2.ALPHA / joint2.RANK,
        "memory_rank": joint2.RANK,
        "memory_directions_per_input": BASIS_WIDTH,
    }


def joint_hash(exit_basis, history_basis):
    return basis_hash(torch.cat((exit_basis, history_basis), dim=1))


class HistoryProjection(MemoryProjection):
    """One down, router, bank and mixer. Each memory gets a 129-coordinate readout."""

    def __init__(self, narrow, history_basis):
        nn.Module.__init__(self)
        if (
            history_basis.shape != narrow.directions.shape
            or history_basis.dtype != torch.float32
            or history_basis.requires_grad
            or not torch.isfinite(history_basis).all()
            or narrow.up.out_features != HEAD
        ):
            raise ValueError("expected fixed 128-direction bases for both memories")
        dev = narrow.directions.device
        self.down = narrow.down
        self.router = narrow.router
        self.message_gains = narrow.message_gains
        self.register_buffer("directions", narrow.directions)
        self.register_buffer("history_basis", history_basis.to(dev).clone())
        object.__setattr__(self, "_net", narrow.net)
        object.__setattr__(self, "_particles", narrow._particles)
        self.multiplier = 0.0
        with torch.random.fork_rng(devices=[dev] if dev.type == "cuda" else []):
            self.up = nn.Linear(
                self.rank, HEAD * 2, bias=False, device=dev, dtype=torch.float32
            )
            nn.init.zeros_(self.up.weight)

    @staticmethod
    def decode(hidden, update, directions):
        coords, discard = update.split((BASIS_WIDTH, 1), dim=-1)
        outside = hidden - (hidden @ directions) @ directions.T
        scale = (hidden.square().mean(-1, keepdim=True) + 1e-6).sqrt()
        correction = (coords @ directions.T) * (scale * hidden.shape[-1] ** 0.5)
        return hidden + correction - discard.tanh() * outside

    def forward(self, hidden):
        if not self.multiplier:
            return hidden, hidden
        updates = (
            joint2.SharedNetBranch.forward(self, hidden, self._particles)
            * self.multiplier
        )
        previous_exit, previous_history = updates.split(HEAD, dim=-1)
        return (
            self.decode(hidden, previous_exit, self.directions),
            self.decode(hidden, previous_history, self.history_basis),
        )


class HistorySlider(Joint2Slider):
    def __init__(self, model, directions, history_basis):
        super().__init__(model, directions)
        try:
            self.projections[MEMORY] = HistoryProjection(
                self.projections[MEMORY], history_basis
            )
            self.names[-1] = TARGET
        except BaseException:
            self.close()
            raise

    def _receive(self, _layer, args, kwargs, *, index):
        state = self._memory_pass
        if not state.strength:
            return None
        if len(args) != 2 or kwargs.get("messages") is not None:
            raise ValueError("requires a native first pass without prior messages")
        if index == BAND.start:
            hidden, blocks = args
            if self._tower.config.loop_num_passes != 1 or blocks.shape[-2] != 1:
                raise ValueError("expected one pass and one native pre-loop block")
            exit17, history11 = self.projections[MEMORY](hidden.float())
            state.prediction = exit17.to(hidden.dtype)
            # Preserve the native sliced block-history layout and the full gradient path.
            history = torch.cat(
                (
                    blocks,
                    hidden.unsqueeze(-2),
                    history11.to(hidden.dtype).unsqueeze(-2),
                ),
                dim=-2,
            )
            state.history = history[..., -1:, :]
        messages = self._tower.message_input(
            state.history, state.prediction, index - BAND.start
        )
        return args, {**kwargs, "messages": messages}


def load_history_packet(packet, tower):
    meta, state = packet["run"], packet["slider"]
    expected = {
        **RAW_RELEASES[PG_VERSION],
        "pg_version": PG_VERSION,
        "weights_sha256": MASTER,
        "teacher_passes": 3,
        "student_passes": 1,
        "response_binding": FAMILY,
        "targets": attention_targets(tower, BAND) + [TARGET],
        "anima_source": ANIMA_SOURCE,
        "inkling_source": INKLING_SOURCE,
        "formulation": geometry(),
        "ema_decay": None,
        "rank": joint2.RANK,
        "alpha": joint2.ALPHA,
        "n_particles": joint2.PARTICLES,
        "particle_dim": joint2.PARTICLE_DIM,
    }
    if len(tower.layers) != 24 or any(meta.get(k) != v for k, v in expected.items()):
        raise ValueError("incompatible two-memory Inkling RAW")
    d17 = state[f"projections.{MEMORY}.directions"]
    d11 = state[f"projections.{MEMORY}.history_basis"]
    if meta.get("basis_sha256") != joint_hash(d17, d11):
        raise ValueError("unverified memory bases")
    slider = HistorySlider(tower, d17, d11)
    try:
        if sum(p.numel() for p in slider.parameters()) != meta["parameters"]:
            raise ValueError("memory parameter count changed")
        engine._validate_module(slider, state)
        slider.load_state_dict(state, strict=True)
    except BaseException:
        slider.close()
        raise
    return slider.eval(), meta


def load_history_checkpoint(path, tower):
    return load_history_packet(
        torch.load(path, map_location="cpu", weights_only=True), tower
    )
