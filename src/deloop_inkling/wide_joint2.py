"""The experimental wide memory decoder. The 24 native Q/O sliders stay rank 16."""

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

FAMILY = "inkling-deloop-whole-prefix-joint2-wide128-v21-pg0190"
PROFILE = "inkling-joint2-r16-memory128-v1"
TARGET = "loop_memory.layer17.absolute_directions128.shared8x16"
LANES = BASIS_WIDTH // joint2.RANK


def geometry():
    return {
        **joint2.geometry(joint2.PLAIN_FORM),
        "formulation": PROFILE,
        "memory_rank": BASIS_WIDTH,
        "memory_lanes": LANES,
        "memory_scale": joint2.ALPHA / BASIS_WIDTH,
        "memory_router": "tied-between-lanes",
    }


class WideMemoryProjection(MemoryProjection):
    """Route eight groups of 16 features through one unchanged particle router and mixer.

    The native 128-direction decoder, discard scalar, and twelve per-layer
    message gains still operate once per token. The LoRA scale is alpha/rank.
    """

    rank = BASIS_WIDTH
    scale = joint2.ALPHA / rank

    def __init__(self, narrow):
        nn.Module.__init__(self)
        if narrow.rank * LANES != self.rank or narrow.up.out_features != self.rank + 1:
            raise ValueError("expected a rank-16 memory projection onto 128 directions")
        device = narrow._particles.device
        object.__setattr__(self, "_net", narrow.net)
        object.__setattr__(self, "_particles", narrow._particles)
        self.multiplier = 0.0
        self.register_buffer("directions", narrow.directions)
        self.message_gains = narrow.message_gains
        # Do not advance the random streams used to initialize the matched critic.
        with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
            self.down = nn.Linear(
                narrow.down.in_features,
                self.rank,
                bias=False,
                device=device,
                dtype=torch.float32,
            )
            self.router = narrow.router
            self.up = nn.Linear(
                self.rank, self.rank + 1, bias=False, device=device, dtype=torch.float32
            )
            nn.init.zeros_(self.up.weight)

    def routed(self, h, particles):
        groups = h.unflatten(-1, (LANES, joint2.RANK))
        return super().routed(groups, particles).flatten(-2)


class WideJoint2Slider(Joint2Slider):
    def __init__(self, model, directions):
        super().__init__(model, directions)
        try:
            self.projections[MEMORY] = WideMemoryProjection(self.projections[MEMORY])
            self.names[-1] = TARGET
        except BaseException:
            self.close()
            raise


def load_wide_packet(packet, tower):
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
    basis = state[f"projections.{MEMORY}.directions"]
    if (
        len(tower.layers) != 24
        or meta.get("basis_sha256") != basis_hash(basis)
        or any(key not in meta or meta[key] != value for key, value in expected.items())
    ):
        raise ValueError("incompatible wide Inkling Joint2 RAW")
    slider = WideJoint2Slider(tower, basis)
    try:
        if sum(p.numel() for p in slider.parameters()) != meta["parameters"]:
            raise ValueError("wide memory parameter count mismatch")
        engine._validate_module(slider, state)
        slider.load_state_dict(state, strict=True)
    except BaseException:
        slider.close()
        raise
    return slider.eval(), meta


def load_wide_checkpoint(path, tower):
    return load_wide_packet(
        torch.load(path, map_location="cpu", weights_only=True), tower
    )
