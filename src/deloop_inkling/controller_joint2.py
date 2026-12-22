"""One-pass Joint2 controller with two independent, optionally contextual readouts."""

import torch
from deloop_inkling.attention import attention_targets
from particle_sliders import engine, joint2
from torch import nn
from torch.nn import functional as F

from .history_joint2 import (
    HEAD,
    HistoryProjection,
    HistorySlider,
    joint_hash,
)
from .history_joint2 import geometry as history_geometry
from .joint2_slider import (
    ANIMA_SOURCE,
    INKLING_SOURCE,
    MEMORY,
    PG_VERSION,
    RAW_RELEASES,
    Joint2Slider,
)
from .native_inkling import BAND, MASTER

PROFILE = "inkling-joint2-independent-controllers-v1"
FAMILY = "inkling-deloop-joint2-independent-controllers-v21-pg0190"
VARIANTS = {"separate": 0, "attention": 1, "deep": 3}
WIDTH = 64
HEADS = 4


def geometry(variant):
    if variant not in VARIANTS:
        raise ValueError("unknown controller variant")
    blocks = VARIANTS[variant]
    return {
        **history_geometry(),
        "formulation": PROFILE,
        "variant": variant,
        "memory_projections": "independent down, router and up",
        "blocks_per_controller": blocks,
        "context_width": WIDTH if blocks else 0,
        "causal_heads": HEADS if blocks else 0,
        "context_ffn": 2 * WIDTH if blocks else 0,
    }


def target(variant):
    return f"loop_memory.layer17_and_layer11.absolute_directions128.independent_rank16.{variant}"


class CausalBlock(nn.Module):
    """Prefix attention over layer-6 inputs. No future keys or cross-prompt state."""

    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(WIDTH, 3 * WIDTH, bias=False)
        self.mix = nn.Linear(WIDTH, WIDTH, bias=False)
        self.ffn = nn.Sequential(
            nn.Linear(WIDTH, 2 * WIDTH, bias=False),
            nn.SiLU(),
            nn.Linear(2 * WIDTH, WIDTH, bias=False),
        )

    def forward(self, x):
        b, n, d = x.shape
        z = F.rms_norm(x, (d,), eps=1e-6)
        q, k, v = (
            self.qkv(z)
            .view(b, n, 3, HEADS, d // HEADS)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        a = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=True)
        x = x + self.mix(a.transpose(1, 2).reshape(b, n, d))
        return x + self.ffn(F.rms_norm(x, (d,), eps=1e-6))


class PrefixContext(nn.Module):
    """Add bounded prefix features to the direct rank-16 path before routing."""

    def __init__(self, width, blocks):
        super().__init__()
        self.encode = nn.Linear(width, WIDTH, bias=False)
        # Build the readout first to keep the common initialization across depths.
        self.readout = nn.Linear(WIDTH, joint2.RANK, bias=False)
        self.blocks = nn.Sequential(*(CausalBlock() for _ in range(blocks)))

    def forward(self, x):
        y = self.blocks(self.encode(x))
        return self.readout(F.rms_norm(y, (WIDTH,), eps=1e-6))


class ControllerProjection(HistoryProjection):
    """Both heads share the one product particle bank and mixing net with Q/O."""

    def __init__(self, narrow, history_basis, variant):
        nn.Module.__init__(self)
        depth = geometry(variant)["blocks_per_controller"]
        if (
            history_basis.shape != narrow.directions.shape
            or history_basis.dtype != torch.float32
            or history_basis.requires_grad
            or not torch.isfinite(history_basis).all()
            or narrow.up.out_features != HEAD
        ):
            raise ValueError("expected fixed 128-direction bases for both memories")
        dev = narrow.directions.device
        width = narrow.down.in_features
        self.down, self.router, self.up = narrow.down, narrow.router, narrow.up
        self.message_gains = narrow.message_gains
        self.register_buffer("directions", narrow.directions)
        self.register_buffer("history_basis", history_basis.to(dev).clone())
        object.__setattr__(self, "_net", narrow.net)
        object.__setattr__(self, "_particles", narrow._particles)
        self.multiplier = 0.0
        # Isolate new constructor draws from the archived bank, Q/O and critic.
        with torch.random.fork_rng(devices=[dev] if dev.type == "cuda" else []):
            seed = torch.initial_seed()
            torch.random.default_generator.manual_seed((seed + 11) % 2**63)
            self.history = joint2.SharedNetBranch(width, HEAD, self.net)
            object.__setattr__(self.history, "_particles", self._particles)
            self.context = nn.ModuleDict()
            if depth:
                for layer in (17, 11):
                    torch.random.default_generator.manual_seed(
                        (seed + 100 + layer) % 2**63
                    )
                    self.context[str(layer)] = PrefixContext(width, depth)
        self.history.to(device=dev, dtype=torch.float32)
        self.context.to(device=dev, dtype=torch.float32)

    def _predict(self, x, branch, key, basis):
        h = branch.down(x)
        if key in self.context:
            h = h + self.context[key](x)
        delta = (
            branch.up(branch.routed(h, self._particles))
            * branch.scale
            * self.multiplier
        )
        return self.decode(x, delta, basis)

    def forward(self, hidden):
        if not self.multiplier:
            return hidden, hidden
        x = hidden.float()
        return (
            self._predict(x, self, "17", self.directions),
            self._predict(x, self.history, "11", self.history_basis),
        )


class ControllerSlider(HistorySlider):
    """Reuse native two-memory delivery. Generate each prediction separately."""

    def __init__(self, model, directions, history_basis, variant):
        # Start from the 129-wide original exit head, bypassing the tied 258-wide head.
        Joint2Slider.__init__(self, model, directions)
        try:
            self.projections[MEMORY] = ControllerProjection(
                self.projections[MEMORY], history_basis, variant
            )
            self.names[-1] = target(variant)
        except BaseException:
            self.close()
            raise


def load_controller_packet(packet, tower, *, variant=None):
    meta, state = packet["run"], packet["slider"]
    if variant is None:
        variant = meta["formulation"].get("variant")
    expected = {
        **RAW_RELEASES[PG_VERSION],
        "pg_version": PG_VERSION,
        "weights_sha256": MASTER,
        "teacher_passes": 3,
        "student_passes": 1,
        "response_binding": FAMILY,
        "targets": attention_targets(tower, BAND) + [target(variant)],
        "anima_source": ANIMA_SOURCE,
        "inkling_source": INKLING_SOURCE,
        "formulation": geometry(variant),
        "ema_decay": None,
        "rank": joint2.RANK,
        "alpha": joint2.ALPHA,
        "n_particles": joint2.PARTICLES,
        "particle_dim": joint2.PARTICLE_DIM,
    }
    if len(tower.layers) != 24 or any(meta.get(k) != v for k, v in expected.items()):
        raise ValueError("incompatible independent controller RAW")
    d17 = state[f"projections.{MEMORY}.directions"]
    d11 = state[f"projections.{MEMORY}.history_basis"]
    if meta.get("basis_sha256") != joint_hash(d17, d11):
        raise ValueError("unverified memory bases")
    slider = ControllerSlider(tower, d17, d11, variant)
    try:
        if sum(p.numel() for p in slider.parameters()) != meta["parameters"]:
            raise ValueError("controller parameter count changed")
        engine._validate_module(slider, state)
        slider.load_state_dict(state, strict=True)
    except BaseException:
        slider.close()
        raise
    return slider.eval(), meta


def load_controller_checkpoint(path, tower, *, variant=None):
    return load_controller_packet(
        torch.load(path, map_location="cpu", weights_only=True), tower, variant=variant
    )
