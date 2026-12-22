"""Inference and storage for the one-pass Inkling Joint2 adapter."""

from hashlib import sha256
from math import sqrt

import torch
from deloop_inkling.attention import attention_targets
from particle_sliders import engine, joint2
from particle_sliders.adapter_attachment import atomic_attachment
from torch import nn

from .empf.loop_exit_memory_slider import MEMORY, LoopExitMemorySlider
from .native_inkling import BAND, MASTER

BASIS_WIDTH = 128
TARGET = f"loop_memory.layer17.absolute_directions{BASIS_WIDTH}"
ANIMA_SOURCE = "0e56976ed66e6c04fda3f55bf06a1f44c5def194"
CORE_SOURCE = "97ce31edef25a4f62a53ad5494fbf7e6a103d6c9"
PG_SOURCE = "da0ae7bd4eb186fb7d7a91a0857103f9884c8ae8"
INKLING_SOURCE = "7d43491da7822a6ba2479bc3e2a7a4f8d81a381e"
HYPERGAN_SOURCE = "7eb783bbb8ee7c4ef83732328edc923f4fac8015"
PG_VERSION = "0.19.0"
PG_PROFILE = f"release-{PG_VERSION}"
PG_WHEEL_SHA = "c2e5b72b48c23f96ed63e1dff03a1dbc17fe6a707843c09b1b2050c4cb0727a4"
# Core hashes the relative paths and contents of every installed PG Python file.
PG_SOURCES_SHA = "8f382f0f574869186eb63b4462223addc323d7008eab9923e342aa58d66a0039"
CORE_VERSION = "0.19.0"
FAMILY = "inkling-deloop-whole-prefix-joint2-r16-v21-pg0190"
FORMS = (joint2.PLAIN_FORM, joint2.MEMORY_FORM)

# RAW inference shares geometry across these two releases. FULL continuation
# stays inside the original, source-locked trainer and its optimizer version.
RAW_RELEASES = {
    PG_VERSION: {
        "recipe": "unified_v21",
        "response_binding": FAMILY,
        "pg_sources_sha256": PG_SOURCES_SHA,
        "core_version": CORE_VERSION,
        "core_source": CORE_SOURCE,
        "hypergan_source": HYPERGAN_SOURCE,
    },
    "0.18.1": {
        "recipe": "unified_v20",
        "response_binding": "inkling-deloop-whole-prefix-joint2-r16-v20-pg0181",
        "pg_sources_sha256": "eff40317631da00cf82ae2c9f4d2057c231ebbca5e60fac73074b672c9c67237",
        "core_version": "0.18.1",
        "core_source": "2e302158fec08886bdfddc69498d3c69fdc7100c",
        "hypergan_source": "a5370dc9d441289ef8c91a8f7f5c2ecbf57dacdd",
    },
}


def basis_hash(directions):
    return sha256(directions.detach().contiguous().cpu().numpy().tobytes()).hexdigest()


class MemoryProjection(joint2.SharedNetBranch):
    """Decode the routed rank-16 features into Inkling's fixed 128-D memory basis."""

    def __init__(self, width, particles, net, directions):
        super().__init__(width, BASIS_WIDTH + 1, net)
        object.__setattr__(self, "_particles", particles)
        self.multiplier = 0.0
        self.register_buffer("directions", directions.detach().clone())
        # These gates scale the memory branch's output at each receiving layer.
        self.message_gains = nn.Parameter(
            torch.zeros(len(BAND), device=particles.device)
        )
        self.to(device=particles.device, dtype=torch.float32)

    def forward(self, hidden):
        if self.multiplier == 0:
            return hidden
        update = super().forward(hidden, self._particles) * self.multiplier
        coords, discard = update.split((BASIS_WIDTH, 1), dim=-1)
        outside = hidden - (hidden @ self.directions) @ self.directions.T
        scale = (hidden.square().mean(-1, keepdim=True) + 1e-6).sqrt()
        correction = (coords @ self.directions.T) * (scale * sqrt(hidden.shape[-1]))
        return hidden + correction - discard.tanh() * outside


class Joint2Slider(LoopExitMemorySlider):
    @atomic_attachment("model")
    def __init__(self, model, directions):
        nn.Module.__init__(self)
        width = model.config.hidden_size
        if (
            directions.shape != (width, BASIS_WIDTH)
            or directions.dtype != torch.float32
            or directions.requires_grad
            or not torch.isfinite(directions).all()
            or any(p.requires_grad for p in model.parameters())
        ):
            raise ValueError(
                "expected a frozen Inkling tower and frozen memory directions"
            )
        self.names = attention_targets(model, BAND)
        hosts = [model.get_submodule(path) for path in self.names]
        device = hosts[0].weight.device
        if len(set(hosts)) != 24 or any(
            type(host) is not nn.Linear
            or host.weight.device != device
            or getattr(host, "_inkling_slider", None) is not None
            for host in hosts
        ):
            raise ValueError(
                "expected distinct free native Q/O projections on one device"
            )
        object.__setattr__(self, "_tower", model)
        self.particles = joint2.shared_particles(device=device)
        self.net = joint2.shared_net(device=device)
        self.projections = nn.ModuleDict()
        self._attached = []
        for path, host in zip(self.names, hosts, strict=True):
            _, index, _, kind, _ = path.split(".")
            name = f"layer_{index}_{kind}"
            branch = joint2.SharedNetProjection(name, host, self.particles, self.net)
            self.projections[name] = branch
            object.__setattr__(host, "_inkling_slider", self)
            self._attached.append((host, branch))
        self.projections[MEMORY] = MemoryProjection(
            width, self.particles, self.net, directions
        )
        self.names.append(TARGET)
        self._memory_pass = None

    @property
    def message_gains(self):
        return self.projections[MEMORY].message_gains


def load_joint2_checkpoint(path, tower):
    return load_joint2_packet(
        torch.load(path, map_location="cpu", weights_only=True), tower
    )


def load_joint2_packet(packet, tower):
    meta, state = packet["run"], packet["slider"]
    version = meta.get("pg_version")
    release = RAW_RELEASES.get(version)
    if (
        release is None
        or any(meta.get(key) != value for key, value in release.items())
        or len(tower.layers) != 24
        or meta["weights_sha256"] != MASTER
        or (meta["teacher_passes"], meta["student_passes"]) != (3, 1)
        or meta["basis_sha256"] != basis_hash(state[f"projections.{MEMORY}.directions"])
        or meta["targets"] != attention_targets(tower, BAND) + [TARGET]
        or meta.get("anima_source") != ANIMA_SOURCE
        or meta.get("inkling_source") != INKLING_SOURCE
        or meta["ema_decay"] is not None
        or meta["formulation"]
        not in [joint2.geometry(form, pg_version=version) for form in FORMS]
        or (meta["rank"], meta["alpha"], meta["n_particles"], meta["particle_dim"])
        != (joint2.RANK, joint2.ALPHA, joint2.PARTICLES, joint2.PARTICLE_DIM)
    ):
        raise ValueError("incompatible Inkling Joint2 RAW")
    slider = Joint2Slider(tower, state[f"projections.{MEMORY}.directions"])
    try:
        engine._validate_module(slider, state)
        slider.load_state_dict(state, strict=True)
    except BaseException:
        slider.close()
        raise
    return slider.eval(), meta
