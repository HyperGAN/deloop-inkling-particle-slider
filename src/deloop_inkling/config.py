"""Run configuration for the deloop pipeline (JSON, mirroring house style)."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class DeloopConfig:
    # model: "tiny" builds the hermetic CPU toy; anything else is treated as
    # a Hugging Face model id (the declared-target path).
    model: str = "tiny"
    revision: str | None = None
    seed: int = 17361

    # loop geometry: layers [core_start, core_end) form the recurrent band.
    core_start: int = 2
    core_end: int = 6
    teacher_passes: int = 3
    student_passes: int = 1

    # slider geometry (house defaults: 128 particles of dim 4, rank 8, alpha 8)
    n_particles: int = 128
    particle_dim: int = 4
    rank: int = 8
    alpha: float = 8.0

    # calibration / training
    n_prompts: int = 16
    heldout_prompts: int = 8
    seq_len: int = 24
    steps: int = 24
    lr: float = 3e-2
    kl_weight: float = 1.0
    hidden_weight: float = 1.0
    temperature: float = 1.0

    strengths: list = field(default_factory=lambda: [0.0, 0.25, 0.5, 0.75, 1.0])

    def validate(self) -> "DeloopConfig":
        if self.teacher_passes < 2:
            raise ValueError("teacher_passes must be >= 2 for a loop to deloop")
        if self.student_passes != 1:
            raise ValueError("the deloop student is defined at exactly one pass")
        if not (0 <= self.core_start < self.core_end):
            raise ValueError("core band must satisfy 0 <= core_start < core_end")
        if self.steps < 1 or self.n_prompts < 1:
            raise ValueError("steps and n_prompts must be positive")
        return self

    @classmethod
    def from_json(cls, path) -> "DeloopConfig":
        data = json.loads(Path(path).read_text())
        known = {f.name for f in cls.__dataclass_fields__.values()}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"unknown config fields: {sorted(unknown)}")
        return cls(**data).validate()

    def as_dict(self) -> dict:
        return asdict(self)
