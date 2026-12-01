"""The deloop particle slider: a routed particle projection at the loop exit.

The binding math follows the house particle-slider pattern (the same shape
the Hy4 harness documents for Particle Sliders Core's ``TinyParticleProjection``
/ ``RoutedMLP``): a shared bank of low-dimensional particles, a learned router
that mixes them per position, and a low-rank up-projection whose output is
scaled by a strength *multiplier*.

Two house invariants are load-bearing and covered by tests:

- **Zero start.**  The up-projection is zero-initialised, so a fresh slider
  contributes exactly nothing at any strength -- the student starts *at* the
  stock T=1 model, not near it.
- **Bit-exact bypass.**  At strength 0 the projection is skipped entirely
  (no arithmetic on the hidden state), so T=1 + slider @ 0 is bit-exact
  against the plain stock model.

The production training path binds Particle Sliders Core 0.15.2 and the
ParticleGAN game at run time (see README's version pin); this module is the
plain-PyTorch binding used by the CPU contract tests and the toy pipeline,
exactly the split the Hy4 harness uses for its ``head.py``.
"""
from __future__ import annotations

from contextlib import contextmanager
from math import isfinite

import torch
from torch import nn


class RoutedProjection(nn.Module):
    """Particle-routed low-rank increment for a hidden state.

    ``delta(h) = (alpha / rank) * up( mix( softmax(router(down(h))) ) )``

    where ``mix`` contracts the routing weights with the shared particle
    bank and projects the mixture back to ``rank`` dimensions.  ``up`` is
    zero-initialised (zero start, above).
    """

    def __init__(self, width: int, particles: nn.Parameter, rank: int = 8, alpha: float = 8.0):
        super().__init__()
        n_particles, particle_dim = particles.shape
        self.width = width
        self.rank = rank
        self.alpha = float(alpha)
        # Shared bank: registered on the owning slider as well; nn.Module
        # assignment registers the same Parameter object here too, and
        # named_parameters() deduplicates it for the optimiser.
        self.particles = particles
        self.down = nn.Linear(width, rank, bias=False)
        self.router = nn.Linear(rank, n_particles, bias=False)
        self.mix = nn.Linear(particle_dim, rank, bias=False)
        self.up = nn.Linear(rank, width, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        z = self.down(hidden)                       # (..., rank)
        weights = torch.softmax(self.router(z), dim=-1)  # (..., P)
        mixture = weights @ self.particles          # (..., particle_dim)
        lifted = self.mix(mixture)                  # (..., rank)
        return (self.alpha / self.rank) * self.up(lifted)


class DeloopSlider(nn.Module):
    """A particle slider attached at a LoopedBand's exit.

    The slider registers a forward hook on the band: the band's output
    hidden state ``h`` becomes ``h + strength * projection(h)``.  Strength
    is parameterised through :meth:`scaled`, mirroring the house pattern:
    nested contexts restore the previous multiplier, and strength outside
    ``[0, 1]`` is a ``ValueError``.
    """

    def __init__(
        self,
        width: int,
        n_particles: int = 128,
        particle_dim: int = 4,
        rank: int = 8,
        alpha: float = 8.0,
    ):
        super().__init__()
        self.width = width
        self.particles = nn.Parameter(torch.randn(n_particles, particle_dim))
        self.projection = RoutedProjection(width, self.particles, rank=rank, alpha=alpha)
        self.multiplier: float = 1.0
        self.enabled: bool = True
        self.capture: bool = False
        self.last_output: torch.Tensor | None = None
        self._activation_stack: list[float] = []
        self._hook_handle = None
        self._band = None

    # -- attachment -----------------------------------------------------
    def attach(self, band: nn.Module) -> "DeloopSlider":
        if self._hook_handle is not None:
            raise RuntimeError("slider is already attached")
        # object.__setattr__: a plain attribute assignment would make
        # nn.Module register the band as a submodule of the slider, and
        # the slider's state_dict would swallow the base model's layers.
        object.__setattr__(self, "_band", band)

        def _hook(module, inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            if not self.enabled or self.multiplier == 0.0:
                return output
            updated = hidden + float(self.multiplier) * self.projection(hidden)
            if self.capture:
                self.last_output = updated
            if isinstance(output, tuple):
                return (updated,) + output[1:]
            return updated

        self._hook_handle = band.register_forward_hook(_hook)
        return self

    def close(self) -> None:
        if self._activation_stack:
            raise RuntimeError("cannot detach an active slider")
        if self._hook_handle is not None:
            self._hook_handle.remove()
            self._hook_handle = None
        self._band = None

    # -- strength -------------------------------------------------------
    @contextmanager
    def scaled(self, strength):
        if type(strength) not in (int, float) or not isfinite(strength) or not 0 <= strength <= 1:
            raise ValueError("slider strength must be in [0, 1]")
        self._activation_stack.append(self.multiplier)
        self.multiplier = float(strength)
        try:
            yield
        finally:
            self.multiplier = self._activation_stack.pop()

    # -- checkpointing --------------------------------------------------
    def metadata(self) -> dict:
        return {
            "width": self.width,
            "n_particles": int(self.particles.shape[0]),
            "particle_dim": int(self.particles.shape[1]),
            "rank": self.projection.rank,
            "alpha": self.projection.alpha,
        }

    @classmethod
    def from_metadata(cls, metadata: dict) -> "DeloopSlider":
        return cls(
            width=metadata["width"],
            n_particles=metadata["n_particles"],
            particle_dim=metadata["particle_dim"],
            rank=metadata["rank"],
            alpha=metadata["alpha"],
        )
