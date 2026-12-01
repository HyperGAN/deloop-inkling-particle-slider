"""Deloop: pull looped (recurrent-depth) model behaviour back to one pass.

The package has four pieces:

- ``looped``  -- a generic recurrent-depth wrapper for HF decoder stacks.
- ``slider``  -- the particle slider that learns the loop's delta.
- ``harvest`` -- capture T=1 vs T=3 hidden states at the loop-band exit.
- ``train`` / ``eval`` -- distillation of the T=3 teacher into T=1 + slider.
"""

from .looped import LoopedBand, find_band, set_passes, wrap_decoder
from .slider import DeloopSlider, RoutedProjection

__all__ = [
    "LoopedBand",
    "find_band",
    "set_passes",
    "wrap_decoder",
    "DeloopSlider",
    "RoutedProjection",
]

__version__ = "0.1.0"
