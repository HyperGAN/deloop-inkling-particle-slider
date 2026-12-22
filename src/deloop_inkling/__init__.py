"""Training and research utilities for distilling recurrent depth in Inkling.

The native experiments use the Joint2 controllers and the frozen Inkling host.
The generic wrapper and exit slider remain available for the toy example.
For the released PLoRA inference code, see the standalone mini/ directory.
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
