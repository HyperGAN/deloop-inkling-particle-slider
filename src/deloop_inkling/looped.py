"""Generic recurrent-depth (looped) wrapper for Hugging Face decoder stacks.

In the spirit of the Looped-Qwen adapter: a contiguous *core band* of decoder
layers is executed ``T`` times per forward pass, sandwiched between an *entry*
band (layers before the core, run once) and a *coda* band (layers after the
core, run once).  ``T`` is switchable at runtime -- ``T=1`` is exactly the
stock model, ``T=3`` is the looped teacher this project distils from.

Implementation note: the wrapper replaces the core slice of the model's
``nn.ModuleList`` of layers with a single :class:`LoopedBand` module that owns
the slice and replays it.  The host model's own forward machinery (mask
construction, rotary embeddings, final norm, LM head) is untouched, so the
wrapper is model-agnostic for any decoder whose layers share the standard
``(hidden_states, *args, **kwargs) -> hidden_states`` calling convention.
All toy verification runs with ``use_cache=False``; KV-cache semantics across
recurrent passes are a real-training concern (see README run plan).
"""
from __future__ import annotations

from contextlib import contextmanager

import torch
from torch import nn


def _layer_out(out):
    """Normalise a decoder layer's return value to the hidden-state tensor."""
    if isinstance(out, tuple):
        return out[0]
    return out


class LoopedBand(nn.Module):
    """A band of decoder layers executed ``passes`` times per forward.

    ``passes`` is a plain attribute so depth can be switched at runtime
    (1/2/3) without rebuilding the model.  With ``passes == 1`` the band
    performs exactly the stock computation: same layers, same order, same
    arguments -- the wrapped model is bit-exact against the unwrapped one.
    """

    def __init__(self, layers: nn.ModuleList, passes: int = 1):
        super().__init__()
        if passes < 1:
            raise ValueError("passes must be >= 1")
        self.layers = layers
        self.passes = int(passes)

    def forward(self, hidden_states, *args, **kwargs):
        out = hidden_states
        for _ in range(self.passes):
            for layer in self.layers:
                out = _layer_out(layer(out, *args, **kwargs))
        return out

    def extra_repr(self):
        return f"layers={len(self.layers)}, passes={self.passes}"


def find_decoder_layers(model: nn.Module):
    """Locate ``(parent, layers)`` for common HF decoder layouts.

    Supports Llama/Mistral/Qwen-style stacks (``model.model.layers``) and
    GPT-2-style stacks (``model.transformer.h``).  Raises ``TypeError`` for
    anything else -- wiring a new family starts here.
    """
    candidates = []
    inner = getattr(model, "model", None)
    if inner is not None:
        candidates.append((inner, getattr(inner, "layers", None)))
    transformer = getattr(model, "transformer", None)
    if transformer is not None:
        candidates.append((transformer, getattr(transformer, "h", None)))
    candidates.append((model, getattr(model, "layers", None)))
    for parent, layers in candidates:
        if isinstance(layers, nn.ModuleList) and len(layers) > 0:
            return parent, layers
    raise TypeError(f"no decoder layer list found on {type(model).__name__}")


def wrap_decoder(model: nn.Module, core_start: int, core_end: int, passes: int = 1) -> LoopedBand:
    """Replace layers ``[core_start, core_end)`` of ``model`` with a LoopedBand.

    The band takes ownership of the original layer modules (they are moved,
    not copied), so wrapping after weight loading is safe and cheap.  Returns
    the band so callers can switch depth and attach hooks.
    """
    parent, layers = find_decoder_layers(model)
    n = len(layers)
    if not (0 <= core_start < core_end <= n):
        raise ValueError(f"core band [{core_start}, {core_end}) outside [0, {n}]")
    band = LoopedBand(nn.ModuleList(list(layers[core_start:core_end])), passes=passes)
    parent.layers = nn.ModuleList(
        list(layers[:core_start]) + [band] + list(layers[core_end:])
    )
    return band


def find_band(model: nn.Module) -> LoopedBand:
    """Return the LoopedBand previously installed by :func:`wrap_decoder`."""
    _, layers = find_decoder_layers(model)
    for layer in layers:
        if isinstance(layer, LoopedBand):
            return layer
    raise LookupError("model has no LoopedBand; call wrap_decoder first")


def set_passes(model: nn.Module, passes: int) -> None:
    """Switch the recurrent depth of a wrapped model at runtime (1/2/3...)."""
    if passes < 1:
        raise ValueError("passes must be >= 1")
    find_band(model).passes = int(passes)


@contextmanager
def capture_band_exit(band: LoopedBand):
    """Collect the band's output hidden states for each forward inside.

    Yields a list that accumulates one tensor per forward call.  Used by the
    harvester (teacher capture) and by evaluation; the training loop reads
    the student's band exit from the slider itself.
    """
    captured: list[torch.Tensor] = []

    def _hook(module, inputs, output):
        captured.append(_layer_out(output))

    handle = band.register_forward_hook(_hook)
    try:
        yield captured
    finally:
        handle.remove()
