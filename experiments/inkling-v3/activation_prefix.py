"""Reuse frozen Inkling prefix activations with the native loop and suffix intact."""

from contextlib import contextmanager

import torch
from empf_band import capture_prompt
from torch import nn

from deloop_inkling.native_inkling import BAND


class PrefixSlot(nn.Module):
    def __init__(self, block, cache, *, exit_slot):
        super().__init__()
        self.attention_type = block.attention_type
        self.is_block_boundary = block.is_block_boundary
        self.cache = cache
        self.exit_slot = exit_slot

    def forward(self, hidden, blocks, **kwargs):
        if self.exit_slot:
            return self.cache.hidden
        return hidden


class FrozenPrefix:
    """Replace layers 0–5 with their recorded contribution to the first native band pass."""

    def __init__(self, runtime, entries):
        self.model = runtime.model
        self.layers = runtime.model.model.layers
        self.entries = entries
        self.hidden = None
        self.originals = tuple(self.layers[: BAND.start])
        boundaries = [
            i for i, block in enumerate(self.originals) if block.is_block_boundary
        ]
        if BAND.start != 6 or boundaries != [0]:
            raise ValueError(
                "cached prefix requires Inkling v3's single pre-loop residual boundary"
            )
        self.slots = [
            PrefixSlot(block, self, exit_slot=i == BAND.start - 1)
            for i, block in enumerate(self.originals)
        ]
        self.handles = []

    def _start(self, module, args, kwargs):
        ids = kwargs.get("input_ids")
        if (
            args
            or ids is None
            or ids.ndim != 2
            or ids.shape[0] != 1
            or kwargs.get("use_cache") is not False
            or any(
                kwargs.get(k) is not None
                for k in ("attention_mask", "position_ids", "cache", "inputs_embeds")
            )
        ):
            raise ValueError(
                "cached prefix expects a frozen serial prompt without a KV cache"
            )
        key = tuple(ids[0].tolist())
        self.hidden = self.entries[key].to(ids.device)

    def _finish(self, module, args, result):
        self.hidden = None

    def enter(self):
        if self.handles:
            raise RuntimeError("cached prefix is already active")
        for i, slot in enumerate(self.slots):
            self.layers[i] = slot
        self.handles = [
            self.model.register_forward_pre_hook(self._start, with_kwargs=True),
            self.model.register_forward_hook(self._finish, always_call=True),
        ]

    def keep_training_prefix_only(self):
        if not self.handles:
            raise RuntimeError(
                "activate the cached prefix before releasing the original weights"
            )
        self.originals = None
        torch.cuda.empty_cache()

    @contextmanager
    def full_model(self):
        if self.originals is None or not self.handles:
            raise RuntimeError(
                "load the full runtime to render replies and score novel prompts"
            )
        for handle in self.handles:
            handle.remove()
        self.handles = []
        self.hidden = None
        for i, layer in enumerate(self.originals):
            self.layers[i] = layer
        try:
            yield
        finally:
            self.enter()


@torch.no_grad()
def prepare_prefix(rt, records, diagnostic_ids):
    entries = {}
    for row in records:
        h, blocks, _ = row["entry"]
        tokens = tuple(row["ids"])
        if tuple(h.shape) != (
            1,
            len(tokens),
            rt.model.config.hidden_size,
        ) or blocks.shape[:3] != (1, len(tokens), 1):
            raise ValueError("wrong native prefix tensor geometry")
        if tokens in entries and not torch.equal(entries[tokens], h):
            raise ValueError("same tokens have different frozen prefix tensors")
        entries[tokens] = h
    for ids in diagnostic_ids:
        key = tuple(ids[0].tolist())
        if key not in entries:
            _, (hidden, blocks, _) = capture_prompt(rt, ids, 1)
            if blocks.shape[-2] != 1:
                raise ValueError("native capture found a different pre-loop boundary")
            entries[key] = hidden.cpu()
    return FrozenPrefix(rt, entries)
