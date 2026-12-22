"""Materialize each serial forward at the loop boundary so the two GPU stages fit separately."""

from contextlib import contextmanager

import torch
from compare_joint2_v20 import require
from torch import nn

from deloop_inkling.native_inkling import BAND, capture, set_passes


def band_runtime():
    import narrow_joint2_targets as narrow

    return narrow.runtime()


def to_host(x):
    require(
        x.dtype == torch.bfloat16 and x.ndim == 3 and x.shape[-1] == 2304,
        f"unexpected activation layout {x.dtype} {x.shape} {x.stride()} {x.storage_offset()}",
    )
    return {
        "values": x.detach().contiguous().to("cpu", copy=True),
        "stride": list(x.stride()),
        "offset": x.storage_offset(),
    }


def to_device(packet, device):
    src, strides, offset = (packet[k] for k in ("values", "stride", "offset"))
    extent = (
        offset + 1 + sum((n - 1) * s for n, s in zip(src.shape, strides, strict=True))
    )
    require(
        src.dtype == torch.bfloat16
        and src.ndim == 3
        and src.shape[-1] == 2304
        and 0 < extent <= 16 * src.numel(),
        f"unexpected replay layout {src.dtype} {src.shape} {strides} {offset}",
    )
    view = torch.empty(extent, device=device, dtype=src.dtype).as_strided(
        src.shape, strides, offset
    )
    return view.copy_(src)


@torch.no_grad()
def boundary(rt, tokens, depth):
    """Return exactly the two states visible from the last loop pass to the frozen suffix."""
    from capture_native_values import AfterBand
    from run_empf import guard

    guard(rt.device)
    set_passes(rt.model, depth)
    packet = []

    def stop(module, args):
        hidden, blocks = args
        require(blocks.shape == (*tokens.shape, 3, 2304), "wrong history shape")
        require(
            torch.equal(hidden, states[17])
            and torch.equal(blocks[:, :, 2, :], states[11]),
            "wrong layer boundary",
        )
        packet.append((to_host(states[11]), to_host(states[17])))
        raise AfterBand

    with (
        capture(rt.model) as (states, counts),
        rt.model.model.layers[18].register_forward_pre_hook(stop),
    ):
        try:
            rt.model(input_ids=tokens, use_cache=False, logits_to_keep=1)
        except AfterBand:
            pass
    require(
        counts == dict.fromkeys(BAND, depth) and len(packet) == 1,
        "incorrect loop depth",
    )
    return packet[0]


class ReplaySlot(nn.Module):
    def __init__(self, source, index, cache):
        super().__init__()
        self.index = index
        self.cache = cache
        self.attention_type = source.attention_type
        self.is_block_boundary = source.is_block_boundary

    def forward(self, hidden, blocks, **kwargs):
        require(
            self.cache.active is not None and kwargs.get("cache") is None,
            "activation replay requires a single uncached forward",
        )
        # Attention residual blocks are appended at the *start* of layers
        # 0, 6, 12 and 18. Preserve the original embedding, h5, h11 and h17.
        if self.index in (11, 17):
            x = self.cache.active[self.index]
            require(
                x.shape == hidden.shape
                and x.device == hidden.device
                and x.dtype == hidden.dtype,
                "invalid replay tensor",
            )
            return x
        return hidden


class Replay:
    def __init__(self, rt):
        self.active = None
        self.rt = rt
        self.prefix = rt.release_prefix({})
        tower = rt.model.model
        for i in BAND:
            tower.layers[i] = ReplaySlot(tower.layers[i], i, self)
        require(
            [i for i in BAND if tower.layers[i].is_block_boundary] == [6, 12],
            "residual boundary moved",
        )
        set_passes(rt.model, 1)
        torch.cuda.empty_cache()
        rt.load_experts(range(18, 24))

    @contextmanager
    def use(self, states):
        require(self.active is None and len(states) == 2, "nested activation replay")
        self.active = {
            j: to_device(x, self.rt.device)
            for j, x in zip((11, 17), states, strict=True)
        }
        try:
            yield
        finally:
            self.active = None

    @torch.no_grad()
    def logits(self, ids, pair, *, keep=1):
        from run_empf import guard

        guard(self.rt.device)
        with self.use(pair):
            return self.rt.model(
                input_ids=ids, use_cache=False, logits_to_keep=keep
            ).logits


def suffix_runtime():
    import resident_joint2_prefix as prefix

    return Replay(prefix.dense(12))
