"""Restore the pinned convolution output layout before the rank-16 memory projection.

The saved files are dense copies so that older prefix manifests remain valid.
The native post-convolution stride is (T*H, 1, T) for these serial sequences.
"""

import resident_joint2_prefix as original
import torch
from compare_joint2_v20 import require

dense = original.dense


def restore(x):
    require(
        x.ndim == 3
        and x.shape[0] == 1
        and x.shape[2] == 2304
        and x.dtype == torch.bfloat16,
        "requires the original BF16 Inkling prompt",
    )
    n = x.shape[1]
    result = torch.empty_strided(
        x.shape, (n * 2304, 1, n), device=x.device, dtype=x.dtype
    )
    result.copy_(x)
    require(torch.equal(x, result), "native-layout copy changed values")
    return result


def collect(rt, folder, inputs):
    entries = original.collect(rt, folder, inputs)
    for key, value in entries.items():
        entries[key] = restore(value)
    return entries


def open_panel(rows, folder, *, only_prefix=False):
    from search_checkpoint_alpha import encoded

    if only_prefix:
        return original.open_panel(rows, folder, only_prefix=True)
    rt = dense(21)
    inputs = encoded(rt, rows)
    entries = collect(rt, folder, [v[2] for v in inputs])
    rt.release_prefix(entries)
    rt.load_experts(range(6, 24))
    return rt, inputs
