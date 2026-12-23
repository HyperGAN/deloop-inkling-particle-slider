"""Ablate the two memory predictors and learned gate gains, leaving only Q/O.

Use the original model's own messages on every repeat. This diagnostic reuses
the PLoRA checkpoint and does not require any new training.
"""

from contextlib import ExitStack, contextmanager
from functools import partial

import inkling_deloop as ink
import plora
import torch

# Only compare_feedback.py uses this archived second-pass-only schedule.
# The primary benchmark passes 0.5 at every depth in compare_passes.py.
STRENGTHS = {1: (0.5,), 2: (0.0, 0.75), 3: (0.5, 0.5, 0.5)}


@contextmanager
def configured(model, state, strengths):
    """Keep the shared router bank, mixer and 24 per-projection branches."""
    if torch.is_grad_enabled():
        raise ValueError("Use torch.no_grad() for this inference comparison")
    values = plora.schedule(strengths)
    depth = len(values)
    tower = model.model
    current = 0
    counts = {"layers": 0, "native": 0, "q": 0, "o": 0}
    # Make memory tensors inaccessible to the correction itself.
    paths = {k: v for k, v in state.items() if not k.startswith(ink.MEMORY + ".")}

    def enter(_module, args, kwargs, *, index):
        nonlocal current
        current, offset = divmod(counts["layers"] % (12 * depth), 12)
        messages = args[2] if len(args) == 3 else kwargs.get("messages")
        if (
            index != 6 + offset
            or tower.config.loop_num_passes != depth
            or (messages is not None) != bool(current)
        ):
            raise ValueError("Expected Inkling's native layer order and messages")
        counts["layers"] += 1
        counts["native"] += int(messages is not None)

    def residual(_module, args, output, *, role, index):
        strength = values[current]
        if strength == 0:
            return None
        counts[role] += 1
        key = f"projections.layer_{index}_{role}_proj"
        return output + ink._branch(paths, key, args[0], strength).to(output.dtype)

    with ink.configured(model, passes=depth, strength=0), ExitStack() as stack:
        for i in ink.BAND:
            layer = tower.layers[i]
            stack.enter_context(
                layer.register_forward_pre_hook(
                    partial(enter, index=i), with_kwargs=True
                )
            )
            for role in ("q", "o"):
                linear = getattr(layer.self_attn, role + "_proj").linear
                stack.enter_context(
                    linear.register_forward_hook(partial(residual, role=role, index=i))
                )
        yield counts
    n, left = divmod(counts["layers"], 12 * depth)
    expected = n * 12 * sum(v != 0 for v in values)
    if (
        not n
        or left
        or counts["native"] != n * 12 * (depth - 1)
        or counts["q"] != expected
        or counts["o"] != expected
    ):
        raise ValueError(f"Incomplete attention-only pass: {counts}")
