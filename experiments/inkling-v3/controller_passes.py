"""Use a frozen Joint2 adapter during a true native two-pass Inkling forward.

The first traversal can synthesize messages just as in one-pass inference.
The second always reads the two real outputs of the first traversal through
Inkling's own message_input. No externally supplied states or third pass.
"""

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from functools import partial

import torch
from deloop_inkling.empf.loop_exit_memory_slider import MESSAGE_ROLES
from deloop_inkling.history_joint2 import HistorySlider
from deloop_inkling.joint2_slider import MEMORY, Joint2Slider
from deloop_inkling.native_inkling import BAND
from deloop_inkling.attention import Slider


def coefficients(slider, first, second):
    """At zero strength keep each pass's native gate behavior exactly."""
    if any(type(v) not in (float, int) or not 0 <= v <= 1 for v in (first, second)):
        raise ValueError("pass strengths must be finite and in [0,1]")
    gains = slider.message_gains.tanh()
    return (
        gains * first,
        gains if second == 1 else torch.lerp(torch.ones_like(gains), gains, second),
    )


def initial_pair(slider, hidden, blocks):
    memory = slider.projections[MEMORY]
    if getattr(memory, "context", None):
        raise ValueError("only tokenwise memory heads are supported")
    if isinstance(slider, HistorySlider):
        exit17, history11 = memory(hidden.float())
    else:
        exit17, history11 = memory(hidden.float()), hidden
    history = torch.cat(
        (blocks, hidden.unsqueeze(-2), history11.to(hidden.dtype).unsqueeze(-2)), dim=-2
    )
    return history[..., -1:, :], exit17.to(hidden.dtype)


@dataclass
class Calls:
    layers: int = 0
    gates: int = 0
    predicted: int = 0
    received: int = 0


@contextmanager
def two_pass(slider, first=0.0, second=1.0):
    """Scope both activations to an inference call, including repeated decode tokens."""
    if (
        torch.is_grad_enabled()
        or not isinstance(slider, Joint2Slider)
        or slider.training
        or slider._tower.training
        or slider._tower.config.loop_num_passes != 2
        or getattr(slider, "_activation_stack", None)
        or slider._memory_pass is not None
    ):
        raise ValueError("requires a detached activation and native T2 inference")
    gains = coefficients(slider, first, second)
    controls = (first, second)
    calls = Calls()
    pair = None
    phase = None
    width = len(BAND)

    def enter(_layer, args, kwargs, *, offset):
        nonlocal phase, pair
        if slider._tower.config.loop_num_passes != 2:
            raise ValueError("changed loop depth")
        current, expected = divmod(calls.layers % (2 * width), width)
        supplied = args[2] if len(args) == 3 else kwargs.get("messages")
        if expected != offset or (supplied is not None) != bool(current):
            raise ValueError("unexpected native traversal or message order")
        if offset == 0:
            phase = current
            for branch in slider.projections.values():
                branch.multiplier = float(controls[phase])
            pair = None
            if phase == 0 and first:
                pair = initial_pair(slider, args[0], args[1])
                calls.predicted += 1
        calls.layers += 1
        if phase == 1:
            calls.received += 1
            return None
        if pair is not None:
            message = slider._tower.message_input(*pair, offset)
            return args, {**kwargs, "messages": message}
        return None

    def blend(_module, args, y, *, offset):
        calls.gates += 1
        if phase == 1 and not second:
            return None
        hidden = args[0]
        return torch.lerp(hidden.float(), y.float(), gains[phase][offset]).to(
            hidden.dtype
        )

    # Activate the original projection hosts only. The one-pass synthetic
    # receiver is intentionally absent on the native second pass.
    with Slider.scaled(slider, 0.0), ExitStack() as hooks:
        for offset, index in enumerate(BAND):
            layer = slider._tower.layers[index]
            hooks.enter_context(
                layer.register_forward_pre_hook(
                    partial(enter, offset=offset), with_kwargs=True
                )
            )
            for role in MESSAGE_ROLES:
                gate = getattr(layer, role + "_message_gate")
                hooks.enter_context(
                    gate.register_forward_hook(partial(blend, offset=offset))
                )
        yield calls
    cycles, remainder = divmod(calls.layers, 2 * width)
    if (
        not cycles
        or remainder
        or calls.predicted != cycles * bool(first)
        or calls.received != cycles * width
        or calls.gates != cycles * width * len(MESSAGE_ROLES) * (1 + bool(first))
    ):
        raise ValueError("incomplete two-pass execution")
