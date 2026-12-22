"""Standalone native T2 extension for the pinned public Joint2 1,792-step files.

Make the directory containing the downloaded inkling_deloop.py visible via
PYTHONPATH. This module uses the public SafeTensors and its inference code. The
training environment, teacher, recorded features and ARC files are unnecessary.
"""

import argparse
from contextlib import ExitStack, contextmanager
from functools import partial
from pathlib import Path

import torch


@contextmanager
def native_two_pass(model, first=0.0, second=1.0):
    """Evaluate the published slider on two native traversals, using one pair of gains."""
    import inkling_deloop as ink

    if any(type(v) not in (int, float) or not 0 <= v <= 1 for v in (first, second)):
        raise ValueError("Both strengths must be in [0,1]")
    if torch.is_grad_enabled():
        raise ValueError("Use torch.no_grad() for inference")
    tower = model.model
    state = ink.read_adapter("1792", next(tower.parameters()).device)
    g = state[ink.MEMORY + ".message_gains"].tanh()
    strengths = (first, second)
    blends = (
        first * g,
        g if second == 1 else torch.lerp(torch.ones_like(g), g, second),
    )
    phase = None
    pair = None
    calls = 0

    def enter(_layer, args, kwargs, *, index):
        nonlocal phase, pair, calls
        phase, offset = divmod(calls % 24, 12)
        native = args[2] if len(args) == 3 else kwargs.get("messages")
        if (
            tower.config.loop_num_passes != 2
            or index != offset + 6
            or (native is not None) != bool(phase)
        ):
            raise ValueError("Unexpected native Inkling messages or layer order")
        calls += 1
        if phase or not first:
            return None
        if index == 6:
            hidden, blocks = args
            prior = hidden.unsqueeze(-2)
            history = torch.cat((blocks, prior, prior), dim=-2)[..., -1:, :]
            pair = history, ink._predict_memory(state, hidden, first)
        return args, {**kwargs, "messages": tower.message_input(*pair, offset)}

    def attention(_module, args, result, *, key):
        if strengths[phase]:
            delta = ink._branch(state, key, args[0], strengths[phase])
            return result + delta.to(result.dtype)
        return None

    def gate(_module, args, result, *, offset):
        if phase and not second:
            return None
        return torch.lerp(args[0].float(), result.float(), blends[phase][offset]).to(
            args[0].dtype
        )

    with ink.configured(model, strength=0, passes=2), ExitStack() as hooks:
        for i in ink.BAND:
            layer = tower.layers[i]
            hooks.enter_context(
                layer.register_forward_pre_hook(
                    partial(enter, index=i), with_kwargs=True
                )
            )
            for kind in ("q_proj", "o_proj"):
                host = getattr(layer.self_attn, kind).linear
                hooks.enter_context(
                    host.register_forward_hook(
                        partial(attention, key=f"projections.layer_{i}_{kind}")
                    )
                )
            for role in ("q", "k", "v", "mlp"):
                module = getattr(layer, role + "_message_gate")
                hooks.enter_context(
                    module.register_forward_hook(partial(gate, offset=i - 6))
                )
        yield
    if not calls or calls % 24:
        raise ValueError("Expected complete native T2 forwards")


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--first", type=float, default=0.0)
    p.add_argument("--second", type=float, default=1.0)
    p.add_argument("--question", required=True)
    p.add_argument("--options", nargs=4, required=True, metavar=("A", "B", "C", "D"))
    a = p.parse_args()
    import inkling_deloop as ink

    model, tokenizer = ink.load_base(a.base, "cuda:0")
    with native_two_pass(model, a.first, a.second):
        label, _ = ink.answer(model, tokenizer, a.question, a.options)
    print(label, a.options[ink.LETTERS.index(label)])


if __name__ == "__main__":
    main()
