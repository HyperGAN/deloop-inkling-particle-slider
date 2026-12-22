"""Minimal native two-pass inference for the local late-only Inkling export.

Use the public Joint2 inference files on PYTHONPATH. This adapter has no
prediction heads. Its first pass always runs with no adapter contributions.
"""

import argparse
from contextlib import ExitStack, contextmanager
from functools import partial
from pathlib import Path

import torch
from safetensors.torch import load_file

SHA = "a6ef6213f7832a2b6efec26b9356677be328d656d846142b89d9c1e8c70091d2"


def weights(path, device):
    import inkling_deloop as ink

    data = load_file(ink.checked(path, SHA), device=str(device))
    if (
        len(data) != 250
        or sum(v.numel() for v in data.values()) != 2396540
        or any(v.dtype != torch.float32 for v in data.values())
        or {k for k in data if k.startswith(ink.MEMORY + ".")}
        != {ink.MEMORY + ".message_gains"}
    ):
        raise ValueError("Expected the 896-step Q/O and message-gain export")
    return data


@contextmanager
def late_only(model, state, strength=0.75):
    """Use all 24 attention projections and the gate gains only on pass two."""
    import inkling_deloop as ink

    if (
        torch.is_grad_enabled()
        or type(strength) not in (float, int)
        or not 0 <= strength <= 1
    ):
        raise ValueError("Use torch.no_grad() and a finite strength in [0, 1]")
    tower = model.model
    gain = state[ink.MEMORY + ".message_gains"].tanh()
    blend = (
        gain
        if strength == 1
        else torch.lerp(torch.ones_like(gain), gain, float(strength))
    )
    layers = 0
    gates = 0
    active = False

    def enter(_layer, args, kwargs, *, index):
        nonlocal active, layers
        phase, offset = divmod(layers % 24, 12)
        messages = args[2] if len(args) == 3 else kwargs.get("messages")
        active = messages is not None
        if (
            tower.config.loop_num_passes != 2
            or active != bool(phase)
            or index != 6 + offset
        ):
            raise ValueError("Unexpected traversal or native message order")
        layers += 1

    def attention(_module, args, output, *, name):
        if not active or not strength:
            return None
        delta = ink._branch(state, name, args[0], strength)
        return output + delta.to(output.dtype)

    def gate(_module, args, output, *, offset):
        nonlocal gates
        if not active:
            raise ValueError("Unexpected first-pass gate")
        gates += 1
        if not strength:
            return None
        x = args[0]
        return torch.lerp(x.float(), output.float(), blend[offset]).to(x.dtype)

    with ink.configured(model, strength=0, passes=2), ExitStack() as hooks:
        for i in ink.BAND:
            layer = tower.layers[i]
            hooks.enter_context(
                layer.register_forward_pre_hook(
                    partial(enter, index=i), with_kwargs=True
                )
            )
            for target in ("q_proj", "o_proj"):
                host = getattr(layer.self_attn, target).linear
                hooks.enter_context(
                    host.register_forward_hook(
                        partial(attention, name=f"projections.layer_{i}_{target}")
                    )
                )
            for role in ("q", "k", "v", "mlp"):
                gate_module = getattr(layer, role + "_message_gate")
                hooks.enter_context(
                    gate_module.register_forward_hook(partial(gate, offset=i - 6))
                )
        yield
    if not layers or layers % 24 or gates != 2 * layers:
        raise ValueError("Expected complete native two-pass forwards")


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--slider", type=Path, required=True)
    p.add_argument("--strength", type=float, default=0.75)
    p.add_argument("--question", required=True)
    p.add_argument("--options", nargs=4, required=True, metavar=("A", "B", "C", "D"))
    a = p.parse_args()
    import inkling_deloop as ink

    model, tokenizer = ink.load_base(a.base, "cuda:0")
    state = weights(a.slider, "cuda:0")
    with late_only(model, state, a.strength):
        label, _ = ink.answer(model, tokenizer, a.question, a.options)
    print(label, a.options[ink.LETTERS.index(label)])


if __name__ == "__main__":
    main()
