"""Run the Inkling Joint2 addendum. One strength per native loop traversal.

The default uses two passes and reads only separate-896-late.safetensors.
For one pass at half strength use --strengths 0.5. See ADDENDUM.md.
"""

import argparse
import json
from contextlib import ExitStack, contextmanager
from functools import partial
from math import sqrt
from pathlib import Path

import inkling_deloop as ink
import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parent
SPEC = json.loads((ROOT / "two_pass.json").read_text())
NEW = "separate-896"
FILES = {
    "late": "a6ef6213f7832a2b6efec26b9356677be328d656d846142b89d9c1e8c70091d2",
    "heads": "f4e8b683457f72bcbdc1d4fa3ba61dcc8cd2779362a35a0f4c1bae47597ec849",
}


def schedule(adapter=NEW, strengths=None):
    """A single number requests ordinary one-pass inference."""
    if adapter not in (NEW, "896", "1792"):
        raise ValueError("Unknown adapter")
    if strengths is None:
        strengths = SPEC["default_strengths"][adapter]
    if not isinstance(strengths, (list, tuple)) or len(strengths) not in (1, 2):
        raise ValueError("Supply one or two strengths")
    maximum = 1.5 if len(strengths) == 1 else 1.0
    if any(type(v) not in (int, float) or not 0 <= v <= maximum for v in strengths):
        raise ValueError(f"Expected finite strengths in [0, {maximum}]")
    return tuple(map(float, strengths))


def read_state(adapter, device, first):
    if adapter != NEW:
        return ink.read_adapter(adapter, device)
    if SPEC["master_sha256"] != ink.SPEC["base_sha256"][ink.SHARD]:
        raise ValueError("The addendum requires the pinned Inkling v3 base")
    state = {}
    for part in ("late", "heads") if first else ("late",):
        name = f"{NEW}-{part}.safetensors"
        meta = SPEC["files"][part]
        path = ink.checked(ROOT / name, FILES[part])
        section = load_file(path, device=str(device))
        if (
            meta["sha256"] != FILES[part]
            or meta["filename"] != name
            or len(section) != meta["tensors"]
            or sum(v.numel() for v in section.values()) != meta["elements"]
            or any(v.dtype != torch.float32 for v in section.values())
            or state.keys() & section.keys()
        ):
            raise ValueError(f"Invalid {name}")
        state.update(section)
    return state


def _history(state, hidden, strength):
    """The new layer-11 head has its own projection and shares the particle mixer."""
    x = hidden.float()
    basis = state[ink.MEMORY + ".history_basis"]
    update = ink._branch(state, ink.MEMORY + ".history", x, strength)
    coords, discard = update.split((128, 1), dim=-1)
    outside = x - (x @ basis) @ basis.T
    scale = (x.square().mean(-1, keepdim=True) + 1e-6).sqrt()
    correction = (coords @ basis.T) * (scale * sqrt(x.shape[-1]))
    return (x + correction - discard.tanh() * outside).to(hidden.dtype)


@contextmanager
def configured(model, adapter=NEW, strengths=None):
    """Scope hooks to complete forwards on a frozen tower. Use with torch.no_grad()."""
    if torch.is_grad_enabled():
        raise ValueError("Use torch.no_grad() for inference")
    values = schedule(adapter, strengths)
    depth = len(values)
    first, second = values[0], values[-1] if depth == 2 else 0.0
    if not any(values) or (depth == 1 and adapter != NEW):
        with ink.configured(model, adapter=adapter, passes=depth, strength=first):
            yield
        return

    tower = model.model
    state = read_state(adapter, next(tower.parameters()).device, first)
    gains = state[ink.MEMORY + ".message_gains"].tanh()
    blends = (
        first * gains,
        gains if second == 1 else torch.lerp(torch.ones_like(gains), gains, second),
    )
    calls = gates = 0
    phase = None
    pair = None

    def enter(_layer, args, kwargs, *, index):
        nonlocal phase, pair, calls
        phase, offset = divmod(calls % (12 * depth), 12)
        native = args[2] if len(args) == 3 else kwargs.get("messages")
        if (
            tower.config.loop_num_passes != depth
            or index != offset + 6
            or (native is not None) != bool(phase)
        ):
            raise ValueError("Unexpected native message or traversal order")
        calls += 1
        if phase or not first:
            pair = None
            return None
        if index == 6:
            hidden, blocks = args
            h11 = _history(state, hidden, first) if adapter == NEW else hidden
            # Keep the same block-history layout as Inkling's native slice.
            history = torch.cat(
                (blocks, hidden.unsqueeze(-2), h11.unsqueeze(-2)), dim=-2
            )
            pair = history[..., -1:, :], ink._predict_memory(state, hidden, first)
        return args, {**kwargs, "messages": tower.message_input(*pair, offset)}

    def attention(_module, args, result, *, key):
        if not values[phase]:
            return None
        delta = ink._branch(state, key, args[0], values[phase])
        return result + delta.to(result.dtype)

    def gate(_module, args, result, *, offset):
        nonlocal gates
        gates += 1
        if phase and not second:
            return None
        x = args[0]
        return torch.lerp(x.float(), result.float(), blends[phase][offset]).to(x.dtype)

    with ink.configured(model, strength=0, passes=depth), ExitStack() as hooks:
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
                        partial(attention, key=f"projections.layer_{i}_{target}")
                    )
                )
            for role in ("q", "k", "v", "mlp"):
                module = getattr(layer, role + "_message_gate")
                hooks.enter_context(
                    module.register_forward_hook(partial(gate, offset=i - 6))
                )
        yield
    n, remainder = divmod(calls, 12 * depth)
    if not n or remainder or gates != 48 * n * (depth - 1 + bool(first)):
        raise ValueError("Expected complete native Inkling forwards")


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", default=NEW, choices=(NEW, "896", "1792"))
    parser.add_argument(
        "--strengths",
        type=float,
        nargs="+",
        metavar="ALPHA",
        help="One number for one pass or two numbers for two passes",
    )
    parser.add_argument(
        "--base", type=Path, help="Existing v3 folder. Omit for the pinned download."
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--question")
    parser.add_argument("--options", nargs=4, metavar=("A", "B", "C", "D"))
    args = parser.parse_args()
    if (args.question is None) != (args.options is None):
        parser.error("Supply both --question and --options")
    try:
        values = schedule(args.adapter, args.strengths)
    except ValueError as err:
        parser.error(str(err))
    model, tokenizer = ink.load_base(args.base, args.device)
    question = (
        args.question or "Which instrument should you use to measure water temperature?"
    )
    options = args.options or ["A ruler", "A thermometer", "A balance", "A clock"]
    with configured(model, args.adapter, values):
        label, scores = ink.answer(model, tokenizer, question, options)
    print(f"{args.adapter}, pass strengths", *values)
    print(f"{label}. {options[ink.LETTERS.index(label)]}")
    print("A–D logits", scores)


if __name__ == "__main__":
    main()
