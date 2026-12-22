"""Answer one four-choice prompt with a calibrated fallback to native Inkling.

Put the verified Joint2 addendum on PYTHONPATH. All intermediate tensors are
scoped to one example. No teacher, stored questions or gold answers are loaded.
"""

import argparse
import math
from contextlib import ExitStack
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

import inkling_deloop as ink
import torch

import late_controller as late

# Calibration uses the first model's A-D logit gaps on 247 validation questions.
# These percentiles are calibration targets, not guaranteed traffic fractions.
CUTS = {
    5: 0.8907279968261719,
    10: 2.0850276947021484,
    20: 4.249967575073242,
    30: 5.299924850463867,
}


def decide(logits, budget=20):
    if (
        budget not in CUTS
        or len(logits) != 4
        or not all(math.isfinite(x) for x in logits)
    ):
        raise ValueError("Expected a calibrated budget and four finite scores")
    first, second, *_ = sorted(logits, reverse=True)
    gap = first - second
    return gap, gap <= CUTS[budget]


@dataclass
class Prefix:
    """Retain only native, prompt-local inputs needed to replay passes 2 and 3."""

    initial: tuple | None = None
    history: tuple | None = None
    arguments: dict = field(default_factory=dict)

    def capture_layer(self, _module, args, kwargs, *, idx):
        if kwargs.get("cache") is not None:
            raise ValueError("Prefix reuse requires an uncached full prompt")
        if idx == 6 and len(args) == 2:
            self.initial = args
        if idx >= 18 or len(args) == 3:
            if idx in self.arguments:
                raise ValueError("Unexpected repeated traversal")
            self.arguments[idx] = dict(kwargs)

    def capture_messages(self, _module, args):
        block, hidden, offset = args
        if offset == 0:
            if self.history is not None:
                raise ValueError("Expected just the first-pass messages")
            self.history = (block, hidden)

    def listen(self, tower, stack):
        stack.enter_context(
            tower.message_input.register_forward_pre_hook(self.capture_messages)
        )
        for idx in range(6, 24):
            stack.enter_context(
                tower.layers[idx].register_forward_pre_hook(
                    partial(self.capture_layer, idx=idx), with_kwargs=True
                )
            )

    def finish_native(self, model):
        tower = model.model
        if (
            torch.is_grad_enabled()
            or model.training
            or tower.config.loop_num_passes != 3
            or getattr(tower, "_joint2_active", False)
            or self.initial is None
            or self.history is None
            or set(self.arguments) != set(range(6, 24))
        ):
            raise ValueError(
                "Expected a clean native tower and a complete two-pass probe"
            )
        # The adapted pass changed both attention and message gains. Recompute
        # native pass 2 before pass 3. Reusing the adapted history would differ.
        prior = self.history
        skip = self.initial[1].shape[-2] + 1
        for turn in (1, 2):
            hidden, blocks = self.initial
            for idx in ink.BAND:
                args = self.arguments[idx].copy()
                if args["cache_offset"] != 18:
                    raise ValueError("Unexpected native second-pass offset")
                args["cache_offset"] += (turn - 1) * 12
                messages = tower.message_input(*prior, idx - 6)
                hidden, blocks = advance(
                    tower.layers[idx], hidden, blocks, args, messages
                )
            prior = (blocks[..., skip:, :], hidden)
        for idx in range(18, 24):
            hidden, blocks = advance(
                tower.layers[idx], hidden, blocks, self.arguments[idx]
            )
        output = tower.final_input(blocks, hidden)[0]
        output = tower.norm(output).to(self.initial[0].dtype)
        return model.logit_softcap(model.lm_head(output[:, -1:, :]).float())[0, -1]


def advance(layer, hidden, blocks, kwargs, *messages):
    y = layer(hidden, blocks, *messages, **kwargs)
    if layer.is_block_boundary:
        blocks = torch.cat([blocks.to(hidden.device), hidden.unsqueeze(-2)], dim=-2)
    return y, blocks


def load(model):
    return late.weights(
        ink.ROOT / "separate-896-late.safetensors", next(model.parameters()).device
    )


@torch.no_grad()
def score(model, state, ids, letters, budget=20):
    """Use a single loaded tower, with no references surviving the current call."""
    if model.model.config.loop_num_passes != 3 or model.training:
        raise ValueError("Use the frozen, unmodified three-pass model")
    prefix = Prefix()
    with ExitStack() as stack:
        prefix.listen(model.model, stack)
        stack.enter_context(late.late_only(model, state, strength=0.75))
        first = ink.last_logits(model, ids)[letters].tolist()
    gap, rerun = decide(first, budget)
    scores = prefix.finish_native(model)[letters].tolist() if rerun else first
    if not all(math.isfinite(x) for x in scores):
        raise ValueError("Nonfinite native option score")
    return {
        "first": first,
        "gap": gap,
        "rerun": rerun,
        "choice": ink.LETTERS[scores.index(max(scores))],
        "logits": scores,
        "blocks": 66 if rerun else 36,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--budget", default=20, type=int, choices=tuple(CUTS))
    p.add_argument("--question", required=True)
    p.add_argument("--options", nargs=4, required=True)
    args = p.parse_args()
    model, tok = ink.load_base(args.base, args.device)
    info = score(
        model,
        load(model),
        *ink.encode_question(tok, args.question, args.options),
        budget=args.budget,
    )
    print(info["choice"], args.options[ink.LETTERS.index(info["choice"])])
    print(
        "Top-two gap",
        info["gap"],
        "native fallback",
        info["rerun"],
        "decoder blocks",
        info["blocks"],
    )


if __name__ == "__main__":
    main()
