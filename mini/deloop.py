"""Deloop Inkling Mini. Run the full PLoRA adapter or original Inkling."""

import argparse
from pathlib import Path

import inkling_deloop as ink
import torch

import adaptive
import plora


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--base",
        type=Path,
        help="Use an existing verified Inkling v3 folder instead of downloading the base",
    )
    p.add_argument("--device", default="cuda:0")
    modes = p.add_mutually_exclusive_group()
    modes.add_argument(
        "--passes",
        type=int,
        choices=(1, 2, 3),
        help="1 uses full PLoRA (default), 2 uses full PLoRA on pass two, 3 runs original Inkling",
    )
    modes.add_argument(
        "--strengths",
        type=float,
        nargs="+",
        metavar="GAIN",
        help="One gain per pass, e.g. 0 0.75, or 0.5 0.5 0.5",
    )
    modes.add_argument(
        "--adaptive",
        type=int,
        choices=(20, 30),
        help="Escalate close multiple-choice calls. Uses the fixed validation threshold for this percentile.",
    )
    p.add_argument("--question", help="Ask a question with exactly four options")
    p.add_argument("--options", nargs=4, metavar=("A", "B", "C", "D"))
    p.add_argument(
        "--prompt", help="Try a short greedy completion instead of four-way scoring"
    )
    p.add_argument("--max-new-tokens", type=int, default=24)
    args = p.parse_args(argv)
    if (args.question is None) != (args.options is None):
        p.error("--question requires four --options and vice versa")
    if args.prompt is not None and (args.question is not None or args.adaptive):
        p.error("Use --prompt only with a fixed number of passes")
    if not 1 <= args.max_new_tokens <= 128:
        p.error("Use 1 through 128 new tokens for the short example")
    if args.strengths is None:
        args.strengths = {1: [0.5], 2: [0, 0.75], 3: [0, 0, 0]}[args.passes or 1]
    try:
        args.strengths = plora.schedule(args.strengths)
    except ValueError as e:
        p.error(str(e))
    return args


@torch.no_grad()
def main():
    args = parse()
    model, tok = ink.load_base(args.base, args.device)
    state = plora.load_adapter(model) if args.adaptive or any(args.strengths) else None
    question = (
        args.question or "Which instrument should you use to measure water temperature?"
    )
    options = args.options or ["A ruler", "A thermometer", "A balance", "A clock"]
    if args.adaptive:
        r = adaptive.score(
            model,
            state,
            *ink.encode_question(tok, question, options),
            budget=args.adaptive,
        )
        label, logits = r["choice"], r["logits"]
        print(
            "Adaptive, used native fallback", r["rerun"], "decoder blocks", r["blocks"]
        )
    else:
        print("Full PLoRA" if state is not None else "Original")
        print("Pass strengths", *args.strengths)
        context = (
            plora.configured(model, state, args.strengths)
            if state is not None
            else ink.configured(model, passes=len(args.strengths), strength=0)
        )
        with context:
            if args.prompt is not None:
                print(ink.complete(model, tok, args.prompt, args.max_new_tokens))
                return
            label, logits = ink.answer(model, tok, question, options)
    print(f"{label}. {options[ink.LETTERS.index(label)]}")
    print("A–D logits", logits)


if __name__ == "__main__":
    main()
