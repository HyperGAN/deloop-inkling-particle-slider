"""Deloop Inkling Mini. Run Inkling with no adapter, full or attention-only PLoRA, or standard LoRA."""

import argparse
from pathlib import Path

import inkling_deloop as ink
import torch


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--base",
        type=Path,
        help="Use an existing verified Inkling v3 folder instead of downloading the base",
    )
    p.add_argument("--device", default="cuda:0")
    method = p.add_mutually_exclusive_group()
    method.add_argument(
        "--original", action="store_true", help="Original Inkling without an adapter"
    )
    method.add_argument(
        "--plora",
        action="store_true",
        help="Full particle adapter at 0.5 on every pass",
    )
    method.add_argument(
        "--attention-only",
        action="store_true",
        help="PLoRA at 0.5 with the learned feedback path disabled",
    )
    method.add_argument(
        "--lora",
        nargs="?",
        type=Path,
        const=Path(__file__).resolve().parent / "standard-lora",
        metavar="DIRECTORY",
        help="Use the distilled PEFT LoRA at strength 1 for each pass, without PLoRA",
    )
    modes = p.add_mutually_exclusive_group()
    modes.add_argument(
        "--passes",
        type=int,
        choices=(1, 2, 3),
        help="Number of native passes (default 1). Without a model flag, 1 uses PLoRA, 2 uses PLoRA only on pass two and 3 runs original Inkling",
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
    if args.original or args.plora or args.attention_only or args.lora is not None:
        if args.adaptive is not None or args.strengths is not None:
            p.error(
                "Use --passes with a model flag. Custom schedules and fallback select PLoRA directly."
            )
        gain = 0.0 if args.original else (1.0 if args.lora is not None else 0.5)
        args.strengths = (gain,) * (args.passes or 1)
        return args
    import plora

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
    state = None
    if args.lora is not None:
        import json

        import standard_lora

        manifest = (
            Path(__file__).resolve().parent
            / "evaluation/standard_lora/distillation.json"
        )
        files = json.loads(manifest.read_text())["files"]
        model = standard_lora.attach(model, args.lora, expected=files)
    elif args.adaptive or any(args.strengths):
        import plora

        state = plora.load_adapter(model)
    question = (
        args.question or "Which instrument should you use to measure water temperature?"
    )
    options = args.options or ["A ruler", "A thermometer", "A balance", "A clock"]
    if args.adaptive:
        import adaptive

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
        if args.lora is not None:
            print("Distilled LoRA")
            context = standard_lora.configured(model, len(args.strengths))
        elif args.attention_only:
            import attention_only

            print("Attention-only PLoRA")
            context = attention_only.configured(model, state, args.strengths)
        elif state is not None:
            print("Full PLoRA")
            context = plora.configured(model, state, args.strengths)
        else:
            print("Original")
            context = ink.configured(model, passes=len(args.strengths), strength=0)
        print("Pass strengths", *args.strengths)
        with context:
            if args.prompt is not None:
                print(ink.complete(model, tok, args.prompt, args.max_new_tokens))
                return
            label, logits = ink.answer(model, tok, question, options)
    print(f"{label}. {options[ink.LETTERS.index(label)]}")
    print("A–D logits", logits)


if __name__ == "__main__":
    main()
