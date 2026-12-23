"""Capture Joint2's routed bottleneck on the full one-pass PLoRA.

The task produces one answer token, so each training question supplies one
prefill call to each projection. No teacher cache, answer keys or test inputs
enter the fit. See Particle Sliders' text_distill._collect.
"""

import argparse
from contextlib import ExitStack
from pathlib import Path
from time import monotonic

import evaluate_mini as ev
import inkling_deloop as ink
import plora
import torch
from safetensors.torch import save_file
from torch.nn import functional as F

from study_utils import (
    CALIBRATION_SHA,
    RIDGE,
    ROWS,
    STRENGTH,
    TARGETS,
    TRAIN_SHA,
    check,
    column,
    load,
    ordered,
    questions,
    record,
    sha,
    stem,
)

SHARD = 16


def bottleneck(state, name, x):
    h = F.linear(x, state[name + ".down.weight"])
    query = ink._mlp(state, name + ".router", h)
    bank = state["particles"]
    w = (query @ bank.T / bank.shape[1] ** 0.5).softmax(-1)
    routed = ink._mlp(state, "net.net", torch.cat((h, w @ bank), dim=-1))
    # The teacher strength and the original alpha/rank are absorbed into A.
    return routed * STRENGTH * (8.0 / 16.0)


def observe(model, state, tokens, verify=False):
    seen = {}

    def capture(name):
        def hook(module, args, result):
            check(name not in seen, "Unexpected extra traversal")
            x = args[0].detach().flatten(end_dim=-2)
            check(
                x.size(0) >= ROWS and x.dtype == torch.bfloat16,
                "Expected >=16 BF16 tokens",
            )
            idx = torch.arange(ROWS, device=x.device) * len(x) // ROWS
            sample = x.index_select(0, idx)
            y = bottleneck(state, name, sample.float())
            if verify:
                expected = ink._branch(state, name, sample, STRENGTH)
                check(
                    torch.equal(F.linear(y, state[name + ".up.weight"]), expected),
                    f"Delta mismatch at {name}",
                )
            seen[name] = (sample, y)

        return hook

    with plora.configured(model, state, [STRENGTH]) as stats, ExitStack() as stack:
        for name, path in TARGETS.items():
            stack.enter_context(
                model.get_submodule(path).register_forward_hook(capture(name))
            )
        logits = ink.last_logits(model, tokens)
    check(
        set(seen) == set(TARGETS)
        and stats
        == {"layers": 12, "gates": 48, "predictions": 1, "native": 0, "q_o": 24},
        "The full adapter must run once, including the feedback predictors and gates",
    )
    return seen, logits


def gather(model, state, tok, rows, where):
    where.mkdir(exist_ok=True)
    start = monotonic()
    for i in range(0, len(rows), SHARD):
        section = rows[i : i + SHARD]
        out = where / f"{i:04d}.safetensors"
        receipt = out.with_suffix(".json")
        ids = [r[0] for r in section]
        if receipt.exists():
            check(
                load(receipt) == {"ids": ids, "sha256": sha(out)},
                "Inconsistent saved activations",
            )
            continue
        samples = []
        for j, (_, q, answers) in enumerate(section):
            tokens, _ = ink.encode_question(tok, q, answers)
            signals, logits = observe(model, state, tokens, i + j == 0)
            samples.append(signals)
        check(torch.isfinite(logits).all().item(), "Non-finite source logits")
        tensors = {
            f"{name}.{part}": torch.stack([case[name][idx] for case in samples]).cpu()
            for name in TARGETS
            for idx, part in enumerate(("x", "y"))
        }
        tmp = out.with_suffix(".partial")
        save_file(tensors, tmp)
        tmp.replace(out)
        record(receipt, {"ids": ids, "sha256": sha(out)})
        n = i + len(section)
        if n == SHARD or 4 * n % len(rows) == 0:
            print(
                where.name,
                n,
                "/",
                len(rows),
                round(monotonic() - start, 2),
                "s",
                flush=True,
            )


def data(args):
    ids = args.evidence / "standard_lora/calibration_ids.json"
    check(sha(ids) == CALIBRATION_SHA, "Calibration ID list changed")
    train = questions(args.train, load(ids), TRAIN_SHA)
    challenge = ink.SPEC["arc_sha256"]
    others = {
        k: questions(file, column(args.evidence / "mini" / (k + ".csv")), digest)
        for k, file, digest in (
            ("validation", args.validation, challenge["validation"]),
            ("pooled", args.test, challenge["test"]),
            ("easy", args.easy, ev.EASY_SHA),
        )
    }
    check(
        list(map(len, [train, *others.values()])) == [896, 247, 942, 256],
        "Wrong panels",
    )
    for key in [lambda r: r[0], lambda r: stem(r[1])]:
        a = {key(r) for r in train}
        check(
            len(a) == 896
            and not a.intersection(key(r) for group in others.values() for r in group),
            "Calibration set overlaps evaluation",
        )
    # Validation captures are only used for reconstruction diagnostics.
    return train, others["validation"][:32]


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for a in ("base", "train", "validation", "test", "easy", "evidence", "out"):
        parser.add_argument("--" + a, type=Path, required=True)
    args = parser.parse_args()
    train, held = data(args)
    args.out.mkdir(parents=True, exist_ok=True)
    record(
        args.out / "recipe.json",
        {
            "source_adapter": plora.DIGEST,
            "source_base": ink.SPEC["base_sha256"][ink.SHARD],
            "strength": STRENGTH,
            "ridge": RIDGE,
            "rows_per_call": ROWS,
            "calibration": CALIBRATION_SHA,
            "validation_ids": [q[0] for q in held],
            "targets": TARGETS,
            "capture": sha(__file__),
            "utils": sha(Path(__file__).with_name("study_utils.py")),
            "validation_role": "diagnostic only",
        },
    )
    model, tok = ink.load_base(args.base)
    state = plora.load_adapter(model)
    prompts = [
        ink.encode_question(tok, q, choices)[0] for _, q, choices in [train[0], held[0]]
    ]
    reference = [observe(model, state, ids, True)[1] for ids in prompts]
    with ordered(model):
        for ids, expected in zip(prompts, reference, strict=True):
            check(
                torch.equal(observe(model, state, ids)[1], expected),
                "Ordered dispatch changed scores",
            )
        print(
            "Verified native full PLoRA and optimized dispatch, starting calibration",
            flush=True,
        )
        gather(model, state, tok, train, args.out / "train")
        gather(model, state, tok, held, args.out / "validation")
    print("PASS", len(train), len(held), flush=True)


if __name__ == "__main__":
    main()
