"""Time the nine primary cells on the same pre-encoded ARC prompts.

One resident set of frozen weights backs two independent module trees. One
runs original Inkling and PLoRA. The other runs an ordinary PEFT model.
The separate accuracy study measures standalone LoRA in a clean process.
"""

import argparse
import copy
import math
from pathlib import Path
from random import Random
from statistics import median
from time import perf_counter

import compare_passes as cp
import inkling_deloop as ink
import plora
import standard_lora as regular
import torch

from study_utils import check, load, record, sha

ORDER_SEED = 18
SAMPLES = 64


def schedule():
    """Balance time trends over nine cyclic rotations, shuffling each block."""
    names = [f"{key}-{d}" for d in cp.DEPTHS for key in cp.COLUMNS]
    rng = Random(ORDER_SEED)
    for i in range(SAMPLES):
        shift = i % len(names)
        if shift == 0:
            rng.shuffle(names)
        yield names[shift:] + names[:shift]


def make_peft(base, receipt):
    state = {id(t): t for t in (*base.parameters(), *base.buffers())}
    other = copy.deepcopy(base, state)
    check(
        not set(base.modules()) & set(other.modules())
        and base.model.config is not other.model.config
        and all(
            p is q for p, q in zip(base.parameters(), other.parameters(), strict=True)
        ),
        "Expected disjoint module trees with shared frozen tensors",
    )
    result = regular.attach(other, expected=receipt["files"])
    check(
        all(
            type(base.get_submodule(k)) is torch.nn.Linear
            and other.get_submodule(k).get_base_layer().weight
            is base.get_submodule(k).weight
            for k in regular.HOSTS
        ),
        "Base and PEFT targets are not isolated",
    )
    return result


def select(base, state, peft, key):
    model, num = key.rsplit("-", 1)
    depth = int(num)
    if model == "original":
        return base, ink.configured(base, passes=depth, strength=0)
    if model == "full-plora":
        return base, plora.configured(base, state, [0.5] * depth)
    check(model == "distilled-lora", "Unknown timing condition")
    return peft, regular.configured(peft, depth)


def digest_times(samples):
    results = {}
    for key in sorted(samples[0]["seconds"]):
        durations = sorted(s["seconds"][key] for s in samples)
        results[key] = {
            "total": sum(durations),
            "median": median(durations),
            "p95": durations[math.ceil(len(durations) * 0.95) - 1],
        }
    return results


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("base", "test", "out"):
        p.add_argument("--" + arg, type=Path, required=True)
    args = p.parse_args()
    check(not args.out.exists(), "Use a fresh timing file")
    evidence = cp.HERE / "evaluation"
    study = load(evidence / "mini/timing.json")["challenge_fixed"]
    ids = [s["id"] for s in study["samples"]]
    check(len(set(ids)) == len(ids) == SAMPLES, "Expected the original timing sample")
    cases, rows, _ = cp.table("pooled", args.test)
    model, tok = ink.load_base(args.base)
    state = plora.load_adapter(model)
    dist = load(cp.DATA / "distillation.json")
    peft = make_peft(model, dist)
    inputs = {
        r["id"]: (r, ink.encode_question(tok, *q[:2]))
        for q, r in zip(cases, rows, strict=True)
        if r["id"] in ids
    }
    check(len(inputs) == SAMPLES, "Missing question")
    device = next(model.parameters()).device

    def run(qid, key):
        row, (tokens, options) = inputs[qid]
        runner, scope = select(model, state, peft, key)
        with scope:
            torch.cuda.synchronize(device)
            start = perf_counter()
            values = ink.last_logits(runner, tokens)[options].tolist()
            torch.cuda.synchronize(device)
            dt = perf_counter() - start
        check(
            ink.LETTERS[values.index(max(values))] == row[key],
            f"Replay differs on {qid} {key}",
        )
        return dt

    order = list(schedule())
    for key in reversed(order[0]):
        run(ids[0], key)
    samples = []
    for i, (qid, settings) in enumerate(zip(ids, order, strict=True), 1):
        times = {k: run(qid, k) for k in settings}
        samples.append({"id": qid, "seconds": times})
        if i % 16 == 0:
            print(i, "/", SAMPLES, flush=True)
    data = {
        "scores_sha256": sha(cp.DATA / "scores.json"),
        "hardware": torch.cuda.get_device_name(device),
        "unit": "seconds",
        "policy": (
            "One warmup per condition. Pre-encoded prompts, synchronized wall time, "
            "including input transfer and A-D score readback. No model loading, "
            "adapter setup, tokenization or file I/O. Native release kernels. "
            "Every question has all nine settings in the recorded order. No exclusions."
        ),
        "order_seed": ORDER_SEED,
        "observations": len(samples) * len(order[0]),
        "times": digest_times(samples),
        "samples": samples,
    }
    record(args.out, data)
    print("PASS", data["observations"], "choices", flush=True)


if __name__ == "__main__":
    main()
