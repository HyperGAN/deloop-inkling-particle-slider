"""Benchmark one-pass telemetry on frozen RAWs, without creating an optimizer."""

from contextlib import contextmanager
from functools import partial
from pathlib import Path
from statistics import median
from time import perf_counter

import run_empf as runner
import torch
from activation_prefix import FrozenPrefix
from compare_joint2_v20 import require
from continue_memory_screen import verified_raw
from extend_joint2 import ARM
from joint2_diversity import ROOT
from run_anima_joint2 import prepare
from run_joint2_content import protocol
from run_reasoning_screen import digest, frozen_json
from torch.nn import functional as F

from deloop_inkling.joint2_slider import load_joint2_checkpoint
from deloop_inkling.native_inkling import BAND, capture, differences, set_passes, sweep

DEST = ROOT.with_name("inkling-joint2-v21-content-comparison") / "throughput"


def groups(lengths, width):
    if width <= 0 or not lengths or min(lengths) < 1:
        raise ValueError("expected positive group and prompt lengths")
    order = sorted(range(len(lengths)), key=lengths.__getitem__)
    return [order[j : j + width] for j in range(0, len(order), width)]


@contextmanager
def activate(cache, hidden):
    """Use the cached 0–5 result for these rows. The native band still sees a batch."""
    require(
        cache.hidden is None and not torch.is_grad_enabled(),
        "active prefix or enabled gradients",
    )
    cache.hidden = hidden
    try:
        yield
    finally:
        cache.hidden = None


def batch_hidden(model, ids):
    prefix = model.model.layers[0].cache
    require(
        isinstance(prefix, FrozenPrefix) and prefix.handles and prefix.model is model,
        "missing frozen prefix",
    )
    device = ids[0].device
    n = max(x.size(1) for x in ids)
    tokens = torch.cat([F.pad(x, (0, n - x.size(1))) for x in ids])
    states = torch.cat(
        [
            F.pad(prefix.entries[tuple(x[0].tolist())], (0, 0, 0, n - x.size(1)))
            for x in ids
        ]
    ).to(device)
    # Zero padding is strictly on the right. No valid position attends to it.
    # Calling the tower directly bypasses only FrozenPrefix's single-row ID lookup.
    with activate(prefix, states), capture(model) as (exits, counts):
        hidden = model.model(input_ids=tokens, use_cache=False).last_hidden_state
    require(counts == dict.fromkeys(BAND, 1), "expected one native pass")
    return hidden, exits


@torch.no_grad()
def batch_metrics(model, slider, ids, targets, width):
    require(len(ids) == len(targets) > 0, "mismatched diagnostic set")
    set_passes(model, 1)
    lengths = [x.size(1) for x in ids]
    values = [None] * len(ids)
    with slider.scaled(1.0):
        for order in groups(lengths, width):
            h, raw = batch_hidden(model, [ids[j] for j in order])
            for ix, j in enumerate(order):
                end = lengths[j]
                logits = model.logit_softcap(
                    model.lm_head(h[ix : ix + 1, :end]).float()
                )[0]
                states = {layer: v[ix : ix + 1, :end] for layer, v in raw.items()}
                ref = targets[j]
                kl, mses = differences(logits, states, ref)
                cosine = F.cosine_similarity(
                    states[17].float(), ref[1][-1].to(h.device).float(), dim=-1
                ).mean()
                agree = (
                    (logits.argmax(-1) == ref[0].to(h.device).argmax(-1)).float().mean()
                )
                values[j] = torch.cat([torch.stack([kl, cosine, agree]), mses])
                del logits
            del h, raw
    kl, cosine, agreement, *mses = torch.stack(values).cpu().double().mean(0).tolist()
    return {
        "strength": 1.0,
        "kl_to_teacher": kl,
        "band_exit_mse": mses[-1],
        "band_exit_cosine": cosine,
        "argmax_agreement": agreement,
        "mean_band_mse": sum(mses) / len(mses),
        "layer_exit_mse": dict(zip(BAND, mses, strict=True)),
    }


def timed(rt, fn):
    runner.guard(rt.device)
    torch.cuda.synchronize(rt.device)
    start = perf_counter()
    result = fn()
    torch.cuda.synchronize(rt.device)
    return result, perf_counter() - start


def compare(a, b):
    return {
        **{
            k: abs(a[k] - b[k])
            for k in (
                "mean_band_mse",
                "band_exit_cosine",
                "kl_to_teacher",
                "argmax_agreement",
                "band_exit_mse",
            )
        },
        "max_layer_mse_change": max(
            abs(a["layer_exit_mse"][k] - b["layer_exit_mse"][k]) for k in BAND
        ),
    }


@torch.no_grad()
def test():
    import json

    DEST.mkdir(exist_ok=True)
    rt, _, _, _ = prepare(protocol(), checking=False, storage="resident")
    folder = ROOT / ARM
    data = None
    result = {}
    for tick in (896, 112, 448):
        path = verified_raw(folder, tick)
        slider, _meta = load_joint2_checkpoint(path, rt.model.model)
        try:
            if data is None:
                data = runner.heldout_targets(rt, slider)
            ids, targets = data
            rng = torch.cuda.get_rng_state(rt.device)
            reference = runner.read(folder / f"fidelity-{tick}.json")["metrics"]

            def serial(slider=slider, data=data):
                return sweep(rt.model, slider, *data, strengths=(1.0,))[0]

            ref, duration = timed(rt, serial)
            require(
                json.loads(json.dumps(ref)) == reference,
                "serial control missed the saved measurements",
            )
            trials = {1: [duration]}
            errors = {}
            sizes = [2, 4, 8, 16] if tick == 896 else [8, 16]
            for width in sizes:
                row, seconds = timed(
                    rt, partial(batch_metrics, rt.model, slider, ids, targets, width)
                )
                trials[width] = [seconds]
                errors[width] = compare(row, ref)
            if tick == 896:
                for i in range(2):
                    for width in [16, 8, 4, 2, 1] if not i else [1, 2, 4, 8, 16]:
                        row, seconds = timed(
                            rt,
                            serial
                            if width == 1
                            else partial(
                                batch_metrics, rt.model, slider, ids, targets, width
                            ),
                        )
                        trials[width].append(seconds)
                        if width == 1:
                            require(row == ref, "serial replay drifted")
                        else:
                            require(
                                compare(row, ref) == errors[width], "unstable telemetry"
                            )
            require(
                torch.equal(rng, torch.cuda.get_rng_state(rt.device)),
                "diagnostic consumed PG randomness",
            )
            result[str(tick)] = {
                "times": {str(k): v for k, v in trials.items()},
                "seconds": {str(k): median(v) for k, v in trials.items()},
                "drift": {str(k): v for k, v in errors.items()},
                "raw": digest(path),
            }
            print(
                "Verified timed telemetry",
                tick,
                result[str(tick)]["seconds"],
                errors[16],
                flush=True,
            )
        finally:
            slider.close()
    proof = {
        "optimizer_updates": 0,
        "device": torch.cuda.get_device_name(rt.device),
        "shapes": [x.size(1) for x in ids],
        "source": digest(Path(__file__)),
        "no_rng_draws": True,
        "results": result,
        "max_reserved_gib": torch.cuda.max_memory_reserved(rt.device) / 2**30,
    }
    frozen_json(DEST / "timed-telemetry.json", proof)


if __name__ == "__main__":
    test()
