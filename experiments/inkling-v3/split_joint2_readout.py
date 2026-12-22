"""Reproduce the native held-out sweep in two CUDA phases without changing optimization.

Keep only the two inputs required by the suffix and the band diagnostics. All losses
and layer metrics are computed on CUDA. The reader never owns the training graph.
"""

from time import perf_counter

import fast_joint2_metrics as fast
import split_joint2_forward as split
import torch
from capture_native_values import AfterBand
from compare_joint2_v20 import require
from run_empf import guard, read
from screen_joint2_combined import serial_step
from torch.nn import functional as F

from deloop_inkling.native_inkling import BAND, STRENGTHS, capture, set_passes


def measure_at(step):
    if step == 0:
        return (0.0,)
    if step in (112, 448, 840) or step % 200 == 0:
        return STRENGTHS
    return (1.0,)


def prompts(rt, source):
    ids = [
        rt.tokenizer(p, return_tensors="pt").input_ids.to(rt.device)
        for p in read(source)["heldout"]
    ]
    require(len(ids) == 16, "changed held-out data")
    return ids


def batch(cache, ids):
    if len(ids) == 1:
        tokens = ids[0]
        entry = cache.entries[tuple(tokens[0].tolist())]
        require(
            entry.stride() == (entry.size(1) * 2304, 1, entry.size(1)),
            "serial prelude lost its native layout",
        )
        return tokens, entry.to(tokens.device)
    n = max(i.shape[1] for i in ids)
    tokens = torch.cat([F.pad(i, (0, n - i.size(1))) for i in ids])
    states = torch.cat(
        [
            F.pad(cache.entries[tuple(i[0].tolist())], (0, 0, 0, n - i.size(1)))
            for i in ids
        ]
    ).to(tokens.device)
    return tokens, states


@torch.no_grad()
def stop_at_band(rt, samples, depth):
    guard(rt.device)
    model = rt.model
    prefix = model.model.layers[0].cache
    set_passes(model, depth)
    ids, states = batch(prefix, samples)

    def stop(_module, args):
        hidden, blocks = args
        require(
            torch.equal(blocks[:, :, 2], exits[11]) and torch.equal(hidden, exits[17]),
            "incorrect readout layout",
        )
        raise AfterBand

    with (
        fast.activate(prefix, states),
        capture(model) as (exits, counts),
        model.model.layers[18].register_forward_pre_hook(stop),
    ):
        try:
            model.model(input_ids=ids, use_cache=False)
        except AfterBand:
            pass
        else:
            raise ValueError("failed to intercept suffix")
    require(counts == dict.fromkeys(BAND, depth), "wrong depth")
    return exits


def pair(states):
    return tuple(split.to_host(states[k]) for k in (11, 17))


@torch.no_grad()
def teacher(rt, ids):
    rows = []
    for sample in ids:
        states = stop_at_band(rt, [sample], 3)
        rows.append(
            {
                "boundary": pair(states),
                # The native cosine reduction also depends on the original strides.
                "layers": [states[j].cpu() for j in BAND],
            }
        )
    set_passes(rt.model, 1)
    return rows


@torch.no_grad()
def collect(rt, slider, ids, targets, tick):
    device = rt.device
    cpu_before = torch.random.get_rng_state()
    before = torch.cuda.get_rng_state(device)
    start = perf_counter()
    lengths = [x.size(1) for x in ids]
    panels = (
        [[i] for i in range(len(ids))]
        if serial_step(tick)
        else fast.groups(lengths, 16)
    )
    sweeps = []
    for strength in measure_at(tick):
        pairs = []
        metrics = [None] * len(ids)
        with slider.scaled(strength):
            for order in panels:
                states = stop_at_band(rt, [ids[j] for j in order], 1)
                pairs.append(pair(states))
                for i, j in enumerate(order):
                    target = targets[j]["layers"]
                    h = [states[k][i : i + 1, : lengths[j]].float() for k in BAND]
                    m = [
                        F.mse_loss(x, t.to(device).float())
                        for x, t in zip(h, target, strict=True)
                    ]
                    cosine = F.cosine_similarity(
                        h[-1], target[-1].to(device).float(), dim=-1
                    ).mean()
                    metrics[j] = torch.stack([cosine, *m])
        sweeps.append(
            {
                "strength": strength,
                "panels": panels,
                "pairs": pairs,
                "metrics": torch.stack(metrics).cpu(),
            }
        )
    require(
        torch.equal(cpu_before, torch.random.get_rng_state())
        and torch.equal(before, torch.cuda.get_rng_state(device)),
        "measurement drew random numbers",
    )
    return {"step": tick, "sweeps": sweeps, "band_seconds": perf_counter() - start}


@torch.no_grad()
def project(replay, ids, packet):
    guard(replay.rt.device)
    rt = replay.rt
    model = rt.model
    inputs, hidden = batch(replay.prefix, ids)
    with fast.activate(replay.prefix, hidden), replay.use(packet):
        h = model.model(input_ids=inputs, use_cache=False).last_hidden_state
    for i, t in enumerate(ids):
        yield model.logit_softcap(model.lm_head(h[i : i + 1, : t.size(1)]).float())[0]


@torch.no_grad()
def targets(replay, ids, stored):
    return [
        next(project(replay, [q], t["boundary"])).cpu()
        for q, t in zip(ids, stored, strict=True)
    ]


@torch.no_grad()
def replay_metrics(replay, ids, targets, packet):
    start = perf_counter()
    tick = packet["step"]
    results = []
    require(
        [v["strength"] for v in packet["sweeps"]] == list(measure_at(tick)),
        "changed strengths",
    )
    for data in packet["sweeps"]:
        vals = [None] * len(ids)
        for order, item in zip(data["panels"], data["pairs"], strict=True):
            outputs = project(replay, [ids[j] for j in order], item)
            for j, logits in zip(order, outputs, strict=True):
                require(vals[j] is None, "repeated prompt")
                target = targets[j].to(logits.device)
                kl = F.kl_div(
                    logits.log_softmax(-1), target.softmax(-1), reduction="batchmean"
                )
                agree = (logits.argmax(-1) == target.argmax(-1)).float().mean()
                vals[j] = torch.stack((kl, agree))
                del logits, target
        values = torch.stack(vals).cpu()
        layer_metrics = data["metrics"]
        require(
            torch.isfinite(values).all() and torch.isfinite(layer_metrics).all(),
            "non-finite measurement",
        )
        kl, agreement = values.double().mean(0).tolist()
        cosine, *mses = layer_metrics.double().mean(0).tolist()
        row = {
            "strength": data["strength"],
            "kl_to_teacher": kl,
            "band_exit_mse": mses[-1],
            "band_exit_cosine": cosine,
            "argmax_agreement": agreement,
            "mean_band_mse": sum(mses) / len(mses),
            "layer_exit_mse": {str(k): v for k, v in zip(BAND, mses, strict=True)},
        }
        if not serial_step(tick):
            row.update(
                diagnostic_batch_size=16,
                diagnostic_seconds=packet["band_seconds"] + perf_counter() - start,
            )
        results.append(row)
    return results
