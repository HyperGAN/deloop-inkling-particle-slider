"""Qualify a frozen question-specific option readout for band-only training."""

import argparse
import fcntl
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from statistics import mean

import torch
from experiment_paths import RUN_LOG
from reasoning_cache import centered
from run_empf import guard, read, runtime
from run_reasoning_screen import digest
from run_token_screen import RATE

from deloop_inkling.native_inkling import BAND, MASTER, set_passes, write_json
from deloop_inkling.train import load_checkpoint

LAYERS = (11, 17)
INDICES = tuple(BAND.index(i) for i in LAYERS)


def suffix_gradient(rt, ids, labels):
    set_passes(rt.model, 3)
    counts = dict.fromkeys(LAYERS, 0)
    leaves = {}

    def make_leaf(_module, _args, output, *, layer):
        counts[layer] += 1
        if counts[layer] == 3:
            leaves[layer] = output.detach().requires_grad_(True)
            return leaves[layer]
        return None

    with ExitStack() as hooks:
        for layer in LAYERS:
            host = rt.model.model.layers[layer]
            hooks.enter_context(
                host.register_forward_hook(partial(make_leaf, layer=layer))
            )
        logits = rt.model(input_ids=ids, use_cache=False, logits_to_keep=1).logits
        margins = centered(logits, labels).flatten()
    if counts != dict.fromkeys(LAYERS, 3):
        raise ValueError("the native teacher did not complete its three passes")
    inputs = tuple(leaves[i] for i in LAYERS)
    states = torch.stack([leaf.detach()[0].float() for leaf in inputs], dim=1)
    return margins.detach(), states, readout_matrix(margins, inputs)


def readout_matrix(margins, inputs):
    rows = []
    for index, margin in enumerate(margins):
        grads = torch.autograd.grad(margin, inputs, retain_graph=index < 3)
        rows.append(torch.stack([part[0].float() for part in grads], dim=1).flatten())
    matrix = torch.stack(rows)
    if not torch.isfinite(matrix).all() or not matrix.count_nonzero():
        raise ValueError("the frozen suffix did not produce a usable gradient")
    return matrix


def anchor_neutral(matrix, neutral, target, neutral_logits, target_logits):
    """Fix the directional prediction along the measured plain-to-teacher segment."""
    shift = (neutral - target).flatten()
    scale = shift.dot(shift)
    if scale <= 0:
        raise ValueError("the native loop did not change the readout input")
    difference = neutral_logits - target_logits
    correction = (difference - matrix @ shift).unsqueeze(-1) * (shift / scale)
    adjusted = matrix + correction
    if not torch.allclose(adjusted @ shift, difference, atol=1e-4, rtol=1e-5):
        raise ValueError("the fixed readout did not interpolate both native endpoints")
    return adjusted


def prepare(rt, source):
    manifest = source / "data/teacher-prompts.json"
    cache = source / "data/native-pairs"
    split = read(manifest)
    split_hash = digest(manifest)
    if (
        read(cache / "complete.json")["corpus_sha256"] != split_hash
        or len(split["probe"]) != 32
    ):
        raise ValueError("expected the reserved native pairs")
    records = []
    for index, q in enumerate(split["probe"], start=len(split["train"])):
        guard(rt.device)
        p = torch.load(cache / f"{index:03}.pt", map_location="cpu", weights_only=True)
        if p["question_id"] != q["id"] or "answerKey" in q:
            raise ValueError("wrong unlabeled native pair")
        ids = rt.tensor(p["ids"])
        reference, states, matrix = suffix_gradient(rt, ids, p["labels"])
        if not torch.equal(
            reference, p["target_margins"].flatten().to(rt.device)
        ) or not torch.equal(states, p["target"][:, INDICES].to(rt.device)):
            raise ValueError("the frozen readout changed its teacher inputs or logits")
        neutral = p["neutral"][:, INDICES].float().to(rt.device)
        off = p["neutral_margins"].flatten().to(rt.device)
        records.append(
            {
                "id": q["id"],
                "ids": ids,
                "labels": p["labels"],
                "target": states,
                "reference": reference,
                "matrix": matrix,
                "anchored": anchor_neutral(matrix, neutral, states, off, reference),
            }
        )
        if len(records) % 8 == 0:
            print(f"Captured {len(records)}/32 frozen suffix readouts", flush=True)
    return split_hash, records


@torch.no_grad()
def evaluate(rt, raw, records):
    slider, _ = load_checkpoint(raw, tower=rt.model.model)
    rows = []
    try:
        set_passes(rt.model, 1)
        with slider.scaled(1.0):
            for row in records:
                guard(rt.device)
                states = {}

                def remember(_module, _args, output, *, index, captures):
                    captures[index] = output[0].float()

                with ExitStack() as hooks:
                    for index in LAYERS:
                        host = rt.model.model.layers[index]
                        hooks.enter_context(
                            host.register_forward_hook(
                                partial(remember, index=index, captures=states)
                            )
                        )
                    logits = rt.model(
                        input_ids=row["ids"], use_cache=False, logits_to_keep=1
                    ).logits
                actual = centered(logits, row["labels"]).flatten()
                hidden = torch.stack([states[i] for i in LAYERS], dim=1)
                shift = (hidden - row["target"]).flatten()
                results = {}
                for name in ("matrix", "anchored"):
                    predicted = row["reference"] + row[name] @ shift
                    results[name] = {
                        "rmse": (predicted - actual).square().mean().sqrt().item(),
                        "same_choice": bool(predicted.argmax() == actual.argmax()),
                    }
                rows.append({"id": row["id"], "results": results})
    finally:
        slider.close()
    return rows


def run(source, output):
    rt = runtime()
    split_hash, records = prepare(rt, source)
    summary = {}
    for mode, step in (("decision", 112), ("decision", 448), ("decision-margin", 112)):
        folder = source / f"{mode}--{RATE}"
        raw = folder / f"RAW-{step}.pt"
        sha = digest(raw)
        if read(folder / f"fidelity-{step}.json")["raw_sha256"] != sha:
            raise ValueError("wrong frozen q/o checkpoint")
        key = f"{mode} {step}"
        items = evaluate(rt, raw, records)
        summary[key] = {
            "checkpoint_sha256": sha,
            "items": items,
            **{
                name: {
                    "mean_logit_rmse": mean(
                        row["results"][name]["rmse"] for row in items
                    ),
                    "same_choice": sum(
                        row["results"][name]["same_choice"] for row in items
                    ),
                }
                for name in ("matrix", "anchored")
            },
        }
        print(key, summary[key]["matrix"], summary[key]["anchored"], flush=True)
    write_json(
        output / "suffix-readout.json",
        {
            "weights_sha256": MASTER,
            "corpus_sha256": split_hash,
            "band_inputs": list(LAYERS),
            "questions": len(records),
            "predictions": summary,
        },
    )
    lines = [
        "# Frozen suffix readout from the native loop band",
        "",
        "The four option logits depend on the layer 11 and 17 exits carried into the frozen suffix. I computed the teacher’s derivatives with respect to those states before evaluating any student. The anchored readout also reproduces the measured native one-pass and three-pass logits at its reference points.",
        "",
        "| Frozen student | Teacher-gradient logit RMSE | Choice match /32 | Anchored logit RMSE | Choice match /32 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name, row in summary.items():
        a, b = row["matrix"], row["anchored"]
        lines.append(
            f"| {name} | {a['mean_logit_rmse']:.3f} | {a['same_choice']} | {b['mean_logit_rmse']:.3f} | {b['same_choice']} |"
        )
    lines += [
        "",
        "Choice match compares the readout with the actual frozen student logits. This assay uses unlabeled questions. It freezes the backbone and runs zero optimizer updates.",
        "",
        "[Per-question readout errors](suffix-readout.json)",
    ]
    report = output / "RESULTS.md"
    pending = report.with_suffix(".tmp")
    pending.write_text("\n".join(lines) + "\n")
    pending.replace(report)
    log = RUN_LOG
    heading = "## Inkling frozen suffix option readout"
    with log.open("a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        if heading not in f.read():
            row = summary["decision 448"]
            f.write(
                f"\n{heading}\n\nThe frozen gradient readout reproduced {row['matrix']['same_choice']}/32 actual one-pass checkpoint choices. Anchoring at both native depths reproduced {row['anchored']['same_choice']}/32. [Readout comparison]({report})\n"
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    run(args.source, args.output)
