"""Choose frozen Inkling slider strengths on validation data, then confirm on ARC."""

import argparse
import hashlib
from contextlib import ExitStack, contextmanager
from pathlib import Path

import torch
from arc_benchmark import LABELS, encode, repeat_bridges
from replay_arc_checkpoint import PANEL_SHA
from run_empf import guard, heldout_targets, read, runtime

from deloop_inkling.native_inkling import BAND, set_passes, sweep, write_json
from deloop_inkling.train import load_checkpoint

# Integer thousandths keep grid points and immutable measurement keys exact.
COARSE = (0, 125, 250, 375, 500, 625, 750, 875, 1000, 1125, 1250, 1500, 2000)
MODES = ("once", "repeat3")


@contextmanager
def binding(slider, mode, point):
    with ExitStack() as stack:
        if mode == "repeat3":
            stack.enter_context(repeat_bridges(slider, BAND, 3))
        strength = point / 1000.0
        if strength > 1:
            # Same native multiplier location after casting the adapter residual.
            # Extend only this inference context, without changing RAW tensors.
            for projection in slider.projections.values():
                original = projection.scale
                stack.callback(setattr, projection, "scale", original)
                projection.scale = original * strength
            strength = 1.0
        yield strength


def selected(measured):
    rows = list(measured.values())
    return {
        "validation_accuracy": min(
            rows,
            key=lambda row: (
                -row["dev48"]["correct"],
                abs(row["point"] - 1000),
                row["point"],
            ),
        )["point"],
        "latent_mse": min(
            rows,
            key=lambda row: (
                row["latent"]["mean_band_mse"],
                abs(row["point"] - 1000),
                row["point"],
            ),
        )["point"],
    }


@torch.no_grad()
def score(rt, slider, gain, inputs, depth=1):
    set_passes(rt.model, depth)
    answers = []
    with slider.scaled(gain):
        for name, gold, ids, labels in inputs:
            logits = (
                rt.model(input_ids=ids.to(rt.device), use_cache=False, logits_to_keep=1)
                .logits[0, -1, labels]
                .float()
            )
            if not logits.isfinite().all():
                raise FloatingPointError("nonfinite ARC logits")
            chosen = LABELS[logits.argmax().item()]
            answers.append(
                dict(id=name, gold=gold, choice=chosen, logits=logits.tolist())
            )
    return dict(
        correct=sum(x["choice"] == x["gold"] for x in answers),
        total=len(answers),
        items=answers,
    )


def encoded(rt, rows):
    return [
        (
            row["id"],
            LABELS[row["choices"]["label"].index(row["answerKey"])],
            *encode(rt.tokenizer, row),
        )
        for row in rows
    ]


def run(root, step):
    arm = read(root / "owner-selection.json")["winner"]
    directory = root / arm
    checkpoint = directory / f"RAW-{step}.pt"
    prior = read(directory / f"fidelity-{step}.json")
    raw_sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if raw_sha != prior["raw_sha256"]:
        raise ValueError("raw checkpoint and held-out evidence differ")
    dest = directory / f"alpha-search-{step}"
    dest.mkdir(exist_ok=True)
    protocol = dict(
        step=step,
        raw_sha256=raw_sha,
        coarse_thousandths=list(COARSE),
        range=[0, 2],
        refine_offsets_thousandths=[-75, -50, -25, 25, 50, 75],
        refinement="Around each mode's coarse validation-accuracy and latent-MSE optima; clipped to [0,2].",
        validation="ARC validation 48 items",
        latent="mean band MSE on original 16 prompts",
        tie_break="closest to strength 1, then smaller strength",
        selection_panels=["dev48", "latents16"],
        confirmation_panels=["original24", "new96"],
        training_updates=0,
    )
    if (dest / "protocol.json").exists() and read(dest / "protocol.json") != protocol:
        raise ValueError("search protocol changed")
    write_json(dest / "protocol.json", protocol)
    path = root.parent / "inkling-v3-empf-loop-shortcuts" / "panels.json"
    if hashlib.sha256(path.read_bytes()).hexdigest() != PANEL_SHA:
        raise ValueError("ARC panel changed")
    panels = read(path)
    ids = [row["id"] for key in ("dev48", "original24", "new96") for row in panels[key]]
    if len(ids) != 168 or len(set(ids)) != 168:
        raise ValueError("ARC panels overlap")
    rt = runtime()
    slider, meta = load_checkpoint(checkpoint, tower=rt.model.model)
    try:
        if meta["steps"] != step:
            raise ValueError("wrong checkpoint")
        targets = heldout_targets(rt, slider)
        dev = encoded(rt, panels["dev48"])
        evidence = {mode: {} for mode in MODES}

        def measure(mode, point):
            if point in evidence[mode]:
                return
            name = dest / f"validation-{mode}-{point:04}.json"
            if name.exists():
                row = read(name)
                if (
                    row["raw_sha256"] != raw_sha
                    or row["point"] != point
                    or row["mode"] != mode
                ):
                    raise ValueError("incompatible validation cache")
            else:
                guard(rt.device)
                with binding(slider, mode, point) as gain:
                    latent = sweep(rt.model, slider, *targets, strengths=(gain,))[0]
                    latent["strength"] = point / 1000
                    val = score(rt, slider, gain, dev)
                if mode == "once" and point in (0, 250, 500, 750, 1000):
                    original = next(
                        x
                        for x in prior["strength_sweep"]
                        if x["strength"] == point / 1000.0
                    )
                    if abs(latent["mean_band_mse"] - original["mean_band_mse"]) > 1e-6:
                        raise ValueError("stored reference latent MSE failed replay")
                row = dict(
                    mode=mode, point=point, raw_sha256=raw_sha, latent=latent, dev48=val
                )
                write_json(name, row)
                print(
                    f"{mode} strength {point / 1000:g}: dev {val['correct']}/48, latent MSE {latent['mean_band_mse']:.5f}",
                    flush=True,
                )
            evidence[mode][point] = row

        for mode in MODES:
            for point in COARSE:
                measure(mode, point)
            coarse = selected(evidence[mode])
            finer = {
                max(0, min(2000, p + delta))
                for p in coarse.values()
                for delta in protocol["refine_offsets_thousandths"]
            }
            for point in sorted(finer):
                measure(mode, point)
        choices = {mode: selected(evidence[mode]) for mode in MODES}
        frozen = dict(raw_sha256=raw_sha, choices=choices, protocol=protocol)
        frozen_path = dest / "frozen-choices.json"
        if frozen_path.exists() and read(frozen_path) != frozen:
            raise ValueError("different previously frozen strengths")
        write_json(frozen_path, frozen)
        test = {}
        for panel in protocol["confirmation_panels"]:
            inputs = encoded(rt, panels[panel])
            test[panel] = {}
            for key, depth in (("plain_t1", 1), ("teacher_t3", 3)):
                test[panel][key] = score(rt, slider, 0.0, inputs, depth)
            for mode in MODES:
                for point in sorted({1000, *choices[mode].values()}):
                    with binding(slider, mode, point) as gain:
                        test[panel][f"{mode}-{point}"] = score(rt, slider, gain, inputs)
            print(panel, {k: v["correct"] for k, v in test[panel].items()}, flush=True)
        before = read(directory / f"arc-original24-{step}.json")["items"]
        for key, old in (
            ("plain_t1", "plain_t1"),
            ("teacher_t3", "teacher_t3"),
            ("once-1000", "sliders_t1"),
            ("repeat3-1000", "repeat_bridges_t1"),
        ):
            current = test["original24"][key]["items"]
            if any(
                a["id"] != b["id"] or a["choice"] != b["modes"][old]["choice"]
                for a, b in zip(current, before, strict=True)
            ):
                raise ValueError("original panel or strength-one predictions changed")
        summary = {}
        for mode in MODES:
            summary[mode] = {}
            for rule, point in {"reference": 1000, **choices[mode]}.items():
                row = evidence[mode][point]
                key = f"{mode}-{point}"
                summary[mode][rule] = dict(
                    strength=point / 1000,
                    validation48=row["dev48"]["correct"],
                    mean_band_mse=row["latent"]["mean_band_mse"],
                    kl=row["latent"]["kl_to_teacher"],
                    original24=test["original24"][key]["correct"],
                    new96=test["new96"][key]["correct"],
                )
        write_json(
            dest / "result.json", dict(**frozen, summary=summary, test_items=test)
        )
        lines = [
            f"# Inference strength search at update {step:,}",
            "",
            "| Particle bridge | Selection | Strength | ARC validation /48 | Original ARC /24 | Separate ARC /96 | Latent MSE | Logit KL |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for mode, rows in summary.items():
            for rule, row in rows.items():
                lines.append(
                    f"| {mode} | {rule} | {row['strength']:.3f} | {row['validation48']} | {row['original24']} | {row['new96']} | {row['mean_band_mse']:.4f} | {row['kl']:.4f} |"
                )
        lines.extend(
            [
                "",
                "The same immutable RAW was used for all strengths. ARC validation accuracy and the original 16-prompt latent MSE each selected a strength before the test panels were scored. The native slider control covers 0–1. Above 1, the replay temporarily scales the same q/o residual after its native dtype cast; checkpoint weights are unchanged.",
                "",
                f"[All frozen choices, controls, and item predictions]({dest / 'result.json'})",
            ]
        )
        (dest / "RESULTS.md").write_text("\n".join(lines) + "\n")
    finally:
        slider.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--step", type=int, required=True)
    args = parser.parse_args()
    run(args.root, args.step)
