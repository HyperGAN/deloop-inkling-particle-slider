"""Train matched ParticleGAN arms and freeze the winner by held-out decision-position latent MSE."""

import argparse
import fcntl
import hashlib
import os
from contextlib import nullcontext
from pathlib import Path

import run_empf as runner
import torch
from arc_benchmark import repeat_bridges
from reasoning_cache import centered
from reasoning_teacher import data_for, make_decision_game, records_from_cache
from run_paired_campaign import BUDGET, SCREEN, SEED
from run_token_screen import RATE
from torch.nn import functional as F

from deloop_inkling.native_inkling import BAND, capture, set_passes, write_json
from deloop_inkling.train import load_checkpoint

MODES = ("decision-margin", "decision", "rotating", "decision-recurrent-margin")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frozen_json(path, data):
    if path.exists():
        if runner.read(path) != data:
            raise ValueError(f"frozen evidence differs at {path}")
        return
    write_json(path, data)


def bridge_count(mode):
    return 3 if mode == "decision-recurrent-margin" else 1


def qualify(rt, records, identity, mode, output):
    data = data_for(rt, records[:2], identity, mode)
    set_passes(rt.model, 1)
    native, game = make_decision_game(
        rt, data, mode + "--" + RATE, SEED, "stock", schedule_steps=BUDGET
    )
    try:
        ids, real, condition, target, samples = game._batch("d")
        with torch.no_grad():
            fresh = game._generated(ids, samples)
            off = torch.cat([samples[i].neutral for i in ids.tolist()])
            if not torch.equal(fresh, off) or not torch.equal(real, target):
                raise ValueError(
                    "fresh student or matched teacher differs from native reference"
                )
            if not torch.all(
                game.critic(real, condition) > game.critic(fresh, condition)
            ):
                raise ValueError("critic does not recognize matched teacher pairs")
        stats = game.step()
        ups = [m.lora_up.weight for m in native.slider.projections.values()]
        if len(ups) != 24 or not all(
            torch.isfinite(p).all() and p.count_nonzero() for p in ups
        ):
            raise ValueError("first step failed to train all 24 q/o branches")
        write_json(
            output,
            dict(
                native_identity=True,
                teacher_is_real=True,
                changed_branches=len(ups),
                bridge_iterations=bridge_count(mode),
                g_loss=stats["g_loss"],
            ),
        )
    finally:
        native.slider.close()


@torch.no_grad()
def decision_probe(
    rt, records, raw=None, repeats=1, *, loader=load_checkpoint, attached_slider=None
):
    slider = attached_slider
    owns_slider = raw is not None and slider is None
    if owns_slider:
        slider, _ = loader(raw, tower=rt.model.model)
    try:
        set_passes(rt.model, 1)
        with (
            slider.scaled(1.0) if slider is not None else nullcontext(),
            repeat_bridges(slider, BAND, repeats) if repeats > 1 else nullcontext(),
        ):
            items = []
            for r in records:
                with capture(rt.model) as (states, counts):
                    logits = rt.model(
                        input_ids=rt.tensor(r["ids"]), use_cache=False, logits_to_keep=1
                    ).logits
                if counts != dict.fromkeys(BAND, 1):
                    raise ValueError("probe changed transformer depth")
                live = torch.stack([states[i][0, -1] for i in BAND]).float()
                target = r["target"][-1].to(rt.device).float()
                opt = centered(logits, r["labels"])
                reference = r["target_margins"].to(rt.device)
                if slider is None and (
                    not torch.equal(live, r["neutral"][-1].to(rt.device))
                    or not torch.equal(opt, r["neutral_margins"].to(rt.device))
                ):
                    raise ValueError("cached neutral and live observations disagree")
                items.append(
                    dict(
                        id=r["question_id"],
                        layer_mse=(live - target).square().mean(1).tolist(),
                        option_kl=F.kl_div(
                            opt.log_softmax(-1),
                            reference.softmax(-1),
                            reduction="batchmean",
                        ).item(),
                        agrees=bool(opt.argmax() == reference.argmax()),
                    )
                )
        layers = torch.tensor(
            [v["layer_mse"] for v in items], dtype=torch.float64
        ).mean(0)
        return dict(
            n=len(items),
            mean_band_mse=layers.mean().item(),
            per_layer=dict(zip(map(str, BAND), layers.tolist())),
            teacher_choice_agreement=sum(v["agrees"] for v in items),
            option_kl=sum(v["option_kl"] for v in items) / len(items),
            bridge_iterations=repeats,
            raw_sha256=digest(raw) if raw else None,
            items=items,
        )
    finally:
        if owns_slider:
            slider.close()


def measure(
    rt,
    root,
    key,
    records,
    raw=None,
    repeats=1,
    *,
    loader=load_checkpoint,
    attached_slider=None,
):
    path = root / f"probe-{key}.json"
    if path.exists():
        row = runner.read(path)
        if (
            row["raw_sha256"] != (digest(raw) if raw else None)
            or row["bridge_iterations"] != repeats
            or [v["id"] for v in row["items"]] != [r["question_id"] for r in records]
        ):
            raise ValueError("incompatible probe cache")
        return row
    row = decision_probe(
        rt, records, raw, repeats, loader=loader, attached_slider=attached_slider
    )
    write_json(path, row)
    print(
        key,
        "decision-position MSE",
        row["mean_band_mse"],
        "A–D KL",
        row["option_kl"],
        flush=True,
    )
    return row


def train(rt, root, data, mode, budget):
    name = mode + "--" + RATE
    dest = root / name
    dest.mkdir(exist_ok=True)
    if budget > SCREEN and runner.read(root / "selection.json")["winner"] != mode:
        raise ValueError("only the selected 112-update winner can continue")
    with (dest / ".training.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        runner.train(
            rt,
            data,
            name,
            budget,
            SEED,
            per_update=True,
            schedule_steps=BUDGET,
            game_factory=make_decision_game,
        )
    result = runner.read(dest / f"verification-{budget}.json")
    if result["steps"] != budget or not (
        result["base_frozen"] and result["exact_zero"]
    ):
        raise ValueError("incomplete or unverified checkpoint")
    return dest / f"RAW-{budget}.pt"


def screen_report(root, rows, winner):
    lines = [
        "# Decision-position ParticleGAN screen at 112 updates",
        "",
        "| Configuration | Updates | Decision-position MSE, 32 questions | Teacher choice agreement /32 | Four-option teacher KL |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    arms = [
        ("Plain T1", 0, "plain"),
        ("Generic ParticleGAN", 112, "generic-112"),
        ("Generic ParticleGAN", 1400, "generic-1400"),
    ]
    arms.extend(
        (name, 112, name + "-112")
        for name in sorted(rows, key=lambda k: rows[k]["mean_band_mse"])
    )
    for label, step, key in arms:
        metrics = runner.read(root / f"probe-{key}.json")
        lines.append(
            f"| {label} | {step} | {metrics['mean_band_mse']:.4f} | {metrics['teacher_choice_agreement']} | {metrics['option_kl']:.4f} |"
        )
    lines += [
        "",
        f"The lowest decision-position latent MSE among the four matched arms belonged to {winner}. The probe consists of 32 questions from the official ARC training split, excluded from optimizer updates. Choice agreement and four-option KL are diagnostics against the teacher. All comparisons use strength 1 for active sliders and their trained bridge count.",
    ]
    if (
        rows[winner]["mean_band_mse"]
        >= runner.read(root / "probe-plain.json")["mean_band_mse"]
    ):
        lines.append(
            "\nAll four candidates scored at or above plain T1 on the selection metric. The screen ended at 112 updates for every candidate."
        )
    tmp = root / "SCREEN.tmp"
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(root / "SCREEN.md")


def screen(root, reference, original):
    runner.OUT, runner.PROMPTS = root, original / "data/prompts-448.json"
    if (
        digest(runner.PROMPTS)
        != runner.read(original / "protocol.json")["prompt_sha256"]
    ):
        raise ValueError("generic 16-prompt diagnostic changed")
    protocols = dict(
        seed=SEED,
        rate=RATE,
        modes=list(MODES),
        training_items=448,
        selection_items=32,
        selector="lowest mean native T3 hidden MSE across 32 reserved training-split questions, at the answer position in all 12 band layers, at each candidate's trained bridge count, strength 1; ties by mode name",
        screen_updates=SCREEN,
        schedule_steps=BUDGET,
        selected_extension=448,
        training_uses_gold=False,
        layers=list(BAND),
        score_labels="opened only after the 112-step winner is frozen",
        split_sha256=digest(root / "data/teacher-prompts.json"),
        generic_split_sha256=digest(runner.PROMPTS),
    )
    frozen_json(root / "protocol.json", protocols)
    records, identity = records_from_cache(root)
    if len(records) != 480 or len({r["question_id"] for r in records}) != 480:
        raise ValueError("expected distinct 448 training and 32 reserved questions")
    training, probes = records[:448], records[448:]
    rt = runner.runtime()
    historical = reference / runner.read(reference / "owner-selection.json")["winner"]
    measure(rt, root, "plain", probes)
    for step in (112, 1400):
        raw = historical / f"RAW-{step}.pt"
        if (
            digest(raw)
            != runner.read(historical / f"fidelity-{step}.json")["raw_sha256"]
        ):
            raise ValueError("historical RAW differs from its record")
        measure(rt, root, f"generic-{step}", probes, raw)
    rows = {}
    for mode in MODES:
        qualified = root / f"qualification-{mode}.json"
        if not qualified.exists():
            qualify(rt, training, identity, mode, qualified)
        raw = train(rt, root, data_for(rt, training, identity, mode), mode, SCREEN)
        result = measure(rt, root, mode + "-112", probes, raw, bridge_count(mode))
        rows[mode] = dict(
            raw_sha256=result["raw_sha256"],
            mean_band_mse=result["mean_band_mse"],
            generic16_mse=runner.read(raw.parent / "fidelity-112.json")["metrics"][
                "mean_band_mse"
            ],
        )
    winner = min(rows, key=lambda k: (rows[k]["mean_band_mse"], k))
    frozen_json(
        root / "selection.json",
        dict(winner=winner, candidates=rows, selector=protocols["selector"]),
    )
    screen_report(root, rows, winner)
    plain = runner.read(root / "probe-plain.json")["mean_band_mse"]
    if rows[winner]["mean_band_mse"] >= plain:
        print(
            "No candidate improved on plain T1 at the answer position; preserving all 112-step checkpoints.",
            flush=True,
        )
        return
    raw = train(rt, root, data_for(rt, training, identity, winner), winner, 448)
    for step in (224, 448):
        measure(
            rt,
            root,
            f"{winner}-{step}",
            probes,
            raw.with_name(f"RAW-{step}.pt"),
            bridge_count(winner),
        )
    from reasoning_benchmark import confirm

    confirm(rt, root, historical, raw.parent, winner)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "reference", "original"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in ("0", "1"):
        raise ValueError("explicitly select one shared physical device")
    screen(a.root, a.reference, a.original)
