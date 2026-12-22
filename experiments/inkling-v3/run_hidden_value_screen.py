"""Test the learned value path with the leading hidden-state discriminator."""

import argparse
import fcntl
import os
from pathlib import Path

import run_empf as runner
import torch
from attention_message_slider import (
    AttentionMessageResponse,
    load_attention_message_checkpoint,
)
from empf_band import BandPairs
from empf_rates import factors, rate_options
from empf_teacher_critic import TeacherPairCritic, TeacherPairGame
from empf_tokens import live_positions
from experiment_paths import RUN_LOG
from inkling2_sliders.slider import _initialize
from particle_sliders.field_critic import seed_initialization_rng
from particlegan import get_recipe
from reasoning_teacher import DecisionCorpus, to_device
from run_attention_message_screen import prepare
from run_paired_campaign import BUDGET, SCREEN, SEED
from run_reasoning_screen import digest, frozen_json, measure
from run_token_screen import RATE

from deloop_inkling.native_inkling import BAND, set_passes, write_json

ARM = "query-output-value-hidden--" + RATE


class AttentionHiddenResponse(AttentionMessageResponse):
    def __init__(self, rt, entries):
        super().__init__(rt, ("v",))
        self.entries = entries
        self.mode = "decision"
        self.with_margins = False
        self.optimizer_blocks = BAND

    def generated(self, prepared):
        entry = to_device(self.entries[prepared.row.neutral_ids], self.runtime.device)
        with self.network.scaled(prepared.row.scale):
            return live_positions(self.runtime, entry, prepared.indices)


def make_hidden_game(rt, data, arm, seed, critic_kind, *, schedule_steps):
    if arm != ARM or data.rows.mode != "decision" or critic_kind != "stock":
        raise ValueError("expected the matched hidden-state answer-position experiment")
    recipe = get_recipe("empf", batch_size=2, total_steps=schedule_steps)
    seed_initialization_rng(seed, [rt.device.index])
    native = AttentionHiddenResponse(rt, data.entries)
    try:
        critic = TeacherPairCritic().to(rt.device)
        native.initialization = _initialize(
            native, critic, seed, "inkling-v3-deloop-band-empf-common-start"
        )
        game = TeacherPairGame(
            native,
            data.rows,
            critic,
            conditions=None,
            particles=native.particles,
            preset="empf",
            optimizer_dense_profile="recipe",
            response_domain="continuous_vector",
            penalty_input_domain="continuous",
            total_steps=schedule_steps,
            seed=seed,
            batch_size=2,
            recipe_overrides=rate_options(recipe, factors(RATE)),
        )
        if game.recipe.ema_decay != 0 or game.prior.z is not native.particles:
            raise ValueError("unexpected bank or EMA")
        return native, game
    except BaseException:
        native.slider.close()
        raise


def qualify(rt, data, control, output):
    set_passes(rt.model, 1)
    expected = runner.read(control / "initial.json")
    native, game = make_hidden_game(rt, data, ARM, SEED, "stock", schedule_steps=BUDGET)
    try:
        params = native.slider.state_dict()
        common = {name: v for name, v in params.items() if "_v_proj." not in name}
        if (
            runner.render_hash(common) != expected["slider"]
            or runner.render_hash(game.critic.state_dict()) != expected["critic"]
        ):
            raise ValueError(
                "q/o, bank or discriminator initialization differs from control"
            )
        ids, real, condition, target, samples = game._batch("d")
        with torch.no_grad():
            fresh = game._generated(ids, samples)
        neutral = torch.cat([samples[i].neutral for i in ids.tolist()])
        if not torch.equal(fresh, neutral) or not torch.equal(real, target):
            raise ValueError("frozen student or teacher states changed")
        stats = game.step()
        ups = [p.lora_up.weight for p in native.slider.projections.values()]
        if len(ups) != 36 or not all(
            torch.isfinite(p).all() and p.count_nonzero() for p in ups
        ):
            raise ValueError("hidden-state gradients did not update all 36 projections")
        write_json(
            output,
            dict(
                matched_common_initialization=True,
                exact_native_response=True,
                changed_up_projections=len(ups),
                isolated_qualification_updates=1,
                g_loss=stats["g_loss"],
            ),
        )
    finally:
        native.slider.close()


def compare(root, source, values, control, checkpoint, probe):
    names = (
        ("q/o, hidden states", source / "probe-decision-112.json", control),
        ("q/o/v, hidden states", root / "probe-112.json", checkpoint.parent),
        (
            "q/o, hidden states and option logits",
            source / "probe-decision-margin-112.json",
            source / ("decision-margin--" + RATE),
        ),
        (
            "q/o/v, hidden states and option logits",
            values / "probe-query-output-value-112.json",
            values / ("query-output-value--" + RATE),
        ),
    )
    lines = [
        "# Matched value-projection test with the hidden-state discriminator",
        "",
        "| Frozen configuration at 112 | Answer-position MSE | Teacher agreement /32 | Original 16-prompt MSE |",
        "| --- | ---: | ---: | ---: |",
    ]
    for label, p, folder in names:
        row = runner.read(p)
        generic = runner.read(folder / "fidelity-112.json")["metrics"]["mean_band_mse"]
        lines.append(
            f"| {label} | {row['mean_band_mse']:.4f} | {row['teacher_choice_agreement']} | {generic:.4f} |"
        )
    previous = runner.read(source / "probe-decision-112.json")
    delta = probe["mean_band_mse"] - previous["mean_band_mse"]
    lines += [
        "",
        f"Adding native values to the hidden-state arm changed answer-position MSE by {delta:+.4f}. The optimizer evaluated only layers 6–17. The held-out latent and logits measurements used the native suffix. Each comparison used 112 ParticleGAN 0.12.0 updates, the same seed and rates, and the same 448 unlabeled questions and 32 held-out probes.",
        "",
        f"[Frozen RAW checkpoint]({checkpoint}) · [Per-question evidence](probe-112.json)",
    ]
    report = root / "RESULTS.md"
    temp = report.with_suffix(".tmp")
    temp.write_text("\n".join(lines) + "\n")
    temp.replace(report)
    log = RUN_LOG
    heading = "## Inkling value projections with hidden-state supervision"
    with log.open("a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        if heading not in f.read():
            f.write(
                f"\n{heading}\n\nAt 112 updates, adding native values to the hidden-state discriminator changed decision-position MSE from {previous['mean_band_mse']:.5f} to {probe['mean_band_mse']:.5f}. [Matched four-way result]({report})\n"
            )


def run(root, source, values, original, *, qualify_only):
    root.mkdir(exist_ok=True)
    control = source / ("decision--" + RATE)
    frozen_json(
        root / "protocol.json",
        dict(
            comparison="same q/o initialization, add V only; hidden-state answer-position discriminator",
            screen_updates=SCREEN,
            schedule_steps=BUDGET,
            seed=SEED,
            rates=RATE,
            source_corpus_sha256=digest(source / "data/teacher-prompts.json"),
            prefix_qualification_sha256=digest(values / "prefix-qualification.json"),
            matched_control_sha256=digest(control / "RAW-112.pt"),
        ),
    )
    rt, records, margin_data, _ = prepare(values, source, original, screen_only=True)
    runner.OUT = root
    training = records[:448]
    data = BandPairs(
        {v["row"].neutral_ids: v["entry"] for v in training},
        DecisionCorpus(training, margin_data.rows.digest, "decision", rt.device),
        None,
    )
    qualified = root / "qualification.json"
    if not qualified.exists():
        qualify(rt, data, control, qualified)
    if qualify_only:
        return
    folder = root / ARM
    folder.mkdir(exist_ok=True)
    with (folder / ".training.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not (folder / "verification-112.json").exists():
            runner.train(
                rt,
                data,
                ARM,
                SCREEN,
                SEED,
                per_update=True,
                schedule_steps=BUDGET,
                game_factory=make_hidden_game,
            )
    verification = runner.read(folder / "verification-112.json")
    if (
        not verification["exact_zero"]
        or verification["changed_branches"] != 36
        or verification["steps"] != SCREEN
    ):
        raise ValueError("failed the native 112-update checkpoint checks")
    checkpoint = folder / "RAW-112.pt"
    if digest(checkpoint) != runner.read(folder / "fidelity-112.json")["raw_sha256"]:
        raise ValueError("the scored weights differ from the recorded RAW")
    probe = measure(
        rt,
        root,
        "112",
        records[448:],
        checkpoint,
        loader=load_attention_message_checkpoint,
    )
    compare(root, source, values, control, checkpoint, probe)


def remaining_arc_gap(source):
    scored = source / "confirmation"
    return {
        panel: runner.read(scored / f"teacher-{panel}.json")["result"]["correct"]
        - runner.read(scored / f"selected112-{panel}.json")["result"]["correct"]
        for panel in ("new96", "audit96")
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "source", "values", "original"):
        p.add_argument(name, type=Path)
    p.add_argument("--qualify-only", action="store_true")
    p.add_argument("--after-arc", action="store_true")
    a = p.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in ("0", "1"):
        raise ValueError("select an explicit physical GPU")
    if a.after_arc:
        gaps = remaining_arc_gap(a.source)
        if max(gaps.values()) <= 0:
            write_json(
                a.root / "DISPOSITION.json",
                dict(reason="matched teacher accuracy on both ARC panels", gaps=gaps),
            )
            raise SystemExit(0)
    run(a.root, a.source, a.values, a.original, qualify_only=a.qualify_only)
