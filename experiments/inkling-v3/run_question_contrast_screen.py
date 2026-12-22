"""Teach absolute native layer states and their differences between two questions."""

import argparse
import fcntl
from dataclasses import dataclass
from pathlib import Path

import run_empf as runner
import torch
from audit_question_residual import replay
from empf_band import BandPairs
from empf_rates import factors, rate_options
from empf_teacher_critic import TeacherPairCritic, TeacherPairGame
from empf_tokens import LAYER_WIDTH, POSITIONS, live_positions
from experiment_paths import RUN_LOG
from inkling2_sliders.slider import _initialize
from particle_sliders.field_critic import seed_initialization_rng
from particlegan import get_recipe
from reasoning_teacher import (
    DecisionCorpus,
    DecisionResponse,
    DecisionSample,
    to_device,
)
from run_attention_message_screen import prepare
from run_paired_campaign import BUDGET, SCREEN, SEED
from run_reasoning_screen import digest, frozen_json, measure
from run_token_screen import RATE
from search_decision_gain import probe_data

from deloop_inkling.native_inkling import set_passes, write_json
from deloop_inkling.train import load_checkpoint

ARM = "decision-question-contrast--" + RATE
WIDTH = POSITIONS * LAYER_WIDTH
META = POSITIONS * 4


@dataclass
class QuestionPair:
    first: DecisionSample
    second: DecisionSample
    neutral: torch.Tensor
    target: torch.Tensor

    @property
    def row(self):
        return self.first.row


def pair(first, second):
    return torch.cat((first, first - second), dim=1)


class PairedQuestions(DecisionCorpus):
    response_shape = (1, 2 * WIDTH)

    def __init__(self, records, digest, device):
        super().__init__(records, digest, "decision", device)
        self.response_shape = type(self).response_shape

    def identity(self):
        return {
            **super().identity(),
            "partner": "different deterministic offset ((133+103*visit) mod (n-1))+1",
            "response": "anchor and anchor-minus-partner",
        }

    def sample(self, i, visit):
        j = (int(i) + 1 + ((133 + 103 * visit) % (len(self) - 1))) % len(self)
        a, b = super().sample(i, visit), super().sample(j, visit)
        return QuestionPair(a, b, pair(a.neutral, b.neutral), pair(a.target, b.target))

    def condition(self, sample):
        a, b = sample.first, sample.second
        center = super().condition(a)
        offset = sample.neutral[:, WIDTH:].reshape(POSITIONS, LAYER_WIDTH)
        a_len, b_len = len(a.row.neutral_ids), len(b.row.neutral_ids)
        position = offset.new_tensor(
            [[a_len, b_len, i, j] for i, j in zip(a.indices, b.indices, strict=True)]
        )
        return torch.cat(
            (center, torch.cat((offset, position), dim=1).reshape(1, -1)), dim=1
        )


class PairedResponse(DecisionResponse):
    optimizer_layer_calls = 8

    def __init__(self, rt, entries):
        super().__init__(rt, entries, "decision")

    def generated(self, sample):
        def hidden(x):
            entry = to_device(self.entries[x.row.neutral_ids], self.runtime.device)
            return live_positions(self.runtime, entry, x.indices)

        with self.network.scaled(sample.row.scale):
            return pair(hidden(sample.first), hidden(sample.second))

    def metadata(self):
        return {
            **super().metadata(),
            "response_width": 2 * WIDTH,
            "contrast": "Matched raw hidden-state differences between two unlabeled questions",
        }


class PairedCritic(TeacherPairCritic):
    def __init__(self):
        super().__init__()
        self.difference = TeacherPairCritic()

    def forward(self, response, cond):
        state, difference = response.split((WIDTH, WIDTH), dim=1)
        off, off_diff, teacher, teacher_diff = cond.split(
            (WIDTH + META, WIDTH + META, WIDTH, WIDTH), dim=1
        )
        return 0.5 * (
            super().forward(state, torch.cat((off, teacher), dim=1))
            + self.difference(difference, torch.cat((off_diff, teacher_diff), dim=1))
        )


def make_game(rt, data, arm, seed, critic_kind, *, schedule_steps):
    if arm != ARM or critic_kind != "stock":
        raise ValueError("expected the question contrast arm")
    recipe = get_recipe("empf", batch_size=2, total_steps=schedule_steps)
    seed_initialization_rng(seed, [rt.device.index])
    native = PairedResponse(rt, data.entries)
    try:
        critic = PairedCritic().to(rt.device)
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
            raise ValueError("unexpected shared bank or EMA")
        return native, game
    except BaseException:
        native.slider.close()
        raise


def verify_start(rt, data, control, output):
    expected = runner.read(control / "initial.json")
    set_passes(rt.model, 1)
    native, game = make_game(rt, data, ARM, SEED, "stock", schedule_steps=BUDGET)
    try:
        base = {
            k: v
            for k, v in game.critic.state_dict().items()
            if not k.startswith("difference.")
        }
        if (
            runner.render_hash(native.slider.state_dict()) != expected["slider"]
            or runner.render_hash(base) != expected["critic"]
        ):
            raise ValueError("absolute-response control initialization changed")
        ids, real, _, target, examples = game._batch("d")
        with torch.no_grad():
            initial = game._generated(ids, examples)
        if not torch.equal(
            initial, torch.cat([examples[i].neutral for i in ids.tolist()])
        ) or not torch.equal(real, target):
            raise ValueError("initial native states or paired differences diverged")
        stats = game.step()
        ups = [m.lora_up.weight for m in native.slider.projections.values()]
        if len(ups) != 24 or not all(
            torch.isfinite(p).all() and p.count_nonzero() for p in ups
        ):
            raise ValueError("contrast supervision failed to train a routed projection")
        write_json(
            output,
            dict(
                matched_initializer=True,
                exact_absolute_and_differenced_inputs=True,
                isolated_updates=1,
                updated_projections=24,
                g_loss=stats["g_loss"],
            ),
        )
    finally:
        native.slider.close()


def run(root, source, roles, original, *, qualify_only):
    matched = source / ("decision--" + RATE)
    evidence = source / "question-residual.json"
    decomposition = runner.read(evidence)
    matched_sha = digest(matched / "RAW-112.pt")
    baseline = runner.read(source / "probe-decision-112.json")
    if baseline["raw_sha256"] != matched_sha or (
        decomposition["raw_sha256"]["Answer-position at 112"] != matched_sha
    ):
        raise ValueError("the matched checkpoint differs from its probe evidence")
    if decomposition["results"]["Answer-position at 224"]["varying"] <= 0:
        raise ValueError("expected an observed question-varying residual")
    frozen_json(
        root / "protocol.json",
        dict(
            seed=SEED,
            rates=RATE,
            optimizer_updates=SCREEN,
            official_schedule=BUDGET,
            source_corpus_sha256=digest(source / "data/teacher-prompts.json"),
            matched_raw_sha256=matched_sha,
            evidence_sha256=digest(evidence),
            native_student_passes=1,
            teacher_passes=3,
            targets="absolute plus question-to-question differences at the same native layer",
            selection="mean held-out raw answer-position latent MSE",
        ),
    )
    rt, records, prepared, _ = prepare(roles, source, original, screen_only=True)
    runner.OUT = root
    population = records[:2] if qualify_only else records[:448]
    data = BandPairs(
        {r["row"].neutral_ids: r["entry"] for r in population},
        PairedQuestions(population, prepared.rows.digest, rt.device),
        None,
    )
    qualification = root / (
        "preview.json" if qualify_only else "training-qualification.json"
    )
    if not qualification.exists():
        verify_start(rt, data, matched, qualification)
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
                game_factory=make_game,
            )
    raw = folder / "RAW-112.pt"
    checks = runner.read(folder / "verification-112.json")
    if (
        not checks["exact_zero"]
        or not checks["base_frozen"]
        or not checks["bank_changed"]
        or checks["changed_branches"] != 24
        or checks["steps"] != SCREEN
        or digest(raw) != runner.read(folder / "fidelity-112.json")["raw_sha256"]
    ):
        raise ValueError("incomplete question-pair checkpoint")
    observation = measure(rt, root, "112", records[448:], raw)
    residual = root / "question-residual.json"
    if not residual.exists():
        slider, _ = load_checkpoint(raw, tower=rt.model.model)
        try:
            result = replay(rt, probe_data(rt, source), slider)
        finally:
            slider.close()
        if abs(result["total"] - observation["mean_band_mse"]) > 1e-7:
            raise ValueError("the question residual and held-out probe disagree")
        write_json(residual, dict(raw_sha256=digest(raw), **result))
    result = runner.read(residual)
    if result["raw_sha256"] != observation["raw_sha256"]:
        raise ValueError("the question residual belongs to a different checkpoint")
    baseline_residual = decomposition["results"]["Answer-position at 112"]
    report = root / "RESULTS.md"
    pending = report.with_suffix(".tmp")
    pending.write_text(
        "# ParticleGAN with question-to-question latent contrasts\n\n"
        "| Training discriminator inputs | Answer-position MSE | Shared error | Question-varying error | Teacher agreement /32 |\n"
        "| --- | ---: | ---: | ---: | ---: |\n"
        f"| Absolute states | {baseline['mean_band_mse']:.5f} | {baseline_residual['shared']:.5f} | {baseline_residual['varying']:.5f} | {baseline['teacher_choice_agreement']} |\n"
        f"| Absolute states and question-pair differences | {observation['mean_band_mse']:.5f} | {result['shared']:.5f} | {result['varying']:.5f} | {observation['teacher_choice_agreement']} |\n\n"
        "Both models used 112 ParticleGAN updates. The question-pair arm ran one native band pass per question during training. Each student uses one transformer pass with q/o adapters at the same layers at inference.\n\n"
        "[Per-question results](probe-112.json) · [Absolute and question-varying error by layer](question-residual.json)\n"
    )
    pending.replace(report)
    log = RUN_LOG
    heading = "## Inkling question-to-question latent contrasts"
    with log.open("a+") as journal:
        fcntl.flock(journal, fcntl.LOCK_EX)
        journal.seek(0)
        if heading not in journal.read():
            journal.write(
                f"\n{heading}\n\nAt 112 updates, question-pair supervision changed answer-position latent MSE from {baseline['mean_band_mse']:.5f} to {observation['mean_band_mse']:.5f}. The question-varying portion moved from {baseline_residual['varying']:.5f} to {result['varying']:.5f}. [Frozen results]({report})\n"
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "source", "roles", "original"):
        p.add_argument(name, type=Path)
    p.add_argument("--qualify-only", action="store_true")
    a = p.parse_args()
    run(a.root, a.source, a.roles, a.original, qualify_only=a.qualify_only)
