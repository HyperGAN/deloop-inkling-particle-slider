"""Distil native attention values and layer exits in the same ParticleGAN game."""

import argparse
import fcntl
from dataclasses import replace
from pathlib import Path

import run_empf as runner
import torch
from attention_message_slider import load_attention_message_checkpoint
from capture_native_values import VALUE_WIDTH, BandValueCapture
from empf_band import BandPairs, band_response
from empf_rates import factors, rate_options
from empf_teacher_critic import TeacherPairCritic, TeacherPairGame
from empf_tokens import LAYER_WIDTH, POSITIONS
from experiment_paths import RUN_LOG
from inkling2_sliders.slider import _initialize
from particle_sliders.field_critic import seed_initialization_rng
from particlegan import get_recipe
from reasoning_teacher import DecisionCorpus, to_device
from run_attention_message_screen import prepare
from run_hidden_value_screen import ARM as CONTROL_ARM
from run_hidden_value_screen import AttentionHiddenResponse
from run_paired_campaign import BUDGET, SCREEN, SEED
from run_reasoning_screen import digest, frozen_json, measure
from run_token_screen import RATE

from deloop_inkling.native_inkling import BAND, MASTER, set_passes, write_json

ARM = "query-output-value-native-target--" + RATE
HIDDEN = POSITIONS * LAYER_WIDTH
VALUE_BLOCK = len(BAND) * VALUE_WIDTH
VALUES = POSITIONS * VALUE_BLOCK
META = POSITIONS * 4


class ValueCorpus(DecisionCorpus):
    def __init__(self, records, identity, source_digest, device):
        super().__init__(records, identity, "decision", device)
        self.source_digest = source_digest
        self.response_shape = (1, HIDDEN + VALUES)

    def identity(self):
        return {**super().identity(), "native_value_pairs": self.source_digest}

    def sample(self, i, visit):
        item = super().sample(i, visit)
        packet = self.records[i]["value_packet"]

        def with_values(base, key):
            values = packet[key][list(item.indices)].reshape(1, VALUES)
            return torch.cat((base, values.to(self.device, torch.float32)), dim=1)

        return replace(
            item,
            neutral=with_values(item.neutral, "neutral"),
            target=with_values(item.target, "target"),
        )

    def condition(self, sample):
        hidden_condition = super().condition(sample)
        neutral = sample.neutral[:, HIDDEN:].reshape(POSITIONS, VALUE_BLOCK)
        length = len(sample.row.neutral_ids)
        info = neutral.new_tensor([[length, length, p, 1] for p in sample.indices])
        return torch.cat(
            (hidden_condition, torch.cat((neutral, info), dim=1).reshape(1, -1)), dim=1
        )


class ValueResponse(AttentionHiddenResponse):
    def generated(self, prepared):
        with BandValueCapture(self.runtime.model.model) as capture:
            hidden = super().generated(prepared)
        values = capture.coordinates(1)[list(prepared.indices)].reshape(1, VALUES)
        return torch.cat((hidden, values.float()), dim=1)

    def metadata(self):
        return {
            **super().metadata(),
            "response_width": HIDDEN + VALUES,
            "value_target": "native value vectors after convolution and RMS on the final teacher pass",
        }


class ValueCritic(TeacherPairCritic):
    def __init__(self):
        super().__init__()
        self.values = TeacherPairCritic(layers=len(BAND), width=VALUE_WIDTH, tile=32)

    def forward(self, response, condition):
        h, v = response.split((HIDDEN, VALUES), dim=1)
        base_h, base_v, target_h, target_v = condition.split(
            (HIDDEN + META, VALUES + META, HIDDEN, VALUES), dim=1
        )
        q = super().forward(h, torch.cat((base_h, target_h), dim=1))
        w = self.values(v, torch.cat((base_v, target_v), dim=1))
        return 0.5 * (q + w)


def make_game(rt, data, arm, seed, critic_kind, *, schedule_steps):
    if arm != ARM or critic_kind != "stock":
        raise ValueError("expected the matched value-target experiment")
    recipe = get_recipe("empf", batch_size=2, total_steps=schedule_steps)
    seed_initialization_rng(seed, [rt.device.index])
    native = ValueResponse(rt, data.entries)
    try:
        critic = ValueCritic().to(rt.device)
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
            raise ValueError("unexpected bank configuration")
        return native, game
    except BaseException:
        native.slider.close()
        raise


def verify_start(rt, data, control, output):
    expected = runner.read(control / "initial.json")
    set_passes(rt.model, 1)
    native, game = make_game(rt, data, ARM, SEED, "stock", schedule_steps=BUDGET)
    try:
        critic = {
            k: v
            for k, v in game.critic.state_dict().items()
            if not k.startswith("values.")
        }
        if (
            runner.render_hash(native.slider.state_dict()) != expected["slider"]
            or runner.render_hash(critic) != expected["critic"]
        ):
            raise ValueError("the shared adapter or critic initialization changed")
        ids, real, c, target, examples = game._batch("d")
        with torch.no_grad():
            nominal = game._generated(ids, examples)
        if not torch.equal(
            nominal, torch.cat([examples[i].neutral for i in ids.tolist()])
        ) or not torch.equal(real, target):
            raise ValueError("the native student or teacher diverged")
        stats = game.step()
        ups = [m.lora_up.weight for m in native.slider.projections.values()]
        if len(ups) != 36 or not all(
            torch.isfinite(p).all() and p.count_nonzero() for p in ups
        ):
            raise ValueError(
                "the value-target loss did not reach all 36 q/o/v up-projections"
            )
        write_json(
            output,
            dict(
                exact_native_states_and_values=True,
                matched_common_initialization=True,
                isolated_updates=1,
                changed_branches=36,
                g_loss=stats["g_loss"],
            ),
        )
    finally:
        native.slider.close()


@torch.no_grad()
def value_probe(rt, records, folder, options):
    pairs = []
    for i, record in enumerate(records, start=448):
        cached = torch.load(
            folder / f"{i:03}.pt", map_location="cpu", weights_only=True
        )
        if cached["id"] != record["question_id"]:
            raise ValueError("held-out value target no longer matches its question")
        pairs.append((record["entry"], cached["target"]))
    result = {}
    set_passes(rt.model, 1)
    for name, raw in options.items():
        if digest(raw) != runner.read(raw.with_name("fidelity-112.json"))["raw_sha256"]:
            raise ValueError("held-out values require the exact measured checkpoint")
        runner.guard(rt.device)
        slider, _ = load_attention_message_checkpoint(raw, rt.model.model)
        try:
            errors = []
            with slider.scaled(1.0):
                for entry, target in pairs:
                    with BandValueCapture(rt.model.model) as capture:
                        band_response(rt, to_device(entry, rt.device))
                    diff = capture.coordinates(1).float() - target.to(
                        rt.device, torch.float32
                    )
                    mse = diff.square().mean(-1)
                    errors.append(torch.stack((mse.mean(0), mse[-1])).cpu())
            mean, answer = torch.stack(errors).to(torch.float64).mean(0)
            result[name] = dict(
                raw_sha256=digest(raw),
                all_token_mse=mean.mean().item(),
                answer_mse=answer.mean().item(),
                layers={
                    str(i): dict(all_token=a, answer=b)
                    for i, a, b in zip(
                        BAND, mean.tolist(), answer.tolist(), strict=True
                    )
                },
            )
        finally:
            slider.close()
    return result


def run(root, source, roles, controls, original):
    dest = root / "data/values"
    pair_manifest = dest / "complete.json"
    cache = runner.read(pair_manifest)
    if (
        cache["rows"] != 480
        or cache["native_value_width"] != VALUE_WIDTH
        or cache["model"] != MASTER
    ):
        raise ValueError("wrong native value capture")
    frozen_json(
        root / "protocol.json",
        dict(
            source_corpus_sha256=cache["corpus_sha256"],
            value_target_sha256=digest(pair_manifest),
            seed=SEED,
            rates=RATE,
            native_student_passes=1,
            teacher_passes=3,
            optimizer_updates=112,
            value_coordinates="native attention inputs after value convolution and RMS",
            criterion="paired layer outputs and native value vectors; stock ParticleGAN 0.12 EMPF loss",
            comparison="q/o/v architecture, same as matched hidden-state-only value control",
            selector="answer-position latent MSE on the same 32 held-out questions at fixed strength 1",
        ),
    )
    rt, records, prepared, _ = prepare(roles, source, original, screen_only=True)
    runner.OUT = root
    if prepared.rows.digest != cache["corpus_sha256"]:
        raise ValueError("teacher value prompts differ from the base experiment")
    training = records[:448]
    for i, row in enumerate(training):
        q = torch.load(dest / f"{i:03}.pt", map_location="cpu", weights_only=True)
        shape = (len(row["ids"]), len(BAND), VALUE_WIDTH)
        if q["id"] != row["question_id"] or any(
            q[k].shape != shape for k in ("target", "neutral")
        ):
            raise ValueError("misaligned native value target")
        row["value_packet"] = q
    data = BandPairs(
        {v["row"].neutral_ids: v["entry"] for v in training},
        ValueCorpus(training, prepared.rows.digest, digest(pair_manifest), rt.device),
        None,
    )
    qualified = root / "training-qualification.json"
    control = controls / CONTROL_ARM
    if not qualified.exists():
        verify_start(rt, data, control, qualified)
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
    checkpoint = folder / "RAW-112.pt"
    checks = runner.read(folder / "verification-112.json")
    if (
        not checks["exact_zero"]
        or not checks["base_frozen"]
        or not checks["bank_changed"]
        or checks["changed_branches"] != 36
        or checks["steps"] != 112
        or digest(checkpoint) != runner.read(folder / "fidelity-112.json")["raw_sha256"]
    ):
        raise ValueError("incomplete frozen value-target checkpoint")
    score = measure(
        rt,
        root,
        "112",
        records[448:],
        checkpoint,
        loader=load_attention_message_checkpoint,
    )
    control_score = runner.read(controls / "probe-112.json")["mean_band_mse"]
    qo_score = runner.read(source / "probe-decision-112.json")["mean_band_mse"]
    value_diagnostics = root / "heldout-values.json"
    if not value_diagnostics.exists():
        write_json(
            value_diagnostics,
            value_probe(
                rt,
                records[448:],
                dest,
                {"hidden_only": control / "RAW-112.pt", "native_values": checkpoint},
            ),
        )
    values = runner.read(value_diagnostics)
    report = root / "RESULTS.md"
    tmp = report.with_suffix(".tmp")
    lines = [
        "# ParticleGAN with native value targets at 112 updates",
        "",
        "| Configuration | Answer-position latent MSE |",
        "| --- | ---: |",
        f"| Query and output, hidden states | {qo_score:.4f} |",
        f"| Query, output and value, hidden states | {control_score:.4f} |",
        f"| Query, output and value, hidden states and native values | {score['mean_band_mse']:.4f} |",
        "",
        "| q/o/v training objective | All-token native value MSE | Answer-position native value MSE |",
        "| --- | ---: | ---: |",
        f"| Hidden states | {values['hidden_only']['all_token_mse']:.4f} | {values['hidden_only']['answer_mse']:.4f} |",
        f"| Hidden states and native values | {values['native_values']['all_token_mse']:.4f} | {values['native_values']['answer_mse']:.4f} |",
        "",
        "All arms use the same seed, rates and frozen 448 teacher prompts. This intervention adds native value vectors to the discriminator and uses the stock adversarial generator loss and bank prior. The student runs one native transformer pass at inference.",
        "",
        "[Latent results by question and layer](probe-112.json) · [Value fidelity by layer](heldout-values.json)",
    ]
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(report)
    log = RUN_LOG
    heading = "## Inkling native value targets in the ParticleGAN discriminator"
    with log.open("a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        if heading not in f.read():
            f.write(
                f"\n{heading}\n\nMatched q/o/v training changed answer-position MSE from {control_score:.5f} to {score['mean_band_mse']:.5f} when the discriminator received the native value tensors in addition to the hidden states. [Frozen results]({report})\n"
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "source", "roles", "controls", "original"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    run(a.root, a.source, a.roles, a.controls, a.original)
