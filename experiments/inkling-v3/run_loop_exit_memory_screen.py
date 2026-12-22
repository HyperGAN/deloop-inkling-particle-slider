"""Screen a directly supervised one-pass memory predictor with ParticleGAN EMPF."""

import argparse
import fcntl
from dataclasses import replace
from pathlib import Path

import run_empf as runner
import torch
from empf_band import BandPairs, band_response
from empf_rates import factors, rate_options
from empf_shortcut import WIDTH
from empf_teacher_critic import TeacherPairCritic, TeacherPairGame
from empf_tokens import LAYER_WIDTH, POSITIONS
from experiment_paths import RUN_LOG
from inkling2_sliders.slider import _initialize
from loop_exit_memory_slider import (
    MEMORY,
    MEMORY_FAMILY,
    MEMORY_RANK,
    LoopExitMemorySlider,
    load_loop_exit_memory_checkpoint,
)
from particle_sliders.audio import ARLastHiddenResponseAdapter
from particle_sliders.field_critic import seed_initialization_rng
from particlegan import get_recipe
from reasoning_teacher import DecisionCorpus, DecisionResponse, to_device
from run_attention_message_screen import prepare
from run_paired_campaign import BUDGET, SCREEN, SEED
from run_reasoning_screen import digest, frozen_json, measure
from run_token_screen import RATE

from deloop_inkling.native_inkling import BAND, MASTER, capture, set_passes, write_json

ARM = "decision-native-layer17-memory--" + RATE
HIDDEN = POSITIONS * LAYER_WIDTH
MEMORY_SIZE = POSITIONS * WIDTH
META = POSITIONS * 4


class MemoryCorpus(DecisionCorpus):
    def __init__(self, records, corpus_sha, memory_sha, rt):
        super().__init__(records, corpus_sha, "decision", rt.device)
        self.memory_sha = memory_sha
        self.norm = rt.model.model.message_input.norm
        self.response_shape = (1, HIDDEN + MEMORY_SIZE)

    def identity(self):
        return {**super().identity(), "native_previous_pass_memory": self.memory_sha}

    def sample(self, i, visit):
        item = super().sample(i, visit)
        record = self.records[i]

        def append_memory(states, raw):
            hidden = raw[list(item.indices)].to(self.device, torch.float32)
            values = self.norm(hidden).reshape(1, MEMORY_SIZE)
            return torch.cat((states, values), dim=1)

        return replace(
            item,
            neutral=append_memory(item.neutral, record["entry"][0][0]),
            target=append_memory(item.target, record["loop_memory"]),
        )

    def condition(self, sample):
        hidden = super().condition(sample)
        earlier = sample.neutral[:, HIDDEN:].reshape(POSITIONS, WIDTH)
        n = len(sample.row.neutral_ids)
        position = earlier.new_tensor([[n, n, p, 1] for p in sample.indices])
        return torch.cat(
            (hidden, torch.cat((earlier, position), dim=1).reshape(1, -1)), dim=1
        )


class MemoryResponse(DecisionResponse):
    family = MEMORY_FAMILY

    def __init__(
        self,
        rt,
        entries,
        *,
        slider_factory=LoopExitMemorySlider,
        family=MEMORY_FAMILY,
        memory_metadata=None,
    ):
        self.runtime, self.entries, self.initialization = rt, entries, None
        self.binding, self.mode, self.with_margins = "native", "decision", False
        self.optimizer_blocks = BAND
        self.family = family
        self.memory_metadata = memory_metadata or {}
        slider = slider_factory(rt.model.model)
        try:
            ARLastHiddenResponseAdapter.__init__(
                self,
                rt.model.model,
                slider,
                model_identity=rt.identity,
                penalty_input_domain="continuous",
            )
        except BaseException:
            slider.close()
            raise

    def generated(self, sample):
        entry = to_device(self.entries[sample.row.neutral_ids], self.runtime.device)
        with (
            self.slider.scaled(sample.row.scale) as memory,
            capture(self.runtime.model) as (states, counts),
        ):
            band_response(self.runtime, entry)
        if counts != dict.fromkeys(BAND, 1):
            raise ValueError(
                "the memory predictor must run exactly one native loop-band pass"
            )
        live = torch.stack([states[i][0, list(sample.indices)] for i in BAND], dim=1)
        prediction = entry[0] if memory.prediction is None else memory.prediction
        features = self.slider.memory_coordinates(prediction[0, list(sample.indices)])
        return torch.cat((live.reshape(1, -1).float(), features.reshape(1, -1)), dim=1)

    def metadata(self):
        return {
            **super().metadata(),
            "response_width": HIDDEN + MEMORY_SIZE,
            "memory_target": "RMS-normalized layer 17 exit of the native second pass",
            "memory_input": "frozen loop-entry hidden state at each causal token",
            "memory_rank": MEMORY_RANK,
            "memory_alpha": MEMORY_RANK,
            "controller": "native four message gates with zero-start per-layer gains",
            **self.memory_metadata,
        }


class MemoryCritic(TeacherPairCritic):
    def __init__(self):
        super().__init__()
        self.memory = TeacherPairCritic(layers=1, width=WIDTH)

    def forward(self, response, condition):
        h, m = response.split((HIDDEN, MEMORY_SIZE), dim=1)
        base_h, base_m, target_h, target_m = condition.split(
            (HIDDEN + META, MEMORY_SIZE + META, HIDDEN, MEMORY_SIZE), dim=1
        )
        return 0.5 * (
            super().forward(h, torch.cat((base_h, target_h), dim=1))
            + self.memory(m, torch.cat((base_m, target_m), dim=1))
        )


def make_game(
    rt,
    data,
    arm,
    seed,
    critic_kind,
    *,
    schedule_steps,
    expected_arm=ARM,
    slider_factory=LoopExitMemorySlider,
    family=MEMORY_FAMILY,
    memory_metadata=None,
):
    if arm != expected_arm or critic_kind != "stock":
        raise ValueError("expected the native layer-17 memory screen")
    recipe = get_recipe("empf", batch_size=2, total_steps=schedule_steps)
    seed_initialization_rng(seed, [rt.device.index])
    native = MemoryResponse(
        rt,
        data.entries,
        slider_factory=slider_factory,
        family=family,
        memory_metadata=memory_metadata,
    )
    try:
        critic = MemoryCritic().to(rt.device)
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
        if (
            game.recipe.ema_decay != 0
            or game.prior.z is not native.particles
            or game.signature["pg_version"] != "0.12.0"
        ):
            raise ValueError(
                "expected the original ParticleGAN package, one bank and no EMA"
            )
        return native, game
    except BaseException:
        native.slider.close()
        raise


def qualify(rt, data, control, output, *, arm=ARM, game_factory=make_game):
    expected = runner.read(control / "initial.json")
    set_passes(rt.model, 1)
    probe = rt.tensor(data.rows[0].row.neutral_ids)
    with torch.no_grad():
        plain = rt.model(input_ids=probe, use_cache=False, logits_to_keep=1).logits
        set_passes(rt.model, 3)
        teacher = rt.model(input_ids=probe, use_cache=False, logits_to_keep=1).logits
        set_passes(rt.model, 1)
    native, game = game_factory(rt, data, arm, SEED, "stock", schedule_steps=BUDGET)
    try:
        base_slider = {
            k: v
            for k, v in native.slider.state_dict().items()
            if not k.startswith(f"projections.{MEMORY}.") and k != "message_gains"
        }
        base_critic = {
            k: v
            for k, v in game.critic.state_dict().items()
            if not k.startswith("memory.")
        }
        if (
            runner.render_hash(base_slider) != expected["slider"]
            or runner.render_hash(base_critic) != expected["critic"]
        ):
            raise ValueError("matched q/o, critic or bank initialization changed")
        ids, real, _, target, examples = game._batch("d")
        with torch.no_grad():
            fresh = game._generated(ids, examples)
            expected_neutral = torch.cat([examples[i].neutral for i in ids.tolist()])
            with native.slider.scaled(1.0):
                enabled = rt.model(
                    input_ids=probe, use_cache=False, logits_to_keep=1
                ).logits
        if not (
            torch.equal(fresh, expected_neutral)
            and torch.equal(real, target)
            and torch.equal(plain, enabled)
        ):
            raise ValueError("fresh one-pass or teacher values changed")
        stats = game.step()
        ups = [m.lora_up.weight for m in native.slider.projections.values()]
        gains = native.slider.message_gains
        if len(ups) != 25 or not all(
            torch.isfinite(w).all() and w.count_nonzero() for w in ups
        ):
            raise ValueError(
                "the first update did not train all q/o and memory projections"
            )
        if not torch.isfinite(gains).all() or not gains.count_nonzero():
            raise ValueError(
                "the first update did not activate any native message gates"
            )
        with torch.no_grad(), native.slider.scaled(0.0):
            off = rt.model(input_ids=probe, use_cache=False, logits_to_keep=1).logits
            set_passes(rt.model, 3)
            teacher_off = rt.model(
                input_ids=probe, use_cache=False, logits_to_keep=1
            ).logits
        set_passes(rt.model, 1)
        if not (torch.equal(plain, off) and torch.equal(teacher, teacher_off)):
            raise ValueError(
                "trained memory strength zero changed native T1 or T3 logits"
            )
        write_json(
            output,
            {
                "matched_qo_critic_and_bank": True,
                "exact_fresh_and_trained_bypass": True,
                "exact_native_teacher_bypass": True,
                "exact_plain_and_teacher_targets": True,
                "isolated_updates": 1,
                "updated_projections": len(ups),
                "changed_layer_gains": gains.count_nonzero().item(),
                "g_loss": stats["g_loss"],
            },
        )
    finally:
        set_passes(rt.model, 1)
        native.slider.close()


def attach_memories(root, records):
    for i, row in enumerate(records):
        packet = torch.load(
            root / "data/memories" / f"{i:03}.pt", map_location="cpu", weights_only=True
        )
        tokens = len(row["ids"])
        if (
            packet["id"] != row["question_id"]
            or packet["tokens"] != tokens
            or packet["layer17"].shape != (tokens, WIDTH)
        ):
            raise ValueError(
                "the cached teacher memory has the wrong question or shape"
            )
        row["loop_memory"] = packet["layer17"]


@torch.no_grad()
def probe_memories(rt, records, raw, *, loader=load_loop_exit_memory_checkpoint):
    slider, _ = loader(raw, rt.model.model)
    errors = []
    try:
        with slider.scaled(1.0):
            for row in records:
                runner.guard(rt.device)
                entry = row["entry"][0].to(rt.device)
                expected = slider.memory_coordinates(row["loop_memory"].to(rt.device))
                pred = slider.projections[MEMORY](entry.float()).to(entry.dtype)[0]
                off = slider.memory_coordinates(entry[0])
                on = slider.memory_coordinates(pred)
                a = (off - expected).square().mean(-1)
                b = (on - expected).square().mean(-1)
                errors.append(torch.stack((a.mean(), b.mean(), a[-1], b[-1])).cpu())
        values = torch.stack(errors).to(torch.float64).mean(0).tolist()
        return {
            "raw_sha256": digest(raw),
            "all_tokens_off": values[0],
            "all_tokens_on": values[1],
            "answer_off": values[2],
            "answer_on": values[3],
            "layer_message_gains": slider.message_gains.detach().tanh().cpu().tolist(),
        }
    finally:
        slider.close()


def run(
    root,
    source,
    roles,
    original,
    *,
    qualify_only,
    memory_root=None,
    arm=ARM,
    game_factory=make_game,
    loader=load_loop_exit_memory_checkpoint,
    memory_metadata=None,
):
    caches = memory_root or root
    filename = (
        "protocol.json" if qualify_only and memory_root is None else "complete.json"
    )
    manifest = caches / "data" / filename
    cache = runner.read(manifest)
    corpus_sha = digest(source / "data/teacher-prompts.json")
    if (
        cache["model"] != MASTER
        or cache["corpus_sha256"] != corpus_sha
        or cache["training_rows"] != 448
        or cache["heldout_rows"] != 32
        or cache["memory_layer"] != 17
        or cache["source_pass"] != 2
    ):
        raise ValueError("expected the native T3 controller's cached previous pass")
    control = source / ("decision--" + RATE)
    frozen_json(
        root / "protocol.json",
        {
            "seed": SEED,
            "rates": RATE,
            "optimizer_updates": SCREEN,
            "official_schedule": BUDGET,
            "corpus_sha256": corpus_sha,
            "memory_manifest_sha256": digest(manifest),
            "matched_raw_sha256": digest(control / "RAW-112.pt"),
            "teacher_passes": 3,
            "student_passes": 1,
            "memory_rank": MEMORY_RANK,
            "selector": "answer-position latent MSE on the same 32 held-out prompts at strength one",
            **(memory_metadata or {}),
        },
    )
    rt, records, _, _ = prepare(roles, source, original, screen_only=True)
    runner.OUT = root
    attach_memories(caches, records[:2] if qualify_only else records)
    population = records[:2] if qualify_only else records[:448]
    data = BandPairs(
        {r["row"].neutral_ids: r["entry"] for r in population},
        MemoryCorpus(population, corpus_sha, digest(manifest), rt),
        None,
    )
    proof = root / ("preview.json" if qualify_only else "training-qualification.json")
    if not proof.is_file():
        qualify(rt, data, control, proof, arm=arm, game_factory=game_factory)
    if qualify_only:
        return
    folder = root / arm
    folder.mkdir(exist_ok=True)
    with (folder / ".training.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not (folder / "verification-112.json").exists():
            runner.train(
                rt,
                data,
                arm,
                SCREEN,
                SEED,
                per_update=True,
                schedule_steps=BUDGET,
                game_factory=game_factory,
            )
    raw = folder / "RAW-112.pt"
    verified = runner.read(folder / "verification-112.json")
    if (
        not (
            verified["exact_zero"]
            and verified["base_frozen"]
            and verified["bank_changed"]
        )
        or verified["steps"] != SCREEN
        or verified["changed_branches"] != 25
        or digest(raw) != runner.read(folder / "fidelity-112.json")["raw_sha256"]
    ):
        raise ValueError("incomplete native memory checkpoint")
    selected = measure(rt, root, "112", records[448:], raw, loader=loader)
    memory = probe_memories(rt, records[448:], raw, loader=loader)
    write_json(root / "memory-112.json", memory)
    baseline = runner.read(source / "probe-decision-112.json")
    report = root / "RESULTS.md"
    pending = report.with_suffix(".tmp")
    pending.write_text(
        "# ParticleGAN predicts Inkling's previous layer-17 state\n\n"
        "| Frozen configuration at 112 | Answer-position latent MSE | Teacher agreement /32 |\n"
        "| --- | ---: | ---: |\n"
        f"| Matched q/o | {baseline['mean_band_mse']:.5f} | {baseline['teacher_choice_agreement']} |\n"
        f"| Q/o and learned native memory | {selected['mean_band_mse']:.5f} | {selected['teacher_choice_agreement']} |\n\n"
        f"The normalized memory MSE at the answer token changed from {memory['answer_off']:.5f} to {memory['answer_on']:.5f}. "
        "The predictor uses the frozen loop-entry state, shares a particle bank with the q/o branches, and drives the original message gates. "
        "Inference runs each transformer block once.\n\n"
        "[Held-out native band](probe-112.json) · [Memory error and gate strengths](memory-112.json)\n"
    )
    pending.replace(report)
    log = RUN_LOG
    heading = "## Inkling learned one-pass layer-17 memory"
    if memory_metadata:
        heading += " in frozen principal directions"
    with log.open("a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        if heading not in f.read():
            f.write(
                f"\n{heading}\n\nAt 112 updates, the native memory arm had latent MSE {selected['mean_band_mse']:.5f} and the matched q/o arm had {baseline['mean_band_mse']:.5f}. The answer-position memory prediction had normalized MSE {memory['answer_on']:.5f}. [Frozen results]({report})\n"
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "source", "roles", "original"):
        p.add_argument(name, type=Path)
    p.add_argument("--qualify-only", action="store_true")
    a = p.parse_args()
    run(a.root, a.source, a.roles, a.original, qualify_only=a.qualify_only)
