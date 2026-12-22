"""Test an option-sensitive discriminator while optimizing only Inkling’s loop band."""

import argparse
import fcntl
from pathlib import Path

import run_empf as runner
import torch
from audit_suffix_readout import LAYERS
from empf_band import BandPairs, band_response
from empf_rates import factors, rate_options
from empf_teacher_critic import TeacherPairGame
from empf_tokens import LAYER_WIDTH, POSITIONS
from experiment_paths import RUN_LOG
from inkling2_sliders.slider import _initialize
from particle_sliders.field_critic import seed_initialization_rng
from particlegan import get_recipe
from reasoning_teacher import DecisionCorpus, DecisionResponse, MarginCritic, to_device
from run_attention_message_screen import prepare
from run_paired_campaign import BUDGET, SCREEN, SEED
from run_reasoning_screen import digest, frozen_json, measure
from run_token_screen import RATE

from deloop_inkling.native_inkling import BAND, MASTER, capture, set_passes, write_json

ARM = "decision-suffix-readout--" + RATE
OPTION_SCALE = 0.25
WIDTH = POSITIONS * LAYER_WIDTH


class ReadoutCorpus(DecisionCorpus):
    def __init__(self, records, corpus_sha, readout_sha, device):
        super().__init__(records, corpus_sha, "decision-margin", device)
        self.readout_sha = readout_sha

    def identity(self):
        return {
            **super().identity(),
            "frozen_option_readout": self.readout_sha,
            "option_scale": OPTION_SCALE,
        }

    def sample(self, i, visit):
        response = super().sample(i, visit)
        response.neutral[:, WIDTH:] *= OPTION_SCALE
        response.target[:, WIDTH:] *= OPTION_SCALE
        return response


class ReadoutResponse(DecisionResponse):
    family = "inkling-deloop-frozen-suffix-readout"

    def __init__(self, rt, entries):
        super().__init__(rt, entries, "decision-margin")
        self.optimizer_blocks = BAND

    def generated(self, sample):
        entry, values = self.entries[sample.row.neutral_ids]
        entry, values = (
            to_device(entry, self.runtime.device),
            to_device(values, self.runtime.device),
        )
        with (
            self.network.scaled(sample.row.scale),
            capture(self.runtime.model) as (states, counts),
        ):
            band_response(self.runtime, entry)
        if counts != dict.fromkeys(BAND, 1):
            raise ValueError("the optimizer changed native band depth")
        live = torch.stack([states[i][0, list(sample.indices)] for i in BAND], dim=1)
        slots = torch.stack([states[i][0] for i in LAYERS], dim=1).float()
        delta = (slots - values["neutral"]).flatten()
        logits = values["neutral_logits"] + values["readout"] @ delta
        return torch.cat(
            (live.reshape(1, -1).float(), logits.reshape(1, -1) * OPTION_SCALE), dim=1
        )

    def metadata(self):
        return {
            **super().metadata(),
            "option_readout_layers": list(LAYERS),
            "option_scale": OPTION_SCALE,
            "response_coordinates": "four matched token positions and four frozen option-readout coordinates",
        }


def make_game(rt, data, arm, seed, critic_kind, *, schedule_steps):
    if arm != ARM or critic_kind != "stock":
        raise ValueError("expected the frozen suffix-readout arm")
    recipe = get_recipe("empf", batch_size=2, total_steps=schedule_steps)
    seed_initialization_rng(seed, [rt.device.index])
    native = ReadoutResponse(rt, data.entries)
    try:
        critic = MarginCritic().to(rt.device)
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
        if game.signature["pg_version"] != "0.12.0":
            raise ValueError("expected Inkling's pinned ParticleGAN 0.12.0 engine")
        return native, game
    except BaseException:
        native.slider.close()
        raise


def data_for(rt, root, records, corpus_sha, readout_sha):
    entries = {}
    for i, record in enumerate(records):
        value = torch.load(
            root / "data/readouts" / f"{i:03}.pt", map_location="cpu", weights_only=True
        )
        tokens = len(record["ids"])
        shape = (tokens, len(LAYERS), rt.model.config.hidden_size)
        if (
            value["question_id"] != record["question_id"]
            or value["tokens"] != tokens
            or value["neutral"].shape != shape
            or value["neutral_logits"].shape != (4,)
            or value["readout"].shape != (4, shape[0] * shape[1] * shape[2])
        ):
            raise ValueError("cached option readout has the wrong question or shape")
        entries[record["row"].neutral_ids] = (record["entry"], value)
    return BandPairs(
        entries, ReadoutCorpus(records, corpus_sha, readout_sha, rt.device), None
    )


def qualify(rt, data, control, output):
    expected = runner.read(control / "initial.json")
    set_passes(rt.model, 1)
    native, game = make_game(rt, data, ARM, SEED, "stock", schedule_steps=BUDGET)
    try:
        for name, module in (("slider", native.slider), ("critic", game.critic)):
            if runner.render_hash(module.state_dict()) != expected[name]:
                raise ValueError("the original q/o option-logit initialization changed")
        ids, real, _, target, examples = game._batch("d")
        neutral = torch.cat([examples[i].neutral for i in ids.tolist()])
        with torch.no_grad():
            generated = game._generated(ids, examples)
        if not torch.equal(real, target) or not torch.equal(generated, neutral):
            raise ValueError(
                "fresh native or frozen option-readout values differ from the cache"
            )
        stats = game.step()
        updates = [m.lora_up.weight for m in native.slider.projections.values()]
        if len(updates) != 24 or not all(
            torch.isfinite(w).all() and w.count_nonzero() for w in updates
        ):
            raise ValueError("the option readout did not train all 24 routed branches")
        write_json(
            output,
            {
                "matched_initializer": True,
                "exact_plain_and_teacher_targets": True,
                "isolated_updates": 1,
                "updated_projections": len(updates),
                "g_loss": stats["g_loss"],
            },
        )
    finally:
        native.slider.close()


def run(root, source, roles, original, *, qualify_only):
    cache = root / "data" / ("protocol.json" if qualify_only else "complete.json")
    manifest = runner.read(cache)
    corpus_sha = digest(source / "data/teacher-prompts.json")
    if (
        manifest["model"] != MASTER
        or manifest["corpus_sha256"] != corpus_sha
        or manifest["rows"] != 448
    ):
        raise ValueError(
            "expected the frozen readouts for all 448 unlabeled training prompts"
        )
    readout_sha = digest(cache)
    control = source / ("decision-margin--" + RATE)
    frozen_json(
        root / "protocol.json",
        {
            "seed": SEED,
            "rates": RATE,
            "optimizer_updates": SCREEN,
            "official_schedule": BUDGET,
            "corpus_sha256": corpus_sha,
            "readout_manifest_sha256": readout_sha,
            "matched_raw_sha256": digest(control / "RAW-112.pt"),
            "option_scale": OPTION_SCALE,
            "teacher_passes": 3,
            "student_passes": 1,
            "selector": "answer-position latent MSE on the same 32 held-out prompts at strength one",
        },
    )
    rt, records, _, _ = prepare(roles, source, original, screen_only=True)
    runner.OUT = root
    population = records[:2] if qualify_only else records[:448]
    data = data_for(rt, root, population, corpus_sha, readout_sha)
    proof = root / ("preview.json" if qualify_only else "training-qualification.json")
    if not proof.exists():
        qualify(rt, data, control, proof)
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
    check = runner.read(folder / "verification-112.json")
    if (
        not (check["exact_zero"] and check["base_frozen"] and check["bank_changed"])
        or check["steps"] != SCREEN
        or check["changed_branches"] != 24
        or digest(raw) != runner.read(folder / "fidelity-112.json")["raw_sha256"]
    ):
        raise ValueError("incomplete frozen suffix-readout checkpoint")
    selected = measure(rt, root, "112", records[448:], raw)
    hidden = runner.read(source / "probe-decision-112.json")
    direct = runner.read(source / "probe-decision-margin-112.json")
    rows = (
        ("Hidden states", hidden),
        ("Exact option logits", direct),
        ("Frozen option readout", selected),
    )
    lines = [
        "# ParticleGAN with a frozen option readout",
        "",
        "| Discriminator inputs at 112 updates | Answer-position latent MSE | Teacher agreement /32 |",
        "| --- | ---: | ---: |",
        *[
            f"| {label} | {row['mean_band_mse']:.5f} | {row['teacher_choice_agreement']} |"
            for label, row in rows
        ],
        "",
        "The readout uses gradients captured from the frozen suffix before training. Its four option coordinates are scaled to one quarter of their original units inside the discriminator. The optimizer runs only layers 6–17. All arms use the same 448 unlabeled prompts and share the seed, rates and 112-update budget.",
        "",
        "[Per-question and layer results](probe-112.json)",
    ]
    report = root / "RESULTS.md"
    pending = report.with_suffix(".tmp")
    pending.write_text("\n".join(lines) + "\n")
    pending.replace(report)
    log = RUN_LOG
    heading = "## Inkling ParticleGAN with a frozen option readout"
    with log.open("a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        if heading not in f.read():
            f.write(
                f"\n{heading}\n\nAt 112 updates, the band-only readout arm had latent MSE {selected['mean_band_mse']:.5f}. The matched hidden and exact-option-logit arms had MSE {hidden['mean_band_mse']:.5f} and {direct['mean_band_mse']:.5f}. [Frozen readout screen]({report})\n"
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "source", "roles", "original"):
        p.add_argument(name, type=Path)
    p.add_argument("--qualify-only", action="store_true")
    a = p.parse_args()
    run(a.root, a.source, a.roles, a.original, qualify_only=a.qualify_only)
