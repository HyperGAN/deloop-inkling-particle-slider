"""Screen learned Inkling value adapters using the matched ParticleGAN game."""

import argparse
import fcntl
import os
from contextlib import nullcontext
from pathlib import Path

import run_empf as runner
from activation_prefix import prepare_prefix
from attention_message_slider import (
    EXTRA_ROLES,
    load_attention_message_checkpoint,
    make_attention_message_game,
)
from checkpoint_replies import observe_replies
from reasoning_teacher import data_for, records_from_cache
from run_paired_campaign import BUDGET, SCREEN, SEED
from run_reasoning_screen import digest, frozen_json, measure
from run_token_screen import RATE

from deloop_inkling.native_inkling import BAND

ARMS = ("query-output-value", "query-output-key-value")
EXTENSION = 448
AUDIT_SHA = "170303d2866c12c7fa7bb7c2a17bfedb3ae1e43d566d0b4970e501fd4171a996"


def train(rt, data, root, mode, budget, prefix):
    if budget > SCREEN:
        choice = runner.read(root / "selection.json")
        if choice["winner"] != mode or choice["budget"] != budget:
            raise ValueError("only the frozen latent-MSE winner may pass 112")
    arm = mode + "--" + RATE
    folder = root / arm
    folder.mkdir(exist_ok=True)

    def record_replies(rt, slider, target, step):
        with prefix.full_model() if prefix is not None else nullcontext():
            observe_replies(rt, slider, target, step)

    verification = folder / f"verification-{budget}.json"
    with (folder / ".training.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not verification.exists():
            runner.train(
                rt,
                data,
                arm,
                budget,
                SEED,
                per_update=True,
                schedule_steps=BUDGET,
                game_factory=make_attention_message_game,
                checkpoint_observer=record_replies,
            )
    check = runner.read(verification)
    if not (
        check["exact_zero"]
        and check["base_frozen"]
        and check["bank_changed"]
        and check["steps"] == budget
        and check["changed_branches"] == (2 + len(EXTRA_ROLES[mode])) * 12
    ):
        raise ValueError("native attention candidate verification failed")
    raw = folder / f"RAW-{budget}.pt"
    if digest(raw) != runner.read(folder / f"fidelity-{budget}.json")["raw_sha256"]:
        raise ValueError("candidate weights differ from the measured RAW")
    return raw


def prepare(root, source, original, *, screen_only):
    runner.OUT = root
    runner.PROMPTS = original / "data/prompts-448.json"
    prompt_sha = digest(runner.PROMPTS)
    if prompt_sha != runner.read(original / "protocol.json")["prompt_sha256"]:
        raise ValueError("generic 16 prompts changed")
    if digest(root / "independent96.json") != AUDIT_SHA:
        raise ValueError("reserved ARC audit changed")
    graph_baseline = source / "probe-plain.json"
    frozen_json(root / graph_baseline.name, runner.read(graph_baseline))
    proof = root / "prefix-qualification.json"
    replay_prefix = proof.exists() and runner.read(proof)["bit_exact"]
    if screen_only and not replay_prefix:
        raise ValueError(
            "parallel screening requires the qualified resident prefix reuse"
        )
    frozen_json(
        root / "protocol.json",
        dict(
            modes=list(ARMS),
            graph_prefix="inkling-value-path",
            seed=SEED,
            rate=RATE,
            screen_updates=SCREEN,
            selected_extension=EXTENSION,
            schedule_steps=BUDGET,
            training="same 448 unlabeled ARC training prompts, with the same teacher, native option margins and answer-position latent states",
            training_split_sha256=digest(source / "data/teacher-prompts.json"),
            generic_prompt_sha256=prompt_sha,
            base_protocol_sha256=digest(source / "protocol.json"),
            prefix_qualification_sha256=digest(proof) if replay_prefix else None,
            audit_sha256=AUDIT_SHA,
            selector="lowest mean active one-pass answer-position latent MSE, same 32 probe prompts. A new arm continues only if it beats the already frozen q/o winner at 112.",
            teacher_logits_used=True,
            gold_answer_keys_used=False,
        ),
    )
    records, identity = records_from_cache(source)
    rt = runner.runtime()
    prefix = None
    if replay_prefix:
        diagnostic_ids = [
            rt.tokenizer(p, return_tensors="pt").input_ids.to(rt.device)
            for p in runner.read(runner.PROMPTS)["heldout"]
        ]
        prefix = prepare_prefix(rt, records, diagnostic_ids)
        prefix.enter()
        rt.frozen_prefix_layers = tuple(range(BAND.start))
        if screen_only:
            prefix.keep_training_prefix_only()
        runner.guard(rt.device)
    return rt, records, data_for(rt, records[:448], identity, "decision-margin"), prefix


def screen_arm(rt, data, records, source, root, mode, prefix):
    q_o = source / ("decision-margin--" + RATE)
    initial = runner.read(q_o / "initial.json")
    trained = runner.read(root / "qualification.json")[mode]
    if (
        trained["initial_qo_and_bank_sha256"] != initial["slider"]
        or trained["initial_critic_sha256"] != initial["critic"]
        or trained["finite_and_connected"] != (2 + len(EXTRA_ROLES[mode])) * 12
    ):
        raise ValueError("native preflight differed from the stored q/o control")
    raw = train(rt, data, root, mode, SCREEN, prefix)
    row = measure(
        rt,
        root,
        f"{mode}-{SCREEN}",
        records[448:],
        raw,
        loader=load_attention_message_checkpoint,
    )
    return {
        k: row[k]
        for k in (
            "raw_sha256",
            "mean_band_mse",
            "teacher_choice_agreement",
            "option_kl",
        )
    }


def run(root, source, generic, original, mode=None):
    rt, records, data, prefix = prepare(
        root, source, original, screen_only=mode is not None
    )
    if mode:
        screen_arm(rt, data, records, source, root, mode, prefix)
        return
    source_choice = runner.read(source / "selection.json")
    source_winner = source_choice["winner"]
    winning_mse = source_choice["candidates"][source_winner]["mean_band_mse"]
    new = {
        arm: screen_arm(rt, data, records, source, root, arm, prefix) for arm in ARMS
    }
    winner = min(new, key=lambda x: (new[x]["mean_band_mse"], x))
    budget = EXTENSION if new[winner]["mean_band_mse"] < winning_mse else SCREEN
    frozen_json(
        root / "selection.json",
        dict(
            winner=winner,
            budget=budget,
            candidates=new,
            parent_winner=source_winner,
            parent_mse=winning_mse,
            parent_selection_sha256=digest(source / "selection.json"),
        ),
    )
    if budget > SCREEN:
        raw = train(rt, data, root, winner, budget, prefix)
        for step in (224, budget):
            measure(
                rt,
                root,
                f"{winner}-{step}",
                records[448:],
                raw.with_name(f"RAW-{step}.pt"),
                loader=load_attention_message_checkpoint,
            )
    from value_path_benchmark import confirm

    with prefix.full_model() if prefix is not None else nullcontext():
        confirm(rt, root, source, generic)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "source", "generic", "original"):
        p.add_argument(name, type=Path)
    p.add_argument("--screen-only", choices=ARMS)
    args = p.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in ("0", "1"):
        raise ValueError("select a physical GPU explicitly")
    run(args.root, args.source, args.generic, args.original, args.screen_only)
