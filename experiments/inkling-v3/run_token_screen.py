"""Test text-position and native-state discriminator bindings in matched 112-update screens."""

import argparse
import fcntl
import hashlib
import os
from pathlib import Path

import run_empf as runner
import torch
from empf_teacher_critic import make_teacher_game
from empf_tokens import make_token_game, prepare_tokens
from run_paired_campaign import BUDGET, SCREEN, SEED

from deloop_inkling.native_inkling import write_json

ARMS = ("layer-native", "layer-residual", "token-residual")
RATE = "g0p73_c0p61_b1p37"


def qualify(rt, texts, output, arms=ARMS, factory=make_token_game):
    data = prepare_tokens(rt, texts)
    results = []
    for kind in arms:
        native, game = factory(
            rt, data, kind + "--" + RATE, SEED, "stock", schedule_steps=BUDGET
        )
        try:
            state = game.state_dict()
            ids, real, condition, target, samples = game._batch("d")
            with torch.no_grad():
                student = game._generated(ids, samples)
            expected = real + (student - target)
            if native.binding == "native":
                if not torch.equal(real, target) or not torch.allclose(
                    expected, student, rtol=3e-6, atol=3e-6
                ):
                    raise RuntimeError(
                        "discriminator input differs from native teacher or student"
                    )
            game.load_state_dict(state)
            seen = []

            def record(module, args):
                if len(seen) < 2:
                    seen.append(tuple(v.detach().clone() for v in args))

            with game.critic.register_forward_pre_hook(record):
                stats = game.step()
            for entry, reference in zip(seen, (real, expected), strict=True):
                if not torch.equal(entry[0], reference) or not torch.equal(
                    entry[1], condition
                ):
                    raise RuntimeError("stock ParticleGAN update saw different inputs")
            ups = [m.lora_up.weight for m in native.slider.projections.values()]
            if len(ups) != 24 or not all(v.count_nonzero() for v in ups):
                raise RuntimeError("missing first update to q/o branches")
            replay = {}
            if kind == "teacher-pair":
                with torch.no_grad():
                    matched = game.critic(real, condition)
                    displaced = game.critic(expected, condition)
                    if not torch.all(matched > displaced):
                        raise RuntimeError(
                            "real native pairs must outscore displaced pairs"
                        )
                saved = game.state_dict()
                reference_stats = game.step()
                reference = runner.render_hash(native.slider.state_dict())
                game.load_state_dict(saved)
                restored_stats = game.step()
                if any(
                    restored_stats[k] != reference_stats[k]
                    for k in ("g_loss", "g_adv", "d_adv", "d_pen", "g_rows", "d_rows")
                ) or reference != runner.render_hash(native.slider.state_dict()):
                    raise RuntimeError(
                        "rotating positions or optimizer changed after FULL restore"
                    )
                replay = dict(
                    native_teacher_outscores_student=True, two_update_replay_exact=True
                )
            results.append(
                dict(
                    arm=kind,
                    teacher_as_real=native.binding == "native",
                    stock_step_inputs_verified=True,
                    native_fake_max_error=(expected - student).abs().max().item()
                    if native.binding == "native"
                    else None,
                    changed_up_branches=24,
                    g_loss=stats["g_loss"],
                    **replay,
                )
            )
        finally:
            native.slider.close()
    write_json(output, results)


def run(root, previous, arms, budget):
    root.mkdir(exist_ok=True, parents=True)
    policy = runner.read(root / "HOLD_LONG_RUN.json")
    if budget > SCREEN and (
        len(arms) != 1
        or arms[0] != policy.get("selected_arm")
        or budget > policy.get("selected_max_updates", 0)
    ):
        raise ValueError("only a selected 112-step winner can continue")
    runner.OUT = root
    runner.PROMPTS = previous / "data/prompts-448.json"
    split = runner.read(runner.PROMPTS)
    if (
        hashlib.sha256(runner.PROMPTS.read_bytes()).hexdigest()
        != runner.read(previous / "protocol.json")["prompt_sha256"]
        or len(set(split["train"])) != 448
        or len(split["heldout"]) != 16
    ):
        raise ValueError("expected the exact previous corpus and holdout")
    rt = runner.runtime()
    if budget > SCREEN and any(root.glob("checkpoint-*-request.json")):
        from checkpoint_observations import observe

        observe(rt, root)
    kinds = {arm.split("--")[0] for arm in arms}
    for filename, architectures, factory in (
        ("qualification.json", ARMS, make_token_game),
        ("qualification-teacher-pair.json", ("teacher-pair",), make_teacher_game),
    ):
        output = root / filename
        if kinds.intersection(architectures) and not output.exists():
            qualify(rt, split["train"][:2], output, architectures, factory)
    data = prepare_tokens(rt, split["train"], runner.guard)
    print(
        "Captured 448 native text sequences with all frozen token/layer targets",
        flush=True,
    )
    for arm in arms:
        kind, _ = arm.split("--")
        if kind not in (*ARMS, "teacher-pair"):
            raise ValueError("unknown discriminator")
        dest = root / arm
        dest.mkdir(exist_ok=True)
        with (dest / ".training.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            runner.train(
                rt,
                data,
                arm,
                budget,
                SEED,
                per_update=True,
                game_factory=make_teacher_game
                if kind == "teacher-pair"
                else make_token_game,
                schedule_steps=BUDGET,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("previous", type=Path)
    parser.add_argument("--arms", nargs="+", default=[a + "--" + RATE for a in ARMS])
    parser.add_argument("--budget", type=int, choices=(SCREEN, BUDGET), default=SCREEN)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in ("0", "1"):
        parser.error("bind exactly one shared A6000")
    run(args.root, args.previous, args.arms, args.budget)
