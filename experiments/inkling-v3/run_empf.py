"""Screen and exactly resume fresh ParticleGAN loop-layer shortcuts."""

import argparse
import fcntl
import json
import os
from contextlib import nullcontext
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import torch
from checkpoint_replies import REPLY_INTERVAL, observe_replies
from empf_band import BandPairs, PairedBandResponse, prepare_band
from empf_rates import factors, make_game
from empf_shortcut import BAND, SCREEN, SEED, STEPS, count_blocks, passes, prepare
from experiment_paths import BASE_DIR, RUNS
from inkling2_sliders.native import Runtime

from deloop_inkling.latent_selection import blocking_stops
from deloop_inkling.native_inkling import MASTER, forward, save, sweep, write_json

OUT = RUNS / "inkling-v3-empf-loop-shortcuts"
PAIRED_OUT = OUT.with_name("inkling-v3-empf-raw-paired-band")
MODEL = BASE_DIR
PROMPTS = Path(__file__).with_name("prompts.json")


def read(path):
    return json.loads(path.read_text())


def resolve_formulation(root, requested=None):
    families = {
        read(path)["backend"]["family"] for path in root.glob("*/signature.json")
    }
    known = {PairedBandResponse.family: "paired", "inkling-deloop-band-empf": "legacy"}
    if families - known.keys() or len(families) > 1:
        raise ValueError("run directory contains incompatible training formulations")
    existing = known[next(iter(families))] if families else None
    if requested and existing and requested != existing:
        raise ValueError(f"run directory already contains {existing} checkpoints")
    return requested or existing or "paired"


def guard(device):
    if torch.cuda.mem_get_info(device)[0] < 5 * 2**30:
        raise RuntimeError("less than 5 GiB device memory free")
    with open("/proc/meminfo") as f:
        available = next(
            int(line.split()[1]) for line in f if line.startswith("MemAvailable:")
        )
    if available < 47 * 2**20:
        raise RuntimeError("less than 47 GiB host memory available")


def runtime(*, runtime_class=Runtime):
    dev = torch.device("cuda:0")
    guard(dev)
    free, total = torch.cuda.mem_get_info(dev)
    torch.cuda.set_per_process_memory_fraction(
        min(34 * 2**30, free - 5 * 2**30) / total, dev
    )
    rt = runtime_class(MODEL, str(dev), storage="resident")
    if rt.identity["files"]["model-00001-of-00001.safetensors"] != MASTER:
        raise RuntimeError("wrong Inkling reconstruction")
    return rt


def render_hash(parameters):
    h = sha256()
    for name, v in parameters.items():
        h.update(name.encode())
        h.update(v.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def up_weight(branch):
    # Core's shared-net projections use up. Historical LoRAs use lora_up.
    return (branch.up if hasattr(branch, "up") else branch.lora_up).weight


def raw(rt, dir, step, native, game, seed=SEED):
    attention = next(iter(native.slider.projections.values()))
    n_particles, particle_dim = native.particles.shape
    signature = game.signature
    extra = {}
    if "formulation" in signature:
        extra = {
            key: signature[key]
            for key in (
                "formulation",
                "basis_sha256",
                "pg_sources_sha256",
                "anima_source",
                "core_source",
                "hypergan_source",
                "inkling_source",
            )
            if key in signature
        }
    policy = getattr(getattr(game, "provider", None), "position_policy", None)
    if policy is not None:
        extra.update(position_policy=policy, rows_sha256=signature["rows_sha256"])
    save(
        dir / f"RAW-{step}.pt",
        dict(
            slider=native.slider.state_dict(),
            run=dict(
                weights_sha256=MASTER,
                targets=native.slider.names,
                rank=attention.rank,
                alpha=attention.rank * attention.scale,
                n_particles=n_particles,
                particle_dim=particle_dim,
                steps=step,
                seed=seed,
                teacher_passes=3,
                student_passes=1,
                pg_version=signature["pg_version"],
                core_version=version("particle-sliders-core"),
                recipe=game.recipe.name,
                response_binding=native.family,
                ema_decay=None,
                origin="fresh",
                effective_rates=game.base_lrs,
                parameters=sum(p.numel() for p in native.slider.parameters()),
                **extra,
            ),
        ),
    )


@torch.no_grad()
def heldout_targets(rt, slider):
    ids = [
        rt.tokenizer(p, return_tensors="pt").input_ids.to(rt.device)
        for p in read(PROMPTS)["heldout"]
    ]
    targets = []
    with slider.scaled(0.0):
        for prompt in ids:
            logits, states = forward(rt.model, prompt, 3)
            targets.append((logits.cpu(), [states[i].cpu() for i in BAND]))
    passes(rt, 1)
    return ids, targets


def record_latents(
    rt,
    slider,
    diagnostic_data,
    dest,
    arm,
    tick,
    *,
    strengths=(0.0, 0.25, 0.5, 0.75, 1.0),
    selector="mean_band_mse",
):
    scores = sweep(rt.model, slider, *diagnostic_data, strengths=strengths)
    path = dest / f"RAW-{tick}.pt"
    write_json(
        dest / f"fidelity-{tick}.json",
        dict(
            step=tick,
            raw_sha256=sha256(path.read_bytes()).hexdigest(),
            prompt_sha256=sha256(PROMPTS.read_bytes()).hexdigest(),
            prompts=len(diagnostic_data[0]),
            kl_direction="KL(teacher T3 || student T1)",
            selector=selector,
            metrics=scores[-1],
            strength_sweep=scores,
        ),
    )
    print(
        f"{arm} step {tick}: held-out mean band MSE {scores[-1]['mean_band_mse']:.5f}; "
        f"logit KL {scores[-1]['kl_to_teacher']:.5f}",
        flush=True,
    )

    return scores[-1]


def train(
    rt,
    data,
    arm,
    budget,
    seed=SEED,
    per_update=False,
    critic_kind="stock",
    *,
    schedule_steps=STEPS,
    game_factory=make_game,
    checkpoint_observer=observe_replies,
    position_sampler=None,
    observation_steps=None,
):
    if not 0 < budget <= schedule_steps:
        raise ValueError("update budget must fit the ParticleGAN schedule")
    measurement = {}
    if position_sampler is not None:
        if not per_update or position_sampler is not data.rows:
            raise ValueError(
                "position sampling requires the live rows and per-update evidence"
            )
        measurement["selector"] = "latest completed update at the requested budget"
    dest = OUT / arm
    dest.mkdir(parents=True, exist_ok=True)
    if next(blocking_stops(dest), None):
        print("Preserved stopped candidate", arm, flush=True)
        return
    passes(rt, 1)
    prompt_ids = (
        data.rows[0].row.neutral_ids
        if isinstance(data, BandPairs)
        else data[1][0].prompt_ids
    )
    probe = rt.tensor(prompt_ids)
    with torch.no_grad():
        plain = rt.model(input_ids=probe, use_cache=False).logits
    native, game = game_factory(
        rt, data, arm, seed, critic_kind, schedule_steps=schedule_steps
    )
    try:
        if (
            game.signature["objective"] != "g_adv+public_prior;d_adv+public_penalty"
            or game.loss.loss != "non_saturating"
        ):
            raise RuntimeError(
                "the Inkling rate search requires the product's non-saturating adversarial objective"
            )
        slider = native.slider
        with torch.no_grad():
            if any(
                torch.count_nonzero(up_weight(p)) for p in slider.projections.values()
            ):
                raise RuntimeError("fresh up-projection is nonzero")
            for strength in (0.0, 1.0):
                with slider.scaled(strength):
                    if not torch.equal(
                        plain, rt.model(input_ids=probe, use_cache=False).logits
                    ):
                        raise RuntimeError(
                            f"fresh slider differs from plain logits at strength {strength}"
                        )
        initial = {
            name: render_hash(module.state_dict())
            for name, module in (("slider", slider), ("critic", game.critic))
        }
        if critic_kind == "response-skip":
            if torch.count_nonzero(game.critic.shortcut_weight):
                raise RuntimeError("fresh direct critic projection is nonzero")
            initial["stock_critic"] = render_hash(
                {f"net.{k}": v for k, v in game.critic.net.state_dict().items()}
            )
        start_bank = native.particles.detach().clone()
        if not (dest / "signature.json").exists():
            write_json(dest / "signature.json", game.signature)
            write_json(dest / "initial.json", initial)
        elif read(dest / "initial.json") != initial:
            raise RuntimeError("fresh initialization changed before exact resume")
        full = dest / "FULL.pt"
        frames = dest / "frames"
        if per_update:
            frames.mkdir(exist_ok=True)
        if full.exists():
            state = torch.load(full, map_location="cpu", weights_only=True)
            frame = state.pop("inkling_frame", None)
            game.load_state_dict(state)
            if per_update and frame:
                if frame["step"] != game.completed_steps or frame["seed"] != seed:
                    raise RuntimeError("checkpoint and metric frame disagree")
                write_json(frames / f"{game.completed_steps}.json", frame)
        if game.completed_steps > budget or (
            game.completed_steps == budget
            and (dest / f"verification-{budget}.json").exists()
            and (dest / f"fidelity-{budget}.json").exists()
        ):
            if not (dest / f"RAW-{budget}.pt").exists():
                raise RuntimeError("missing requested finished checkpoint")
            return
        history_path = dest / "curve.json"
        history = read(history_path) if history_path.exists() else []
        history = [r for r in history if r["step"] <= game.completed_steps]
        if per_update:
            last = history[-1]["step"] if history else 0
            for n in range(last + 1, game.completed_steps + 1):
                history.append(read(frames / f"{n}.json")["optimizer_stats"])
        quarters = {budget * i // 4 for i in (1, 2, 3, 4)}
        reply_steps = set(range(REPLY_INTERVAL, budget + 1, REPLY_INTERVAL))
        observations = (
            reply_steps if observation_steps is None else set(observation_steps)
        )
        marks = reply_steps | {SCREEN, 448, 840, 1260, 1680, 2100, 2520, 2940, STEPS}
        measurements = quarters | marks | set(range(28, budget + 1, 28))
        if not observations <= measurements or (
            checkpoint_observer is observe_replies and not observations <= reply_steps
        ):
            raise ValueError("observation must use an eligible saved checkpoint")
        diagnostic_data = heldout_targets(rt, slider)
        if per_update and not (OUT / "fidelity-off.json").exists():
            baseline = sweep(rt.model, slider, *diagnostic_data, strengths=(0.0,))[0]
            write_json(OUT / "fidelity-off.json", baseline)
        restored = game.completed_steps
        if restored:
            immutable = dest / f"FULL-{restored}.pt"
            if restored in marks and not immutable.exists():
                os.link(full, immutable)
            if (not per_update or restored in measurements) and not (
                dest / f"RAW-{restored}.pt"
            ).exists():
                raw(rt, dest, restored, native, game, seed)
            if (not per_update or restored in measurements) and not (
                dest / f"fidelity-{restored}.json"
            ).exists():
                record_latents(
                    rt, slider, diagnostic_data, dest, arm, restored, **measurement
                )
            if restored in observations:
                checkpoint_observer(rt, slider, dest, restored)
        for tick in range(game.completed_steps + 1, budget + 1):
            if per_update or tick % 28 == 1:
                guard(rt.device)
            if position_sampler is not None:
                position_sampler.begin_update(game)
            with count_blocks(rt.model) if tick == 1 else nullcontext() as counts:
                stats = game.step()
            if position_sampler is not None:
                sampled = position_sampler.end_update(stats)
            if tick == 1:
                if counts != [
                    getattr(native, "optimizer_layer_calls", 4)
                    if i in getattr(native, "optimizer_blocks", BAND)
                    else 0
                    for i in range(24)
                ]:
                    raise RuntimeError(f"unexpected optimizer block calls {counts}")
                write_json(
                    dest / "execution.json",
                    dict(
                        first_step_native_block_calls=counts,
                        **(
                            {"frozen_prefix_replayed": list(rt.frozen_prefix_layers)}
                            if hasattr(rt, "frozen_prefix_layers")
                            else {}
                        ),
                        critic_architecture=type(game.critic).__name__,
                        critic_parameters=sum(
                            p.numel() for p in game.critic.parameters()
                        ),
                        **(
                            {
                                "direct_weights_updated": int(
                                    game.critic.shortcut_weight.count_nonzero()
                                )
                            }
                            if critic_kind == "response-skip"
                            else {}
                        ),
                        generator=type(game.opt_g).__name__,
                        critic=type(game.opt_d).__name__,
                        generator_class=type(game.loss).__module__,
                        penalty=type(game.penalty).__name__,
                        prior=type(game.spread).__name__,
                        base_frozen=all(
                            not p.requires_grad for p in rt.model.parameters()
                        ),
                    ),
                )
            history.append(
                {
                    k: stats[k]
                    for k in (
                        "step",
                        "d_adv",
                        "d_pen",
                        "g_loss",
                        "g_adv",
                        "prior_regularization",
                    )
                }
            )
            if tick in measurements and not per_update:
                save(full, game.state_dict())
                immutable = dest / f"FULL-{tick}.pt"
                if tick in marks and not immutable.exists():
                    os.link(full, immutable)
                write_json(history_path, history)
            if tick in measurements:
                raw(rt, dest, tick, native, game, seed)
                print(
                    f"{arm} {tick}/{budget} PG {game.signature['pg_version']} {game.recipe.name}, "
                    f"g_adv {stats['g_adv']:.4g}, d_adv {stats['d_adv']:.4g}",
                    flush=True,
                )
            if tick in marks:
                metric = record_latents(
                    rt, slider, diagnostic_data, dest, arm, tick, **measurement
                )
            elif tick in measurements:
                metric = record_latents(
                    rt,
                    slider,
                    diagnostic_data,
                    dest,
                    arm,
                    tick,
                    strengths=(1.0,),
                    **measurement,
                )
            elif per_update:
                metric = sweep(rt.model, slider, *diagnostic_data, strengths=(1.0,))[0]
            if per_update:
                frame = dict(
                    step=tick,
                    seed=seed,
                    g_loss=stats["g_loss"],
                    prompts=len(diagnostic_data[0]),
                    metrics=metric,
                    optimizer_stats=history[-1],
                )
                if position_sampler is not None:
                    frame["position_draws"] = sampled
                state = game.state_dict()
                state["inkling_frame"] = frame
                save(full, state)
                immutable = dest / f"FULL-{tick}.pt"
                if tick in marks and not immutable.exists():
                    os.link(full, immutable)
                write_json(frames / f"{tick}.json", frame)
                if tick in measurements:
                    write_json(history_path, history)
            if tick in observations:
                checkpoint_observer(rt, slider, dest, tick)
        with torch.no_grad(), slider.scaled(0.0):
            if not torch.equal(
                plain, rt.model(input_ids=probe, use_cache=False).logits
            ):
                raise RuntimeError("trained slider strength zero differs")
        changed = sum(
            bool(torch.count_nonzero(up_weight(p))) for p in slider.projections.values()
        )
        if (
            changed != len(slider.names)
            or torch.equal(native.particles, start_bank)
            or any(p.grad is not None for p in rt.model.parameters())
        ):
            raise RuntimeError(
                "missing routed-branch update, bank update or unexpected base gradient"
            )
        write_json(
            dest / f"verification-{budget}.json",
            dict(
                exact_zero=True,
                changed_branches=changed,
                bank_changed=True,
                base_frozen=True,
                critic_changed=render_hash(game.critic.state_dict())
                != initial["critic"],
                pg_version=game.signature["pg_version"],
                steps=game.completed_steps,
            ),
        )
    finally:
        native.slider.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, default=MODEL)
    ap.add_argument(
        "--formulation",
        choices=("paired", "legacy"),
        help="Fresh runs use Inkling prompt pairs and raw, fully connected band states. Existing runs retain their saved formulation.",
    )
    ap.add_argument(
        "--runs",
        type=Path,
        help="directory for immutable RAW, complete optimizer states and held-out latent measurements",
    )
    ap.add_argument(
        "--arms",
        nargs="+",
        default=["stock"],
        help="named product arm or g1p25_c0p8_b2p15 for independent multipliers",
    )
    ap.add_argument(
        "--budget", type=int, choices=[SCREEN, 1680, STEPS, 6000], required=True
    )
    ap.add_argument("--prompts", type=Path, default=PROMPTS)
    ap.add_argument(
        "--schedule-steps",
        type=int,
        help="Full recipe horizon, including during screening",
    )
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--critic", choices=("stock", "response-skip"), default="stock")
    ap.add_argument(
        "--metrics-every-update",
        action="store_true",
        help="Save total generator loss and full held-out MSE and logit KL after each optimizer update.",
    )
    args = ap.parse_args()
    for arm in args.arms:
        factors(arm)
    OUT = args.runs or (OUT if args.formulation == "legacy" else PAIRED_OUT)
    MODEL = args.model
    PROMPTS = args.prompts
    horizon = (
        args.schedule_steps
        if args.schedule_steps is not None
        else max(args.budget, STEPS)
    )
    if horizon < args.budget:
        ap.error("training budget exceeds recipe horizon")
    try:
        formulation = resolve_formulation(OUT, args.formulation)
    except ValueError as error:
        ap.error(str(error))
    if formulation == "paired" and args.critic != "stock":
        ap.error("the prompt-paired formulation uses Inkling’s stock critic")
    hold = OUT / "HOLD_LONG_RUN.json"
    if hold.exists():
        policy = read(hold)
        if args.budget > policy["max_updates"] and (
            args.arms != [policy.get("selected_arm")]
            or args.budget > policy.get("selected_max_updates", 0)
            or os.environ.get("CUDA_VISIBLE_DEVICES", "0")
            != str(policy.get("device", 0))
        ):
            ap.error(
                "Only the selected 112-step checkpoint may continue on its assigned GPU."
            )
    rt = runtime()
    # Older RAWs may predate the full latent sweep. Reuse a resident host to
    # recover those measurements once without replaying training or ARC.
    if args.budget > SCREEN:
        from fidelity_empf import measure

        OUT.mkdir(parents=True, exist_ok=True)
        with (OUT / ".initial-fidelity.lock").open("a") as ledger:
            try:
                fcntl.flock(ledger, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                pass
            else:
                measure(
                    rt, root=OUT, max_step=SCREEN, arms=args.arms, prompts_path=PROMPTS
                )
    prepare_rows = prepare_band if formulation == "paired" else prepare
    data = prepare_rows(rt, read(PROMPTS)["train"])
    print(
        f"Captured native teacher targets across the 12 loop layers for {formulation} EMPF",
        flush=True,
    )
    for arm in args.arms:
        (OUT / arm).mkdir(parents=True, exist_ok=True)
        with (OUT / arm / ".training.lock").open("a") as ledger:
            fcntl.flock(ledger, fcntl.LOCK_EX | fcntl.LOCK_NB)
            train(
                rt,
                data,
                arm,
                args.budget,
                args.seed,
                args.metrics_every_update or formulation == "paired",
                args.critic,
                schedule_steps=horizon,
            )
