"""Inspect the pinned Inkling Joint2 experiment. Only --train starts a fresh screen."""

import argparse
import json
import os
from functools import partial
from importlib.metadata import version
from pathlib import Path

# The frozen pairs used native PyTorch convolution on CUDA. Transformers
# 5.27 otherwise tries to fetch an optional kernel even on an offline host.
os.environ.setdefault("USE_HUB_KERNELS", "NO")

import run_empf as runner
import torch
from activation_prefix import prepare_prefix
from anima_joint2 import RESPONSE_WIDTH, SITES, Joint2Corpus, check_release, create_game
from continue_memory_screen import verified_raw
from empf_band import BandPairs
from inkling2_sliders.paired_runtime import SHARD, Runtime
from particle_sliders import joint2
from particlegan import get_recipe
from reasoning_teacher import records_from_cache
from run_fresh_whole_prefix_v17 import (
    ARCHIVE,
    BASIS,
    DIAGNOSTICS,
    MEMORY_CACHE,
    PREFIX,
    SOURCE,
)
from run_loop_exit_memory_screen import attach_memories
from run_paired_campaign import BUDGET, SCREEN, SEED
from run_reasoning_screen import digest, frozen_json, measure
from safetensors import safe_open
from verify_anima_joint2 import verify

from deloop_inkling.joint2_slider import (
    ANIMA_SOURCE,
    CORE_SOURCE,
    CORE_VERSION,
    FAMILY,
    FORMS,
    HYPERGAN_SOURCE,
    INKLING_SOURCE,
    PG_PROFILE,
    PG_SOURCE,
    PG_SOURCES_SHA,
    PG_VERSION,
    PG_WHEEL_SHA,
    load_joint2_checkpoint,
)
from deloop_inkling.native_inkling import BAND, MASTER

CONTROL = ARCHIVE / "inkling-v3-anima-paired-cycle28-pg0162-seed18"
REFERENCE = CONTROL / "probe-anima-cycle28-112.json"
PROMPTS = DIAGNOSTICS / "data/prompts-448.json"


def protocol(form):
    """Reuse Cycle28's frozen split, directions, rates and 112-step reference."""
    check_release()
    if os.environ["USE_HUB_KERNELS"].upper() not in {"NO", "0", "FALSE", "OFF"}:
        raise ValueError("the frozen Inkling cache requires USE_HUB_KERNELS=NO")
    if (
        digest(CONTROL / "protocol.json")
        != "1a0f6e65d1257d3bff41cc6043f781d1cdbb655d7bb69f28946da14dc3c30432"
        or digest(REFERENCE)
        != "0c1ca7743b38a79f90f28898fc1a3ec2f4e47b9035bd54a665d364b1acfef186"
    ):
        raise ValueError("the frozen Cycle28 reference changed")
    previous = runner.read(CONTROL / "protocol.json")
    shared = {
        "base_sha256": MASTER,
        "seed": SEED,
        "teacher_passes": 3,
        "student_passes": 1,
        "training_rows": 448,
        "heldout_rows": 32,
        "corpus_sha256": digest(SOURCE / "data/teacher-prompts.json"),
        "memory_manifest_sha256": digest(MEMORY_CACHE / "data/complete.json"),
        "fixed_memory_basis_sha256": digest(BASIS),
        "schedule_steps": BUDGET,
        "updates": SCREEN,
        "recipe_overrides": previous["recipe_overrides"],
        "effective_lrs": previous["effective_lrs"],
        "sigma_shared_noise": joint2.SIGMA,
        "ema_decay": None,
    }
    if previous["recipe"] != "unified_v17" or any(
        previous[k] != value for k, value in shared.items()
    ):
        raise ValueError(
            "the paired Inkling control differs from the planned comparison"
        )
    split = runner.read(SOURCE / "data/teacher-prompts.json")
    if (
        len(split["train"]) != 448
        or len(split["probe"]) != 32
        or len({r["id"] for r in split["train"] + split["probe"]}) != 480
        or [r["id"] for r in split["probe"]]
        != [r["id"] for r in runner.read(REFERENCE)["items"]]
    ):
        raise ValueError("expected the identical disjoint 448/32 prompt split")
    if (
        digest(PROMPTS)
        != "680c84e605fc02f95783f31d55630d9386912d24060ae7e5b2ab102c0a417fc5"
        or digest(PREFIX / "prefix-qualification.json")
        != "f087827bd3b325a35a5039484bd29ad28a420e8184a57fa075ff3fdf8b517a69"
        or digest(SOURCE / "data/native-pairs/complete.json")
        != "a9094caded992b241e702628782036d526360346be63decd11ab78fa32b89973"
    ):
        raise ValueError(
            "frozen prefix, diagnostic prompts or paired-state manifest changed"
        )
    return {
        **shared,
        "origin": "fresh",
        "recipe": joint2.PRESET,
        "reference_recipe": previous["recipe"],
        "use_hub_kernels": False,
        "transport_weight": get_recipe(joint2.PRESET).rhbi_cond_ot_weight,
        "hypergan_source": HYPERGAN_SOURCE,
        "inkling_source": INKLING_SOURCE,
        "runtime": {
            name: version(name)
            for name in (
                "hypergan",
                "torch",
                "transformers",
                "triton",
                "accelerate",
                "safetensors",
                "numpy",
                "particle-slider-merging",
            )
        },
        "response_binding": FAMILY,
        "formulation": joint2.geometry(form),
        "anima_source": ANIMA_SOURCE,
        "core": CORE_VERSION,
        "core_source": CORE_SOURCE,
        "particlegan": PG_VERSION,
        "pg_source_profile": PG_PROFILE,
        "pg_commit": PG_SOURCE,
        "wheel_sha256": PG_WHEEL_SHA,
        "pg_sources_sha256": PG_SOURCES_SHA,
        "batch_size": 2,
        "band": list(BAND),
        "attention": ["q_proj", "o_proj"],
        "memory_basis_width": 128,
        "message_gains": len(BAND),
        "sites": SITES,
        "transport_response_width": RESPONSE_WIDTH,
        "transport_context": "Core capture of frozen target then neutral, including memory",
        "transport_context_width": 2 * RESPONSE_WIDTH,
        "selector": "latest completed update at the requested budget",
        "mse_role": "stability diagnostic only",
        "reference_sha256": digest(REFERENCE),
    }


def mapped_verification_runtime(device):
    """Use the native CUDA decoder with a smaller resident expert set on a shared GPU."""
    free, total = torch.cuda.mem_get_info(device)
    torch.cuda.set_per_process_memory_fraction(
        min(12 * 2**30, free - 5 * 2**30) / total, device
    )
    rt = Runtime(runner.MODEL, str(device), storage="mmap")
    # Runtime has already verified this shard. The shipped mmap profile
    # keeps eight expert layers resident, leaving little room for backward
    # on a busy card. Stage the same packed rows as the other mapped layers.
    resident = {6, 11, 17}
    with safe_open(rt.path / SHARD, framework="pt", device="cpu") as shard:
        for i in set(rt.identity["resident_expert_layers"]) - resident:
            experts = rt.model.model.layers[i].mlp.experts
            experts.load_packed(
                shard, f"model.llm.layers.{i}.mlp.experts", device, resident=False
            )
    rt.identity["resident_expert_layers"] = sorted(resident)
    torch.cuda.empty_cache()
    return rt


def prepare(plan, *, checking, storage):
    device = torch.device("cuda:0")
    runner.guard(device)
    if storage == "resident":
        rt = runner.runtime(runtime_class=Runtime)
    else:
        if not checking:
            raise ValueError("mapped storage is for zero-update checks only")
        rt = mapped_verification_runtime(device)
    if rt.identity["files"][SHARD] != MASTER:
        raise ValueError("wrong Inkling Unbound v3 master")
    # The host advertises its own original Transformers checkout. Record the
    # actual installed runtime independently, including any compatibility pin.
    rt.identity["host_transformers_reference"] = rt.identity["transformers"]
    rt.identity["transformers"] = version("transformers")
    rt.identity["inkling_source"] = INKLING_SOURCE
    records, corpus = records_from_cache(SOURCE, limit=2 if checking else None)
    train, probes = records[:448], records[448:]
    if corpus != plan["corpus_sha256"] or len(records) != (2 if checking else 480):
        raise ValueError("wrong number or provenance of native pairs")
    if not checking:
        runner.PROMPTS = PROMPTS
        diagnostic = [
            rt.tokenizer(p, return_tensors="pt").input_ids.to(device)
            for p in runner.read(PROMPTS)["heldout"]
        ]
        prefix = prepare_prefix(rt, records, diagnostic)
        prefix.enter()
        prefix.keep_training_prefix_only()
        rt.frozen_prefix_layers = tuple(range(BAND.start))
    runner.guard(device)
    attach_memories(MEMORY_CACHE, train)
    data = BandPairs(
        {row["row"].neutral_ids: row["entry"] for row in train},
        Joint2Corpus(train, corpus, plan["memory_manifest_sha256"], rt),
        None,
    )
    directions = torch.load(BASIS, map_location="cpu", weights_only=True)["absolute128"]
    factory = partial(
        create_game,
        directions=directions,
        rates=plan["recipe_overrides"],
        form=plan["formulation"]["critic"],
    )
    return rt, data, probes, factory


def screen(root, arm, plan):
    # A new profile may never resume or overwrite a Cycle28 or EMPF directory.
    root.mkdir(parents=True, exist_ok=False)
    frozen_json(root / "protocol.json", plan)
    frozen_json(
        root / "graph.json",
        {
            "winner": arm,
            "run_id": root.name,
            "name": f"Inkling · {arm} · PG {PG_VERSION}",
            "budget": SCREEN,
            "seed": SEED,
            "measurement_interval": 1,
        },
    )
    rt, data, probes, factory = prepare(plan, checking=False, storage="resident")
    runner.OUT = root
    runner.train(
        rt,
        data,
        arm,
        SCREEN,
        SEED,
        per_update=True,
        schedule_steps=BUDGET,
        game_factory=factory,
    )
    folder = root / arm
    proof = runner.read(folder / f"verification-{SCREEN}.json")
    if (
        proof["steps"] != SCREEN
        or proof["changed_branches"] != 25
        or not all(
            proof[key]
            for key in ("base_frozen", "exact_zero", "bank_changed", "critic_changed")
        )
    ):
        raise ValueError("incomplete training verification")
    raw = verified_raw(folder, SCREEN)
    result = measure(
        rt, root, f"{arm}-{SCREEN}", probes, raw, loader=load_joint2_checkpoint
    )
    previous = runner.read(REFERENCE)
    frozen_json(
        root / "comparison.json",
        {
            "checkpoint_policy": plan["selector"],
            "metric": "mean answer-position band MSE on 32 held-out prompts, strength 1",
            "use": plan["mse_role"],
            "step": SCREEN,
            "reference": "anima-paired-cycle28",
            "reference_raw_sha256": previous["raw_sha256"],
            "raw_sha256": digest(raw),
            "reference_mse": previous["mean_band_mse"],
            "candidate_mse": result["mean_band_mse"],
            "mse_change": result["mean_band_mse"] - previous["mean_band_mse"],
        },
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--formulation", choices=["joint2"], default="joint2")
    parser.add_argument("--critic", choices=FORMS, default=joint2.PLAIN_FORM)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check",
        action="store_true",
        help="inspect release and data locks (default, no GPU)",
    )
    mode.add_argument(
        "--verify",
        action="store_true",
        help="two real CUDA pairs, forward/backward only",
    )
    mode.add_argument(
        "--train", action="store_true", help="start a fresh 112-update screen"
    )
    parser.add_argument(
        "--runs", type=Path, help="a new output directory, required only for --train"
    )
    parser.add_argument(
        "--storage",
        choices=["resident", "mmap"],
        default="resident",
        help="native weight storage for --verify",
    )
    args = parser.parse_args(argv)
    if args.train != (args.runs is not None):
        parser.error("--train and --runs must be supplied together")
    if args.storage != "resident" and not args.verify:
        parser.error("mapped storage is for --verify only")
    plan = protocol(args.critic)
    arm = f"anima-{args.critic}"
    if args.train:
        screen(args.runs, arm, plan)
        return
    report = {"plan": plan, "optimizer_updates": 0}
    if args.verify:
        rt, data, _, factory = prepare(plan, checking=True, storage=args.storage)
        report["verification"] = verify(rt, data, factory, arm, SEED, BUDGET)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
