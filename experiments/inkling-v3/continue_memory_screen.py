"""Exactly resume the frozen layer-17 latent-MSE leader on the matched cohort."""

import argparse
import ast
import fcntl
import hashlib
import json
import sys
from contextlib import contextmanager, nullcontext
from functools import partial
from pathlib import Path
from types import ModuleType

import run_empf as runner
import run_loop_exit_memory_screen as current
import torch
from aligned_loop_memory_slider import load_aligned_memory_checkpoint
from checkpoint_replies import observe_replies
from confirm_hidden_value import MEMORY_AUDIT_SHA, confirm_final_arc
from loop_exit_memory_slider import (
    MEMORY_FAMILY,
    LoopExitMemorySlider,
    load_loop_exit_memory_checkpoint,
)
from reasoning_benchmark import paired
from replay_arc_checkpoint import PANEL_SHA
from run_aligned_loop_memory_screen import ARM as ALIGNED_ARM
from run_aligned_loop_memory_screen import aligned_game_factory
from run_paired_campaign import BUDGET, SCREEN, SEED
from run_reasoning_screen import digest, frozen_json, measure
from search_checkpoint_alpha import encoded
from value_path_benchmark import verify
from verify_value_resume import ITERATION_STATS, compare

from deloop_inkling.native_inkling import set_passes

EXTENSION = 448
CURVE_STEPS = (112, 200, 224, 400, EXTENSION)


@contextmanager
def sealed_main(path, expected_sha):
    """Restore the original script's class namespace without invoking its CLI."""
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != expected_sha:
        raise ValueError("archived training source differs from the FULL signature")
    tree = ast.parse(source, filename=str(path))
    guard = tree.body.pop()
    expected_guard = ast.parse('if __name__ == "__main__": pass').body[0].test
    if not isinstance(guard, ast.If) or ast.dump(guard.test) != ast.dump(
        expected_guard
    ):
        raise ValueError("the archived training source has no original CLI guard")
    prior = sys.modules["__main__"]
    original = ModuleType("__main__")
    original.__file__ = str(path)
    sys.modules["__main__"] = original
    try:
        exec(compile(tree, str(path), "exec"), original.__dict__)  # noqa: S102
        yield original
    finally:
        sys.modules["__main__"] = prior


def verified_raw(folder, step):
    raw = folder / f"RAW-{step}.pt"
    metrics = runner.read(folder / f"fidelity-{step}.json")
    if digest(raw) != metrics["raw_sha256"]:
        raise ValueError(f"the step-{step} RAW differs from its frozen measurement")
    return raw


def choose(original, aligned, release=None):
    entries = []
    for root, arm in ((original, current.ARM), (aligned, ALIGNED_ARM)):
        selection = runner.read(root / "selection.json")
        probe = runner.read(root / "probe-112.json")
        raw = verified_raw(root / arm, SCREEN)
        if (
            selection["update"] != SCREEN
            or selection["depth"] != 1
            or selection["strength"] != 1.0
            or selection["matched_probe_mse"] != probe["mean_band_mse"]
            or selection["checkpoint_sha256"] != probe["raw_sha256"]
            or probe["raw_sha256"] != digest(raw)
            or probe["n"] != 32
        ):
            raise ValueError("invalid frozen 112-update selection")
        entries.append((root, arm, selection))
    chosen = min(entries, key=lambda entry: entry[2]["matched_probe_mse"])
    if not chosen[2]["arc_admitted"]:
        raise ValueError(
            "neither memory candidate beat the matched latent-MSE controls"
        )
    if release is None:
        return chosen

    base, base_arm, base_selection = chosen
    protocol = runner.read(release / "release-comparison.json")
    selection = runner.read(release / "selection.json")
    probe = runner.read(release / "probe-112.json")
    old_probe = runner.read(base / "probe-112.json")
    arm = protocol["architecture"]
    raw = verified_raw(release / arm, SCREEN)
    verified = runner.read(raw.parent / f"verification-{SCREEN}.json")
    if (
        Path(protocol["baseline"]) != base
        or arm != base_arm
        or protocol["screen_updates"] != SCREEN
        or protocol["baseline_raw_sha256"] != base_selection["checkpoint_sha256"]
        or selection["pg012_raw_sha256"] != base_selection["checkpoint_sha256"]
        or selection["pg012_mse"] != base_selection["matched_probe_mse"]
        or selection["release_mse"] != probe["mean_band_mse"]
        or selection["raw_sha256"] != probe["raw_sha256"]
        or probe["raw_sha256"] != digest(raw)
        or [item["id"] for item in probe["items"]]
        != [item["id"] for item in old_probe["items"]]
        or verified["steps"] != SCREEN
        or not (verified["exact_zero"] and verified["base_frozen"])
    ):
        raise ValueError("the released checkpoint does not match the frozen comparison")
    improves = selection["release_mse"] < selection["pg012_mse"]
    if selection["arc_admitted"] != improves:
        raise ValueError("the release comparison must select on latent MSE")
    if not improves:
        return chosen
    return (
        release,
        arm,
        {
            "checkpoint_sha256": selection["raw_sha256"],
            "matched_probe_mse": selection["release_mse"],
            "arc_admitted": True,
        },
    )


def load_full(path, step):
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    frame = state.pop("inkling_frame")
    if (
        state["completed_steps"] != step
        or frame["step"] != step
        or frame["seed"] != SEED
    ):
        raise ValueError("FULL does not match the committed update and seed")
    return state, frame


def preflight(rt, data, root, arm, factory, output):
    folder = root / arm
    full_path = folder / f"FULL-{SCREEN}.pt"
    full, frame = load_full(full_path, SCREEN)
    raw_path = verified_raw(folder, SCREEN)
    raw = torch.load(raw_path, map_location="cpu", weights_only=True, mmap=True)
    names = full["config"]["backend"]["adapter_names"]
    if (
        raw["run"]["steps"] != SCREEN
        or raw["run"]["pg_version"] != full["config"]["pg_version"]
        or raw["run"]["ema_decay"] is not None
        or json.loads(json.dumps(frame)) != runner.read(folder / "frames/112.json")
        or len(names) != len(full["network"])
        or any(
            not torch.equal(full["network"][f"weights.{i}"], raw["slider"][n])
            for i, n in enumerate(names)
        )
    ):
        raise ValueError("the full and inference packets disagree at update 112")
    proof = output / "resume-112.json"
    if proof.exists():
        saved = runner.read(proof)
        if saved["raw_sha256"] != digest(raw_path) or saved["full_sha256"] != digest(
            full_path
        ):
            raise ValueError("the checkpoint changed after exact resume qualification")
        return
    set_passes(rt.model, 1)
    native, game = factory(rt, data, arm, SEED, "stock", schedule_steps=BUDGET)
    try:
        game.load_state_dict(full)
        tensors = compare(game.state_dict(), full)
        evidence = root / "resume-evidence/pair.json"
        replay = None
        if evidence.is_file():
            pair = runner.read(evidence)
            previous, after = [
                evidence.parent / pair[label] for label in ("previous", "next")
            ]
            if (
                digest(previous) != pair["previous_sha256"]
                or digest(after) != pair["next_sha256"]
            ):
                raise ValueError("the uninterrupted resume reference changed")
            first, second = (
                int(path.stem.split("-")[-1]) for path in (previous, after)
            )
            reference, saved_frame = load_full(after, second)
            replay_input, _ = load_full(previous, first)
            if second != first + 1:
                raise ValueError(
                    "resume qualification requires consecutive live snapshots"
                )
            game.load_state_dict(replay_input)
            stats = game.step()
            if any(
                stats[key] != saved_frame["optimizer_stats"][key]
                for key in ITERATION_STATS
            ):
                raise ValueError("the resumed update changed an optimizer statistic")
            replay = {
                "from": first,
                "to": second,
                "exact_tensors": compare(game.state_dict(), reference),
            }
        frozen_json(
            proof,
            {
                "step": SCREEN,
                "full_sha256": digest(full_path),
                "raw_sha256": digest(raw_path),
                "exact_loaded_tensors": tensors,
                "uninterrupted_replay": replay,
            },
        )
    finally:
        native.slider.close()


def confirm(rt, root, source, output, raw, step, loader, *, whole_prefix_control=None):
    fixed = source.parent / "inkling-v3-empf-loop-shortcuts/panels.json"
    release = root / "release-comparison.json"
    control = Path(runner.read(release)["baseline"]) if release.is_file() else root
    case_name = "pg016" if release.is_file() else "selected_value112"
    if whole_prefix_control is not None:
        control, case_name = whole_prefix_control, "pg016"
    audit = control / "independent96.json"
    if digest(fixed) != PANEL_SHA or digest(audit) != MEMORY_AUDIT_SHA:
        raise ValueError("matched ARC panels changed")
    inputs = {
        "separate96": (encoded(rt, runner.read(fixed)["new96"]), PANEL_SHA),
        "audit96": (encoded(rt, runner.read(audit)), MEMORY_AUDIT_SHA),
    }
    destination = output / "confirmation"
    destination.mkdir(exist_ok=True)
    candidate = verify(
        rt, ("selected", raw, step, 1.0, 1, 1, loader), inputs, destination
    )
    start_raw = verified_raw(raw.parent, SCREEN)
    original = verify(
        rt,
        (case_name, start_raw, SCREEN, 1.0, 1, 1, loader),
        inputs,
        root / "confirmation",
    )
    teacher = {}
    for label, (_, panel_sha) in inputs.items():
        evidence = runner.read(control / "confirmation" / f"teacher-{label}.json")
        config = evidence["config"]
        if (
            config["panel_sha256"] != panel_sha
            or config["native_passes"] != 3
            or config["bridge_iterations"] != 1
            or config["strength"] != 0.0
        ):
            raise ValueError("native teacher ARC control changed")
        teacher[label] = evidence["outcome"]
    rows = {
        label: {
            "selected": candidate[label]["correct"],
            "start_112": original[label]["correct"],
            "teacher": teacher[label]["correct"],
            "paired_start": paired(candidate[label], original[label]),
            "paired_teacher": paired(candidate[label], teacher[label]),
        }
        for label in inputs
    }
    frozen_json(destination / "paired.json", rows)
    confirm_final_arc(
        rt,
        output,
        source / "goal-audit/independent81.json",
        raw,
        loader,
        {"selected_value112": candidate, "teacher": teacher},
        step=step,
    )
    return rows


def report(output, frozen, best, scores):
    lines = [
        "# Exact continuation of the Inkling memory winner",
        "",
        "| Updates | Held-out latent MSE | Four-option KL | Teacher choices /32 |",
        "| ---: | ---: | ---: | ---: |",
    ]
    for step, row in frozen.items():
        lines.append(
            f"| {step} | {row['mean_band_mse']:.5f} | {row['option_kl']:.5f} | {row['teacher_choice_agreement']} |"
        )
    lines.extend(
        ("", f"Latent MSE selected update {best} on the same 32 questions.", "")
    )
    if scores:
        lines.extend(
            (
                "| ARC panel | Step 112 /96 | Selected /96 | Native T3 /96 |",
                "| --- | ---: | ---: | ---: |",
            )
        )
        for title, key in (("Separate", "separate96"), ("Memory audit", "audit96")):
            row = scores[key]
            lines.append(
                f"| {title} | {row['start_112']} | {row['selected']} | {row['teacher']} |"
            )
        lines.extend(("", "[Paired ARC details](confirmation/paired.json)"))
    lines.extend(("", "[Resume verification](resume-112.json)"))
    pending = output / "RESULTS.tmp"
    pending.write_text("\n".join(lines) + "\n")
    pending.replace(output / "RESULTS.md")


def release_factory(root, arm, source, aligned):
    from run_pg016_memory_screen import release_game

    signature = runner.read(root / arm / "signature.json")
    if (
        digest(Path(release_game.__code__.co_filename))
        != signature["conditional_binding_sha256"]
    ):
        raise ValueError(
            "the 0.16 training entry point changed after the frozen screen"
        )
    protocol = runner.read(root / "release-comparison.json")
    if arm == ALIGNED_ARM:
        parent, _ = aligned_game_factory(aligned, source)
        slider = parent.keywords["slider_factory"]
        family = parent.keywords["family"]
        loader = load_aligned_memory_checkpoint
    else:
        slider, family, loader = (
            LoopExitMemorySlider,
            MEMORY_FAMILY,
            load_loop_exit_memory_checkpoint,
        )
    return partial(
        release_game,
        recipe=protocol["recipe"],
        rates=protocol["recipe_overrides"],
        slider=slider,
        family=family,
    ), loader


def whole_prefix_winner(unrestricted, aligned, root):
    from run_whole_prefix_memory_screen import ARM

    baseline, _, old = choose(unrestricted, aligned)
    plan = runner.read(root / "comparison.json")
    selected = runner.read(root / "selection.json")
    candidate = runner.read(root / "probe-112.json")
    prior = runner.read(aligned / "probe-112.json")
    folder = root / ARM
    raw = verified_raw(folder, SCREEN)
    verified = runner.read(folder / "verification-112.json")
    if (
        baseline != aligned
        or plan["architecture"] != ARM
        or plan["updates"] != SCREEN
        or plan["reference_checkpoint_sha256"] != old["checkpoint_sha256"]
        or selected["pg012_raw_sha256"] != old["checkpoint_sha256"]
        or selected["pg012_mse"] != old["matched_probe_mse"]
        or selected["release_mse"] != candidate["mean_band_mse"]
        or selected["raw_sha256"] != candidate["raw_sha256"]
        or digest(raw) != selected["raw_sha256"]
        or candidate["n"] != 32
        or [x["id"] for x in candidate["items"]] != [x["id"] for x in prior["items"]]
        or verified["steps"] != SCREEN
        or verified["changed_branches"] != 25
        or not (
            verified["exact_zero"]
            and verified["base_frozen"]
            and verified["bank_changed"]
        )
        or not selected["arc_admitted"]
        or selected["release_mse"] >= selected["pg012_mse"]
        or not (root / "confirmation/paired.json").is_file()
    ):
        raise ValueError(
            "whole-prefix continuation requires the fully measured 112-update winner"
        )
    return (
        root,
        ARM,
        {
            "checkpoint_sha256": selected["raw_sha256"],
            "matched_probe_mse": selected["release_mse"],
            "arc_admitted": True,
        },
    )


def whole_prefix_factory(root, arm, source):
    from run_whole_prefix_memory_screen import make_game
    from whole_prefix_memory_slider import (
        WholePrefixMemorySlider,
        load_whole_prefix_checkpoint,
    )

    signature = runner.read(root / arm / "signature.json")
    comparison = runner.read(root / "comparison.json")
    basis_path = root / "full-token-bases.pt"
    basis = torch.load(basis_path, map_location="cpu", weights_only=True, mmap=True)
    backend = signature["backend"]
    if (
        digest(Path(make_game.__code__.co_filename))
        != signature["whole_prefix_game_sha256"]
        or digest(basis_path) != backend["fixed_memory_basis_sha256"]
        or digest(basis_path) != comparison["basis_sha256"]
        or basis["corpus_sha256"] != digest(source / "data/teacher-prompts.json")
        or signature["recipe"]["name"] != "empf"
        or signature["pg_version"] != comparison["particlegan"]
    ):
        raise ValueError("the whole-prefix training entry point or fixed basis changed")
    fields = (
        "memory_rank",
        "memory_alpha",
        "memory_output",
        "fixed_memory_basis_sha256",
        "released_optimizer_recipe",
    )
    return partial(
        make_game,
        slider=partial(WholePrefixMemorySlider, directions=basis["absolute128"]),
        rates=comparison["rates"],
        metadata={field: backend[field] for field in fields},
    ), load_whole_prefix_checkpoint


def run(
    source, roles, original, unrestricted, aligned, release=None, whole_prefix=None
):
    root, arm, selection = (
        whole_prefix_winner(unrestricted, aligned, whole_prefix)
        if whole_prefix is not None
        else choose(unrestricted, aligned, release)
    )
    output = root / "continuation-448"
    output.mkdir(exist_ok=True)
    for final_arc in (
        root / "final-arc/paired.json",
        root / "memory-gain-search/final-arc/paired.json",
    ):
        if not final_arc.is_file():
            continue
        final = runner.read(final_arc)
        if (
            final["checkpoint_sha256"] == selection["checkpoint_sha256"]
            and final["scores"]["student"] >= final["scores"]["teacher"]
        ):
            print(
                "The frozen memory winner already matched the teacher on the reserved ARC panel.",
                flush=True,
            )
            return
    frozen_json(
        output / "plan.json",
        {
            "arm": arm,
            "selected_at": SCREEN,
            "raw_sha256": selection["checkpoint_sha256"],
            "selected_mse": selection["matched_probe_mse"],
            "seed": SEED,
            "budget": EXTENSION,
            "schedule_steps": BUDGET,
        },
    )
    frozen_json(
        output / "graph.json",
        {
            "winner": arm,
            "run_id": (
                "inkling-memory-whole-prefix-empf-448"
                if root == whole_prefix
                else "inkling-memory-winner-448"
            ),
            "name": "Inkling · layer-17 memory winner · 448 updates",
            "budget": EXTENSION,
            "seed": SEED,
            "measurement_interval": 1,
        },
    )
    folder = root / arm
    base = runner.read(folder / "signature.json")["implementation_sources"]
    binding = (
        sealed_main(
            unrestricted / "resume-source/run_loop_exit_memory_screen.py",
            base["__main__"],
        )
        if root == unrestricted
        else nullcontext(current)
    )
    with binding as memory:
        if root == whole_prefix:
            factory, loader = whole_prefix_factory(root, arm, source)
        elif root == release:
            factory, loader = release_factory(root, arm, source, aligned)
        elif root == unrestricted:
            factory, loader = memory.make_game, load_loop_exit_memory_checkpoint
        else:
            factory, _ = aligned_game_factory(root, source)
            loader = load_aligned_memory_checkpoint
        defer_full_model_eval = root == whole_prefix
        rt, records, _, prefix = memory.prepare(
            roles, source, original, screen_only=defer_full_model_eval
        )
        runner.OUT = root
        memory.attach_memories(unrestricted, records)
        population = records[:448]
        data = memory.BandPairs(
            {row["row"].neutral_ids: row["entry"] for row in population},
            memory.MemoryCorpus(
                population,
                digest(source / "data/teacher-prompts.json"),
                digest(unrestricted / "data/complete.json"),
                rt,
            ),
            None,
        )

        def replies(runtime, slider, directory, step):
            if defer_full_model_eval:
                print(f"Saved update {step} for frozen reply sampling", flush=True)
                return
            with prefix.full_model() if prefix is not None else nullcontext():
                observe_replies(runtime, slider, directory, step)

        with (folder / ".training.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            cursor = torch.load(
                folder / "FULL.pt", map_location="cpu", weights_only=True, mmap=True
            )
            step = cursor["completed_steps"]
            if not SCREEN <= step <= EXTENSION or (
                step == SCREEN
                and digest(folder / "FULL.pt") != digest(folder / "FULL-112.pt")
            ):
                raise ValueError("rolling resume cursor differs from the selected run")
            preflight(rt, data, root, arm, factory, output)
            if root == whole_prefix:
                torch.cuda.empty_cache()
            runner.train(
                rt,
                data,
                arm,
                EXTENSION,
                SEED,
                per_update=True,
                schedule_steps=BUDGET,
                game_factory=factory,
                checkpoint_observer=replies,
            )
        verification = runner.read(folder / f"verification-{EXTENSION}.json")
        if not (
            verification["steps"] == EXTENSION
            and verification["exact_zero"]
            and verification["base_frozen"]
            and verification["bank_changed"]
            and verification["changed_branches"] == 25
        ):
            raise ValueError("incomplete memory continuation")
        frozen = {112: runner.read(root / "probe-112.json")}
        for step in CURVE_STEPS[1:]:
            frozen[step] = measure(
                rt,
                output,
                str(step),
                records[448:],
                verified_raw(folder, step),
                loader=loader,
            )
        best = min(frozen, key=lambda step: (frozen[step]["mean_band_mse"], step))
        frozen_json(
            output / "selection.json",
            {
                "selected_update": best,
                "raw_sha256": frozen[best]["raw_sha256"],
                "rows": {
                    str(step): {
                        k: row[k]
                        for k in (
                            "mean_band_mse",
                            "option_kl",
                            "teacher_choice_agreement",
                            "raw_sha256",
                        )
                    }
                    for step, row in frozen.items()
                },
            },
        )
        print(
            f"Selected update {best} at MSE {frozen[best]['mean_band_mse']:.5f}",
            flush=True,
        )
        scores = None
        if best > SCREEN and not defer_full_model_eval:
            with prefix.full_model() if prefix is not None else nullcontext():
                scores = confirm(
                    rt,
                    root,
                    source,
                    output,
                    verified_raw(folder, best),
                    best,
                    loader,
                    whole_prefix_control=aligned if root == whole_prefix else None,
                )
        report(output, frozen, best, scores)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "roles", "original", "unrestricted", "aligned"):
        p.add_argument(name, type=Path)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--release", type=Path)
    group.add_argument("--whole-prefix", type=Path)
    args = p.parse_args()
    run(
        args.source,
        args.roles,
        args.original,
        args.unrestricted,
        args.aligned,
        args.release,
        args.whole_prefix,
    )
