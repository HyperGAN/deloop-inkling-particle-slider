"""Measure the completed fresh memory run and compare its frozen checkpoints."""

import argparse
import fcntl
from pathlib import Path

import torch
from checkpoint_replies import REPLY_INTERVAL, observe_replies
from confirm_hidden_value import MEMORY_AUDIT_SHA
from continue_memory_screen import verified_raw
from experiment_paths import RUN_LOG
from reasoning_benchmark import paired
from reasoning_teacher import records_from_cache
from replay_arc_checkpoint import PANEL_SHA
from run_empf import guard, read, runtime
from run_fresh_whole_prefix_v17 import (
    ARCHIVE,
    ARM,
    MEMORY_CACHE,
    PRIOR,
    SOURCE,
    UPDATES,
)
from run_loop_exit_memory_screen import attach_memories, probe_memories
from run_reasoning_screen import digest, frozen_json, measure
from search_checkpoint_alpha import encoded
from value_path_benchmark import verify
from whole_prefix_memory_slider import load_whole_prefix_checkpoint

from deloop_inkling.native_inkling import set_passes, write_json

REPLY_STEPS = tuple(range(REPLY_INTERVAL, UPDATES + 1, REPLY_INTERVAL))
MATCHED_UPDATE = 364
PROBE_STEPS = tuple(sorted({112, 224, MATCHED_UPDATE, 448, UPDATES, *REPLY_STEPS}))
ALIGNED = ARCHIVE / "inkling-v3-native-layer17-aligned-pg012-seed18"
TRANSPORT_OFF = (
    ARCHIVE / "inkling-v3-whole-prefix128-unified-v17-fresh1680-seed18" / ARM
)
LOG = RUN_LOG


def confirm_arc(rt, root, raw, step):
    panels_path = ARCHIVE / "inkling-v3-empf-loop-shortcuts/panels.json"
    audit_path = ALIGNED / "independent96.json"
    if (digest(panels_path), digest(audit_path)) != (PANEL_SHA, MEMORY_AUDIT_SHA):
        raise ValueError("the matched ARC panels changed")
    inputs = {
        "separate96": (encoded(rt, read(panels_path)["new96"]), PANEL_SHA),
        "audit96": (encoded(rt, read(audit_path)), MEMORY_AUDIT_SHA),
    }
    out = root / "confirmation"
    out.mkdir(exist_ok=True)
    fresh = verify(
        rt,
        ("selected", raw, step, 1.0, 1, 1, load_whole_prefix_checkpoint),
        inputs,
        out,
    )
    previous = PRIOR / "continuation-448/confirmation"
    scores = {}
    for panel, (_, panel_sha) in inputs.items():
        old = read(previous / f"selected-{panel}.json")
        teacher = read(ALIGNED / "confirmation" / f"teacher-{panel}.json")
        if any(
            report["config"]["panel_sha256"] != panel_sha
            or report["config"]["native_passes"] != passes
            or report["config"]["strength"] != strength
            or report["config"]["bridge_iterations"] != 1
            or report["outcome"]["total"] != 96
            for report, passes, strength in ((old, 1, 1.0), (teacher, 3, 0.0))
        ):
            raise ValueError("the saved ARC controls do not match")
        scores[panel] = {
            "fresh": fresh[panel]["correct"],
            "empf_448": old["outcome"]["correct"],
            "native_t3": teacher["outcome"]["correct"],
            "paired_empf": paired(fresh[panel], old["outcome"]),
            "paired_t3": paired(fresh[panel], teacher["outcome"]),
        }
    frozen_json(out / "paired.json", scores)
    return scores


def report(root, baseline, old, off, fresh, best, arc):
    def cells(row):
        return f"{row['mean_band_mse']:.5f} | {row['option_kl']:.5f} | {row['teacher_choice_agreement']} /32"

    lines = [
        "# Fresh Unified-v17 training on Inkling whole-prefix memory",
        "",
        "ParticleGAN 0.16.2 trained a fresh rank-128 memory adapter, q/o projections, critic and shared bank for 1,680 updates. The generator, critic and bank rates were 0.0049932, 0.01098 and 0.04110. The released Unified-v17 recipe kept its 1.5 transport weight and used an explicit 32-feature context from the frozen loop entry. Transport and the critic both received the full response. The base, frozen training-only directions, 448 training prompts and 32 answer-position probes matched the earlier EMPF experiment.",
        "",
        "| Recipe | Update | Held-out latent MSE | Four-option KL | Teacher choices |",
        "| --- | ---: | ---: | ---: | ---: |",
        f"| Plain native T1 | 0 | {cells(baseline)} |",
    ]
    for step in sorted(set(old) | set(fresh)):
        if step in old:
            lines.append(f"| Prior EMPF | {step} | {cells(old[step])} |")
        if step == MATCHED_UPDATE:
            lines.append(
                f"| Prior Unified-v17, transport off | {step} | {cells(off)} |"
            )
        if step in fresh:
            lines.append(f"| Fresh Unified-v17 | {step} | {cells(fresh[step])} |")
    best_mse = fresh[best]["mean_band_mse"]
    old_mse = old[448]["mean_band_mse"]
    lines.extend(
        [
            "",
            f"Update {best} had the lowest fresh held-out latent MSE, {best_mse:.5f}. Its change against the earlier EMPF update 448 was {best_mse - old_mse:+.5f}. The fresh run ended at {fresh[UPDATES]['mean_band_mse']:.5f}.",
            "",
            "| ARC panel | Fresh selected /96 | Prior EMPF 448 /96 | Native T3 /96 |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for panel, row in arc.items():
        lines.append(
            f"| {panel} | {row['fresh']} | {row['empf_448']} | {row['native_t3']} |"
        )
    lines.extend(
        [
            "",
            "[Run protocol](protocol.json) · [Frozen selection](selection.json) · [Paired ARC evidence](confirmation/paired.json)",
        ]
    )
    path = root / "RESULTS.md"
    pending = path.with_suffix(".tmp")
    pending.write_text("\n".join(lines) + "\n")
    pending.replace(path)
    with LOG.open("a+") as log:
        fcntl.flock(log, fcntl.LOCK_EX)
        log.seek(0)
        heading = "## Inkling fresh whole-prefix memory with Unified-v17"
        if heading not in log.read():
            log.write(
                f"\n{heading}\n\nCompleted 1,680 fresh updates with released ParticleGAN 0.16.2 and its default conditional transport weight. Step {best} had held-out latent MSE {best_mse:.5f} against {old_mse:.5f} for the earlier EMPF 448 checkpoint. [Run results]({path})\n"
            )


def evaluate(root):
    folder = root / ARM
    receipt = read(folder / f"verification-{UPDATES}.json")
    frames = {int(path.stem) for path in (folder / "frames").glob("*.json")}
    if (
        receipt["steps"] != UPDATES
        or not all(
            receipt[key]
            for key in ("exact_zero", "base_frozen", "bank_changed", "critic_changed")
        )
        or receipt["changed_branches"] != 25
        or frames != set(range(1, UPDATES + 1))
    ):
        raise ValueError("expected a complete run with all per-update measurements")
    raw = {step: verified_raw(folder, step) for step in PROBE_STEPS}
    rt = runtime()
    records, corpus_sha = records_from_cache(SOURCE)
    probes = records[448:]
    if corpus_sha != read(root / "protocol.json")["corpus_sha256"] or len(probes) != 32:
        raise ValueError("the original held-out prompt split changed")
    attach_memories(MEMORY_CACHE, records)
    del records
    baseline = measure(rt, root, "plain", probes)
    old = {112: read(PRIOR / "probe-112.json")}
    for step in (200, 224, 400, 448):
        old[step] = read(PRIOR / "continuation-448" / f"probe-{step}.json")
    if any(
        [v["id"] for v in row["items"]] != [p["question_id"] for p in probes]
        for row in old.values()
    ):
        raise ValueError("the previous memory probes are not comparable")
    off = measure(
        rt,
        root,
        f"transport-off-{MATCHED_UPDATE}",
        probes,
        verified_raw(TRANSPORT_OFF, MATCHED_UPDATE),
        loader=load_whole_prefix_checkpoint,
    )
    fresh = {}
    for step, checkpoint in raw.items():
        guard(rt.device)
        fresh[step] = measure(
            rt, root, str(step), probes, checkpoint, loader=load_whole_prefix_checkpoint
        )
    best = min(fresh, key=lambda step: (fresh[step]["mean_band_mse"], step))
    frozen_json(
        root / "selection.json",
        {
            "metric": "held-out answer-position latent MSE",
            "prompts": len(probes),
            "native_passes": 1,
            "strength": 1.0,
            "selected_update": best,
            "raw_sha256": fresh[best]["raw_sha256"],
            "mean_band_mse": fresh[best]["mean_band_mse"],
        },
    )
    memories = probe_memories(
        rt, probes, raw[best], loader=load_whole_prefix_checkpoint
    )
    write_json(root / f"memory-{best}.json", memories)
    for step in REPLY_STEPS:
        slider, metadata = load_whole_prefix_checkpoint(raw[step], rt.model.model)
        try:
            if metadata["steps"] != step:
                raise ValueError("the reply checkpoint changed")
            set_passes(rt.model, 1)
            observe_replies(rt, slider, folder, step)
        finally:
            slider.close()
            torch.cuda.empty_cache()
    arc = confirm_arc(rt, root, raw[best], best)
    report(root, baseline, old, off, fresh, best, arc)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    evaluate(parser.parse_args().root)
