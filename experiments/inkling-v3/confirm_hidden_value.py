"""Score new Inkling adapters after they lead the frozen latent screen."""

import argparse
import fcntl
from pathlib import Path

from attention_message_slider import load_attention_message_checkpoint
from experiment_paths import RUN_LOG
from reasoning_benchmark import paired
from replay_arc_checkpoint import PANEL_SHA
from run_empf import read, runtime
from run_hidden_value_screen import ARM
from run_reasoning_screen import bridge_count, digest, frozen_json
from run_token_screen import RATE
from search_checkpoint_alpha import encoded
from value_path_benchmark import verify

from deloop_inkling.native_inkling import write_json
from deloop_inkling.train import load_checkpoint

AUDIT_SHA = "382cc38a237f4c89b9cb78925974af30aaf1866896e334884c2f2bf582fc02d8"
DIRECT_AUDIT_SHA = "044e42139e51bd36984389d8c4ee1dc6a68cbf6ea8074a0cbe54c30dcd14e227"
CONTRAST_AUDIT_SHA = "a7d809d59b2bc81a50ce556788b5eaa456416fd9f7e9843b02152fd703d9636f"
READOUT_AUDIT_SHA = "2516caf12fe6cea59f655d9e596d354d927856c167a8011f57c3daf522185b8d"
MEMORY_AUDIT_SHA = "49eb66d3a5c9a5ea8f2d52d2f5d3e39547cf811b9647280f451767b024515dbd"
FINAL_ARC_SHA = "699975c76e42fd794fb5ebb9c555c94b034301a9ea160842fdeec9ce5734623e"


def freeze(
    root,
    source,
    values,
    *,
    arm=ARM,
    audit_sha=AUDIT_SHA,
    hidden_control=None,
    native_control=None,
    contrast_control=None,
    readout_control=None,
    memory_control=None,
):
    candidate = root / arm / "RAW-112.pt"
    validation = read(root / "probe-112.json")
    base_selection = read(source / "selection.json")
    value_scores = {
        mode: read(values / f"probe-{mode}-112.json")["mean_band_mse"]
        for mode in ("query-output-value", "query-output-key-value")
    }
    controls = {
        **{k: v["mean_band_mse"] for k, v in base_selection["candidates"].items()},
        **value_scores,
    }
    if hidden_control is not None:
        controls["query-output-value-hidden"] = read(hidden_control / "probe-112.json")[
            "mean_band_mse"
        ]
    if native_control is not None and (native_control / "probe-112.json").is_file():
        controls["query-output-value-native-target"] = read(
            native_control / "probe-112.json"
        )["mean_band_mse"]
    if contrast_control is not None:
        controls["decision-question-contrast"] = read(
            contrast_control / "probe-112.json"
        )["mean_band_mse"]
    if readout_control is not None and (readout_control / "probe-112.json").is_file():
        controls["decision-suffix-readout"] = read(readout_control / "probe-112.json")[
            "mean_band_mse"
        ]
    if memory_control is not None and (memory_control / "probe-112.json").is_file():
        controls["decision-native-layer17-memory"] = read(
            memory_control / "probe-112.json"
        )["mean_band_mse"]
    if validation["raw_sha256"] != digest(candidate):
        raise ValueError("the value checkpoint differs from its latent measurement")
    best_control = min(controls, key=controls.get)
    qualified = validation["mean_band_mse"] < controls[best_control]
    frozen_json(
        root / "selection.json",
        {
            "checkpoint_sha256": validation["raw_sha256"],
            "depth": 1,
            "bridge_iterations": 1,
            "strength": 1.0,
            "update": 112,
            "matched_probe_mse": validation["mean_band_mse"],
            "reference_mse": controls,
            "best_control": best_control,
            "arc_admitted": qualified,
            "audit_sha256": audit_sha,
        },
    )
    return candidate if qualified else None


def report(
    root,
    results,
    comparisons,
    *,
    direct,
    contrast,
    readout=False,
    memory=False,
    aligned=False,
):
    scores = {k: {p: v[p]["correct"] for p in v} for k, v in results.items()}
    write_json(
        root / "confirmation/paired.json", {"scores": scores, "paired": comparisons}
    )
    labels = {
        "plain": "Plain one-pass Inkling",
        "teacher": "Native three-pass Inkling",
        "generic1400": "Generic q/o at 1,400, three bridge iterations",
        "matched_qo112": "Matched q/o with the hidden-state discriminator",
        "matched_hidden_value112": "Matched q/o/v with hidden-state targets",
        "matched_exact_options112": "Matched q/o with exact option logits",
        "selected_contrast112": "Question-pair latent-MSE winner",
        "selected_readout112": "Frozen option-readout latent-MSE winner",
        "selected_memory112": "Unrestricted layer-17 memory",
        "selected_qo112": "Earlier q/o latent-MSE winner",
        "selected_value112": "New latent-MSE winner",
    }
    lines = [
        "# Independent ARC comparison at 112 updates",
        "",
        "The checkpoint led the latent-MSE screen at 112 updates. The student used one transformer pass and one particle-bridge pass at strength 1.",
        "",
        "| Frozen configuration | Separate ARC /96 | Matched memory audit /96 |"
        if aligned
        else "| Frozen configuration | Separate ARC /96 | Fresh independent ARC /96 |",
        "| --- | ---: | ---: |",
    ]
    for name, row in scores.items():
        lines.append(f"| {labels[name]} | {row['separate96']} | {row['audit96']} |")
    for key, title in (
        ("separate96", "the separate ARC panel"),
        (
            "audit96",
            "the matched memory audit"
            if aligned
            else "the fresh independent ARC panel",
        ),
    ):
        if aligned and "selected_memory112" in scores:
            reference = "selected_memory112"
            change = "fixing the layer-17 correction directions"
            control = "unrestricted layer-17 memory"
        elif memory:
            reference = "matched_qo112"
            change = "adding the learned native layer-17 memory"
            control = "matched q/o"
        elif readout:
            reference = "matched_exact_options112"
            change = "using the frozen option readout"
            control = "q/o with exact option logits"
        elif contrast:
            reference = "matched_qo112"
            change = "adding question-pair supervision"
            control = "matched q/o"
        elif direct:
            reference = "matched_hidden_value112"
            change = "adding the native value targets"
            control = "matched q/o/v"
        else:
            reference = "matched_qo112"
            change = "adding the value projections"
            control = "matched q/o"
        p = comparisons[key][reference]
        lines += [
            "",
            f"On {title}, {change} gained {p['gained']} answers and lost {p['lost']} against {control} ({p['net']:+d} net, exact paired two-sided p={p['exact_paired_two_sided_p']:.4f}).",
        ]
    lines += ["", "[Paired measurements](confirmation/paired.json)"]
    path = root / "ARC-112.md"
    tmp = path.with_suffix(".tmp")
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(path)
    log = RUN_LOG
    if aligned:
        method = "aligned native memory"
    elif memory:
        method = "learned native memory"
    elif readout:
        method = "frozen option readout"
    elif contrast:
        method = "question-pair"
    else:
        method = "native value-target" if direct else "hidden-state value"
    heading = f"## Independently scored Inkling {method} checkpoint"
    with log.open("a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        if heading not in f.read():
            f.write(
                f"\n{heading}\n\nAt 112 updates, the selected checkpoint scored {scores['selected_value112']['separate96']}/96 on the separate ARC panel and {scores['selected_value112']['audit96']}/96 on the audit. The teacher scored {scores['teacher']['audit96']}/96 on the audit. [Frozen controls and paired results]({path})\n"
            )


def confirm_final_arc(
    rt, root, manifest, candidate, loader, results, *, step=112, student_gain=None
):
    student = results["selected_value112"]
    teacher = results["teacher"]
    if any(student[key]["correct"] < teacher[key]["correct"] for key in student):
        return
    if digest(manifest) != FINAL_ARC_SHA:
        raise ValueError("the reserved ARC confirmation set changed")
    questions = read(manifest)
    if len(questions) != 81 or len({row["id"] for row in questions}) != 81:
        raise ValueError("expected 81 distinct reserved questions")

    output = root / "final-arc"
    output.mkdir(exist_ok=True)
    inputs = {"final81": (encoded(rt, questions), FINAL_ARC_SHA)}
    final = {}
    for name, gain, passes in (
        ("plain", 0.0, 1),
        ("student", 1.0, 1),
        ("teacher", 0.0, 3),
    ):
        case = (name, candidate, step, gain, passes, 1, loader)
        final[name] = verify(
            rt,
            case,
            inputs,
            output,
            gain_scope=student_gain if name == "student" else None,
        )["final81"]
    comparison = paired(final["student"], final["teacher"])
    scores = {name: data["correct"] for name, data in final.items()}
    frozen_json(
        output / "paired.json",
        {
            "checkpoint_sha256": digest(candidate),
            "panel_sha256": FINAL_ARC_SHA,
            "scores": scores,
            "paired": comparison,
            **({"gain_protocol": student_gain[1]} if student_gain is not None else {}),
        },
    )
    path = output / "RESULTS.md"
    pending = path.with_suffix(".tmp")
    mode = "at calibrated strength" if student_gain is not None else "at strength 1"
    pending.write_text(
        "# Reserved ARC Challenge confirmation\n\n"
        "| Configuration | Correct /81 |\n"
        "| --- | ---: |\n"
        f"| Plain one-pass Inkling | {scores['plain']} |\n"
        f"| One pass with the frozen memory slider {mode} | {scores['student']} |\n"
        f"| Native three-pass Inkling | {scores['teacher']} |\n\n"
        f"The student gained {comparison['gained']} and lost {comparison['lost']} answers "
        f"against the native teacher ({comparison['net']:+d} net).\n\n"
        "[Paired counts](paired.json) · [Student choices](student-final81.json) · "
        "[Teacher choices](teacher-final81.json)\n"
    )
    pending.replace(path)


def run(
    root,
    source,
    values,
    generic,
    hidden_control=None,
    native_control=None,
    contrast_control=None,
    readout_control=None,
    memory_control=None,
):
    direct = hidden_control is not None
    contrast = native_control is not None
    aligned = memory_control is not None
    memory = readout_control is not None or aligned
    readout = contrast_control is not None and not memory
    arm, audit_sha = ARM, AUDIT_SHA
    candidate_loader = load_attention_message_checkpoint
    if aligned:
        from aligned_loop_memory_slider import load_aligned_memory_checkpoint
        from run_aligned_loop_memory_screen import ARM as aligned_arm

        arm, audit_sha = aligned_arm, MEMORY_AUDIT_SHA
        candidate_loader = load_aligned_memory_checkpoint
    elif memory:
        from loop_exit_memory_slider import load_loop_exit_memory_checkpoint
        from run_loop_exit_memory_screen import ARM as memory_arm

        arm, audit_sha = memory_arm, MEMORY_AUDIT_SHA
        candidate_loader = load_loop_exit_memory_checkpoint
    elif readout:
        from run_suffix_readout_screen import ARM as readout_arm

        arm, audit_sha = readout_arm, READOUT_AUDIT_SHA
        candidate_loader = load_checkpoint
    elif contrast:
        from run_question_contrast_screen import ARM as question_contrast_arm

        arm, audit_sha = question_contrast_arm, CONTRAST_AUDIT_SHA
        candidate_loader = load_checkpoint
    elif direct:
        from run_native_value_target_screen import ARM as native_value_arm

        arm, audit_sha = native_value_arm, DIRECT_AUDIT_SHA
    audit = root / "independent96.json"
    panel = source.parent / "inkling-v3-empf-loop-shortcuts/panels.json"
    if digest(audit) != audit_sha or digest(panel) != PANEL_SHA:
        raise ValueError("frozen ARC panels changed")
    candidate = freeze(
        root,
        source,
        values,
        arm=arm,
        audit_sha=audit_sha,
        hidden_control=hidden_control,
        native_control=native_control,
        contrast_control=contrast_control,
        readout_control=readout_control,
        memory_control=memory_control,
    )
    if candidate is None:
        print(
            "The experimental arm finished at 112. The earlier latent-MSE leader still ranks first.",
            flush=True,
        )
        return
    rt = runtime()
    inputs = {
        "separate96": (encoded(rt, read(panel)["new96"]), PANEL_SHA),
        "audit96": (encoded(rt, read(audit)), audit_sha),
    }
    chosen = read(source / "selection.json")["winner"]
    control = source / ("decision--" + RATE) / "RAW-112.pt"
    historic = (
        generic / read(generic / "owner-selection.json")["winner"] / "RAW-1400.pt"
    )
    cases = [
        (
            "selected_value112",
            candidate,
            112,
            1.0,
            1,
            1,
            candidate_loader,
        ),
        ("plain", historic, 1400, 0.0, 1, 1, load_checkpoint),
        ("teacher", historic, 1400, 0.0, 3, 1, load_checkpoint),
        ("generic1400", historic, 1400, 1.0, 1, 3, load_checkpoint),
        ("matched_qo112", control, 112, 1.0, 1, 1, load_checkpoint),
    ]
    if readout or memory:
        cases.append(
            (
                "matched_exact_options112",
                source / ("decision-margin--" + RATE) / "RAW-112.pt",
                112,
                1.0,
                1,
                1,
                load_checkpoint,
            )
        )
        if (
            contrast_control is not None
            and read(contrast_control / "selection.json")["arc_admitted"]
        ):
            from run_question_contrast_screen import ARM as question_contrast_arm

            cases.append(
                (
                    "selected_contrast112",
                    contrast_control / question_contrast_arm / "RAW-112.pt",
                    112,
                    1.0,
                    1,
                    1,
                    load_checkpoint,
                )
            )
        if (
            readout_control is not None
            and (readout_control / "selection.json").is_file()
            and read(readout_control / "selection.json")["arc_admitted"]
        ):
            from run_suffix_readout_screen import ARM as readout_arm

            cases.append(
                (
                    "selected_readout112",
                    readout_control / readout_arm / "RAW-112.pt",
                    112,
                    1.0,
                    1,
                    1,
                    load_checkpoint,
                )
            )
        if (
            aligned
            and (memory_control / "selection.json").is_file()
            and read(memory_control / "selection.json")["arc_admitted"]
        ):
            from loop_exit_memory_slider import load_loop_exit_memory_checkpoint
            from run_loop_exit_memory_screen import ARM as memory_arm

            cases.append(
                (
                    "selected_memory112",
                    memory_control / memory_arm / "RAW-112.pt",
                    112,
                    1.0,
                    1,
                    1,
                    load_loop_exit_memory_checkpoint,
                )
            )
    elif direct and not contrast:
        cases.append(
            (
                "matched_hidden_value112",
                hidden_control / ARM / "RAW-112.pt",
                112,
                1.0,
                1,
                1,
                load_attention_message_checkpoint,
            )
        )
    if chosen != "decision":
        cases.append(
            (
                "selected_qo112",
                source / (chosen + "--" + RATE) / "RAW-112.pt",
                112,
                1.0,
                1,
                bridge_count(chosen),
                load_checkpoint,
            )
        )
    dest = root / "confirmation"
    dest.mkdir(exist_ok=True)
    if aligned:
        preceding = memory_control / "confirmation"
        for name, *_ in cases:
            if name == "selected_value112":
                continue
            prior_name = "selected_value112" if name == "selected_memory112" else name
            for panel in inputs:
                path = preceding / f"{prior_name}-{panel}.json"
                target = dest / f"{name}-{panel}.json"
                if path.is_file() and not target.exists():
                    write_json(target, read(path))
    results = {c[0]: verify(rt, c, inputs, dest) for c in cases}
    comparisons = {
        k: {
            ref: paired(results["selected_value112"][k], row[k])
            for ref, row in results.items()
            if ref != "selected_value112"
        }
        for k in inputs
    }
    report(
        root,
        results,
        comparisons,
        direct=direct,
        contrast=contrast,
        readout=readout,
        memory=memory,
        aligned=aligned,
    )
    if memory:
        confirm_final_arc(
            rt,
            root,
            source / "goal-audit/independent81.json",
            candidate,
            candidate_loader,
            results,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "source", "values", "generic"):
        p.add_argument(name, type=Path)
    p.add_argument("--hidden-control", type=Path)
    p.add_argument("--native-control", type=Path)
    p.add_argument("--contrast-control", type=Path)
    p.add_argument("--readout-control", type=Path)
    p.add_argument("--memory-control", type=Path)
    a = p.parse_args()
    run(
        a.root,
        a.source,
        a.values,
        a.generic,
        a.hidden_control,
        a.native_control,
        a.contrast_control,
        a.readout_control,
        a.memory_control,
    )
