"""Confirm the frozen value-path result on matched ARC panels and an untouched audit."""

import fcntl
from contextlib import nullcontext

from arc_benchmark import repeat_bridges
from attention_message_slider import load_attention_message_checkpoint
from experiment_paths import RUN_LOG
from reasoning_benchmark import paired
from replay_arc_checkpoint import PANEL_SHA
from run_empf import guard, read
from run_reasoning_screen import bridge_count, digest
from run_token_screen import RATE
from search_checkpoint_alpha import encoded, score

from deloop_inkling.native_inkling import BAND, write_json
from deloop_inkling.train import load_checkpoint


def verify(rt, case, inputs, output, *, gain_scope=None):
    name, raw, step, gain, depth, bridges, load = case
    sha = digest(raw)
    if sha != read(raw.with_name(f"fidelity-{step}.json"))["raw_sha256"]:
        raise ValueError("mismatch between checkpoint and held-out evidence")
    slider, meta = load(raw, tower=rt.model.model)
    try:
        if meta["steps"] != step:
            raise ValueError("wrong checkpoint")
        outcomes = {}
        for key, (rows, panel_sha) in inputs.items():
            guard(rt.device)
            path = output / f"{name}-{key}.json"
            config = {
                "checkpoint_sha256": sha,
                "panel_sha256": panel_sha,
                "strength": gain,
                "native_passes": depth,
                "bridge_iterations": bridges,
            }
            binding = nullcontext()
            if gain_scope is not None:
                scope, gains = gain_scope
                binding = scope(slider)
                config["gain_protocol"] = gains
            if path.exists():
                cached = read(path)
                if cached["config"] != config:
                    raise ValueError("benchmark cache configuration changed")
                outcome = cached["outcome"]
            else:
                with (
                    binding,
                    (
                        repeat_bridges(slider, BAND, bridges)
                        if bridges > 1
                        else nullcontext()
                    ),
                ):
                    outcome = score(rt, slider, gain, rows, depth)
                write_json(path, {"config": config, "outcome": outcome})
            if [(r["id"], r["gold"]) for r in outcome["items"]] != [
                (i, g) for i, g, *_ in rows
            ]:
                raise ValueError("benchmark item ordering changed")
            outcomes[key] = outcome
            print(name, key, outcome["correct"], "/", outcome["total"], flush=True)
        return outcomes
    finally:
        slider.close()


def confirm(rt, root, source, generic):
    selection = read(root / "selection.json")
    protocol = read(root / "protocol.json")
    mode, step = selection["winner"], selection["budget"]
    parent_mode = selection["parent_winner"]
    proposed = root / (mode + "--" + RATE)
    start = proposed / "RAW-112.pt"
    if digest(start) != selection["candidates"][mode]["raw_sha256"]:
        raise ValueError("ARC requires a frozen 112-update selection")
    if read(proposed / f"verification-{step}.json")["steps"] != step:
        raise ValueError("expected verified final checkpoint")
    parent = source / (parent_mode + "--" + RATE)
    parent_step = 448 if (parent / "verification-448.json").exists() else 112
    baseline = generic / read(generic / "owner-selection.json")["winner"]
    prior = baseline / "RAW-1400.pt"
    paired_control = source / ("decision-margin--" + RATE) / "RAW-112.pt"
    panel_path = source.parent / "inkling-v3-empf-loop-shortcuts/panels.json"
    audit = root / "independent96.json"
    if digest(panel_path) != PANEL_SHA or digest(audit) != protocol["audit_sha256"]:
        raise ValueError("frozen ARC panels changed")
    panels = read(panel_path)
    inputs = {
        "original24": (encoded(rt, panels["original24"]), PANEL_SHA),
        "separate96": (encoded(rt, panels["new96"]), PANEL_SHA),
        "audit96": (encoded(rt, read(audit)), protocol["audit_sha256"]),
    }
    cases = [
        ("plain", prior, 1400, 0.0, 1, 1, load_checkpoint),
        ("teacher", prior, 1400, 0.0, 3, 1, load_checkpoint),
        ("generic1400", prior, 1400, 1.0, 1, 3, load_checkpoint),
        ("qo_decision112", paired_control, 112, 1.0, 1, 1, load_checkpoint),
        (
            "qo_winner",
            parent / f"RAW-{parent_step}.pt",
            parent_step,
            1.0,
            1,
            bridge_count(parent_mode),
            load_checkpoint,
        ),
        ("value_path112", start, 112, 1.0, 1, 1, load_attention_message_checkpoint),
    ]
    if step > 112:
        cases.append(
            (
                "value_path_final",
                proposed / f"RAW-{step}.pt",
                step,
                1.0,
                1,
                1,
                load_attention_message_checkpoint,
            )
        )
    output = root / "confirmation"
    output.mkdir(exist_ok=True)
    results = {c[0]: verify(rt, c, inputs, output) for c in cases}
    selected_name = "value_path_final" if step > 112 else "value_path112"
    comparisons = {
        k: {
            ref: paired(results[selected_name][k], results[ref][k])
            for ref in (
                "plain",
                "teacher",
                "generic1400",
                "qo_decision112",
                "qo_winner",
            )
        }
        for k in inputs
    }
    write_json(
        output / "paired.json",
        dict(
            selected=selected_name,
            selected_updates=step,
            comparisons=comparisons,
        ),
    )
    report(root, source, results, selected_name, step, parent_step, comparisons)


def report(root, source, scores, selected, step, control_step, comparisons):
    selection = read(root / "selection.json")
    mode = selection["winner"]
    qual = read(root / "qualification.json")
    old = read(source / "selection.json")
    report = [
        "# ParticleGAN on Inkling's native value path",
        "",
        f"**{mode}** had the lowest latent MSE among the two value-path variants at step 112. Its saved checkpoint used {step} updates. The one-pass transformer ran each routed projection once at strength 1.",
        "",
        "| Configuration at 112 | Answer-position latent MSE |",
        "| --- | ---: |",
    ]
    for name, x in sorted(
        {**old["candidates"], **selection["candidates"]}.items(),
        key=lambda row: row[1]["mean_band_mse"],
    ):
        report.append(f"| {name} | {x['mean_band_mse']:.4f} |")
    report += [
        "",
        "| Frozen configuration | Original ARC /24 | Separate ARC /96 | Independent audit /96 |",
        "| --- | ---: | ---: | ---: |",
    ]
    labels = dict(
        plain="Plain one-pass Inkling",
        teacher="Native three-pass Inkling",
        generic1400="Generic q/o, step 1,400, three slider bridges",
        qo_decision112="Matched q/o, step 112",
        qo_winner=f"Earlier q/o winner, step {control_step}",
        value_path112="Value-path winner, step 112",
        value_path_final=f"Value-path winner, step {step}",
    )
    for key, vals in scores.items():
        report.append(
            f"| {labels[key]} | {vals['original24']['correct']} | {vals['separate96']['correct']} | {vals['audit96']['correct']} |"
        )
    for panel, title in (
        ("separate96", "the separate 96"),
        ("audit96", "the independent 96"),
    ):
        p = comparisons[panel]["qo_winner"]
        native = scores["teacher"][panel]["correct"]
        fine = scores[selected][panel]["correct"]
        report.append(
            f"\nOn {title}, the value-path checkpoint answered {fine} correctly and the teacher answered {native}. Against the earlier q/o winner it gained {p['gained']} and lost {p['lost']} ({p['net']:+d} net, exact paired two-sided p={p['exact_paired_two_sided_p']:.4f})."
        )
    report += [
        "",
        f"Each training example used two rotating token positions and two copies of the answer position. The discriminator also saw the centered A–D logits, as in the matched q/o control. The value paths routed {qual[mode]['parameters']:,} parameters through one 128×4 bank and rank-8, alpha-8 projections. The independent ARC audit excluded every training, latent-selection and prior ARC question by ID and normalized question text. All runs used seed 18 and ParticleGAN EMPF 0.12.0.",
        "",
        "[Full paired counts](confirmation/paired.json)",
    ]
    path = root / "RESULTS.md"
    tmp = path.with_suffix(".tmp")
    tmp.write_text("\n".join(report) + "\n")
    tmp.replace(path)
    log = RUN_LOG
    heading = "## Inkling ParticleGAN value-path intervention"
    with log.open("a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        if heading not in f.read():
            f.write(
                f"\n{heading}\n\n{mode} used {step} updates. It scored {scores[selected]['separate96']['correct']}/96 on the established separate ARC panel and {scores[selected]['audit96']['correct']}/96 on the preregistered, disjoint audit. The native T3 scored {scores['teacher']['audit96']['correct']}/96 on the audit. [Matched comparisons]({path})\n"
            )
