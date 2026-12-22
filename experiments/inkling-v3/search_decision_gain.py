"""Tune a frozen one-pass adapter on latent MSE, then compare ARC after selection."""

import argparse
import fcntl
from contextlib import ExitStack, contextmanager
from functools import partial
from pathlib import Path

import torch
from empf_band import band_response
from experiment_paths import RUN_LOG
from reasoning_benchmark import AUDIT_SHA as PRIOR_AUDIT_SHA
from reasoning_benchmark import paired
from reasoning_teacher import to_device
from replay_arc_checkpoint import PANEL_SHA
from run_empf import guard, read, runtime
from run_reasoning_screen import digest, frozen_json
from run_token_screen import RATE
from search_checkpoint_alpha import encoded, score

from deloop_inkling.native_inkling import BAND, set_passes, write_json
from deloop_inkling.train import load_checkpoint

UNIT = (1000, 1000)
COARSE = (0, 500, 750, 875, 1000, 1125, 1250, 1500, 2000)
AUDIT_SHA = "1a953ba182e341e2765306b5596e6d989d5263ac4f1804e64f2a7979ba511186"


@contextmanager
def strengths(slider, gains):
    if len(gains) != 2 or not all(type(x) is int and 0 <= x <= 2000 for x in gains):
        raise ValueError("strength must be specified in thousandths in [0,2]")
    if gains == (0, 0):
        yield 0.0
        return
    with ExitStack() as undo:
        for name, projection in slider.projections.items():
            layer = int(name.split("_")[1])
            if layer not in BAND:
                raise ValueError(
                    "the decision adapter should bind the native loop band"
                )
            original = projection.scale
            undo.callback(setattr, projection, "scale", original)
            projection.scale *= gains[int(layer >= 12)] / 1000
        yield 1.0


def _check_token_input(host, inputs):
    if len(inputs) != 1 or inputs[0].ndim != 3 or inputs[0].dtype != host.weight.dtype:
        raise ValueError("token strengths require native sequence-shaped q/o inputs")


def _scale_token_residual(_up, _inputs, residual, *, dtype, context, answer):
    cast = residual.to(dtype=dtype)
    return torch.cat((cast[:, :-1] * context, cast[:, -1:] * answer), dim=1)


@contextmanager
def token_strengths(slider, gains):
    """Scale the existing routed residual by position in one serial prefill."""
    if gains == (0, 0):
        yield 0.0
        return
    context, answer = (g / 1000 for g in gains)
    with ExitStack() as hooks:
        for host, projection in slider._attached:
            if projection.scale != 1.0:
                raise ValueError(
                    "token strengths expect the original rank-eight adapter scale"
                )
            hooks.enter_context(host.register_forward_pre_hook(_check_token_input))
            hooks.enter_context(
                projection.lora_up.register_forward_hook(
                    partial(
                        _scale_token_residual,
                        dtype=host.weight.dtype,
                        context=context,
                        answer=answer,
                    )
                )
            )
        yield 1.0


def probe_data(rt, source):
    p = source / "data/teacher-prompts.json"
    split = read(p)
    cache = source / "data/native-pairs"
    if (
        digest(p) != read(cache / "complete.json")["corpus_sha256"]
        or len(split["probe"]) != 32
    ):
        raise ValueError("wrong held-out native latents")
    result = []
    for i, q in enumerate(split["probe"], start=len(split["train"])):
        r = torch.load(cache / f"{i:03}.pt", map_location="cpu", weights_only=True)
        if r["question_id"] != q["id"] or "answerKey" in q:
            raise ValueError("wrong reserved latent comparison item")
        result.append(
            (
                q["id"],
                to_device(r["entry"], rt.device),
                r["target"][-1].to(rt.device, torch.float32),
            )
        )
    return result


@torch.no_grad()
def latent_measure(rt, slider, records, gains, scope=strengths):
    set_passes(rt.model, 1)
    with scope(slider, gains) as gain, slider.scaled(gain):
        by_item = [
            (band_response(rt, entry).reshape(len(BAND), -1) - ref)
            .square()
            .mean(1)
            .tolist()
            for _, entry, ref in records
        ]
    value = torch.tensor(by_item, dtype=torch.float64)
    return dict(
        mean=value.mean().item(), per_layer=value.mean(0).tolist(), by_item=by_item
    )


def fit(rt, root, slider, records, raw_sha, *, by_position=False):
    measured = {}
    n = len(records)

    def observe(gains):
        token_split = by_position and gains[0] != gains[1]
        prefix = "token-latent" if token_split else "latent"
        path = root / f"{prefix}-{gains[0]:04}-{gains[1]:04}.json"
        if gains not in measured:
            if path.exists():
                record = read(path)
            else:
                guard(rt.device)
                record = dict(
                    raw_sha256=raw_sha,
                    gains=list(gains),
                    probe_ids=[r[0] for r in records],
                    n=n,
                    **latent_measure(
                        rt,
                        slider,
                        records,
                        gains,
                        token_strengths if token_split else strengths,
                    ),
                )
                write_json(path, record)
            if (
                record["raw_sha256"] != raw_sha
                or record["gains"] != list(gains)
                or record["n"] != n
                or record["probe_ids"] != [r[0] for r in records]
            ):
                raise ValueError("incompatible strength measurement")
            measured[gains] = record["mean"]
            print(
                f"{prefix} {gains[0] / 1000:g} / {gains[1] / 1000:g}  held-out MSE {record['mean']:.6f}",
                flush=True,
            )
        return measured[gains]

    def rank(gains):
        return (
            observe(gains),
            gains[0] != gains[1],
            sum(abs(x - 1000) for x in gains),
            gains,
        )

    reference = observe(UNIT)
    uniform = min(((k, k) for k in COARSE), key=rank)
    m = uniform[0]
    uniform = min(
        ((x, x) for x in {max(0, min(2000, m + d)) for d in (-125, -62, 0, 62, 125)}),
        key=rank,
    )
    block = uniform
    for index in (0, 1):
        candidates = {
            max(500, min(1750, block[index] + offset))
            for offset in (-250, -125, 0, 125, 250)
        }
        if by_position:
            candidates.update((0, 500, 1000))
        options = {(s, block[1]) if index == 0 else (block[0], s) for s in candidates}
        block = min(options | {block}, key=rank)
    best = min((uniform, block, UNIT), key=rank)
    return dict(
        checkpoint_sha256=raw_sha,
        default=list(UNIT),
        uniform=list(uniform),
        **{"two_positions" if by_position else "two_blocks": list(block)},
        selected=list(best),
        default_mse=reference,
        uniform_mse=observe(uniform),
        **({"two_positions_mse": observe(block)} if by_position else {}),
        selected_mse=observe(best),
        probes=n,
    )


def compare_arc(
    rt, root, source, slider, selected, *, step=112, arm="decision", audit_sha=AUDIT_SHA
):
    panel_path = source.parent / "inkling-v3-empf-loop-shortcuts/panels.json"
    fresh = root / "independent96.json"
    previous = source / "data/independent96.json"
    if (
        digest(panel_path) != PANEL_SHA
        or digest(fresh) != audit_sha
        or digest(previous) != PRIOR_AUDIT_SHA
    ):
        raise ValueError("ARC panel checksum changed")
    panels = {
        "established96": read(panel_path)["new96"],
        "prior-audit96": read(previous),
        "fresh96": read(fresh),
    }
    model_choice = tuple(selected["selected"])
    position_scope = selected.get("selected_scope") == "token positions"
    prior_folder = source / "confirmation"
    outcome = {}
    for label, rows in panels.items():
        inputs = encoded(rt, rows)
        prior_label = "new96" if label == "established96" else "audit96"
        for name, gains, passes in [
            ("strength-one", UNIT, 1),
            ("latent-selected", model_choice, 1),
            ("teacher", (0, 0), 3),
        ]:
            path = root / f"arc-{name}-{label}.json"
            guard(rt.device)
            if path.exists():
                result = read(path)
            elif name == "latent-selected" and gains == UNIT:
                result = outcome[label]["strength-one"]
                write_json(path, result)
            elif label != "fresh96" and (
                name == "teacher" or (name == "strength-one" and arm == "decision")
            ):
                control = f"selected{step}" if name == "strength-one" else "teacher"
                prior = read(prior_folder / f"{control}-{prior_label}.json")
                if name == "strength-one" and (
                    prior["config"]["raw_sha256"] != selected["checkpoint_sha256"]
                    or prior["config"]["gain"] != 1
                    or prior["config"]["depth"] != 1
                    or prior["config"]["repeats"] != 1
                ):
                    raise ValueError(
                        "cached strength-one control is a different checkpoint"
                    )
                result = prior["result"]
                write_json(path, result)
            else:
                scope = (
                    token_strengths
                    if name == "latent-selected" and position_scope
                    else strengths
                )
                with scope(slider, gains) as gain:
                    result = score(rt, slider, gain, inputs, depth=passes)
                write_json(path, result)
            if [(q["id"], q["gold"]) for q in result["items"]] != [
                (i, g) for i, g, *_ in inputs
            ]:
                raise ValueError("ARC question ordering changed")
            outcome.setdefault(label, {})[name] = result
            print(label, name, result["correct"], f"/ {len(inputs)}", flush=True)

    paired_counts = {
        k: paired(v["latent-selected"], v["strength-one"]) for k, v in outcome.items()
    }
    write_json(root / "paired.json", paired_counts)
    lines = [
        "# One-pass Inkling strength calibration",
        "",
        f"The {step}-update {arm} checkpoint used one particle-bridge iteration. Every configuration used the same frozen model and adapter weights.",
        "Layer strengths apply to layers 6–11 and 12–17. Token strengths apply to the prompt context and final decision token.",
        "",
        "| Calibration on 32 reserved questions | Strengths | Answer-position latent MSE |",
        "| --- | --- | ---: |",
        f"| Default | 1.000, 1.000 | {selected['default_mse']:.5f} |",
        f"| Selected constant | {selected['uniform'][0] / 1000:.3f} in both groups | {selected['uniform_mse']:.5f} |",
    ]
    if "token_trial" in selected:
        for label, scope in (
            ("Best layer strengths", selected["layer_trial"]),
            ("Best token strengths", selected["token_trial"]),
        ):
            a, b = scope["selected"]
            lines.append(
                f"| {label} | {a / 1000:.3f}, {b / 1000:.3f} | {scope['selected_mse']:.5f} |"
            )
    lines += [
        f"| Selected overall ({selected.get('selected_scope', 'layers')}) | {model_choice[0] / 1000:.3f}, {model_choice[1] / 1000:.3f} | {selected['selected_mse']:.5f} |",
        "",
        "| ARC panel | Default /96 | Latent-selected /96 | Three-pass teacher /96 | Gained | Lost |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for k, v in outcome.items():
        p = paired_counts[k]
        lines.append(
            f"| {k} | {v['strength-one']['correct']} | {v['latent-selected']['correct']} | {v['teacher']['correct']} | {p['gained']} | {p['lost']} |"
        )
    lines += [
        "",
        "The schedules were chosen by latent MSE before scoring the fresh test. The new 96 questions exclude all training, latent-selection and previously reserved ARC items.",
        "",
        "[Paired item evidence](paired.json)",
    ]
    out = root / "RESULTS.md"
    pending = out.with_suffix(".tmp")
    pending.write_text("\n".join(lines) + "\n")
    pending.replace(out)
    log = RUN_LOG
    title = "## Frozen Inkling answer-position strength calibration"
    if step != 112:
        title += f" at {step} updates"
    if arm != "decision":
        title += " with option-logit supervision"
    with log.open("a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        if title not in f.read():
            fresh = outcome["fresh96"]
            f.write(
                f"\n{title}\n\nThe answer-position latent MSE selected gains {model_choice[0] / 1000:.3f} and {model_choice[1] / 1000:.3f}. On the fresh ARC panel, strength one scored {fresh['strength-one']['correct']}/96 and the selected gains scored {fresh['latent-selected']['correct']}/96. The native teacher scored {fresh['teacher']['correct']}/96. [Verified calibration and paired counts]({out})\n"
            )


@torch.no_grad()
def qualify_token_strengths(rt, slider, record):
    """Check the token hook at non-unit strength against the scalar product path."""
    _, entry, _ = record

    def capture(scope, gains):
        with scope(slider, gains) as strength, slider.scaled(strength):
            return band_response(rt, entry)

    at_constant = (813, 813)
    if not torch.equal(
        capture(strengths, at_constant), capture(token_strengths, at_constant)
    ):
        raise ValueError(
            "uniform token strengths failed to reproduce scalar latents bit for bit"
        )
    final_only = capture(token_strengths, (0, 1000))
    if any(
        torch.equal(final_only, capture(strengths, gains)) for gains in ((0, 0), UNIT)
    ):
        raise ValueError(
            "final-token-only strengths did not change the intended prefill"
        )


def run(
    source, root, *, step=112, arm="decision", audit_sha=AUDIT_SHA, by_position=False
):
    chosen = read(source / "selection.json")
    if chosen["winner"] != "decision":
        raise ValueError(
            "this calibration uses the independently scored single-bridge decision winner"
        )
    folder = source / (arm + "--" + RATE)
    parent = folder / "RAW-112.pt"
    raw = folder / f"RAW-{step}.pt"
    sha = digest(raw)
    if (
        digest(parent) != chosen["candidates"][arm]["raw_sha256"]
        or digest(root / "independent96.json") != audit_sha
    ):
        raise ValueError("frozen checkpoint or audit changed")
    expected = chosen["candidates"][arm]["mean_band_mse"]
    extensions = {}
    if step != 112 or by_position or arm != "decision":
        probe = read(source / f"probe-{arm}-{step}.json")
        if (
            probe["raw_sha256"] != sha
            or read(folder / f"fidelity-{step}.json")["raw_sha256"] != sha
        ):
            raise ValueError("calibration must use the measured frozen checkpoint")
        verified = read(folder / f"verification-{step}.json")
        if verified["steps"] != step or not (
            verified["exact_zero"] and verified["base_frozen"]
        ):
            raise ValueError(
                "calibration must preserve a verified native bypass and frozen base"
            )
        expected = probe["mean_band_mse"]
        extensions = dict(checkpoint_step=step, compare_token_strengths=by_position)
    if arm != "decision":
        extensions["checkpoint_arm"] = arm
    if by_position:
        extensions["token_search_offsets"] = [-250, -125, 0, 125, 250]
        extensions["token_search_endpoints"] = [0, 500, 1000]
    frozen_json(
        root / "protocol.json",
        dict(
            checkpoint_sha256=sha,
            selector="mean raw hidden-state MSE across 12 layers at the answer position on the 32 reserved training-split inputs",
            uniform_thousandths=list(COARSE),
            refine=[-125, -62, 0, 62, 125],
            layer_groups=[list(range(6, 12)), list(range(12, 18))],
            block_search_offsets=[-250, -125, 0, 125, 250],
            independent_arc_sha256=audit_sha,
            optimizer_updates=0,
            **extensions,
        ),
    )
    rt = runtime()
    records = probe_data(rt, source)
    slider, _ = load_checkpoint(raw, tower=rt.model.model)
    try:
        selected = fit(rt, root, slider, records, sha)
        if abs(selected["default_mse"] - expected) > 1e-7:
            raise ValueError(
                "the cached band did not reproduce the frozen full-model latent measure"
            )
        if by_position:
            qualify_token_strengths(rt, slider, records[0])
            position = fit(rt, root, slider, records, sha, by_position=True)
            label, best = min(
                (("layers", selected), ("token positions", position)),
                key=lambda trial: trial[1]["selected_mse"],
            )
            selected = {
                **best,
                "selected_scope": label,
                "layer_trial": selected,
                "token_trial": position,
            }
        frozen_json(root / "selection.json", selected)
        compare_arc(
            rt, root, source, slider, selected, step=step, arm=arm, audit_sha=audit_sha
        )
    finally:
        slider.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--arm", choices=("decision", "decision-margin"), default="decision")
    p.add_argument("--step", type=int, default=112)
    p.add_argument("--audit-sha", default=AUDIT_SHA)
    p.add_argument("--token-positions", action="store_true")
    a = p.parse_args()
    run(
        a.source,
        a.output,
        step=a.step,
        arm=a.arm,
        audit_sha=a.audit_sha,
        by_position=a.token_positions,
    )
