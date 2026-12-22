"""Score frozen decision-position and generic controls on identical multiple-choice prompts."""

import argparse
import fcntl
import hashlib
import math
from contextlib import nullcontext
from pathlib import Path

from arc_benchmark import encode, repeat_bridges
from experiment_paths import RUN_LOG
from replay_arc_checkpoint import PANEL_SHA
from run_empf import guard, read, runtime
from search_checkpoint_alpha import encoded, score

from deloop_inkling.native_inkling import BAND, write_json
from deloop_inkling.train import load_checkpoint

AUDIT_SHA = "2b758283c22155012e55b927709a091618a5c589bb511aa04ea85ca7e5c64251"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def paired(a, b):
    gained = lost = 0
    for candidate, control in zip(a["items"], b["items"], strict=True):
        if (candidate["id"], candidate["gold"]) != (control["id"], control["gold"]):
            raise ValueError("paired item alignment differs")
        ok = candidate["choice"] == candidate["gold"]
        old = control["choice"] == control["gold"]
        gained += ok and not old
        lost += old and not ok
    n = gained + lost
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(gained, lost) + 1)) / 2**n)
    return dict(gained=gained, lost=lost, net=gained - lost, exact_paired_two_sided_p=p)


def encoded_panels(rt, root, names=None, *, labeled=True):
    panel_path = root.parent / "inkling-v3-empf-loop-shortcuts/panels.json"
    audit = root / "data/independent96.json"
    if digest(panel_path) != PANEL_SHA or digest(audit) != AUDIT_SHA:
        raise ValueError("benchmark source changed")
    panels = read(panel_path)
    panels["audit96"] = read(audit)
    return {
        k: encoded(rt, v)
        if labeled
        else [(row["id"], None, *encode(rt.tokenizer, row)) for row in v]
        for k, v in panels.items()
        if names is None or k in names
    }


def reveal_controls(path, config, rows):
    prior = read(path)
    items = prior["result"]["items"]
    expected = [(i, None) for i, _, *_ in rows]
    if prior["config"] != config or [(r["id"], r["gold"]) for r in items] != expected:
        raise ValueError("unlabeled control predictions changed")
    revealed = [
        {**item, "gold": gold} for item, (_, gold, *_) in zip(items, rows, strict=True)
    ]
    return dict(
        correct=sum(r["choice"] == r["gold"] for r in revealed),
        total=len(revealed),
        items=revealed,
    )


def evaluate_cases(rt, dest, inputs, configs):
    results = {}
    for name, folder, step, gain, depth, repeats in configs:
        raw = folder / f"RAW-{step}.pt"
        raw_hash = digest(raw)
        if raw_hash != read(folder / f"fidelity-{step}.json")["raw_sha256"]:
            raise ValueError("RAW differs from saved evidence")
        slider, meta = load_checkpoint(raw, tower=rt.model.model)
        try:
            if meta["steps"] != step:
                raise ValueError("checkpoint step mismatch")
            results[name] = {}
            for key, rows in inputs.items():
                guard(rt.device)
                path = dest / f"{name}-{key}.json"
                manifest = dict(
                    raw_sha256=raw_hash,
                    depth=depth,
                    repeats=repeats,
                    gain=gain,
                    panel_sha256=AUDIT_SHA if key == "audit96" else PANEL_SHA,
                )
                with path.with_suffix(".lock").open("a") as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX)
                    if path.exists():
                        stored = read(path)
                        if stored["config"] != manifest:
                            raise ValueError("incompatible benchmark cache")
                        outcome = stored["result"]
                    else:
                        blind = dest / "predictions-only" / path.name
                        if blind.exists():
                            outcome = reveal_controls(blind, manifest, rows)
                        else:
                            with (
                                repeat_bridges(slider, BAND, repeats)
                                if repeats > 1
                                else nullcontext()
                            ):
                                outcome = score(rt, slider, gain, rows, depth=depth)
                        write_json(path, dict(config=manifest, result=outcome))
                if [(r["id"], r["gold"]) for r in outcome["items"]] != [
                    (i, g) for i, g, *_ in rows
                ]:
                    raise ValueError("benchmark items changed")
                results[name][key] = outcome
                if rows and rows[0][1] is None:
                    print(
                        name,
                        key,
                        f"saved {outcome['total']} unlabeled predictions",
                        flush=True,
                    )
                else:
                    print(
                        name, key, outcome["correct"], "/", outcome["total"], flush=True
                    )
        finally:
            slider.close()
    return results


def verify_archived_controls(historical, results):
    established = read(historical / "alpha-search-1400/result.json")["test_items"]
    for key in ("original24", "new96"):
        for new, old in (("plain", "plain_t1"), ("teacher", "teacher_t3")):
            reference = established[key]
            if [r["choice"] for r in results[new][key]["items"]] != [
                r["choice"] for r in reference[old]["items"]
            ]:
                raise ValueError("plain or teacher reference decisions changed")


def confirm(rt, root, historical, chosen, mode):
    decision = read(root / "selection.json")
    if decision["winner"] != mode or decision["candidates"][mode][
        "raw_sha256"
    ] != digest(chosen / "RAW-112.pt"):
        raise ValueError("ARC scoring requires a committed selection and exact RAW")
    dest = root / "confirmation"
    dest.mkdir(exist_ok=True)
    inputs = encoded_panels(rt, root)
    trained = 3 if mode == "decision-recurrent-margin" else 1
    configs = [
        ("plain", historical, 112, 0.0, 1, 1),
        ("teacher", historical, 112, 0.0, 3, 1),
        ("generic112", historical, 112, 1.0, 1, trained),
        ("selected112", chosen, 112, 1.0, 1, trained),
        ("generic448", historical, 448, 1.0, 1, trained),
        ("selected448", chosen, 448, 1.0, 1, trained),
        ("generic1400-repeat3", historical, 1400, 1.0, 1, 3),
        ("generic2000-repeat3", historical, 2000, 1.0, 1, 3),
    ]
    if trained == 1:
        configs.append(("selected448-repeat3", chosen, 448, 1.0, 1, 3))
    else:
        configs.append(("selected448-once", chosen, 448, 1.0, 1, 1))
    results = evaluate_cases(rt, dest, inputs, configs)
    verify_archived_controls(historical, results)
    comparisons = {
        k: {
            ref: paired(results["selected448"][k], results[ref][k])
            for ref in ("generic448", "generic1400-repeat3", "plain", "teacher")
        }
        for k in inputs
    }
    write_json(dest / "paired.json", comparisons)
    report(root, mode, trained, results, comparisons)


def report(root, mode, repeats, results, comparisons):
    selection = read(root / "selection.json")
    lines = [
        "# Answer-position ParticleGAN experiment",
        "",
        f"At update 112, {mode} had the lowest decision-position latent MSE. Only this configuration continued to 448. Its trained slider bridge ran {repeats} time(s) per q/o projection. The student ran the transformer once.",
        "",
        "| Configuration at 112 | Decision-position MSE, 32 questions | All-token MSE, original 16 prompts¹ |",
        "| --- | ---: | ---: |",
    ]
    for name, v in sorted(
        selection["candidates"].items(), key=lambda kv: kv[1]["mean_band_mse"]
    ):
        lines.append(
            f"| {name} | {v['mean_band_mse']:.4f} | {v['generic16_mse']:.4f} |"
        )
    lines += [
        "",
        "¹ The original continuous 16-prompt diagnostic runs one slider bridge on every frame. The 32-question selector uses the bridge count each configuration trained with.",
        "",
        "| Frozen configuration, strength 1 for active sliders | Validation /48 | Original /24 | Separate /96 | New audit /96 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name, v in results.items():
        lines.append(
            "| "
            + name
            + " | "
            + " | ".join(
                str(v[k]["correct"])
                for k in ("dev48", "original24", "new96", "audit96")
            )
            + " |"
        )
    for k in ("new96", "audit96"):
        v = comparisons[k]["generic448"]
        lines.append(
            f"\nOn {k}, the selected 448-update checkpoint gained {v['gained']} and lost {v['lost']} questions against the matched generic 448-update model ({v['net']:+d} net, exact paired two-sided p={v['exact_paired_two_sided_p']:.4f})."
        )
    lines += [
        "",
        "The 448 training prompts and 32 MSE selection prompts came from the official ARC training split. All answer keys were discarded. The 96-question audit was reserved before training and excluded every training, selection and established panel question by ID and normalized stem. The original 16 prompts measured generic drift. Gold answers were accessed only for evaluation after the latent-based selection. The legacy ARC panels were used in earlier experiments.",
        "",
        "ParticleGAN 0.12.0 EMPF trained the frozen model’s 24 q/o slider projections, one shared particle bank and a conditional discriminator. For the margin arms the discriminator also saw four centered native option logits. The frozen suffix was evaluated with gradients to the sliders. MSE and logit KL were diagnostics. Checkpoint replies were recorded every 200 updates.",
        "",
        "The new treatments replaced the original generic training prompts with multiple-choice questions. Native passes, base weights, slider targets, rates, seed, schedule and generic holdout matched across arms. This experiment measured one training seed. Items and per-layer errors are saved alongside the checkpoint. No checkpoint was published.",
    ]
    out = root / "RESULTS.md"
    tmp = out.with_suffix(".tmp")
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(out)
    log = RUN_LOG
    with log.open("a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        heading = (
            "## Inkling answer-position ParticleGAN on unlabeled ARC training questions"
        )
        if heading not in f.read():
            f.write(
                f"\n{heading}\n\n{mode} won the 112-step decision-position latent comparison and continued to 448. On the separate 96 questions it scored {results['selected448']['new96']['correct']} vs {results['generic448']['new96']['correct']} at the matched historical step. On the reserved audit it scored {results['selected448']['audit96']['correct']} vs {results['generic448']['audit96']['correct']} for the matched generic model and {results['teacher']['audit96']['correct']} for the native teacher. [Selection, matched tests and deviations]({out})\n"
            )


def confirm_frozen_screen(root, generic):
    from run_token_screen import RATE

    decision = read(root / "selection.json")
    mode = decision["winner"]
    trained = 3 if mode == "decision-recurrent-margin" else 1
    chosen = root / (mode + "--" + RATE)
    if (
        set(decision["candidates"])
        != {"rotating", "decision", "decision-margin", "decision-recurrent-margin"}
        or decision["candidates"][mode]["raw_sha256"] != digest(chosen / "RAW-112.pt")
        or read(chosen / "verification-112.json")["steps"] != 112
    ):
        raise ValueError("only score the frozen 112-update latent-MSE winner")
    historical = generic / read(generic / "owner-selection.json")["winner"]
    dest = root / "confirmation"
    dest.mkdir(exist_ok=True)
    rt = runtime()
    inputs = encoded_panels(rt, root, {"original24", "new96", "audit96"})
    cases = [
        ("selected112", chosen, 112, 1.0, 1, trained),
        ("generic112", historical, 112, 1.0, 1, trained),
        *fixed_cases(historical),
    ]
    results = evaluate_cases(rt, dest, inputs, cases)
    verify_archived_controls(historical, results)
    comparisons = {
        p: {
            ref: paired(results["selected112"][p], results[ref][p])
            for ref in ("generic112", "generic1400-repeat3", "plain", "teacher")
        }
        for p in inputs
    }
    write_json(
        dest / "selected112-head-to-head.json",
        dict(
            mode=mode,
            teacher_passes=3,
            student_passes=1,
            student_bridge_iterations=trained,
            selection_sha256=digest(root / "selection.json"),
            result={
                k: {p: v[p]["correct"] for p in inputs} for k, v in results.items()
            },
            paired=comparisons,
        ),
    )
    labels = dict(
        plain="Plain one-pass Inkling",
        teacher="Native three-pass teacher",
        generic112="Generic q/o at 112",
        selected112="Answer-position winner at 112",
        **{"generic1400-repeat3": "Generic q/o at 1,400, three bridge repeats"},
    )
    lines = [
        "# Independently scored 112-update winner",
        "",
        f"The frozen latent-MSE screen selected {mode}. It used one native transformer pass and {trained} particle-bridge pass(es).",
        "",
        "| Frozen configuration | Original ARC /24 | Separate ARC /96 | Fresh ARC audit /96 |",
        "| --- | ---: | ---: | ---: |",
    ]
    for name in labels:
        row = results[name]
        lines.append(
            "| "
            + labels[name]
            + " | "
            + " | ".join(
                str(row[k]["correct"]) for k in ("original24", "new96", "audit96")
            )
            + " |"
        )
    for k, display in (
        ("new96", "the separate ARC panel"),
        ("audit96", "the fresh ARC audit"),
    ):
        p = comparisons[k]["generic1400-repeat3"]
        found = results["selected112"][k]["correct"]
        teacher = results["teacher"][k]["correct"]
        lines += [
            "",
            f"On {display}, the selected adapter scored {found}/96 against the native teacher’s {teacher}/96. Against the established step-1,400 adapter, it gained {p['gained']} and lost {p['lost']} questions ({p['net']:+d} net).",
        ]
    lines += ["", "[Paired evidence](confirmation/selected112-head-to-head.json)"]
    path = root / "ARC-112.md"
    tmp = path.with_suffix(".tmp")
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(path)
    log = RUN_LOG
    with log.open("a+") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        handle.seek(0)
        heading = "## Frozen answer-position winner at 112 updates"
        if heading not in handle.read():
            handle.write(
                f"\n{heading}\n\n{mode} won by latent MSE and scored {results['selected112']['new96']['correct']}/96 on the established separate panel and {results['selected112']['audit96']['correct']}/96 on the independent audit. [Head-to-head results]({path})\n"
            )


def fixed_cases(historical):
    return [
        ("plain", historical, 112, 0.0, 1, 1),
        ("teacher", historical, 112, 0.0, 3, 1),
        ("generic1400-repeat3", historical, 1400, 1.0, 1, 3),
    ]


def confirm_fixed_controls(root, generic):
    historical = generic / read(generic / "owner-selection.json")["winner"]
    dest = root / "confirmation" / "predictions-only"
    dest.mkdir(parents=True, exist_ok=True)
    rt = runtime()
    inputs = encoded_panels(rt, root, {"original24", "new96", "audit96"}, labeled=False)
    evaluate_cases(rt, dest, inputs, fixed_cases(historical))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("generic", type=Path)
    p.add_argument("--controls-only", action="store_true")
    args = p.parse_args()
    with (args.root / ".arc-screen-device.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if args.controls_only:
            confirm_fixed_controls(args.root, args.generic)
        else:
            confirm_frozen_screen(args.root, args.generic)
