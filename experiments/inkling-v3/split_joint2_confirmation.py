"""Run the predeclared scalar calibration and fresh confirmation in bounded GPU stages."""

import argparse
import fcntl
from functools import partial
from pathlib import Path

import calibrate_joint2_strength as alpha
import compare_joint2_baseline as exit_run
import joint2_split_scoring as stage
import native_joint2_layout as layout
import score_joint2_content as evaluation
import split_joint2_forward as split
import torch
from compare_joint2_v20 import require
from probe_joint2_transfer import OUT, outcome
from report_joint2_content import ROOTS as ALL
from run_empf import guard, read
from run_reasoning_screen import digest, frozen_json
from score_joint2_content import CONFIRM, PANEL_SHA, ROOTS, case, report
from search_checkpoint_alpha import encoded

from deloop_inkling.native_inkling import MASTER, attach_exit_baseline
from deloop_inkling.slider import DeloopSlider

HERE = OUT / "serial-evaluations"
CHECKS = (0, 123, 246)


def calibration():
    require(not (CONFIRM / "frozen.json").exists(), "confirmation already opened")
    alpha.DEST.mkdir(exist_ok=True)
    plan = alpha.protocol()
    frozen_json(alpha.DEST / "plan.json", plan)
    rows = read(alpha.ROTATION / "transfer/validation.json")
    require(len(rows) == 247, "changed validation panel")
    specs = [
        (
            alpha.strength_case(plan["leader"], strength),
            CHECKS if strength == 1 else range(len(rows)),
        )
        for strength in alpha.ALPHAS
    ]
    return plan, rows, specs, CHECKS


def confirmation():
    plan = read(alpha.DEST / "plan.json")
    decision = read(alpha.DEST / "frozen.json")
    selected = alpha.choose_alpha(
        {float(k): v for k, v in decision["validation_correct"].items()}
    )
    hashes = {k: digest(case(k)[1]) for k in ROOTS}
    require(
        plan == alpha.protocol()
        and decision["selection_input"] == digest(alpha.DEST / "plan.json")
        and decision["model"] == plan["leader"]
        and selected == decision["strength"]
        and decision["raw"] == hashes[plan["leader"]]
        and hashes == plan["terminal_raws"],
        "unfrozen development leader, strength or model",
    )
    for k in ROOTS.keys() - {"fixed", "rotated"}:
        require(
            hashes[k] == read(ROOTS[k] / "arc/selection.json")["checkpoint_sha256"]
            and (ROOTS[k] / "arc/scores.json").exists(),
            "unfrozen student",
        )
    require(
        digest(CONFIRM / "panel.json")
        == read(CONFIRM / "protocol.json")["panel"]
        == PANEL_SHA,
        "changed confirmation",
    )
    primary = {
        "native_depths": [1, 2, 3],
        "checkpoints": hashes,
        "step": 896,
        "student_passes": 1,
        "strength": 1.0,
        "master": MASTER,
        "panel": PANEL_SHA,
        "no_selection": True,
    }
    frozen_json(CONFIRM / "frozen.json", primary)
    rows = read(CONFIRM / "panel.json")
    require(
        len(rows) == len({q["id"] for q in rows}) == 384, "invalid confirmation split"
    )
    indices = range(len(rows))
    specs = [(case(k), indices) for k in ROOTS]
    if selected != 1:
        specs.append((alpha.strength_case(plan["leader"], selected), indices))
    return {"primary": primary, "scalar": decision}, rows, specs, indices


def inputs(rows, root, rt):
    traces = encoded(rt, rows)
    cached = layout.collect(rt, root / "prefix", [v[2] for v in traces])
    return traces, cached


@torch.no_grad()
def legacy_capture(rt, folder, sha, traces):
    legacy = attach_exit_baseline(rt.model, exit_run.BASE)
    try:
        for gain in (1.0, 0.5):
            with legacy.scaled(gain):
                name = f"exit-{gain:g}"
                stage.put(
                    rt,
                    folder,
                    sha,
                    traces,
                    name,
                    CHECKS,
                    lambda t, key=name: {key: split.boundary(rt, t, 1)},
                )
    finally:
        legacy.close()


def attach_at_replay(ctx):
    """Use the original projection, weights and hook at the output of replay layer 17."""
    path = exit_run.BASE / "deloop-slider.pt"
    require(digest(path) == exit_run.RAW, "wrong exit-only model")
    old = DeloopSlider(2304).float().to(ctx.rt.device)
    branch = old.projection.forward
    old.projection.forward = lambda x: branch(x.float()).to(x.dtype)
    old.load_state_dict(
        torch.load(path, weights_only=True, map_location="cpu")["slider"]
    )
    return old.attach(ctx.rt.model.model.layers[17])


@torch.no_grad()
def legacy_replay(ctx, folder, sha, traces, indices, checking):
    native = read(folder / "native/complete.json")["files"]
    legacy = attach_at_replay(ctx)
    result = {}

    def full(i, pair):
        return ctx.logits(traces[i][2].to(ctx.rt.device), pair, keep=0)

    try:
        first = indices[0]
        baseline = stage.get(folder, sha, "native", first, traces[first][0], native)[
            "t1"
        ]
        with legacy.scaled(0.0):
            reference = full(first, baseline)
        legacy.enabled = False
        require(
            torch.equal(reference, full(first, baseline)),
            "zero exit strength changed full logits",
        )
        del reference
        legacy.enabled = True
        for gain in (1.0, 0.5):
            key = f"exit-{gain:g}"
            path = folder / key
            path.mkdir(exist_ok=True)
            answers = []
            direct = read(path / "complete.json")["files"] if checking else None
            for i in indices:
                q = traces[i]
                guard(ctx.rt.device)
                dest = path / f"from-t1-{i:03d}.json"
                if not dest.exists():
                    pair = stage.get(folder, sha, "native", i, q[0], native)["t1"]
                    if checking:
                        target = stage.get(folder, sha, key, i, q[0], direct)[key]
                        with legacy.scaled(0.0):
                            expected = full(i, target)
                        with legacy.scaled(gain):
                            require(
                                torch.equal(expected, full(i, pair)),
                                "legacy replay changed full logits",
                            )
                        del expected
                    with legacy.scaled(gain):
                        ans = stage.classify(ctx, q, pair)
                    frozen_json(dest, {"packet": native[str(i)], "answer": ans})
                packet = read(dest)
                require(
                    packet["packet"] == native[str(i)]
                    and packet["answer"]["id"] == q[0],
                    "stale exit record",
                )
                answers.append(packet["answer"])
            result[key] = outcome(answers)
    finally:
        legacy.close()
    return result


def finish_calibration(plan, results, specs):
    for k in ("t1", "t2", "t3"):
        items = alpha.closed_predictions(k, "validation")["items"]
        require(
            results[k] == outcome([items[i] for i in CHECKS]),
            "native earlier pass differs",
        )
    counts = {}
    for spec, _ in specs:
        name, _, _, strength, *_ = spec
        values = results[name]
        if strength == 1:
            complete = alpha.closed_predictions(plan["leader"], "validation")
            require(
                values == outcome([complete["items"][i] for i in CHECKS]),
                "default calibrated replay differs",
            )
            values = complete
        stage.export(alpha.DEST, spec, "validation", plan["validation_sha256"], values)
        counts[strength] = values["correct"]
    decision = {
        "model": plan["leader"],
        "raw": plan["terminal_raws"][plan["leader"]],
        "strength": alpha.choose_alpha(counts),
        "best_in_public_range": max(
            (k for k in alpha.ALPHAS if k <= 1), key=counts.get
        ),
        "validation_correct": {str(k): v for k, v in counts.items()},
        "selection_input": digest(alpha.DEST / "plan.json"),
    }
    frozen_json(alpha.DEST / "frozen.json", decision)
    print("Verified locked development strength", decision, flush=True)


def finish_confirmation(plan, rows, results, specs, exits):
    plain = {}
    for depth in (1, 2, 3):
        name = f"t{depth}"
        cfg = {
            "master": MASTER,
            "native_passes": depth,
            "panel_sha256": PANEL_SHA,
            "strength": 0.0,
        }
        frozen_json(
            CONFIRM / f"{name}-confirmation.json",
            {"config": cfg, "outcome": results[name]},
        )
        plain[name] = results[name]
    for spec, _ in specs:
        name = spec[0]
        stage.export(
            CONFIRM if name in ROOTS else alpha.DEST,
            spec,
            "confirmation",
            PANEL_SHA,
            results[name],
        )
        if name in ROOTS:
            plain[name] = results[name]
    frozen_json(CONFIRM / "scores.json", report(rows, plain))
    chosen = plan["scalar"]
    leader = chosen["model"]
    value = chosen["strength"]
    scalar = (
        plain[leader] if value == 1 else results[alpha.strength_case(leader, value)[0]]
    )
    selected = {k: plain[k] for k in ("fixed", "rotated", "t1", "t3", leader)}
    selected["scalar"] = scalar
    frozen_json(alpha.DEST / "confirmation-summary.json", report(rows, selected))
    for k, values in exits.items():
        cfg = {
            "master": MASTER,
            "checkpoint_sha256": exit_run.RAW,
            "native_passes": 1,
            "panel_sha256": PANEL_SHA,
            "strength": float(k.split("-")[-1]),
        }
        frozen_json(
            exit_run.PATH / f"{k}-confirmation.json", {"config": cfg, "outcome": values}
        )
    frozen_json(exit_run.PATH / "scores.json", report(rows, {**plain, **exits}))
    print(
        "Verified confirmation counts",
        {k: v["correct"] for k, v in {**plain, **exits, "scalar": scalar}.items()},
        flush=True,
    )


@torch.no_grad()
def run(phase, task, history):
    ROOTS.update(
        {
            k: ALL[k]
            for k in (
                ("data896", "mixed", "history") if history else ("data896", "mixed")
            )
        }
    )
    exit_run.freeze()
    checking = task == "calibrate"
    if not checking:
        check = read(HERE / "calibrate/verified.json")
        require(
            check["source"] == digest(Path(__file__))
            and check["engine"] == digest(Path(stage.__file__))
            and check["strength"] == digest(alpha.DEST / "frozen.json"),
            "unverified calibration",
        )
    protocol, rows, cases, native = (calibration if checking else confirmation)()
    folder = HERE / task
    sha = stage.plan(
        folder,
        {
            "design": protocol,
            "original_exit": exit_run.RAW,
            "id_order": [q["id"] for q in rows],
            "native_indices": list(native),
            "cases": {s[0]: list(ix) for s, ix in cases},
        },
        [
            Path(x)
            for x in (__file__, alpha.__file__, evaluation.__file__, exit_run.__file__)
        ],
    )
    rt, traces = stage.runtime(phase, partial(inputs, rows, folder))
    if phase == "band":
        stage.collect(rt, folder, sha, traces, cases, native)
        if checking:
            legacy_capture(rt, folder, sha, traces)
        return
    results = stage.decode(rt, folder, sha, traces, cases, native)
    exits = legacy_replay(rt, folder, sha, traces, native, checking)
    if checking:
        finish_calibration(protocol, results, cases)
    else:
        finish_confirmation(protocol, rows, results, cases, exits)
    frozen_json(
        folder / "verified.json",
        {
            "source": digest(Path(__file__)),
            "engine": digest(Path(stage.__file__)),
            "plan": sha,
            "strength": digest(alpha.DEST / "frozen.json"),
            "legacy_zero": True,
            "legacy_full_controls": 6 if checking else 0,
            "serial": True,
            "optimizer_updates": 0,
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("band", "suffix"))
    cli.add_argument("task", choices=("calibrate", "confirm"))
    cli.add_argument("--history", action="store_true")
    args = cli.parse_args()
    with (OUT / ".serial_lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.phase, args.task, args.history)
