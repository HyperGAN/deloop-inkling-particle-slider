"""Secondary one-scalar calibration on a development split. Keep the primary 1.0 scores."""

import argparse
from contextlib import contextmanager
from pathlib import Path

import torch
from compare_joint2_v20 import require
from extend_joint2 import END
from run_empf import read
from run_joint2_content import ROOT, ROTATION
from run_reasoning_screen import digest, frozen_json
from score_joint2_content import CONFIRM, PANEL_SHA, ROOTS, case, get_runtime, report
from search_checkpoint_alpha import encoded
from value_path_benchmark import verify

# Exact ties keep the default or the closest gain. The frozen priority below
# also makes the lower of two equidistant gains win a tie.
ALPHAS = (1.0, 0.875, 1.125, 0.75, 1.25, 0.625, 0.5, 1.5)
DEST = ROOT / "scalar-strength"


def choose_alpha(counts):
    require(
        set(counts) == set(ALPHAS)
        and all(type(v) == int and 0 <= v <= 247 for v in counts.values()),
        "expected eight development scores",
    )
    return max(ALPHAS, key=counts.get)


def closed_predictions(model, split):
    if model in ("content", "wide", "data896", "mixed", "combined", "history"):
        path = ROOTS[model] / "arc" / f"{model}-{split}.json"
    else:
        path = (
            ROTATION
            / ("transfer" if split == "validation" else "arc")
            / f"{model}-{split}.json"
        )
    obj = read(path)
    if model in ROOTS:
        require(
            obj["config"]["checkpoint_sha256"] == digest(case(model)[1])
            and obj["config"]["strength"] == 1.0
            and obj["config"]["native_passes"] == 1
            and obj["config"]["bridge_iterations"] == 1,
            "mismatched archived trial",
        )
    return obj["outcome"]


def protocol():
    val = ROTATION / "transfer/validation.json"
    require(
        digest(val) == read(ROOT / "plan.json")["validation_sha256"]
        and len(read(val)) == 247,
        "changed validation",
    )
    data = {
        label: [
            closed_predictions(label, key)["correct"]
            for key in ("separate96", "audit96", "validation")
        ]
        for label in ROOTS
    }
    name = max(ROOTS, key=lambda k: sum(data[k]))
    return {
        "role": "Exploratory common slider strength, separate from the primary comparison at 1.0. No additional training.",
        "source": digest(Path(__file__)),
        "leader": name,
        "priority": list(ROOTS),
        "selection": "Most correct across 439 previously used questions at strength one. For that RAW only, maximize validation count on 247 using one scalar. Ties follow the listed priorities. Freeze before opening confirmation.",
        "correct_at_1": data,
        "strengths": list(ALPHAS),
        "extrapolation": "The released host accepts strengths from zero through one. Values above one use an evaluation-only multiplier at each branch and the memory gates, with the original checkpoint unchanged.",
        "validation_sha256": digest(val),
        "terminal_raws": {k: digest(case(k)[1]) for k in ROOTS},
        "step": END,
        "student_passes": 1,
        "extra_bridge_iterations": 0,
    }


class AlphaReplay:
    """Apply the same scalar at every native multiplier, including the message gates.

    The release implements slider.scaled only inside [0,1]. For extrapolation,
    enter a unit-strength activation and change its short-lived coefficients.
    Leaving the activation restores the host even when scoring fails.
    """

    def __init__(self, slider):
        self.slider = slider

    @contextmanager
    def scaled(self, alpha):
        require(alpha in ALPHAS, "outside the calibration grid")
        activation = min(alpha, 1.0)
        with self.slider.scaled(activation) as state:
            projections = list(self.slider.projections.values())
            require(
                len(projections) == 25
                and state.strength == activation
                and all(branch.multiplier == activation for branch in projections),
                "expected 24 attention projections and one memory projection",
            )
            if alpha > 1.0:
                state.strength = alpha
                for branch in projections:
                    branch.multiplier = alpha
            yield state

    def close(self):
        self.slider.close()


def strength_case(name, alpha):
    _, raw, step, _, depth, bridges, load = case(name)

    def evaluated(path, tower):
        slider, meta = load(path, tower)
        return AlphaReplay(slider), meta

    return (f"{name}-alpha-{alpha:g}", raw, step, alpha, depth, bridges, evaluated)


@torch.no_grad()
def calibrate():
    require(
        not (CONFIRM / "frozen.json").exists(), "calibration must precede confirmation"
    )
    DEST.mkdir(exist_ok=True)
    plan = protocol()
    frozen_json(DEST / "plan.json", plan)
    name = plan["leader"]
    rows = read(ROTATION / "transfer/validation.json")
    rt = get_runtime()
    inputs = {"validation": (encoded(rt, rows), plan["validation_sha256"])}
    counts = {}
    for alpha in ALPHAS:
        result = verify(rt, strength_case(name, alpha), inputs, DEST)["validation"]
        if alpha == 1:
            require(
                result == closed_predictions(name, "validation"),
                "default replay failed",
            )
        counts[alpha] = result["correct"]
    selected = {
        "model": name,
        "raw": plan["terminal_raws"][name],
        "strength": choose_alpha(counts),
        "best_in_public_range": max((k for k in ALPHAS if k <= 1), key=counts.get),
        "validation_correct": {str(k): v for k, v in counts.items()},
        "selection_input": digest(DEST / "plan.json"),
    }
    frozen_json(DEST / "frozen.json", selected)
    print("Frozen strength", selected, flush=True)


@torch.no_grad()
def confirm():
    plan = read(DEST / "plan.json")
    selection = read(DEST / "frozen.json")
    main = read(CONFIRM / "frozen.json")
    require(
        plan == protocol()
        and selection["selection_input"] == digest(DEST / "plan.json")
        and main["checkpoints"] == plan["terminal_raws"]
        and main["panel"] == digest(CONFIRM / "panel.json") == PANEL_SHA
        and (CONFIRM / "scores.json").exists(),
        "unmatched score plan or incomplete primary test",
    )
    name = selection["model"]
    alpha = selection["strength"]
    require(
        name == plan["leader"]
        and alpha
        == choose_alpha(
            {float(k): v for k, v in selection["validation_correct"].items()}
        )
        and selection["raw"] == main["checkpoints"][name],
        "post-selection change",
    )
    rows = read(CONFIRM / "panel.json")
    results = {
        k: read(CONFIRM / f"{k}-confirmation.json")["outcome"]
        for k in ("fixed", "rotated", "t1", "t3", name)
    }
    if alpha == 1.0:
        results["scalar"] = results[name]
    else:
        rt = get_runtime()
        inputs = {"confirmation": (encoded(rt, rows), PANEL_SHA)}
        results["scalar"] = verify(rt, strength_case(name, alpha), inputs, DEST)[
            "confirmation"
        ]
    summary = report(rows, results)
    frozen_json(DEST / "confirmation-summary.json", summary)
    print(
        "Verified calibrated confirmation",
        name,
        alpha,
        summary["scalar"]["correct"],
        summary["scalar"]["paired"][name],
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("calibrate", "confirm"))
    parser.add_argument("--data896", action="store_true")
    parser.add_argument("--mixed", action="store_true")
    parser.add_argument("--combined", action="store_true")
    parser.add_argument("--history", action="store_true")
    args = parser.parse_args()
    if args.data896:
        from joint2_diversity import ROOT as EXPANDED

        ROOTS["data896"] = EXPANDED
    if args.mixed:
        from run_joint2_mixed import ROOT as MIXED_ROOT

        ROOTS["mixed"] = MIXED_ROOT
    if args.combined:
        from run_joint2_combined import ROOT as COMBINED_ROOT

        require(args.data896 and args.mixed, "include both matched parents")
        ROOTS["combined"] = COMBINED_ROOT
    if args.history:
        from cache_joint2_history import ROOT as HISTORY_ROOT

        require(args.data896 and args.mixed, "include matched reference models")
        ROOTS["history"] = HISTORY_ROOT
    if args.action == "calibrate":
        calibrate()
    else:
        confirm()
