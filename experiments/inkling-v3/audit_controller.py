"""Close the 112-step leaderboard using saved validation logits, never test answers."""

import argparse
import json
import math
from pathlib import Path

import torch
from deloop_inkling import controller_joint2 as model
from deloop_inkling.native_inkling import MASTER
from deloop_inkling.native_inkling import STRENGTHS as FIDELITY

import controller_trial as trial
import score_controller as scoring
from compare_joint2_rotation import read_packet
from compare_joint2_v20 import require
from controller_trial import (
    ARM,
    CONTROLS,
    END,
    HISTORY,
    MODELS,
    OLD,
    ROOT,
    SCREEN,
    STRENGTHS,
    TRIALS,
    VAL,
    folder,
    raw,
)
from probe_joint2_transfer import outcome
from report_joint2_content import paired_interval
from run_empf import read
from run_reasoning_screen import digest, frozen_json


def check_training(name, step=SCREEN):
    directory = folder(name) / ARM
    path = raw(name, step)
    packet = read_packet(directory, step)
    original = read_packet(OLD / ARM, step)
    reference = read_packet(HISTORY / ARM, step) if step == SCREEN else None
    weights = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
    names = packet["config"]["backend"]["adapter_names"]
    meta = weights["run"]
    frozen = read(directory / f"verification-{END if name == 'single' else step}.json")
    proof_file = directory / f"FULL-{step}.pt"
    require(
        packet["completed_steps"] == meta["steps"] == step
        and meta["weights_sha256"] == MASTER
        and meta["seed"] == 18
        and meta["ema_decay"] is None
        and meta["pg_version"] == "0.19.0"
        and meta["recipe"] == "unified_v21"
        and meta["student_passes"] == 1
        and meta["teacher_passes"] == 3
        and packet["config"]["recipe"]["total_steps"] == 6000
        and len(names) == len(set(names))
        and all(
            torch.equal(weights["slider"][k], packet["network"][f"weights.{j}"])
            for j, k in enumerate(names)
        )
        and torch.equal(weights["slider"]["particles"], packet["prior"]["z"])
        and json.loads(json.dumps(packet["inkling_frame"]))
        == read(directory / f"frames/{step}.json")
        and read(directory / "initial.json")["critic"]
        == read(OLD / ARM / "initial.json")["critic"]
        and read(folder(name) / "fidelity-off.json") == read(OLD / "fidelity-off.json")
        and all(
            frozen[k]
            for k in ("bank_changed", "base_frozen", "critic_changed", "exact_zero")
        ),
        f"incompatible state for {name}",
    )
    if name in MODELS:
        q = read(folder(name) / "proof/qualification.json")
        require(
            meta["formulation"] == model.geometry(name)
            and meta["parameters"] == q["generator_parameters"]
            and frozen["changed_branches"] == 26
            and frozen["causal_heads"] == 2
            and frozen["full"] == digest(proof_file)
            and frozen["raw"] == digest(path)
            and frozen["training"] == digest(ROOT / "training.json")
            and frozen["raw_logits_exact"]
            and frozen["full_logits_exact"]
            and q["optimizer_updates"] == 0
            and q["fresh_identity"]
            and q["zero_bypass"]
            and q["nonzero_up_gradients"] == 26
            and q["nonzero_message_gain_gradients"] == 12
            and q["response_width"] == 56 * 2304
            and q["condition_width"] == 112 * 2304
            and read(directory / "execution.json")
            == read(HISTORY / ARM / "execution.json"),
            f"failed model checks for {name}",
        )
    for side, n in (("g", len(names)), ("d", 6)):
        states = packet[f"opt_{side}"]["state"]
        require(
            all(
                torch.equal(packet[k][side], original[k][side])
                for k in ("row_orders", "exposures")
            )
            and int(packet["exposures"][side].sum()) == step * 2
            and len(states) == n
            and all(int(v["step"]) == step for v in states.values()),
            "unmatched draw or update count",
        )
        if reference and name in MODELS:
            require(
                torch.equal(
                    packet["streams"][side + "_noise"],
                    reference["streams"][side + "_noise"],
                ),
                "different PG noise stream on identical geometry",
            )
    metrics = []
    for i in range(1, step + 1):
        frame = read(directory / f"frames/{i}.json")
        m = frame["metrics"]
        require(
            frame["step"] == frame["optimizer_stats"]["step"] == i
            and frame["prompts"] == 16
            and frame["seed"] == 18
            and frame["position_draws"]
            == read(OLD / ARM / f"frames/{i}.json")["position_draws"]
            and m["strength"] == 1.0
            and len(m["layer_exit_mse"]) == 12
            and math.isclose(
                m["mean_band_mse"], sum(m["layer_exit_mse"].values()) / 12, rel_tol=1e-6
            )
            and all(
                math.isfinite(v)
                for v in [frame["g_loss"], m["mean_band_mse"], m["kl_to_teacher"]]
            )
            and frame["g_loss"] == frame["optimizer_stats"]["g_loss"],
            "incomplete PG or observation record",
        )
        if i == step:
            fidelity = read(directory / f"fidelity-{step}.json")
            require(
                m == fidelity["metrics"]
                and [r["strength"] for r in fidelity["strength_sweep"]]
                == list(FIDELITY),
                "different reported checkpoint",
            )
        metrics.append([i, frame["g_loss"], m["mean_band_mse"], m["kl_to_teacher"]])
    return {
        "raw": digest(path),
        "full": digest(proof_file),
        "steps": step,
        "positions_matched": step,
        "frames": len(metrics),
        "last_g_mse_kl": metrics[-1][1:],
        "same_noise_at_112": name in MODELS and step == SCREEN,
        "parameters": meta["parameters"],
        "binding": meta["response_binding"],
    }


def keys(rows):
    return [
        (r["id"], "ABCD"[r["choices"]["label"].index(r["answerKey"])]) for r in rows
    ]


def verify_items(items, rows):
    require(
        [(v["id"], v["gold"]) for v in items] == keys(rows)
        and all(
            len(v["logits"]) == 4
            and all(map(math.isfinite, v["logits"]))
            and v["choice"] == "ABCD"[v["logits"].index(max(v["logits"]))]
            for v in items
        ),
        "wrong validation ordering or nonfinite answer",
    )
    return outcome(items)


def check_point(path, rows, spec, anchors=None):
    require(read(path / "plan.json") == spec, "different run or scoring protocol")
    result = read(path / "answer.json")
    require(verify_items(result["items"], rows) == result, "miscounted answers")
    if (path / "staged-execution.json").is_file():
        from stage_controller import verify

        verify(path, spec, result)

    stamp = digest(path / "plan.json")
    if anchors is not None:
        require(anchors == result["items"], "archive differs")
    indices = (
        (0, len(rows) // 2, len(rows) - 1) if anchors is not None else range(len(rows))
    )
    for i in indices:
        require(
            read(path / f"{i:03d}.json") == {"plan": stamp, "row": result["items"][i]},
            "changed logits",
        )
    return result


def decision():
    spec = trial.register()
    audit = {name: check_training(name) for name in TRIALS}
    require(
        {k: audit[k]["raw"] for k in CONTROLS} == spec["controls"], "changed references"
    )
    rows = read(VAL)
    prior = keys(rows)
    points = {k: {} for k in TRIALS}
    answers = {}
    for name in TRIALS:
        for a in STRENGTHS:
            dest = scoring.OUT / name / f"{a:g}"
            template = {
                "panel": digest(VAL),
                "protocol": digest(ROOT / "protocol.json"),
                "source": digest(Path(scoring.__file__)),
                "runtime": digest(Path(scoring.original.__file__)),
                "step": SCREEN,
                "depth": 1,
                "n": 247,
                "dispatch": scoring.original.stage.execution()[1],
                "model": name,
                "raw": audit[name]["raw"],
                "strength": a,
            }
            archive = scoring.archive(name, a, prior) if name in CONTROLS else None
            point = check_point(dest, rows, template, archive)
            points[name][a] = point["correct"]
            answers[f"{name}-{a:g}"] = digest(dest / "answer.json")
    result = trial.choose(points)
    chosen = {
        name: read(scoring.OUT / name / f"{a:g}" / "answer.json")["items"]
        for name, a in result["selected"].items()
    }
    out = {
        **result,
        "n": len(rows),
        "protocol": digest(ROOT / "protocol.json"),
        "training": digest(ROOT / "training.json"),
        "raw": {name: v["raw"] for name, v in audit.items()},
        "scores": {
            name: {f"{a:g}": score for a, score in data.items()}
            for name, data in points.items()
        },
        "evidence": answers,
        "tests_used": 0,
        "audit": audit,
        "paired_vs_controls": {
            k: paired_interval(chosen[result["winner"]], chosen[k]) for k in CONTROLS
        },
    }
    frozen_json(ROOT / "decision.json", out)
    print("Locked on validation only", result, flush=True)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("controls", "screen", "decision"))
    a = p.parse_args()
    if a.command == "controls":
        for k in CONTROLS:
            print(k, check_training(k), flush=True)
    else:
        with trial.lease():
            if a.command == "screen":
                for k in TRIALS:
                    check_training(k)
                scoring.validate(TRIALS, STRENGTHS)
            decision()
