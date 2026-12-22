"""Frozen comparison for three one-pass memory generators on identical PG draws."""

import fcntl
import shutil
from contextlib import contextmanager
from pathlib import Path

from deloop_inkling.native_inkling import MASTER

from compare_joint2_v20 import require
from continue_memory_screen import verified_raw
from joint2_scale import ALPHAS, ARM, OLD, VAL
from run_empf import read
from run_reasoning_screen import digest, frozen_json

ROOT = OLD.with_name("inkling-joint2-v21-controller-sweep")
HISTORY = OLD.with_name("inkling-joint2-v21-history11-data896-896")
CONTROLS = {"single": OLD, "shared": HISTORY}
MODELS = {"separate": 0, "attention": 1, "deep": 3}
TRIALS = (*CONTROLS, *MODELS)
STRENGTHS = (0.5, 1.0, 0.75, 0.625, 0.875, 0.375, 1.125, 1.25)
SCREEN = 112
END = 896
LABELS = tuple(range(200, END + 1, 200))


def folder(name):
    require(name in TRIALS, "unknown configuration")
    return CONTROLS.get(name, ROOT / name)


def raw(name, step=SCREEN):
    return verified_raw(folder(name) / ARM, step)


def register():
    ROOT.mkdir(exist_ok=True)
    plan = read(OLD / "plan.json")
    prior = read(HISTORY / "proof/decision.json")
    control_hashes = {k: digest(raw(k)) for k in CONTROLS}
    require(
        control_hashes
        == {"single": prior["control_raw_sha256"], "shared": prior["raw_sha256"]}
        and read(OLD / "positions.json") == read(HISTORY / "positions.json")
        and digest(VAL) == plan["validation_sha256"]
        and plan["base_sha256"] == MASTER
        and plan["training_rows"] == END
        and plan["schedule_steps"] == 6000
        and plan["seed"] == 18
        and plan["ema_decay"] is None,
        "different controls",
    )
    spec = {
        "master": MASTER,
        "controls": control_hashes,
        "variants": MODELS,
        "input_plan": digest(OLD / "plan.json"),
        "targets": digest(HISTORY / "complete.json"),
        "positions": digest(OLD / "positions.json"),
        "basis11": digest(HISTORY / "history-basis.pt"),
        "basis17": plan["fixed_memory_basis_sha256"],
        "samples": 896,
        "batch": 2,
        "arch": "Maintain the 24 Q/O branches, shared rank-16 particle mixer and single bank. Independent down, router and readout for the two controller memories. Add zero, one or three causal attention and MLP blocks per prediction.",
        "objective": "ParticleGAN 0.19.0, Core 0.19.0 Joint2, Unified v21 with transport. No EMPF, no EMA. MSE, KL and G loss are observations.",
        "seed": 18,
        "schedule_steps": 6000,
        "rates": plan["effective_lrs"],
        "screen": SCREEN,
        "validation_sha256": digest(VAL),
        "n": 247,
        "alpha_priority": list(STRENGTHS),
        "selection": "For each 112-step RAW, maximize correct answers on 247 validation questions. Ties use alpha_priority order. Highest of the three fresh candidates wins, ties favor less depth. Continue exactly one only for a strict improvement over both matched archived controls. No MSE, KL or generation selection.",
        "confirmation": "Keep the 942 prior ARC-Challenge test questions out of selection. Evaluate the winning screen and both matched references at their locked settings. If promoted, compare the latest 896 to the published same-data 896 at 0.5 and with validation selection. The 942 are previously observed. No claim of a new untouched test.",
        "final_strength_priority": list(ALPHAS),
        "end_if_promoted": END,
        "reply_steps_if_promoted": list(LABELS),
        "protocol_source": digest(Path(__file__)),
    }
    frozen_json(ROOT / "protocol.json", spec)
    return spec


def best(scores, strength_order=STRENGTHS):
    require(
        set(scores) == set(strength_order)
        and all(type(c) is int and 0 <= c <= 247 for c in scores.values()),
        "missing or invalid outcomes",
    )
    return max(strength_order, key=scores.get)


def choose(results):
    require(set(results) == set(TRIALS), "unmatched candidates")
    selected = {name: best(results[name]) for name in TRIALS}
    counts = {k: results[k][a] for k, a in selected.items()}
    winner = max(MODELS, key=counts.get)
    return {
        "counts": counts,
        "selected": selected,
        "winner": winner,
        "promote": counts[winner] > max(counts[m] for m in CONTROLS),
    }


@contextmanager
def lease():
    ROOT.mkdir(exist_ok=True)
    with (ROOT.parent / ("." + ROOT.name + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(shutil.disk_usage(ROOT).free > 8 * 2**30, "filesystem guard")
        yield


if __name__ == "__main__":
    with lease():
        print(register(), flush=True)
