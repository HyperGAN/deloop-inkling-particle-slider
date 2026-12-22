"""Separate controller-input errors from one-pass performance after decisions are frozen.

These teacher-dependent interventions do not produce a usable slider. They test
which state changes matter for the answers. No parameters are updated.
"""

import argparse
from contextlib import ExitStack, contextmanager
from pathlib import Path
from statistics import mean

import torch
from deloop_inkling.joint2_slider import MEMORY

import confirm_controller as confirm
import controller_trial as trial
import memory_joint2_scale as oracle
import score_controller as score
import score_joint2_scale as old
from audit_controller import verify_items
from compare_joint2_v20 import require
from controller_trial import ROOT, VAL, raw
from probe_joint2_errors import final_logits, record
from report_joint2_content import paired_interval
from run_empf import guard, read
from run_reasoning_screen import digest, frozen_json

PLAIN = ("learned", "layer11", "layer17", "both")
PROJECTED = ("write16", "basis128", "remaining")
OUT = ROOT / "interventions"


def subspaces(memory):
    """Rank-16 coordinate directions sit inside the 128 frozen directions."""
    result = {}
    for key, branch, basis in (
        ("11", memory.history, memory.history_basis),
        ("17", memory, memory.directions),
    ):
        direct = basis @ branch.up.weight[:-1]
        matrices = []
        for source in (direct, basis):
            q, r = torch.linalg.qr(source, mode="reduced")
            require(
                torch.isfinite(q).all() and r.diagonal().abs().min() > 1e-7,
                "singular memory directions",
            )
            matrices.append(q)
        small, large = matrices
        torch.testing.assert_close(
            large @ (large.T @ small), small, rtol=1e-4, atol=2e-6
        )
        result[key] = matrices
    return result


def corrected(norm, predicted, truth, spaces):
    """Repair normalized inputs by orthogonally splitting their discrepancy.

    The write16 intervention does not model the separate scalar discard gate.
    These splits are probes of a fixed system, not a bound on achievable scores.
    """
    result = {k: [] for k in PROJECTED}
    diagnostics = {}
    for key, p, t in zip(("11", "17"), predicted, truth, strict=True):
        actual = norm(t.float())
        start = norm(p.float())
        delta = actual - start
        energy = delta.square().sum()
        require(energy > 0 and torch.isfinite(energy), "no state error")
        q, b = spaces[key]
        low = (delta @ q) @ q.T
        inside = (delta @ b) @ b.T
        outside = delta - inside
        values = {
            k: (x.square().sum() / energy).item()
            for k, x in (("write16", low), ("basis128", inside), ("remaining", outside))
        }
        require(
            -1e-5 <= values["write16"] <= values["basis128"] + 1e-5
            and abs(values["basis128"] + values["remaining"] - 1) < 1e-5,
            "bad energy accounting",
        )
        diagnostics[key] = {
            **values,
            "normalized_cosine": torch.nn.functional.cosine_similarity(
                actual, start, dim=-1
            )
            .mean()
            .item(),
        }
        for k, x in zip(PROJECTED, (low, inside, outside), strict=True):
            result[k].append((start + x).to(p.dtype))
    return {k: tuple(v) for k, v in result.items()}, diagnostics


@contextmanager
def local_only(memory):
    """Keep each trained context block but with only the current token visible."""
    require(len(memory.context) == 2, "no contextual readout")
    observed = []

    def flatten(mod, inputs):
        (x,) = inputs
        require(
            x.ndim == 3 and x.shape[0] == 1 and x.shape[1] > 1, "expected serial prompt"
        )
        return (x.reshape(x.shape[1], 1, x.shape[2]),)

    def restore(mod, inputs, result):
        observed.append(result.shape[0])
        return result.transpose(0, 1)

    with ExitStack() as stack:
        for block in memory.context.values():
            stack.enter_context(block.register_forward_pre_hook(flatten))
            stack.enter_context(block.register_forward_hook(restore))
        yield
    require(len(observed) == 2 and observed[0] == observed[1], "lost context input")


def process(rt, slider, query, teacher, ref, spaces, strength):
    qid, gold, tokens, letters = query
    tokens = tokens.to(rt.device)
    tower = rt.model.model
    memory = slider.projections[MEMORY]

    def answer():
        guard(rt.device)
        return record(qid, gold, final_logits(rt, tokens, letters, 1))

    # The teacher is run only here, with adapters bypassed.
    with slider.scaled(0.0):
        pair = oracle.teacher(rt, tokens, letters, qid, gold, teacher)
    captured = []

    def inspect(mod, args):
        if args[2] == 0:
            captured.append(args[:2])

    with slider.scaled(strength):
        with tower.message_input.register_forward_pre_hook(inspect):
            learned = answer()
        require(
            learned == ref and len(captured) == 1, "changed unaided one-pass result"
        )
        projected, features = corrected(
            tower.message_input.norm, captured[0], pair, spaces
        )
        rows = {"learned": learned}
        for name, mode in (
            ("layer11", "history"),
            ("layer17", "all"),
            ("both", "both"),
        ):
            with oracle.intervene(tower, pair, mode):
                rows[name] = answer()
        for name, states in projected.items():
            with oracle.intervene(tower, states, "both"):
                rows[name] = answer()
        if memory.context:
            with local_only(memory):
                rows["local_only"] = answer()
    return {"answers": rows, "features": features}


def summarize(packets, rows, actual):
    labels = list(packets[0]["answers"])
    items = {m: [p["answers"][m] for p in packets] for m in labels}
    result = {}
    for k, data in items.items():
        entry = verify_items(data, rows)
        result[k] = {
            "correct": entry["correct"],
            "teacher_agreement": sum(
                a["choice"] == b["choice"] for a, b in zip(data, actual, strict=True)
            ),
            "paired": paired_interval(data, items["learned"]),
        }
    features = {
        k: {
            field: mean(p["features"][k][field] for p in packets)
            for field in packets[0]["features"][k]
        }
        for k in ("11", "17")
    }
    return {"n": len(rows), "systems": result, "mean_prompt_features": features}


@torch.no_grad()
def run(strength):
    require(strength in (1.0, 0.5), "this diagnostic has only two fixed settings")
    dest = OUT if strength == 1.0 else ROOT / "interventions-half"
    decision = confirm.checked()
    name = decision["winner"]
    step = trial.END if decision["promote"] else trial.SCREEN
    locked = ROOT / f"replication-{step}/summary.json"
    require(read(locked)["winner"] == name, "unfinished replication")
    if decision["promote"]:
        require(confirm.final_choice(decision)["name"] == name, "wrong chosen arm")
        reference = ROOT / f"final-validation/{strength:g}/answer.json"
    else:
        reference = score.OUT / name / f"{strength:g}/answer.json"
    rows = read(VAL)
    teacher = read(old.OUT / "validation/t3/answer.json")["items"]
    model = raw(name, step)
    vals = read(reference)["items"]
    verify_items(teacher, rows)
    verify_items(vals, rows)
    dest.mkdir(exist_ok=True)
    manifest = {
        "step": step,
        "strength": strength,
        "name": name,
        "raw": digest(model),
        "panel": digest(VAL),
        "source": digest(Path(__file__)),
        "reference": digest(reference),
        "lock": digest(locked),
        "teacher": old.answer_digest(teacher),
        "optimizer_updates": 0,
        "selection": False,
        "methods": list(PLAIN + PROJECTED)
        + (["local_only"] if trial.MODELS[name] else []),
        "units": "Per-question mean over the 247 validation questions. Fractions use total squared error across all tokens after native RMS normalization. Accuracy uses the final A-D logits.",
    }
    frozen_json(dest / "plan.json", manifest)
    sha = digest(dest / "plan.json")
    rt, queries = old.layout.open_panel(rows, old.OUT / "validation/prefix")
    packets = []
    with old.ordered(rt):
        slider, meta = score.load(name, model, rt.model.model)
        try:
            require(meta["steps"] == step, "different step")
            matrices = subspaces(slider.projections[MEMORY])
            for i, query in enumerate(queries):
                path = dest / f"{i:03d}.json"
                if not path.exists():
                    packet = process(
                        rt, slider, query, teacher[i], vals[i], matrices, strength
                    )
                    frozen_json(path, {"plan": sha, **packet})
                item = read(path)
                require(
                    item["plan"] == sha
                    and item["answers"]["learned"] == vals[i]
                    and set(item["answers"]) == set(manifest["methods"]),
                    "stale intervention",
                )
                packets.append(item)
        finally:
            slider.close()
    result = {"plan": sha, **summarize(packets, rows, teacher)}
    frozen_json(dest / "summary.json", result)
    print(
        "Diagnostic",
        name,
        strength,
        step,
        {k: v["correct"] for k, v in result["systems"].items()},
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strength", type=float, choices=(1.0, 0.5), default=1.0)
    args = parser.parse_args()
    with trial.lease():
        run(args.strength)
