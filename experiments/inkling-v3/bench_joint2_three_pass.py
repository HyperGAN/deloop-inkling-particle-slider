"""Compare fixed three-pass slider schedules without an extra teacher or score fitting."""

import argparse
import json
import os
from contextlib import ExitStack, contextmanager
from importlib.util import find_spec
from pathlib import Path
from time import perf_counter

import evaluate_arc as arc
import evaluate_two_pass as ev
import expert_dispatch as dispatch
import inkling_deloop as ink
import torch
import two_pass as tp
from huggingface_hub import get_token

import audit_joint2_selective as a
import joint2_three_pass as driver

ROOT = a.OUT / "three"
HERE = Path(__file__).parent
ARMS = {
    "half": (0.5, 0.5, 0.5),
    "continue": (0, 0.75, 0),
    "repeat": (0, 0.75, 0.75),
    "last": (0, 0, 0.75),
    "light": (0, 0, 0.25),
    "quarter": (0.25, 0.25, 0.25),
    "strong": (0.75, 0.75, 0.75),
    "unit-last": (0, 0, 1),
    "off": (0, 0, 0),
}
PLAN = ROOT / "plan.json"


def protocol():
    ev.check(a.calibrate() == a.read(a.OUT / "routing.json"), "Changed release")
    return {
        "source": {
            p.name: a.sha(p)
            for p in (
                Path(__file__),
                HERE / "joint2_three_pass.py",
                Path(dispatch.__file__),
            )
        },
        "release": a.RELEASE_SHA,
        "arm_order": list(ARMS),
        "strengths": {k: list(v) for k, v in ARMS.items()},
        "optimizer_updates": 0,
        "weights": "separate-896 RAW, including both predictors if pass 1 active",
        "activation": "Three native traversals of 6-17. First uses alpha*tanh(g) and the two predicted signals only at positive strength. Passes two and three always receive native previous hidden states, using 1+alpha*(tanh(g)-1). Q and O use the pass strength.",
        "validation": "All 247 in their existing order. Main question is constant 0.5, the same as the one-pass reference. Compare with native three-pass. No selecting on test.",
        "pooled": "Always replay constant half on 942. Check the zero-first, 0.75-second, native-last continuation only on the 179 primary fallback cases, using the same previously locked decisions. Test at most one more schedule on 942 if strictly higher than native on validation, ties prefer earlier listed. Never claim a cost benefit from a fixed three-pass model.",
        "routing_lock": a.sha(a.OUT / "routing.json"),
        "primary": a.sha(a.OUT / "pooled.json"),
        "native_probes": [0, 123, 246],
    }


@contextmanager
def ordered(model):
    with ExitStack() as stack:
        for layer in model.model.layers:
            host = layer.mlp
            old = host.experts
            ev.check(
                type(old) is ink.PackedExperts
                and old.resident
                and not old.training
                and old.num_experts == 128
                and all(t.is_cuda and not t.requires_grad for t in old.buffers()),
                "Requires resident frozen v3",
            )
            stack.callback(setattr, host, "experts", old)
            host.experts = dispatch._Experts(old, 16)
        yield


def infer(model, state, prompt, values):
    ids, letters = prompt
    with driver.configured(model, state, values) as runs:
        out = ink.last_logits(model, ids)[letters].tolist()
    return {
        "logits": out,
        "choice": ink.LETTERS[out.index(max(out))],
        "calls": dict(runs),
    }


def hooks(model):
    return [(len(m._forward_hooks), len(m._forward_pre_hooks)) for m in model.modules()]


def qualify(model, state, inputs):
    before = hooks(model)
    indexes = a.read(PLAN)["native_probes"]
    expected = {}
    for i in indexes:
        case = inputs[i]
        for name, value in ARMS.items():
            expected[(i, name)] = infer(model, state, case, value)
        for mode in [(0.5,), (0, 0.75), (0.5, 0.5)]:
            result = infer(model, state, case, mode)
            with tp.configured(model, strengths=mode):
                ref = ink.last_logits(model, case[0])[case[1]].tolist()
            ev.check(ref == result["logits"], "One/two pass parity")
    try:
        with driver.configured(model, state, ARMS["half"]):
            raise RuntimeError("abort")
    except RuntimeError as err:
        ev.check(str(err) == "abort", "Unexpected cleanup failure")
    ev.check(
        before == hooks(model) and model.model.config.loop_num_passes == 3,
        "Context cleanup",
    )
    ids = inputs[0][0]
    with driver.configured(model, state, ARMS["off"]):
        off = ink.last_logits(model, ids)
    native = ink.last_logits(model, ids)
    ev.check(torch.equal(native, off) and torch.isfinite(native).all(), "Bypass")
    with ordered(model):
        for (i, name), value in expected.items():
            ev.check(
                value == infer(model, state, inputs[i], ARMS[name]),
                f"Dispatch differed {i} {name}",
            )
    ev.check(before == hooks(model), "Hook leak")
    a.save(
        ROOT / "checks.json",
        {
            "zero_equal": off.numel(),
            "ordered_equal": 4 * len(expected),
            "release_parity": 4 * 3 * len(indexes),
            "cleanup": True,
            "records": {f"{i}-{name}": val for (i, name), val in expected.items()},
        },
    )
    print(
        "Qualified",
        off.numel(),
        "zero",
        4 * len(expected),
        "ordered scores",
        flush=True,
    )


def run(model, state, inputs, cases, where, name, indices):
    folder = ROOT / where / name
    folder.mkdir(exist_ok=True, parents=True)
    tag = a.sha(PLAN)
    values = ARMS[name]
    doc = {
        "policy": tag,
        "name": name,
        "indices": list(indices),
        "strengths": list(values),
        "q": list(values),
        "o": list(values),
        "predicted": [values[0], 0, 0],
        "native": [False, True, True],
        "gate_blend": [v.tolist() for v in driver.coefficients(state, values)],
    }
    a.save(folder / "plan.json", doc)
    stamp = a.sha(folder / "plan.json")
    outputs = []
    start = perf_counter()
    for i in indices:
        dest = folder / f"{i:03d}.json"
        qid = cases[i][3]["id"]
        if not dest.exists():
            row = {
                "plan": stamp,
                "index": i,
                "id": qid,
                **infer(model, state, inputs[i], values),
            }
            tmp = dest.with_suffix(".writing")
            tmp.write_text(json.dumps(row, allow_nan=False) + "\n")
            tmp.replace(dest)
        r = a.read(dest)
        ev.check(
            r["id"] == qid and r["index"] == i and r["plan"] == stamp, "Changed inputs"
        )
        outputs.append(r)
    compare(where, name, outputs, indices, cases, folder)
    print(
        where,
        name,
        len(outputs),
        "in",
        round(perf_counter() - start, 1),
        "seconds",
        flush=True,
    )


def compare(where, name, outputs, indices, cases, folder):
    correct = []
    plain = []
    for r, i in zip(outputs, indices, strict=True):
        _, _, y, ref = cases[i]
        ev.check(
            r["choice"] == "ABCD"[r["logits"].index(max(r["logits"]))]
            and r["calls"]["layers"] == 36
            and r["calls"]["native"] == 24,
            "Bad triple pass",
        )
        correct.append(r["choice"] == y)
        plain.append(ref["t3"] == y)
    if name == "off":
        ev.check(
            ev.logit_hash(outputs)
            == a.read(ev.EVIDENCE / "scores.json")[where]["t3"]["logits_sha256"],
            "Bypass changed T3",
        )
    if name == "unit-last" and where == "validation":
        count = sum(
            r["logits"]
            == a.read(a.NEW / f"interventions/{i:03d}.json")["answers"]["both"][
                "logits"
            ]
            for r, i in zip(outputs, indices, strict=True)
        )
        print(
            "Earlier full-strength memory substitution, exact",
            count,
            len(indices),
            flush=True,
        )
    data = {
        "n": len(outputs),
        "correct": sum(correct),
        "matches_t3": sum(
            r["choice"] == cases[i][3]["t3"]
            for r, i in zip(outputs, indices, strict=True)
        ),
        "paired": ev.paired(correct, plain),
        "hash": ev.logit_hash(outputs),
    }
    if where == "pooled" and len(outputs) == 179:
        adapted = a.archive("pooled", "separate")
        combined = [r["choice"] == g[2] for r, g in zip(adapted, cases, strict=True)]
        for i, hit in zip(indices, correct, strict=True):
            combined[i] = hit
        data["combined_correct"] = sum(combined)
    a.save(folder / "result.json", data)
    print(
        name,
        data["correct"],
        "/",
        data["n"],
        "vs native",
        data["paired"]["gained"],
        data["paired"]["lost"],
        "combined",
        data.get("combined_correct"),
        flush=True,
    )


def decision():
    results = {k: a.read(ROOT / f"validation/{k}/result.json")["correct"] for k in ARMS}
    best = max(results, key=results.get)
    test = ["half"]
    if results[best] > results["off"] and best not in test:
        test.append(best)
    return {
        "validation": results,
        "pooled": test,
        "subset": "continue",
        "plan": a.sha(PLAN),
    }


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["lock", "validation", "pooled"])
    args = p.parse_args()
    plan = protocol()
    if args.action == "lock":
        a.save(PLAN, plan)
        print(a.sha(PLAN))
        return
    ev.check(
        plan == a.read(PLAN)
        and not get_token()
        and all(
            find_spec(k) is None
            for k in ("particlegan", "particle_sliders", "deloop_inkling")
        ),
        "Use the pinned clean setup",
    )
    valid = args.action == "validation"
    if not valid:
        ev.check(a.read(ROOT / "selection.json") == decision(), "Selection differs")
    cases = arc.load_panel(
        args.action, Path(os.environ["VALFILE" if valid else "TESTFILE"])
    )
    model, tok = ink.load_base(Path(os.environ["BASE"]))
    state = tp.read_state(tp.NEW, next(model.parameters()).device, 1)
    inputs = [ink.encode_question(tok, q, options) for q, options, _, _ in cases]
    if valid:
        qualify(model, state, inputs)
    else:
        check = decision()
        for name in [*check["pooled"], "continue"]:
            for i in (0, 471, 941):
                regular = infer(model, state, inputs[i], ARMS[name])
                with ordered(model):
                    ev.check(
                        regular == infer(model, state, inputs[i], ARMS[name]),
                        "Pooled native probe",
                    )
    with ordered(model):
        if valid:
            for name in ARMS:
                run(model, state, inputs, cases, args.action, name, range(len(cases)))
            a.save(ROOT / "selection.json", decision())
        else:
            idx = [
                i
                for i, r in enumerate(a.read(a.OUT / "pooled.json")["primary"])
                if r["rerun"]
            ]
            ev.check(len(idx) == 179, "Wrong subset")
            for name in check["pooled"]:
                run(model, state, inputs, cases, "pooled", name, range(len(cases)))
            if "continue" not in check["pooled"]:
                run(model, state, inputs, cases, "pooled", "continue", idx)


if __name__ == "__main__":
    main()
