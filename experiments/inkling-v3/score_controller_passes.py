"""Exploratory two-pass schedules after the one-pass controller trial.

First independently verify the surprising pass-one intervention with a native
T2 forward for every test item. Use no T3 features. Compare fixed and timed
strengths on validation only, verifying zero against plain T2. Freeze settings
before testing the two RAWs. No training, checkpoint selection or answer hints.
"""

import argparse
from dataclasses import asdict
from itertools import product
from pathlib import Path

import torch
from deloop_inkling.native_inkling import set_passes

import confirm_controller as confirm
import controller_passes as schedule
import controller_trial as trial
import score_controller as score
import score_joint2_scale as old
from audit_controller import verify_items
from compare_joint2_v20 import require
from probe_joint2_errors import final_logits, record
from report_joint2_content import paired_interval
from run_empf import guard, read
from run_reasoning_screen import digest, frozen_json
from search_checkpoint_alpha import encoded

ROOT = trial.ROOT / "two-pass"
PLANS = ROOT / "protocol.json"
VAL = ROOT / "validation"
LOCK = ROOT / "strengths.json"
TEST = ROOT / "test"
DIRECT = ROOT / "public-direct"
MODELS = ("public", "separate")
LEVELS = (0.0, 0.25, 0.5, 0.75, 1.0)
OFF = (0.0, 0.0)
LATE = (0.0, 1.0)
CONSTANT = tuple((k, k) for k in LEVELS)
GRID = tuple(
    sorted(product(LEVELS, repeat=2), key=lambda z: (z[0] != z[1], z[0], z[1]))
)


def key(point):
    a, b = point
    return f"{a:g}-{b:g}"


def choose(scores):
    require(
        set(scores) == {key(q) for q in GRID}
        and all(type(v) is int and 0 <= v <= 247 for v in scores.values()),
        "incomplete two-pass scores",
    )
    return {
        label: key(max(options, key=lambda v: scores[key(v)]))
        for label, options in (("constant", CONSTANT), ("any", GRID))
    }


def checkpoint(name):
    require(name in MODELS, "unsupported two-pass model")
    if name == "public":
        return old.verified_raw(*old.MODELS["longer"])
    return trial.raw(name, trial.END)


def register():
    ROOT.mkdir(exist_ok=True)
    earlier = read(trial.ROOT / "replication-896/summary.json")
    transfer = read(trial.ROOT / "privileged-transfer/summary.json")
    require(
        earlier["winner"] == "separate"
        and earlier["selection"] == digest(trial.ROOT / "final-decision.json")
        and transfer["results"]["from_pass1"]["correct"] == 840
        and digest(checkpoint("public")) == old.sources()["longer"]
        and digest(checkpoint("separate"))
        == read(trial.ROOT / "final-decision.json")["raw"],
        "unexpected parent trials",
    )
    frozen_json(
        PLANS,
        {
            "goal": "Test native T2 alone. Reproduce the observed first-pass substitution, then compare constant and scheduled activation.",
            "primary_complete": digest(trial.ROOT / "replication-896/summary.json"),
            "exploratory_after": digest(
                trial.ROOT / "privileged-transfer/summary.json"
            ),
            "raw": {n: digest(checkpoint(n)) for n in MODELS},
            "validation": digest(trial.VAL),
            "panel": read(trial.ROOT / "privileged-transfer/plan.json")["panels"],
            "source": {
                p.name: digest(p)
                for p in (
                    Path(__file__),
                    Path(schedule.__file__),
                    Path(score.__file__),
                    Path(old.__file__),
                )
            },
            "master": old.MASTER,
            "passes": 2,
            "ema_decay": None,
            "optimizer_updates": 0,
            "first": "Ordinary one-pass adapter at a, including the memory predictions when a is positive.",
            "second": "Native previous messages, Q/O at b, gate blend between native 1 and trained tanh(g) at b.",
            "expected_passes_per_prompt": [1] * 6 + [2] * 12 + [1] * 6,
            "strengths": [list(q) for q in GRID],
            "rule": "For each RAW, maximum correct on 247 validation, ties prefer constants then lower first and lower second. Report best constant, winner and 0 to 1 on the previously seen 942. No choice using test outcomes.",
            "direct": "Before new selection, 0 to 1 on public 1792 must exactly reproduce the first-pass substitution on 942 queries using the unmodified two-pass base, without a prefix cache or T3.",
        },
    )
    return digest(PLANS)


def load(rt, name):
    set_passes(rt.model, 2)
    handle, meta = score.load(
        "single" if name == "public" else name, checkpoint(name), rt.model.model
    )
    require(
        meta["steps"] == (1792 if name == "public" else 896)
        and meta["ema_decay"] is None
        and meta["weights_sha256"] == old.MASTER
        and meta["pg_version"] == "0.19.0",
        "different RAW",
    )
    return handle


def resolved(slider, point):
    a, b = point
    g1, g2 = schedule.coefficients(slider, a, b)
    return {
        "strengths": [a, b],
        "query": [a, b],
        "output": [a, b],
        "predicted_memory": [a, 0.0],
        "gate_blend": [g1.tolist(), g2.tolist()],
        "native_memory": [False, True],
    }


def predict(rt, slider, query, point):
    qid, gold, ids, letters = query
    guard(rt.device)
    with schedule.two_pass(slider, *point) as calls:
        pred = final_logits(rt, ids.to(rt.device), letters, 2)
    require(calls.layers == 24, "not exactly two traversals")
    return record(qid, gold, pred), asdict(calls)


def point_dir(folder, name, point):
    return folder / name / key(point)


def measure(rt, slider, queries, rows, point, folder, name, *, cache):
    folder.mkdir(exist_ok=True, parents=True)
    plan = folder / "plan.json"
    first, second = point
    calls = {
        "layers": 24,
        "gates": 48 * (1 + bool(first)),
        "predicted": int(bool(first)),
        "received": 12,
    }
    frozen_json(
        plan,
        {
            "protocol": digest(PLANS),
            "name": name,
            "input": old.answer_digest(rows),
            "prefix_cache": cache,
            "ordered": cache,
            "adapter": resolved(slider, point),
            "calls": calls,
            "selection": digest(LOCK) if TEST in folder.parents else None,
        },
    )
    stamp = digest(plan)
    items = []
    require(len(queries) == len(rows), "changed prompt count")
    for i, query in enumerate(queries):
        target = folder / f"{i:03d}.json"
        if not target.exists():
            row, observed = predict(rt, slider, query, (first, second))
            frozen_json(target, {"plan": stamp, "row": row, "calls": observed})
        saved = read(target)
        require(
            saved["plan"] == stamp
            and saved["calls"] == calls
            and query[:2] == (saved["row"]["id"], saved["row"]["gold"]),
            "different traversal or question",
        )
        items.append(saved["row"])
    result = verify_items(items, rows)
    frozen_json(folder / "answer.json", result)
    print(name, key(point), result["correct"], "/", len(rows), flush=True)
    return result


def panels():
    sets = {k: old.questions(k) for k in confirm.SPLITS}
    joined = [r for k in confirm.SPLITS for r in sets[k]]
    require(
        old.answer_digest(joined) == read(PLANS)["panel"]
        and confirm.split_check(sets) == read(trial.ROOT / "proof/disjoint.json"),
        "different test set",
    )
    return sets, joined


def native_runtime():
    rt = old.layout.dense(30)
    rt.load_experts(range(24))
    set_passes(rt.model, 2)
    return rt


@torch.no_grad()
def direct():
    # Keep the entire native tower resident. The assisted row files are
    # opened only after all unaided predictions are durable.
    _, rows = panels()
    rt = native_runtime()
    queries = encoded(rt, rows)
    probe = queries[0][2].to(rt.device)
    set_passes(rt.model, 2)
    ref = rt.model(input_ids=probe, use_cache=False, logits_to_keep=0).logits
    slider = load(rt, "public")
    try:
        with schedule.two_pass(slider, *OFF):
            off = rt.model(input_ids=probe, use_cache=False, logits_to_keep=0).logits
        require(torch.equal(ref, off) and torch.isfinite(ref).all(), "T2 zero drift")
        result = measure(rt, slider, queries, rows, LATE, DIRECT, "public", cache=False)
    finally:
        slider.close()
    folder = trial.ROOT / "privileged-transfer"
    stamp = digest(folder / "plan.json")
    prior = [read(folder / f"{i:03d}.json") for i in range(len(rows))]
    require(
        all(r["plan"] == stamp for r in prior)
        and result["items"] == [r["answers"]["from_pass1"] for r in prior]
        and result["correct"] == 840,
        "native T2 differed from the captured first-pass diagnostic",
    )
    frozen_json(
        DIRECT / "exact.json",
        {
            "protocol": digest(PLANS),
            "answer": digest(DIRECT / "answer.json"),
            "zero_exact": ref.numel(),
            "all_answer_logits_exact": 4 * len(rows),
            "correct": result["correct"],
            "external_controller_features": 0,
            "third_pass_calls": 0,
            "prompt_count": len(rows),
        },
    )


def direct_check():
    receipt = read(DIRECT / "exact.json")
    require(
        receipt["protocol"] == digest(PLANS)
        and receipt["answer"] == digest(DIRECT / "answer.json")
        and receipt["all_answer_logits_exact"] == 3768,
        "missing T2 replay",
    )


@torch.no_grad()
def validation():
    direct_check()
    rows = read(trial.VAL)
    baseline = read(old.OUT / "validation/t2/answer.json")
    rt, queries = old.layout.open_panel(rows, old.OUT / "validation/prefix")
    with old.ordered(rt):
        for name in MODELS:
            slider = load(rt, name)
            try:
                for point in GRID:
                    result = measure(
                        rt,
                        slider,
                        queries,
                        rows,
                        point,
                        point_dir(VAL, name, point),
                        name,
                        cache=True,
                    )
                    if point == OFF:
                        require(result == baseline, "T2 zero differs from archive")
            finally:
                slider.close()
    decision()


def decision():
    rows = read(trial.VAL)
    evidence, scores = {}, {}
    for name in MODELS:
        table = {}
        for point in GRID:
            path = point_dir(VAL, name, point)
            plan = read(path / "plan.json")
            items = read(path / "answer.json")
            require(
                plan["protocol"] == digest(PLANS)
                and plan["input"] == old.answer_digest(rows)
                and plan["adapter"]["strengths"] == list(point)
                and plan["selection"] is None
                and plan["name"] == name
                and verify_items(items["items"], rows) == items,
                "invalid schedule evidence",
            )
            table[key(point)] = items["correct"]
            evidence[name + "-" + key(point)] = digest(path / "answer.json")
        scores[name] = table
    selected = {n: choose(v) for n, v in scores.items()}
    data = {
        "scores": scores,
        "selected": selected,
        "evidence": evidence,
        "protocol": digest(PLANS),
        "selection_count": len(rows),
    }
    frozen_json(LOCK, data)
    print("Selected on validation", selected, flush=True)
    return data


def selected_points(doc, name):
    chosen = doc["selected"][name]
    tags = {key(LATE), chosen["constant"], chosen["any"]}
    return tuple(p for p in GRID if key(p) in tags)


@torch.no_grad()
def replicate():
    direct_check()
    require(LOCK.exists(), "missing validation decision")
    doc = decision()
    sets, rows = panels()
    rt, queries = confirm.open_test(sets)
    set_passes(rt.model, 2)
    answers = {}
    with old.ordered(rt):
        for name in MODELS:
            slider = load(rt, name)
            try:
                for point in selected_points(doc, name):
                    path = point_dir(TEST, name, point)
                    data = measure(
                        rt, slider, queries, rows, point, path, name, cache=True
                    )
                    if point == LATE and name == "public":
                        require(
                            data == read(DIRECT / "answer.json"), "ordered T2 drift"
                        )
                    answers[name + "-" + key(point)] = data["items"]
            finally:
                slider.close()
    ref = confirm.references(sets)
    ref["new-0.5"] = read(trial.ROOT / "replication-896/latest-0.5/answer.json")[
        "items"
    ]
    scores = {}
    for tag, items in answers.items():
        scores[tag] = {
            "correct": verify_items(items, rows)["correct"],
            "first768": sum(v["choice"] == v["gold"] for v in items[:768]),
            "last174": sum(v["choice"] == v["gold"] for v in items[768:]),
            "match_t3": sum(
                v["choice"] == t["choice"]
                for v, t in zip(items, ref["t3"], strict=True)
            ),
            "predictions": old.answer_digest(items),
            "paired": {
                k: paired_interval(items, ref[k]) for k in ("new-0.5", "t2", "t3")
            },
        }
    pairs = {}
    for n in MODELS:
        win = answers[n + "-" + doc["selected"][n]["any"]]
        for label, tag in (
            ("constant", doc["selected"][n]["constant"]),
            ("late", key(LATE)),
        ):
            pairs[n + " vs " + label] = paired_interval(win, answers[n + "-" + tag])
    frozen_json(
        TEST / "summary.json",
        {"n": len(rows), "lock": digest(LOCK), "systems": scores, "paired": pairs},
    )
    print("Two-pass test", {k: v["correct"] for k, v in scores.items()}, flush=True)


@torch.no_grad()
def recheck():
    require(digest(LOCK) == read(TEST / "summary.json")["lock"], "unfinished test")
    chosen = decision()
    _, rows = panels()
    ids = (0, 383, 384, 767, 768, 941)
    rt = native_runtime()
    queries = encoded(rt, [rows[i] for i in ids])
    x = queries[0][2].to(rt.device)
    ref = rt.model(input_ids=x, use_cache=False, logits_to_keep=0).logits
    receipts = {}
    for name in MODELS:
        slider = load(rt, name)
        try:
            with schedule.two_pass(slider, *OFF):
                out = rt.model(input_ids=x, use_cache=False, logits_to_keep=0).logits
                require(torch.equal(out, ref), "direct zero drift")
            for point in selected_points(chosen, name):
                path = point_dir(TEST, name, point)
                answers = read(path / "answer.json")["items"]
                obs = [predict(rt, slider, q, point)[0] for q in queries]
                require(
                    obs == [answers[i] for i in ids]
                    and resolved(slider, point) == read(path / "plan.json")["adapter"],
                    "native T2 recheck failed",
                )
                receipts[name + "-" + key(point)] = {
                    "zero_exact": ref.numel(),
                    "answer_logits_exact": len(obs) * 4,
                    "ids": list(ids),
                    "answer": digest(path / "answer.json"),
                }
        finally:
            slider.close()
    frozen_json(TEST / "native.json", receipts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = {
        "direct": direct,
        "validation": validation,
        "test": replicate,
        "recheck": recheck,
    }
    parser.add_argument("mode", choices=("register", *modes))
    args = parser.parse_args()
    with trial.lease():
        print("Two-pass protocol", register(), flush=True)
        if args.mode in modes:
            modes[args.mode]()
