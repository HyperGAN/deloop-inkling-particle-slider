"""Frozen, serial ARC comparisons after training. Select one common scalar per RAW.

Answer order, question order and ties are fixed. Only the validation job can
write the decision. The fresh and replication jobs require that decision.
"""

import argparse
import fcntl
import json
from contextlib import ExitStack, contextmanager
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import bench_joint2_prefill as benchmark
import calibrate_joint2_strength as scalar
import joint2_scale as design
import joint2_split_scoring as stage
import native_joint2_layout as layout
import report_joint2_content as earlier
import report_joint2_gains as previous
import torch
from compare_joint2_v20 import require
from continue_memory_screen import verified_raw
from inkling2_sliders.packed import PackedExperts
from joint2_scale import ALPHAS, ARM, BASE, END, FOLDER, OLD, ROOT
from probe_joint2_errors import final_logits, record
from probe_joint2_transfer import outcome
from run_empf import guard, read
from run_reasoning_screen import digest, frozen_json
from score_joint2_long import historical_panels

from deloop_inkling import expert_dispatch
from deloop_inkling.joint2_slider import load_joint2_checkpoint
from deloop_inkling.native_inkling import MASTER, set_passes

OUT = ROOT / "arc"
LOCK = OUT / "decision.json"
MODELS = {
    "control": (OLD / ARM, BASE),
    "larger": (FOLDER, BASE),
    "longer": (FOLDER, END),
}
SIZES = {"validation": 247, "fresh": 174, "known": 768, "historical": 192}
NATIVE = ("t1", "t2", "t3")


def key(model, a):
    return f"{model}-{a:g}" if a else "t1"


def sources():
    return {
        name: digest(verified_raw(folder, t)) for name, (folder, t) in MODELS.items()
    }


def questions(split):
    if split == "validation":
        return read(design.VAL)
    require(LOCK.exists(), "alpha decisions must be committed before test scoring")
    if split == "fresh":
        return read(design.FRESH)
    if split == "known":
        return [q for file in design.PANELS for q in read(file)]
    require(split == "historical", "unknown panel")
    old = historical_panels()
    return old["separate96"][0] + old["audit96"][0]


def answer_digest(items):
    return sha256(
        json.dumps(
            items, separators=(",", ":"), sort_keys=True, allow_nan=False
        ).encode()
    ).hexdigest()


def archived(split):
    # Reuse matches already scored with identical inputs and the same RAW.
    # Recheck every old validation T1/T2/T3, half and unit answer on this path.
    values = {}
    if split == "validation":
        values.update({k: earlier.evidence(split, k) for k in NATIVE})
        val = read(previous.STUDY / "validation.json")
        require(
            digest(previous.STUDY / "validation.json")
            == read(previous.STUDY / "decision.json")["answers"],
            "changed stored validation",
        )
        for a in design.gains.SCALARS:
            values[key("control", a)] = val[design.gains.code((a,) * 3)]["items"]
        for a in scalar.ALPHAS:
            item = read(earlier.ALPHA / f"data896-alpha-{a:g}-validation.json")
            cfg = item["config"]
            require(
                cfg["strength"] == a
                and cfg["native_passes"] == 1
                and cfg["bridge_iterations"] == 1
                and cfg["checkpoint_sha256"] == digest(OLD / ARM / "RAW-896.pt")
                and cfg["panel_sha256"] == digest(design.VAL),
                "stale calibration point",
            )
            k = key("control", a)
            row = item["outcome"]["items"]
            require(values.get(k, row) == row, "older validation readings disagree")
            values[k] = row
        require(
            len(values) == 16,
            "expected 13 archived alpha strengths and three native references",
        )
    if split == "known":
        audit = read(previous.STUDY / "audit.json")
        for name in NATIVE:
            values[name] = earlier.evidence("confirmation", name) + audit[name]["items"]
        half = read(earlier.ALPHA / "data896-alpha-0.5-confirmation.json")
        values[key("control", 0.5)] = (
            half["outcome"]["items"] + audit[previous.EQUAL]["items"]
        )
        values[key("control", 1.0)] = (
            earlier.evidence("confirmation", "data896") + audit[previous.UNIT]["items"]
        )
    if split == "historical":
        for name in (*NATIVE, "data896"):
            values[key("control", 1) if name == "data896" else name] = [
                item
                for part in ("separate96", "audit96")
                for item in earlier.evidence(part, name)
            ]
    return values


def points(split, winners):
    spec = {name: (None, None, depth) for depth, name in enumerate(NATIVE, 1)}
    for name in MODELS:
        alphas = ALPHAS if split == "validation" else (0.5, 1.0, winners[name])
        for a in alphas:
            if a:
                spec[key(name, a)] = (name, a, 1)
    return spec


def choose(values):
    trials = {}
    best = {}
    for name in MODELS:
        counts = {s: values[key(name, s)]["correct"] for s in ALPHAS}
        best[name] = design.select(counts)
        trials[name] = {f"{s:g}": v for s, v in counts.items()}
    return trials, best


def decision():
    root = OUT / "validation"
    data = read(root / "outcomes.json")
    trials, winners = choose(data)
    design_record = read(root / "plan.json")
    require(
        design_record["panel"] == answer_digest(read(design.VAL))
        and design_record["raw"] == sources()
        and design_record["trial"] == digest(ROOT / "plan.json")
        and all(
            outcome(v["items"]) == v and len(v["items"]) == 247 for v in data.values()
        ),
        "inconsistent selection scores",
    )
    return {
        "scores": trials,
        "winners": winners,
        "validation_outcomes": digest(root / "outcomes.json"),
        "selection_protocol": digest(ROOT / "plan.json"),
        "validation_plan": digest(root / "plan.json"),
        "raw": sources(),
        "reference": 0.5,
        "primary": "longer",
        "optimizer_updates": 0,
    }


def locked():
    report = read(LOCK)
    require(report == decision(), "changed selection")
    return report["winners"]


def benchmark_check():
    b = read(benchmark.ROOT / "report.json")
    p = read(benchmark.ROOT / "plan.json")
    require(
        b["matched_vectors"] == 560
        and b["verified_choices"] == 741
        and b["optimizer_updates"] == 0
        and p["source"]["expert_dispatch.py"] == digest(Path(expert_dispatch.__file__))
        and p["source"]["bench_joint2_prefill.py"] == digest(Path(benchmark.__file__)),
        "missing inference qualification",
    )
    return digest(benchmark.ROOT / "report.json")


@contextmanager
def ordered(rt):
    """After prefix replay, run the qualified kernels on exactly layers 6..23."""
    require(not torch.is_grad_enabled() and not rt.model.training, "inference only")
    tower = rt.model.model
    context, proof = stage.execution()
    require(
        proof["method"] == "ordered-16"
        and tuple(rt.frozen_prefix_layers) == tuple(range(6)),
        "missing exact band dispatch or incorrect prefix",
    )
    with ExitStack() as active:
        active.enter_context(context(tower))
        for i in range(18, 24):
            mlp = tower.layers[i].mlp
            source = mlp.experts
            require(
                type(source) is PackedExperts
                and source.resident
                and not source.training
                and source.num_experts == 128
                and all(t.is_cuda and not t.requires_grad for t in source.buffers()),
                "missing frozen resident suffix",
            )
            active.callback(setattr, mlp, "experts", source)
            mlp.experts = expert_dispatch._Experts(source, 16)
        yield


@contextmanager
def enabled(rt, spec):
    name, a, depth = spec
    set_passes(rt.model, depth)
    if name is None:
        yield
        return
    folder, tick = MODELS[name]
    slider, meta = load_joint2_checkpoint(verified_raw(folder, tick), rt.model.model)
    try:
        require(
            meta["steps"] == tick
            and meta["ema_decay"] is None
            and meta["student_passes"] == depth == 1
            and meta["position_policy"]
            == read(folder.parent / "plan.json")["position_policy"]
            and meta["weights_sha256"] == MASTER,
            "wrong student",
        )
        handle = scalar.AlphaReplay(slider) if a > 1 else slider
        with handle.scaled(a) as state:
            require(
                state.strength == a
                and len(slider.projections) == 25
                and all(x.multiplier == a for x in slider.projections.values()),
                "heterogeneous gain",
            )
            yield
    finally:
        slider.close()


def selected_indices(split, label, count, archive):
    if label not in archive or (
        split == "validation"
        and label in (*NATIVE, key("control", 0.5), key("control", 1))
    ):
        return list(range(count))
    return sorted({0, count // 4, count // 2, 3 * count // 4, count - 1})


def predict(rt, folder, spec, tag, queries, indices, prior):
    folder.mkdir(exist_ok=True)
    result = [None] * len(queries) if prior is None else list(prior)
    start = perf_counter()
    with enabled(rt, spec):
        for i in indices:
            path = folder / f"{i:03}.json"
            qid, gold, tokens, letters = queries[i]
            if not path.exists():
                guard(rt.device)
                vals = final_logits(rt, tokens.to(rt.device), letters, spec[-1])
                frozen_json(path, {"plan": tag, "row": record(qid, gold, vals)})
            item = read(path)
            require(
                item["plan"] == tag
                and (item["row"]["id"], item["row"]["gold"]) == (qid, gold),
                "stale replay",
            )
            if prior is not None:
                require(
                    prior[i] == item["row"],
                    f"serial reference diverged {folder.name} at {i}",
                )
            result[i] = item["row"]
    require(
        len(result) == len(queries)
        and all(
            (x["id"], x["gold"]) == q[:2] for x, q in zip(result, queries, strict=True)
        ),
        "different split",
    )
    report = outcome(result)
    frozen_json(folder / "answer.json", report)
    print(
        "Scored",
        folder.name,
        len(result),
        "anchors" if prior is not None else "full",
        len(indices),
        round(perf_counter() - start, 1),
        "seconds",
        flush=True,
    )
    return report


def phase(split):
    config, _ = design.verified()
    files = sources()
    require(
        files["control"] == config["control_raw_sha256"]
        and all(
            read(ROOT / f"proof/progress-{t}.json")["state"]["raw"] == files[k]
            for k, (_, t) in MODELS.items()
            if k != "control"
        )
        and read(FOLDER / f"verification-{END}.json")["steps"] == END,
        "unverified terminal training",
    )
    if split == "validation":
        require(not LOCK.exists(), "alpha decisions already locked")
        chosen = {}
    else:
        chosen = locked()
    rows = questions(split)
    require(
        len(rows) == len({r["id"] for r in rows}) == SIZES[split], "incorrect ARC panel"
    )
    specs = points(split, chosen)
    inputs = archived(split)
    require(set(inputs) <= specs.keys(), "unknown stored arm")
    checks = {k: selected_indices(split, k, len(rows), inputs) for k in specs}
    settings = {
        "master": MASTER,
        "trial": digest(ROOT / "plan.json"),
        "raw": files,
        "source": digest(Path(__file__)),
        "panel": answer_digest(rows),
        "name": split,
        "size": len(rows),
        "points": {k: list(v) for k, v in specs.items()},
        "selection": None if split == "validation" else digest(LOCK),
        "prefix": digest(Path(layout.__file__)),
        "share": {k: answer_digest(v) for k, v in inputs.items()},
        "checks": checks,
        "benchmark": benchmark_check(),
        "serial": True,
        "batch_size": 1,
        "optimizer_updates": 0,
    }
    return rows, specs, inputs, settings


@torch.no_grad()
def run(split):
    folder = OUT / split
    folder.mkdir(parents=True, exist_ok=True)
    rows, specs, inputs, settings = phase(split)
    frozen_json(folder / "plan.json", settings)
    trace = digest(folder / "plan.json")
    rt, queries = layout.open_panel(rows, folder / "prefix")
    require(
        rt.identity["files"]["model-00001-of-00001.safetensors"] == MASTER,
        "different model",
    )
    scores = {}
    with ordered(rt):
        for name, spec in specs.items():
            scores[name] = predict(
                rt,
                folder / name,
                spec,
                trace,
                queries,
                settings["checks"][name],
                inputs.get(name),
            )
    require(settings == phase(split)[-1], "scoring inputs changed during replay")
    frozen_json(folder / "outcomes.json", scores)
    if split == "validation":
        frozen_json(LOCK, decision())
        print("Locked scalar per RAW", locked(), flush=True)
    else:
        print(split, {k: v["correct"] for k, v in scores.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=SIZES)
    arg = parser.parse_args()
    with (ROOT.parent / f".{ROOT.name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(arg.split)
