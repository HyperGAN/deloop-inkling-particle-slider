"""Time three frozen systems with original and ordered execution on identical IDs.

Compare complete final-position vocabulary bits on every timed item. Verify
all A-D logits against the original 247 serial validation items. Only the
20 established timing prompts enter the latency comparison.
"""

import fcntl
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import compare_joint2_baseline as original
import joint2_split_scoring as stage
import torch
from compare_joint2_v20 import require
from run_empf import guard, read, render_hash
from run_reasoning_screen import digest, frozen_json
from score_joint2_content import case, get_runtime
from search_checkpoint_alpha import encoded

from deloop_inkling import expert_dispatch, prefill_dispatch
from deloop_inkling.native_inkling import MASTER, set_passes

ROOT = original.PATH / "ordered-prefill"
SYSTEMS = ("t1", "half", "t3")
METHODS = ("standard", "all")
CONFIGS = [(name, method) for name in SYSTEMS for method in METHODS] + [
    ("half", "band")
]
ROUNDS = 4


def plan():
    subset, prior = original.freeze()
    chosen = original.leader()
    validation = original.ROTATION / "transfer/validation.json"
    half = original.DEST / "data896-alpha-0.5-validation.json"
    require(
        chosen == "data896"
        and read(original.DEST / "frozen.json")["strength"] == 0.5
        and len(subset) == 20
        and digest(validation) == prior["timing_split"]
        and read(half)["config"]["checkpoint_sha256"] == digest(case(chosen)[1])
        and stage.execution()[1]["method"] == "ordered-16",
        "wrong input",
    )
    return {
        "master": MASTER,
        "student": digest(case(chosen)[1]),
        "verification": stage.execution()[1],
        "source": {
            p.name: digest(p)
            for p in [
                Path(__file__),
                Path(prefill_dispatch.__file__),
                Path(expert_dispatch.__file__),
            ]
        },
        "original": digest(original.PATH / "timing.json"),
        "half": digest(half),
        "timing_ids": prior["timing_ids"],
        "rows": digest(validation),
        "configurations": [list(c) for c in CONFIGS],
        "rounds": ROUNDS,
        "rules": "Four cyclic forward/reverse rounds, two warmups for each path and round. CUDA synchronized batch-one wall time from resident tokens to full last-position logits. Compare standard, all-layer packed execution and the band-only student. No KV cache or sampling. All 20 timed outputs per configuration must match reference vocabulary bits on every repeat. Compare the 3 x 247 A-D logits to archival serial predictions. Time hooks separately on the shortest, middle and longest of the 20.",
        "optimizer_updates": 0,
    }


def references():
    half = read(original.DEST / "data896-alpha-0.5-validation.json")["outcome"]
    return {
        k: {
            x["id"]: x["logits"]
            for x in (
                half if k == "half" else original.closed_predictions(k, "validation")
            )["items"]
        }
        for k in SYSTEMS
    }


@contextmanager
def execution(rt, method, name):
    tower = rt.model.model
    context = {
        "standard": nullcontext,
        "all": lambda: prefill_dispatch.ordered_prefill(tower),
        "band": lambda: expert_dispatch.ordered_experts(tower),
    }[method]
    set_passes(rt.model, 3 if name == "t3" else 1)
    with context():
        if name != "half":
            yield
            return
        _, path, tick, _, _, _, load = case("data896")
        slider, meta = load(path, tower)
        try:
            require(
                tick == meta["steps"] == 896 and meta["ema_decay"] is None,
                "wrong half-strength checkpoint",
            )
            with slider.scaled(0.5):
                yield
        finally:
            slider.close()


def last(rt, ids):
    logits = rt.model(input_ids=ids, use_cache=False, logits_to_keep=1).logits
    require(logits.shape == (1, 1, 200058), "unexpected vocabulary")
    return logits


def compare(logits, letters, ref):
    require(
        logits[0, -1, letters].float().tolist() == ref and torch.isfinite(logits).all(),
        "option logits changed",
    )
    return render_hash({"final_logits": logits})


def warm(rt, subset):
    for _, _, ids, _ in subset[:2]:
        guard(rt.device)
        last(rt, ids)


def timed(rt, subset, ref, round_number, name, method):
    tag = f"{name}-{method}"
    root = ROOT / f"round-{round_number}" / tag
    root.mkdir(exist_ok=True, parents=True)
    times = []
    with execution(rt, method, name):
        needed = any(not (root / f"{i:02d}.json").exists() for i in range(len(subset)))
        if needed:
            warm(rt, subset)
        for i, (qid, _, ids, letters) in enumerate(subset):
            dest = root / f"{i:02d}.json"
            control = ROOT / "round-0" / f"{name}-standard" / f"{i:02d}.json"
            if not dest.exists():
                guard(rt.device)
                torch.cuda.synchronize(rt.device)
                start = perf_counter_ns()
                logits = last(rt, ids)
                torch.cuda.synchronize(rt.device)
                elapsed = (perf_counter_ns() - start) / 1e6
                bits = compare(logits, letters, ref[name][qid])
                frozen_json(dest, {"id": qid, "ms": elapsed, "vocab_hash": bits})
                del logits
            row = read(dest)
            require(
                row["id"] == qid and row["vocab_hash"] == read(control)["vocab_hash"],
                "last-position logits changed",
            )
            times.append(row["ms"])
    return tag, times


def additional(rt, rows, ref, subset):
    retained = {q[0] for q in subset}
    require(len(retained) == 20 and len(rows) == 247, "bad timing set")
    for key in SYSTEMS:
        root = ROOT / "validation" / key
        root.mkdir(exist_ok=True, parents=True)
        with execution(rt, "all", key):
            for i, (qid, _, ids, letters) in enumerate(rows):
                if qid in retained:
                    continue
                dest = root / f"{i:03d}.json"
                if not dest.exists():
                    guard(rt.device)
                    values = last(rt, ids)
                    bits = compare(values, letters, ref[key][qid])
                    frozen_json(
                        dest, {"id": qid, "vocab_hash": bits, "letters": ref[key][qid]}
                    )
                item = read(dest)
                require(
                    item["id"] == qid and item["letters"] == ref[key][qid],
                    "stale validation answers",
                )
        require(len(list(root.glob("*.json"))) == 227, "missing validation answers")
        print("Verified all validation logits", key, len(rows), flush=True)


def profile(rt, subset, ref):
    """Separate attribution from latency. Events include shared-device stalls."""
    order = sorted(subset, key=lambda q: q[2].shape[1])
    selected = [order[0], order[len(order) // 2], order[-1]]
    path = ROOT / "profile.json"
    if path.exists():
        return
    readings = []
    for method in METHODS:
        with execution(rt, method, "half"):
            warm(rt, subset)
            modules = [("expert", layer.mlp.experts) for layer in rt.model.model.layers]
            modules.extend(
                ("convolution", m)
                for m in rt.model.model.modules()
                if type(m).__name__
                in (
                    "Inkling2LoopShortConvolution",
                    "Inkling2LoopDynamicShortConvolution",
                )
            )
            for qid, _, ids, letters in selected:
                guard(rt.device)
                events = {"expert": [], "convolution": []}
                with ExitStack() as hooks:
                    for key, module in modules:
                        start, end = (
                            torch.cuda.Event(enable_timing=True),
                            torch.cuda.Event(enable_timing=True),
                        )

                        def before(m, args, start=start):
                            start.record()

                        def after(
                            m, args, v, key=key, start=start, end=end, events=events
                        ):
                            end.record()
                            events[key].append((start, end))

                        hooks.enter_context(module.register_forward_pre_hook(before))
                        hooks.enter_context(module.register_forward_hook(after))
                    torch.cuda.synchronize(rt.device)
                    t0 = perf_counter_ns()
                    logits = last(rt, ids)
                    torch.cuda.synchronize(rt.device)
                    wall = (perf_counter_ns() - t0) / 1e6
                compare(logits, letters, ref["half"][qid])
                require(
                    len(events["expert"]) == 24 and len(events["convolution"]) > 0,
                    "missing call timing",
                )
                readings.append(
                    {
                        "method": method,
                        "tokens": ids.shape[1],
                        "ms": wall,
                        "counts": {k: len(v) for k, v in events.items()},
                        "modules_ms": {
                            k: sum(a.elapsed_time(b) for a, b in v)
                            for k, v in events.items()
                        },
                    }
                )
    frozen_json(path, readings)


@torch.no_grad()
def run():
    ROOT.mkdir(exist_ok=True)
    design = plan()
    frozen_json(ROOT / "plan.json", design)
    rt = get_runtime()
    ref = references()
    rows = [
        (qid, gold, ids.to(rt.device), labels)
        for qid, gold, ids, labels in encoded(
            rt, read(original.ROTATION / "transfer/validation.json")
        )
    ]
    lookup = {q[0]: q for q in rows}
    subset = [lookup[i] for i in design["timing_ids"]]
    groups = []
    for j in range(ROUNDS):
        offset = (j // 2) * 3
        order = CONFIGS[offset:] + CONFIGS[:offset]
        if j % 2:
            order = order[::-1]
        groups.append(
            dict(timed(rt, subset, ref, j, name, method) for name, method in order)
        )
        print(
            "Verified all 20 vocabulary vectors for",
            len(order),
            "configurations, round",
            j + 1,
            flush=True,
        )
    additional(rt, rows, ref, subset)
    profile(rt, subset, ref)
    require(design == plan(), "source changed")
    typical = {
        k: [median(col) for col in zip(*(r[k] for r in groups), strict=True)]
        for k in groups[0]
    }

    def ratio(a, b):
        return median(x / y for x, y in zip(typical[a], typical[b], strict=True))

    report = {
        "rounds": ROUNDS,
        "matched_vectors": len(subset) * ROUNDS * len(CONFIGS),
        "verified_choices": len(rows) * len(SYSTEMS),
        "median_ms": {k: median(v) for k, v in typical.items()},
        "same_model_speedup": {k: ratio(k + "-standard", k + "-all") for k in SYSTEMS},
        "standard_teacher_over_standard_half": ratio("t3-standard", "half-standard"),
        "ordered_teacher_over_ordered_half": ratio("t3-all", "half-all"),
        "ordered_half_over_ordered_t1": ratio("half-all", "t1-all"),
        "device": torch.cuda.get_device_name(rt.device),
        "optimizer_updates": 0,
    }
    frozen_json(ROOT / "report.json", report)
    print("Verified resident prefills", report, flush=True)


if __name__ == "__main__":
    with (original.OUT / ".serial_lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run()
