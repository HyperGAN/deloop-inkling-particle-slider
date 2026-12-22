"""Serial development checks on isolated GPU stages when the full model cannot fit."""

import argparse
import fcntl
import shutil
from contextlib import nullcontext
from pathlib import Path

import exact_joint2_screen as full
import joint2_expert_groups as groups
import native_joint2_layout as prefix
import probe_joint2_errors as intervention
import probe_joint2_history as causal
import split_joint2_forward as split
import torch
from compare_joint2_v20 import require
from continue_memory_screen import verified_raw
from diagnose_joint2_errors import MODEL_NAME, table
from extend_joint2 import ARM
from probe_joint2_transfer import outcome
from reasoning_benchmark import paired
from run_empf import guard, read
from run_reasoning_screen import digest, frozen_json
from score_joint2_content import loader, report
from search_checkpoint_alpha import encoded
from teacher_message_check import split_regions

from deloop_inkling.native_inkling import save

HERE = full.FOLDER / "split"
NATIVE = HERE / "native"
CONTROLS = ("t1", "t2", "t3", MODEL_NAME)
LIVE = ("handoff", "rolling")


def inputs(rt, cache, rows):
    items = encoded(rt, rows)
    cache.entries.update(prefix.collect(rt, full.CACHE, [x[2] for x in items]))
    return items


def names(task):
    if task == "check":
        return CONTROLS
    if task == "live":
        return LIVE
    if task == "memory":
        return ("t3", *intervention.MODES)
    if task == "curve":
        return ("data896-448",)
    if task == "control":
        return ("data896-112",)
    if task == "others":
        return tuple(f"{k}-112" for k in full.NAMES if k != "data896")
    if task == "early":
        return tuple(f"{k}-112" for k in full.NAMES)
    if task == "history":
        return ("history-112",)
    raise ValueError(task)


def ids(task):
    if task == "check":
        return list(full.CHECKS)
    if task == "memory":
        targets = set(read(intervention.DEST / "profile.json")["teacher_only_ids"])
        order = read(intervention.DEST / "interventions.json")["question_ids"]
        return [i for i, name in enumerate(order) if name not in targets]
    return list(range(439))


def spec(name):
    if name.endswith(("-112", "-448")):
        label, num = name.rsplit("-", 1)
        return label, int(num)
    return MODEL_NAME, 896


def path_to(name):
    key, step = spec(name)
    return verified_raw(full.BINDINGS[key] / ARM, step)


def setup(rows, task):
    full.plan(rows)
    keys = list(names(task))
    folder = NATIVE / task
    folder.mkdir(parents=True, exist_ok=True)
    proof = full.DEST / "experts/results.json"
    require(
        read(proof)["exact"]
        and read(proof.with_name("plan.json"))["implementation"]
        == digest(Path(groups.__file__)),
        "unverified activation grouping",
    )
    frozen_json(
        folder / "plan.json",
        {
            "question_order": digest(full.FOLDER / "design.json"),
            "task": task,
            "indices": ids(task),
            "cases": keys,
            "source": digest(Path(__file__)),
            "runtime": digest(Path(split.__file__)),
            "native_layout": digest(Path(prefix.__file__)),
            "prefix": digest(full.CACHE / "manifest.json"),
            "grouped": digest(proof),
            "raws": {k: digest(path_to(k)) for k in keys},
            "boundary": "Materialize layer 11 and 17 per serial prompt and reconstruct the native residual stack with the frozen embedding and layer-5 cache. All model arithmetic stays on CUDA.",
            "optimizer_updates": 0,
        },
    )
    return folder


def same(a, b):
    return all(torch.equal(x["values"], y["values"]) for x, y in zip(a, b, strict=True))


def relay(rt, slider, query, example):
    messages = []

    def keep(_mod, args):
        if args[2] == 0:
            messages.append(args[:2])

    ids = query[2].to(rt.device)
    with rt.model.model.message_input.register_forward_pre_hook(keep):
        result = {"t3": split.boundary(rt, ids, 3)}
    require(len(messages) == 2, "missing native history")
    native = messages[-1]
    bounds = split_regions(rt.tokenizer, example, ids[0].tolist())
    if example["id"] in {
        read(intervention.DEST / "interventions.json")["question_ids"][j]
        for j in full.CHECKS
    }:
        events = []

        def replay(module, args):
            index = args[2]
            events.append(index)
            return (*native, index)

        with rt.model.model.message_input.register_forward_pre_hook(replay):
            other = split.boundary(rt, ids, 2)
        require(
            events == list(range(12)) and same(result["t3"], other),
            "teacher message replay changed the boundary",
        )
    for mode in intervention.MODES:
        with slider.scaled(1.0), intervention.replace(slider, native, bounds, mode):
            result[mode] = split.boundary(rt, ids, 1)
    return result


def packet(rt, slider, q, i, row, task, k):
    tokens = q[2].to(rt.device)
    if task == "memory":
        return relay(rt, slider, q, row)
    if k in ("t1", "t2", "t3"):
        result = split.boundary(rt, tokens, int(k[-1]))
        if k == "t1" and i == 0:
            for mode in LIVE:
                with causal.refresh(slider, mode) as events, slider.scaled(0.0):
                    require(
                        same(result, split.boundary(rt, tokens, 1)) and not events,
                        "refresh affected zero bypass",
                    )
        return {k: result}
    with (
        causal.refresh(slider, k) if k in LIVE else nullcontext() as events,
        slider.scaled(1.0),
    ):
        value = split.boundary(rt, tokens, 1)
        if events is not None:
            require(events == list(causal.BRANCHES[k]), "incorrect feedback sequence")
        return {k: value}


def stem(task, key):
    return "interventions" if task == "memory" else key


def frozen_record(folder, task, key, i, q):
    location = folder / f"{stem(task, key)}-{i:03d}.pt"
    data = torch.load(location, map_location="cpu", mmap=True, weights_only=True)
    require(
        data["id"] == q[0]
        and data["plan"] == digest(folder / "plan.json")
        and key in data["values"],
        "changed boundary packet",
    )
    return data["values"]


@torch.no_grad()
def generate(rt, traces, rows, task):
    folder = setup(rows, task)
    active = ids(task)
    keys = names(task)
    for key in keys[:1] if task == "memory" else keys:
        if all((folder / f"{stem(task, key)}-{i:03d}.pt").exists() for i in active):
            continue
        label, step = spec(key)
        adapter, meta = loader(label)(path_to(key), rt.model.model)
        try:
            require(meta["steps"] == step and meta["ema_decay"] is None, "wrong RAW")
            for i in active:
                file = folder / f"{stem(task, key)}-{i:03d}.pt"
                if file.exists():
                    continue
                guard(rt.device)
                require(
                    shutil.disk_usage(HERE).free > 5 * 2**30,
                    "insufficient room for activation records",
                )
                values = packet(rt, adapter, traces[i], i, rows[i], task, key)
                save(
                    file,
                    {
                        "plan": digest(folder / "plan.json"),
                        "id": traces[i][0],
                        "values": values,
                    },
                )
        finally:
            adapter.close()
        print("Verified captured boundaries", task, key, len(active), flush=True)
    files = sorted(folder.glob("*.pt"))
    require(
        len(files) == len(active) * (1 if task == "memory" else len(keys)),
        "incomplete stage",
    )
    frozen_json(
        folder / "manifest.json", {"sha256": {p.name: digest(p) for p in files}}
    )


def finish(task, rows, models, answers, folder):
    results = {k: outcome([a[k] for a in answers]) for k in names(task)}
    if task == "check":
        frozen_json(
            NATIVE / "verified.json",
            {
                "cases": list(full.CHECKS),
                "models": list(CONTROLS),
                "exact_logits": 4 * len(full.CHECKS) * len(CONTROLS),
                "plan": digest(folder / "plan.json"),
            },
        )
    elif task == "live":
        base = {k: outcome(models[k]) for k in CONTROLS}
        frozen_json(folder / "scores.json", report(rows, {**base, **results}))
        for mode, vals in results.items():
            print(mode, paired(vals, base[MODEL_NAME]), flush=True)
    elif task == "memory":
        packets = [
            read(intervention.DEST / f"memory/{i:03d}.json") for i in range(len(rows))
        ]
        intervention.summarize_memory(rows, models, packets)
    else:
        for name, values in results.items():
            label, tick = spec(name)
            dest = full.FOLDER / str(tick)
            dest.mkdir(exist_ok=True)
            frozen_json(
                dest / f"{label}.json",
                {"outcome": values, "raw": digest(path_to(name))},
            )
        if task == "history":
            old = read(full.FOLDER / "112/data896.json")
            new = read(full.FOLDER / "112/history.json")
            a, b = old["outcome"], new["outcome"]
            require(
                new["raw"] == read(full.HISTORY / "proof/screen.json")["raw_sha256"],
                "wrong history screen",
            )
            frozen_json(
                full.HISTORY / "proof/decision.json",
                {
                    "counts": {"data896": a["correct"], "history": b["correct"]},
                    "promoted": b["correct"] > a["correct"],
                    "raw_sha256": new["raw"],
                    "control_raw_sha256": old["raw"],
                    "pairs": paired(b, a),
                    "total": 439,
                    "step": 112,
                    "serial": True,
                    "plan": digest(full.FOLDER / "design.json"),
                },
            )
    print(
        "Verified serial decoder",
        task,
        {k: v["correct"] for k, v in results.items()},
        flush=True,
    )


@torch.no_grad()
def decode(replay, traces, rows, models, task):
    require(
        task == "check" or (NATIVE / "verified.json").exists(),
        "controls must precede evaluation",
    )
    folder = setup(rows, task)
    manifest = read(folder / "manifest.json")["sha256"]
    keys = names(task)
    answers = []
    for i in ids(task):
        qid, gold, tokens, letters = traces[i]
        tokens = tokens.to(replay.rt.device)
        where = folder / f"answer-{i:03d}.json"
        if not where.exists():
            packet = {}
            for key in keys[:1] if task == "memory" else keys:
                path = folder / f"{stem(task, key)}-{i:03d}.pt"
                require(
                    digest(path) == manifest[path.name], "uncertified boundary values"
                )
                values = frozen_record(folder, task, key, i, traces[i])
                for k, pair in values.items():
                    logits = replay.logits(tokens, pair)[0, -1, letters].float()
                    require(logits.isfinite().all(), "nonfinite output")
                    packet[k] = intervention.record(qid, gold, logits)
            frozen_json(where, packet)
        result = read(where)
        require(
            set(result) == set(keys)
            and all((q["id"], q["gold"]) == (qid, gold) for q in result.values()),
            "wrong question",
        )
        if task == "check":
            require(
                all(v == models[k][i] for k, v in result.items()),
                f"serial control changed at {i}",
            )
        if task == "memory":
            require(
                result["t3"] == models["t3"][i]
                and result["learned"] == models[MODEL_NAME][i],
                "serial reference changed",
            )
            frozen_json(
                intervention.DEST / f"memory/{i:03d}.json",
                {k: result[k] for k in intervention.MODES},
            )
        answers.append(result)
    finish(task, rows, models, answers, folder)


def main(stage, tasks):
    rows, models = table()
    full.plan(rows)
    if "memory" in tasks:
        intervention.freeze()
    if stage == "band":
        rt, cache = split.band_runtime()
        traces = inputs(rt, cache, rows)
        with groups.grouped(rt.model.model):
            for task in tasks:
                generate(rt, traces, rows, task)
    else:
        replay = split.suffix_runtime()
        traces = inputs(replay.rt, replay.prefix, rows)
        for task in tasks:
            decode(replay, traces, rows, models, task)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("band", "suffix"))
    parser.add_argument(
        "tasks",
        nargs="+",
        choices=(
            "check",
            "live",
            "memory",
            "history",
            "early",
            "curve",
            "control",
            "others",
        ),
    )
    args = parser.parse_args()
    with (full.DEST / ".serial_lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main(args.stage, args.tasks)
