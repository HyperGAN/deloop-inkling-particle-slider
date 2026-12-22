"""Serial scoring in two GPU processes with the exact native prefix and residual layout."""

import shutil
from contextlib import ExitStack
from pathlib import Path

import joint2_expert_groups as groups
import native_joint2_layout as layout
import split_joint2_forward as split
import torch
from compare_joint2_v20 import require
from narrow_joint2_targets import Unused
from probe_joint2_errors import record
from probe_joint2_transfer import outcome
from run_empf import guard, read
from run_reasoning_screen import digest, frozen_json

from deloop_inkling import expert_dispatch
from deloop_inkling.native_inkling import BAND, save


def runtime(phase, inputs):
    if phase == "band":
        rt = layout.dense(12)
        traces, entries = inputs(rt)
        rt.model.lm_head = torch.nn.Identity()
        for i in range(18, 24):
            rt.model.model.layers[i] = Unused(rt.model.model.layers[i])
        rt.release_prefix(entries)
        rt.load_experts(BAND)
        return rt, traces
    decoder = split.suffix_runtime()
    traces, entries = inputs(decoder.rt)
    decoder.prefix.entries.update(entries)
    return decoder, traces


def execution():
    """Use ordered band experts only after both the training and serial audits."""
    from fast_joint2_metrics import DEST

    controls = DEST / "dispatch-controls"
    proof = controls / "report.json"
    if not proof.exists():
        return groups.grouped, {
            "method": "grouped pointwise activations",
            "source": digest(Path(groups.__file__)),
        }
    grad = DEST / "ordered-gradients"
    trial = read(proof)
    request = read(controls / "plan.json")
    replay = read(grad / "report.json")
    source = digest(Path(expert_dispatch.__file__))
    require(
        trial["exact_pairs"] == 878
        and trial["native_and_896_pairs"] == 24
        and trial["timed_pairs"] == 64
        and trial["candidate"] == request["variant"] == "ordered-16"
        and trial["plan"] == digest(controls / "plan.json")
        and request["source"]
        == digest(Path(__file__).with_name("qualify_joint2_dispatch.py"))
        and request["probe"] == digest(grad / "report.json")
        and replay["plan"] == digest(grad / "plan.json")
        and replay["fresh"] == digest(grad / "fresh.json")
        and replay["step"] == 112
        and "ordered-16" in replay["exact"]
        and replay["optimizer_updates"] == trial["optimizer_updates"] == 0
        and read(grad / "plan.json")["host"] == source,
        "unverified ordered expert implementation",
    )
    if trial["paired_ratio"]["grouped"] <= 1.0:
        return groups.grouped, {
            "method": "grouped pointwise activations",
            "source": digest(Path(groups.__file__)),
        }
    return expert_dispatch.ordered_experts, {
        "method": "ordered-16",
        "source": source,
        "proof": digest(proof),
    }


def plan(root, settings, extra_sources):
    root.mkdir(exist_ok=True, parents=True)
    manifest = root / "plan.json"
    sources = (
        Path(__file__),
        Path(split.__file__),
        Path(layout.__file__),
        Path(layout.original.__file__),
        Path(groups.__file__),
        Path(__file__).with_name("narrow_joint2_targets.py"),
        *extra_sources,
    )
    frozen_json(
        manifest,
        {
            "protocol": settings,
            "source": {p.name: digest(p) for p in sources},
            "mode": "Original BF16 strides and separate CUDA stages. Each response is a serial full-sequence prefill. No fitting.",
            "band_execution": execution()[1],
            "updates": 0,
        },
    )
    return digest(manifest)


@torch.no_grad()
def at_depths(rt, ids):
    """Reuse the complete earlier passes of the same native three-pass forward."""
    layers = (11, 17)
    snapshots = {j: [] for j in layers}
    with ExitStack() as scopes:
        for j in layers:

            def keep(module, args, value, j=j):
                snapshots[j].append(value)

            scopes.enter_context(rt.model.model.layers[j].register_forward_hook(keep))
        last = split.boundary(rt, ids, 3)
    require(
        all(len(x) == 3 for x in snapshots.values()), "wrong number of native passes"
    )
    return {
        **{
            f"t{k + 1}": tuple(split.to_host(snapshots[j][k]) for j in layers)
            for k in (0, 1)
        },
        "t3": last,
    }


def fname(root, key, i):
    return root / key / f"{i:03d}.pt"


def put(stage, root, sha, traces, key, indices, fn):
    folder = root / key
    folder.mkdir(exist_ok=True)
    for i in indices:
        path = fname(root, key, i)
        if path.exists():
            continue
        guard(stage.device)
        require(
            shutil.disk_usage(folder).free > 6 * 2**30,
            "insufficient disk for activations",
        )
        name, _, tokens, _ = traces[i]
        values = fn(tokens.to(stage.device))
        save(path, {"plan": sha, "id": name, "states": values})
    frozen_json(
        folder / "complete.json",
        {"files": {str(i): digest(fname(root, key, i)) for i in indices}},
    )
    print("Verified band outputs", key, len(indices), flush=True)


@torch.no_grad()
def collect(rt, root, sha, traces, cases, native):
    scope, proof = execution()
    require(
        proof == read(root / "plan.json")["band_execution"]
        and sha == digest(root / "plan.json"),
        "band dispatch changed",
    )
    with scope(rt.model.model):
        if native:
            put(rt, root, sha, traces, "native", native, lambda t: at_depths(rt, t))
        for spec, indices in cases:
            label, raw, tick, strength, depth, bridges, load = spec
            require(
                (depth, bridges) == (1, 1)
                and digest(raw)
                == read(raw.with_name(f"fidelity-{tick}.json"))["raw_sha256"],
                "unverified student",
            )
            slider, meta = load(raw, rt.model.model)
            try:
                require(
                    meta["steps"] == tick and meta["ema_decay"] is None,
                    "wrong checkpoint",
                )
                with slider.scaled(strength):
                    put(
                        rt,
                        root,
                        sha,
                        traces,
                        label,
                        indices,
                        lambda t, key=label: {key: split.boundary(rt, t, 1)},
                    )
            finally:
                slider.close()


def get(root, sha, key, i, qid, manifest):
    file = fname(root, key, i)
    require(digest(file) == manifest[str(i)], "changed activation packet")
    item = torch.load(file, weights_only=True, map_location="cpu", mmap=True)
    require(item["id"] == qid and item["plan"] == sha, "wrong input binding")
    return item["states"]


def classify(ctx, query, pair):
    qid, gold, tokens, letters = query
    values = ctx.logits(tokens.to(ctx.rt.device), pair)[0, -1, letters].float()
    require(values.shape == (4,) and values.isfinite().all(), "invalid A-D logits")
    return record(qid, gold, values)


@torch.no_grad()
def decode(ctx, root, sha, traces, cases, native):
    results = {}
    for key, indices in ([("native", native)] if native else []) + [
        (case[0], ids) for case, ids in cases
    ]:
        manifest = read(root / key / "complete.json")["files"]
        answers = {}
        for i in indices:
            query = traces[i]
            dest = root / key / f"answer-{i:03d}.json"
            if not dest.exists():
                record = get(root, sha, key, i, query[0], manifest)
                frozen_json(
                    dest,
                    {
                        "digest": manifest[str(i)],
                        "outputs": {
                            name: classify(ctx, query, pair)
                            for name, pair in record.items()
                        },
                    },
                )
            packet = read(dest)
            require(packet["digest"] == manifest[str(i)], "stale suffix capture")
            for name, value in packet["outputs"].items():
                require(
                    (value["id"], value["gold"]) == query[:2],
                    "different question order",
                )
                answers.setdefault(name, []).append(value)
        require(
            set(answers) == ({"t1", "t2", "t3"} if key == "native" else {key})
            and all(len(v) == len(indices) for v in answers.values()),
            "incomplete output set",
        )
        results.update({name: outcome(values) for name, values in answers.items()})
        print("Verified serial predictions", key, len(indices), flush=True)
    return results


def export(folder, spec, split_name, panel_hash, values):
    key, raw, _, gain, depth, iterations, _ = spec
    cfg = {
        "checkpoint_sha256": digest(raw),
        "panel_sha256": panel_hash,
        "strength": gain,
        "native_passes": depth,
        "bridge_iterations": iterations,
    }
    frozen_json(folder / f"{key}-{split_name}.json", {"config": cfg, "outcome": values})
