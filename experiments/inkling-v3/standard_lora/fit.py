"""Distill the calibrated deloop PLoRA to one ordinary rank-16 PEFT LoRA.

Use Particle Sliders' text fitter unchanged, one projection at a time to
bound VRAM. Loading the text model on meta here only resolves names and
dimensions. All activation collection and fitting run on the GPU.
"""

import argparse
import inspect
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import inkling_deloop as ink
import plora
import torch
from particle_sliders_vibe import text_distill as td
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from study_utils import (
    CALIBRATION_SHA,
    RIDGE,
    ROWS,
    STRENGTH,
    TARGETS,
    check,
    keys,
    load,
    record,
    sha,
)

SOLVER = "b277e561517a9cb40d1a399ad07c6350aa22a287232aea816b7f6e434e18a232"
FITTER = "485f3706f4c8c91a5c2fabd04114dd5823f4ba223cc23441416dcf838d25a61a"
RANK = 16


def sections(root, ids):
    found = []
    files = []
    for p in sorted(root.glob("*.json")):
        part = load(p)
        f = p.with_suffix(".safetensors")
        check(sha(f) == part["sha256"], "Changed activation shard")
        found.extend(part["ids"])
        files.append(f)
    check(found == ids, "Wrong or incomplete calibration section")
    return files


def cases(shards, key, path, device):
    out = []
    for file in shards:
        with safe_open(file, framework="pt", device=device) as tensors:
            x = tensors.get_tensor(key + ".x").float()
            y = tensors.get_tensor(key + ".y")
        check(
            x.ndim == 3
            and x.shape[1] == ROWS
            and y.shape == (*x.shape[:2], RANK)
            and y.dtype == torch.float32,
            "Invalid branch observations",
        )
        out.extend({path: (a, b)} for a, b in zip(x, y, strict=True))
    return out


def fit_one(host, path, observations, up):
    # Only the fitted up matrix is needed from the source branch at this point.
    branch = SimpleNamespace(up=SimpleNamespace(weight=up))
    adapter = SimpleNamespace(names=[path], branches=[branch])
    paths, weights = td._fit(host, adapter, observations)
    a, b = keys("model." + path)
    check(
        paths == {path: "model." + path}
        and set(weights) == {a, b}
        and torch.equal(weights[b], up),
        f"Unexpected PEFT export for {path}",
    )
    return weights


def config():
    return {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "inference_mode": True,
        "bias": "none",
        "r": RANK,
        "lora_alpha": RANK,
        "lora_dropout": 0.0,
        "target_modules": list(TARGETS.values()),
        "base_model_name_or_path": ink.SPEC["base"],
        "revision": ink.SPEC["revision"],
    }


def save(final, weights):
    output = final / "adapter_model.safetensors"
    if not output.exists():
        tmp = output.with_suffix(".partial")
        save_file(weights, tmp, metadata={"format": "pt"})
        tmp.replace(output)
    again = load_file(output, device=str(next(iter(weights.values())).device))
    check(
        again.keys() == weights.keys()
        and all(torch.equal(v, again[k]) for k, v in weights.items()),
        "Export did not survive reloading",
    )
    record(final / "adapter_config.json", config())


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "calibration", "ids", "out"):
        p.add_argument("--" + name, required=True, type=Path)
    args = p.parse_args()
    device = "cuda:0"
    check(
        sha(inspect.getfile(td)) == FITTER
        and sha(inspect.getfile(inspect.unwrap(td.fit_routed_down))) == SOLVER
        and td.ROWS_PER_CALL == ROWS
        and td.RIDGE_FRACTION == RIDGE,
        "Different distillation implementation",
    )
    check(sha(args.ids) == CALIBRATION_SHA, "Unexpected training IDs")
    recipe = load(args.calibration / "recipe.json")
    check(
        recipe["source_adapter"] == plora.DIGEST
        and recipe["strength"] == STRENGTH
        and recipe["targets"] == TARGETS
        and recipe["calibration"] == CALIBRATION_SHA
        and recipe["source_base"] == ink.SPEC["base_sha256"][ink.SHARD]
        and recipe["rows_per_call"] == ROWS
        and recipe["ridge"] == RIDGE
        and recipe["utils"] == sha(Path(__file__).with_name("study_utils.py"))
        and recipe["capture"] == sha(Path(__file__).with_name("collect.py")),
        "Wrong source measurements",
    )
    ids = load(args.ids)
    val_ids = recipe["validation_ids"]
    check(
        len(ids) == 896 and len(val_ids) == 32 and not set(val_ids) & set(ids),
        "Expected disjoint inputs",
    )
    train = sections(args.calibration / "train", ids)
    held = sections(args.calibration / "validation", val_ids)
    cfg = ink.checked(args.base / "config.json", ink.SPEC["base_sha256"]["config.json"])
    with torch.device("meta"):
        model = ink.Inkling2LoopForCausalLM(
            ink.Inkling2LoopTextConfig.from_dict(load(cfg)["text_config"])
        )
    host = SimpleNamespace(model=model, tower=model.model)
    source = load_file(
        ink.checked(plora.ROOT / plora.FILENAME, plora.DIGEST), device=device
    )
    out = args.out
    tmp = out / "parts"
    tmp.mkdir(parents=True, exist_ok=True)
    final = out / "standard-lora"
    final.mkdir(exist_ok=True)
    record(
        out / "fit.json",
        {
            "recipe": sha(args.calibration / "recipe.json"),
            "fitter": FITTER,
            "solver": SOLVER,
            "implementation": sha(__file__),
            "config": config(),
        },
    )
    start = monotonic()
    state = {}
    diagnostics = [{} for _ in val_ids]
    names = {}
    for i, (name, full) in enumerate(TARGETS.items(), 1):
        path = full.removeprefix("model.")
        layer = host.tower.get_submodule(path)
        names[path] = full
        up = source[name + ".up.weight"]
        file = tmp / (name + ".safetensors")
        receipt = file.with_suffix(".json")
        if not receipt.exists():
            values = cases(train, name, path, device)
            w = fit_one(host, path, values, up)
            del values
            f = file.with_suffix(".partial")
            save_file(w, f)
            f.replace(file)
            record(receipt, {"key": name, "sha256": sha(file)})
        check(
            load(receipt) == {"key": name, "sha256": sha(file)},
            "Corrupt saved projection",
        )
        result = load_file(file, device=device)
        a, b = keys(full)
        check(
            set(result) == {a, b}
            and result[a].shape == (RANK, layer.in_features)
            and result[b].shape == (layer.out_features, RANK)
            and torch.equal(result[b], up)
            and all(t.isfinite().all().item() for t in result.values()),
            "Invalid factors",
        )
        state.update(result)
        for case, new in zip(diagnostics, cases(held, name, path, device), strict=True):
            case.update(new)
        if i == 1 or i % 6 == 0:
            print(
                "Fitted",
                i,
                len(TARGETS),
                round(monotonic() - start, 1),
                "seconds",
                flush=True,
            )
    check(len(state) == 48, "Missing LoRA weights")
    save(final, state)
    quality = td._score(diagnostics, names, state)
    record(
        out / "distillation.json",
        {
            "source_sha256": plora.DIGEST,
            "base_sha256": recipe["source_base"],
            "source_strength": STRENGTH,
            "lora_strength": 1.0,
            "calibration_questions": len(ids),
            "rows_per_call": ROWS,
            "projection_count": len(TARGETS),
            "rank": RANK,
            "ridge_fraction": RIDGE,
            "calibration_ids_sha256": CALIBRATION_SHA,
            "text_distill_sha256": FITTER,
            "solver_sha256": SOLVER,
            "validation_ids": val_ids,
            "relative_sse_by_question": quality,
            "files": {
                k: sha(final / k)
                for k in ("adapter_config.json", "adapter_model.safetensors")
            },
            "parameters": sum(v.numel() for v in state.values()),
        },
    )
    print(
        "PASS exported",
        len(state),
        "tensors",
        sum(v.numel() for v in state.values()),
        "parameters",
    )


if __name__ == "__main__":
    main()
