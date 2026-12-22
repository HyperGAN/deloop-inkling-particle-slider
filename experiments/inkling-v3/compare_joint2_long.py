"""Check each release's RAW, FULL, frame history and matched native probes."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import fmean

from compare_joint2_v20 import (
    CONTROL_ROOT,
    CYCLE_ROOT,
    digest,
    load,
    paired_change,
    read_probe,
    require,
)

STEPS = (112, 200, 400, 448, 600, 800, 896)
ARM = "anima-joint2"


def packet_proof(folder, step, version):
    import torch

    def load_packet(kind):
        return torch.load(
            folder / f"{kind}-{step}.pt",
            weights_only=True,
            mmap=True,
            map_location="cpu",
        )

    recipe = {"0.18.1": "unified_v20", "0.19.0": "unified_v21"}[version]
    full = load_packet("FULL")
    raw = load_packet("RAW")
    state = full["config"]
    params = state["backend"]["adapter_names"]
    require(
        full["completed_steps"] == raw["run"]["steps"] == step
        and state["recipe"]["name"] == raw["run"]["recipe"] == recipe
        and state["recipe"]["total_steps"] == 6000
        and state["pg_version"] == raw["run"]["pg_version"] == version
        and raw["run"]["ema_decay"] is None
        and state["pg_patch_sha256"] is None
        and len(params) == len(full["network"]) == 260
        and all(
            torch.equal(raw["slider"][p], full["network"][f"weights.{i}"])
            for i, p in enumerate(params)
        )
        and torch.equal(raw["slider"]["particles"], full["prior"]["z"])
        and json.loads(json.dumps(full["inkling_frame"]))
        == load(folder / "frames" / f"{step}.json"),
        f"mismatched FULL and RAW at {step}",
    )
    report = {
        "step": step,
        "trainable_tensors": len(params),
        "full_sha256": digest(folder / f"FULL-{step}.pt"),
    }
    for name, n in (("g", 260), ("d", 6)):
        opt = full["opt_" + name]
        exposure = full["exposures"][name]
        require(
            len(opt["state"]) == n
            and {int(v["step"]) for v in opt["state"].values()} == {step}
            and f"{recipe}_equil" in opt
            and exposure.numel() == 448
            and int(exposure.sum()) == step * 2,
            f"{name} optimizer or exposure mismatch at {step}",
        )
        report[name] = {
            "group_lrs": [g["lr"] for g in opt["param_groups"]],
            "distinct_training_rows": int(exposure.count_nonzero()),
            "samples": int(exposure.sum()),
            "min_visits": int(exposure.min()),
            "max_visits": int(exposure.max()),
        }
    return report


def measured(path, folder, step, ids):
    sha = digest(folder / f"RAW-{step}.pt")
    fidelity = load(folder / f"fidelity-{step}.json")
    require(fidelity["step"] == step and fidelity["raw_sha256"] == sha, "wrong RAW")
    return read_probe(path, sha, ids)


def history(folder):
    rows = []
    for step in range(1, STEPS[-1] + 1):
        x = load(folder / "frames" / f"{step}.json")
        m = x["metrics"]
        stats = x["optimizer_stats"]
        row = {
            "step": step,
            "mse16": m["mean_band_mse"],
            "teacher_kl": m["kl_to_teacher"],
            "g_loss": x["g_loss"],
            "g_adv": stats["g_adv"],
            "d_adv": stats["d_adv"],
            "exit_mse": m["band_exit_mse"],
        }
        require(
            (x["seed"], x["prompts"], m["strength"]) == (18, 16, 1.0)
            and x["step"] == stats["step"] == step
            and stats["g_loss"] == x["g_loss"]
            and math.isclose(m["mean_band_mse"], fmean(m["layer_exit_mse"].values()))
            and all(math.isfinite(v) for v in row.values()),
            f"inconsistent frame at {step}",
        )
        rows.append(row)
    return rows


def summarize(root):
    plan = load(root / "plan.json")
    version = load(root / "parent-protocol.json")["particlegan"]
    require(
        tuple(plan["matched"]) == STEPS and plan["new_updates"] == 784,
        "unexpected schedule",
    )
    archive = root.parent
    primary = root / ARM
    old = archive / CYCLE_ROOT / "continuation-896"
    folders = {
        "inkling-control": archive / CONTROL_ROOT / "whole-prefix128-unified-v17",
        "anima-cycle28": old / "anima-paired-cycle28",
        ARM: primary,
    }
    origin = archive / plan["parent"] / ARM
    require(
        digest(origin / "FULL-112.pt")
        == digest(primary / "FULL-112.pt")
        == plan["full_sha256"]
        and digest(origin / "RAW-112.pt")
        == digest(primary / "RAW-112.pt")
        == plan["raw_sha256"]
        and all(
            load(origin / "frames" / f"{i}.json")
            == load(primary / "frames" / f"{i}.json")
            for i in range(1, 113)
        ),
        "parent changed",
    )
    restore = load(root / "restore-112.json")
    require(
        restore["matches_parent_probe"]
        and restore["next_update"] == 113
        and restore["optimizer_steps_taken"] == 0,
        "missing exact restore",
    )
    native = load(root / "native-replay/checks.json")
    require(
        native["exact_zero"]
        and tuple(native["same_native_probes"]) == STEPS
        and native["updates"] == 0,
        "native replay missing",
    )
    curve = history(primary)
    ids = None
    previous, results = {}, []
    for step in STEPS:
        row = {
            "step": step,
            "diagnostic": curve[step - 1],
            "full": packet_proof(primary, step, version),
        }
        errors = {}
        for label, folder in folders.items():
            name = f"probe-{label}-{step}.json"
            path = (root if label == ARM else old) / name
            if label != ARM:
                require(
                    digest(path) == plan["reference_probes"][name], "control changed"
                )
            else:
                require(
                    load(path) == load(root / "native-replay" / name),
                    "native replay changed",
                )
            ids, errors[label], row[label] = measured(path, folder, step, ids)
        # Reproduce archived v20 tables exactly. The v21 record keeps only
        # the raw stability observations, without MSE-based comparisons.
        if version == "0.18.1":
            current = errors[ARM]
            row["against"] = {
                k: paired_change(current, ref) for k, ref in errors.items() if k != ARM
            }
            row["since"] = {
                str(k): paired_change(current, ref) for k, ref in previous.items()
            }
            previous[step] = current
        results.append(row)
    report = {
        "checkpoint_policy": "latest completed step at the requested budget",
        "mse_role": "stability diagnostic only",
        "evaluated_step": results[-1]["step"],
        "matched": results,
        "windows_16": [
            {
                "first": i + 1,
                "last": i + 112,
                **{
                    key: fmean(v[key] for v in curve[i : i + 112])
                    for key in ("mse16", "teacher_kl", "g_loss")
                },
            }
            for i in range(0, 896, 112)
        ],
    }
    return report, curve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    report, curve = summarize(root)
    (root / "matched.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    with (root / "steps.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(curve[0]))
        writer.writeheader()
        writer.writerows(curve)
    for x in report["matched"]:
        print(
            x["step"],
            *(
                round(x[k]["mean_band_mse"], 6)
                for k in ("inkling-control", "anima-cycle28", ARM)
            ),
            x[ARM]["teacher_choice_agreement"],
            round(x[ARM]["option_kl"], 6),
        )


if __name__ == "__main__":
    main()
