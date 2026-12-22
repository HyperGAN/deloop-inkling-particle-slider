"""Compare frozen RAWs and optional same-runtime replays without scoring ARC."""

import argparse
import csv
import json
import math
from hashlib import sha256
from pathlib import Path
from statistics import fmean

import numpy as np
from experiment_paths import RUNS

STEP = 112
LAYERS = tuple(map(str, range(6, 18)))
PLAIN = "inkling-v3-arc-train-answer-position-seed18/probe-plain.json"
CONTROL_ROOT = "inkling-v3-whole-prefix128-pg0162-fresh1680-seed18"
CYCLE_ROOT = "inkling-v3-anima-paired-cycle28-pg0162-seed18"
FROZEN = {
    "T1": "bcfc5903d47fb728a6118626379e78957ec7976bae787d30572078d8d9421b98",
    "Cycle28": "0c1ca7743b38a79f90f28898fc1a3ec2f4e47b9035bd54a665d364b1acfef186",
    "Whole prefix": "c30656fcfd46e66beb8d54a52e834fe259284a267c3e8d24375a30f4714f95d3",
}


def load(path):
    return json.loads(path.read_text())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def order_hash(ids):
    return sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def require(ok, why):
    if not ok:
        raise ValueError(why)


def read_probe(path, raw_hash, ids=None):
    probe = load(path)
    rows = probe["items"]
    names = [row["id"] for row in rows]
    require(
        len(rows) == len(set(names)) == probe["n"] == 32
        and (ids is None or names == ids)
        and probe["bridge_iterations"] == 1
        and probe["raw_sha256"] == raw_hash,
        f"unmatched samples or checkpoint in {path}",
    )
    errors = np.asarray([row["layer_mse"] for row in rows], dtype=np.float64)
    require(
        errors.shape == (32, 12)
        and np.isfinite(errors).all()
        and (errors >= 0).all()
        and np.allclose(
            errors.mean(0),
            [probe["per_layer"][i] for i in LAYERS],
            rtol=1e-10,
            atol=1e-12,
        )
        and math.isclose(float(errors.mean()), probe["mean_band_mse"])
        and math.isclose(fmean(x["option_kl"] for x in rows), probe["option_kl"])
        and sum(x["agrees"] for x in rows) == probe["teacher_choice_agreement"],
        f"invalid per-prompt measurements in {path}",
    )
    return names, errors.mean(1), {k: v for k, v in probe.items() if k != "items"}


def paired_change(candidate, reference):
    """Resample whole prompts together, keeping all 12 layers paired."""
    delta = candidate - reference
    rng = np.random.default_rng(18)
    sample = delta[rng.integers(0, len(delta), (20_000, len(delta)))].mean(1)
    return {
        "mse_delta": float(delta.mean()),
        "percent_reduction": float(-100 * delta.mean() / reference.mean()),
        "lower_error_prompts": int((delta < 0).sum()),
        "paired_bootstrap_95": np.quantile(sample, [0.025, 0.975]).tolist(),
    }


def frames(folder, raw_hash):
    result = []
    for step in range(1, STEP + 1):
        frame = load(folder / "frames" / f"{step}.json")
        metric = frame["metrics"]
        row = {
            "step": step,
            "latent_mse": metric["mean_band_mse"],
            "kl": metric["kl_to_teacher"],
            "g_loss": frame["g_loss"],
        }
        require(
            (frame["step"], frame["seed"], frame["prompts"], metric["strength"])
            == (step, 18, 16, 1.0)
            and frame["optimizer_stats"]["g_loss"] == row["g_loss"]
            and all(map(math.isfinite, row.values()))
            and math.isclose(
                row["latent_mse"], fmean(metric["layer_exit_mse"][i] for i in LAYERS)
            ),
            f"bad frame at {folder} update {step}",
        )
        if step % 28 == 0:
            fidelity = load(folder / f"fidelity-{step}.json")
            require(
                fidelity["metrics"] == metric
                and fidelity["raw_sha256"] == digest(folder / f"RAW-{step}.pt")
                and fidelity["prompt_sha256"]
                == "680c84e605fc02f95783f31d55630d9386912d24060ae7e5b2ab102c0a417fc5",
                f"unmatched diagnostics for {folder} at {step}",
            )
        result.append(row)
    require(fidelity["raw_sha256"] == raw_hash, f"wrong RAW at {folder}")
    return result


def verify_training_state(folder, plan):
    """Cross-check RAW against every trained G tensor in the completed FULL."""
    import torch

    recipe = {"0.18.1": "unified_v20", "0.19.0": "unified_v21"}.get(plan["particlegan"])
    require(recipe and recipe == plan["recipe"], "unexpected Joint2 release or recipe")
    full = torch.load(folder / f"FULL-{STEP}.pt", weights_only=True, map_location="cpu")
    raw = torch.load(folder / f"RAW-{STEP}.pt", weights_only=True, map_location="cpu")
    state = raw["slider"]
    meta = raw["run"]
    rates = plan["effective_lrs"]
    trained = [p for k, p in state.items() if not k.endswith(".directions")]
    require(
        full["completed_steps"] == meta["steps"] == STEP
        and meta["seed"] == plan["seed"]
        and meta["ema_decay"] is None
        and meta["origin"] == "fresh"
        and meta["effective_rates"]
        == [[rates["generator"], rates["bank"]], [rates["critic"]]]
        and full["config"]["pg_patch_sha256"] is None
        and full["config"]["recipe"]["name"] == meta["recipe"] == recipe
        and full["config"]["pg_version"] == meta["pg_version"] == plan["particlegan"]
        and full["config"]["recipe"]["total_steps"] == plan["schedule_steps"]
        and json.loads(json.dumps(full["inkling_frame"]))
        == load(folder / "frames/112.json")
        and len(trained) == len(full["network"]) == 260
        and all(
            torch.equal(left, right)
            for left, right in zip(trained, full["network"].values(), strict=True)
        )
        and torch.equal(state["particles"], full["prior"]["z"])
        and sum(t.numel() for t in trained) == meta["parameters"],
        f"FULL and RAW or their training settings disagree in {folder}",
    )
    gains = state["projections.loop_exit_memory.message_gains"].tolist()
    require(
        len(gains) == 12
        and all(math.isfinite(g) for g in gains)
        and sum(
            k.endswith(".up.weight") and bool(v.count_nonzero())
            for k, v in state.items()
        )
        == 25,
        f"invalid or untrained branches in {folder}",
    )
    report = {
        "parameters": meta["parameters"],
        "trainable_tensors_matched": len(trained),
        "gains": gains,
        "frame_matched": True,
    }
    for side, n in (("g", 260), ("d", 6)):
        opt = full["opt_" + side]
        counts = full["exposures"][side]
        require(
            f"{recipe}_equil" in opt
            and len(opt["state"]) == n
            and {int(t["step"]) for t in opt["state"].values()} == {STEP}
            and counts.numel() == plan["training_rows"]
            and counts.sum().item() == STEP * plan["batch_size"],
            f"invalid {side} optimizer step or sample count in {folder}",
        )
        report[side] = {
            "optimizer_step": STEP,
            "unique_prompts": int(counts.count_nonzero()),
            "samples": int(counts.sum()),
            "draw_order_sha256": sha256(
                full["row_orders"][side].numpy().tobytes()
            ).hexdigest(),
        }
    return report


def compare(archive, candidates):
    cycle = archive / CYCLE_ROOT
    inputs = {
        "Cycle28": (
            cycle,
            "anima-paired-cycle28",
            cycle / "probe-anima-cycle28-112.json",
        ),
        "Whole prefix": (
            archive / CONTROL_ROOT,
            "whole-prefix128-unified-v17",
            cycle / "probe-inkling-control-112.json",
        ),
    }
    protocol = load(cycle / "protocol.json")
    frozen = (
        "base_sha256",
        "corpus_sha256",
        "fixed_memory_basis_sha256",
        "memory_manifest_sha256",
        "seed",
        "effective_lrs",
        "recipe_overrides",
        "training_rows",
        "heldout_rows",
        "teacher_passes",
        "student_passes",
        "sigma_shared_noise",
        "ema_decay",
    )
    training = {}
    for form, directory in candidates.items():
        root = archive / directory
        recipe = load(root / "protocol.json")
        arm = "anima-" + form
        require(
            all(recipe[k] == protocol[k] for k in frozen)
            and recipe["updates"] == STEP
            and recipe["recipe"] == "unified_v20"
            and recipe["particlegan"] == recipe["core"] == "0.18.1"
            and recipe["formulation"]["critic"] == form
            and recipe["formulation"]["weights"] == "RAW",
            f"unmatched protocol for {directory}",
        )
        check = load(root / arm / f"verification-{STEP}.json")
        require(
            check["steps"] == STEP
            and check["changed_branches"] == 25
            and all(
                check[k]
                for k in ("exact_zero", "base_frozen", "critic_changed", "bank_changed")
            ),
            f"incomplete verification for {form}",
        )
        training[form] = verify_training_state(root / arm, recipe)
        inputs[form] = (root, arm, root / f"probe-{arm}-{STEP}.json")

    values, summary, curves = {}, {}, {}
    plain = archive / PLAIN
    require(digest(plain) == FROZEN["T1"], "plain T1 reference changed")
    ids, values["T1"], summary["T1"] = read_probe(plain, None)
    summary["T1"].update(probe_sha256=FROZEN["T1"], probe_order_sha256=order_hash(ids))
    for name, (root, arm, path) in inputs.items():
        if name in FROZEN:
            require(digest(path) == FROZEN[name], f"{name} reference changed")
        folder = root / arm
        raw_hash = digest(folder / f"RAW-{STEP}.pt")
        ids, values[name], summary[name] = read_probe(path, raw_hash, ids)
        curves[name] = frames(folder, raw_hash)
        summary[name]["off"] = load(root / "fidelity-off.json")
        summary[name]["full_sha256"] = digest(folder / f"FULL-{STEP}.pt")
        summary[name]["probe_sha256"] = digest(path)
        summary[name]["probe_order_sha256"] = order_hash(ids)
        summary[name]["diagnostics"] = curves[name][27::28]
        if name in training:
            summary[name]["training"] = training[name]
        summary[name]["compared_to"] = {
            ref: paired_change(values[name], values[ref])
            for ref in values
            if ref != name
        }
    return summary, curves


def write_results(out, summary, curves):
    out.mkdir(parents=True, exist_ok=True)
    with (out / "steps.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["model", "step", "latent_mse", "kl", "g_loss"]
        )
        writer.writeheader()
        for name, series in curves.items():
            writer.writerows(dict(model=name, **x) for x in series)
    (out / "matched.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )


def compare_replay(directory, matched):
    """Keep historical scores separate from the identical-runtime comparison."""
    replay = load(directory / "replay.json")
    require(
        replay["updates_taken"] == 0
        and replay["full_native_prefix"]
        and (replay["native_passes"], replay["teacher_passes"]) == (1, 3)
        and replay["strength"] == 1,
        "unexpected native replay protocol",
    )
    ids, plain, baseline = read_probe(directory / "probe-t1.json", None)
    require(
        baseline["mean_band_mse"] == replay["t1_mse"] and plain.mean() > 0,
        "wrong T1 reference",
    )
    names = {
        "whole-prefix": "Whole prefix",
        "cycle28": "Cycle28",
        "joint2": "joint2",
        "joint-memvis": "joint-memvis",
    }
    values, result = {"T1": plain}, {}
    for slug, name in names.items():
        arm = replay["arms"][slug]
        require(arm["all_zero_strength_exact"], f"strength zero changed {name}")
        series, by_step = {}, {}
        for step in (28, 56, 84, STEP):
            expected = arm["checkpoints"][str(step)]
            _, by_step[step], score = read_probe(
                directory / f"probe-{slug}-{step}.json", expected["raw_sha256"], ids
            )
            require(
                all(
                    expected[k] == score[k]
                    for k in ("mean_band_mse", "option_kl", "teacher_choice_agreement")
                ),
                f"replay measurements changed for {name} at {step}",
            )
            series[step] = score
        require(
            score["raw_sha256"] == matched[name]["raw_sha256"]
            and order_hash(ids) == matched[name]["probe_order_sha256"],
            f"mismatched RAW112 for {name}",
        )
        final = by_step[STEP]
        result[name] = {
            "curve": series,
            "runtime_delta": score["mean_band_mse"] - matched[name]["mean_band_mse"],
            "compared_to": {k: paired_change(final, v) for k, v in values.items()},
            "since_84": paired_change(final, by_step[84]),
            "since_56": paired_change(final, by_step[56]),
        }
        values[name] = final
    return {
        "T1": baseline,
        "arms": result,
        "exact_reference_rows": replay["exact_reference_rows"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive", type=Path, default=RUNS
    )
    parser.add_argument("--joint2")
    parser.add_argument("--joint-memvis")
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    models = {"joint2": args.joint2, "joint-memvis": args.joint_memvis}
    summary, curves = compare(args.archive, {k: v for k, v in models.items() if v})
    write_results(args.out, summary, curves)
    if args.replay:
        same = compare_replay(args.replay, summary)
        (args.out / "native-summary.json").write_text(
            json.dumps(same, indent=2, allow_nan=False) + "\n"
        )
    for name, values in summary.items():
        print(
            name,
            values["mean_band_mse"],
            values["teacher_choice_agreement"],
            values["option_kl"],
        )


if __name__ == "__main__":
    main()
