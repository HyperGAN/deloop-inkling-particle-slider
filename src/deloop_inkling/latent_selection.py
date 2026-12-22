"""Select a rate from matched, native loop-layer latent measurements."""

import json
import math
from pathlib import Path

ARMS = (
    "stock",
    "generator-half",
    "generator-double",
    "critic-half",
    "critic-double",
    "bank-half",
    "bank-double",
)
COMPARISON = 112


def blocking_stops(directory):
    for path in sorted(directory.glob("STOP-*.json")):
        record = json.loads(path.read_text())
        if record.get("reason") != "qualified finished-text integrity failure":
            yield record


def select_rate(directory: Path, arms=ARMS):
    rows = []
    prompts = None
    for name in arms:
        folder = directory / name
        stop = next(blocking_stops(folder), None)
        if stop:
            rows.append({"arm": name, "stopped": stop})
            continue
        if list(folder.glob("STOP-*.json")) and not all(
            (folder / f"{kind}-{COMPARISON}.json").exists()
            for kind in ("verification", "fidelity")
        ):
            rows.append({"arm": name, "status": "unmeasured at 112 updates"})
            continue
        verification = json.loads(
            (folder / f"verification-{COMPARISON}.json").read_text()
        )
        if not all(
            verification[k]
            for k in ("exact_zero", "base_frozen", "bank_changed", "critic_changed")
        ):
            raise ValueError(f"unverified candidate {name}")
        data = json.loads((folder / f"fidelity-{COMPARISON}.json").read_text())
        metrics = data["metrics"]
        values = metrics["layer_exit_mse"]
        if prompts is None:
            prompts = data["prompt_sha256"]
        if (
            data["step"] != COMPARISON
            or data["prompts"] != 16
            or data["prompt_sha256"] != prompts
            or metrics["strength"] != 1.0
            or set(values) != {str(i) for i in range(6, 18)}
            or not all(math.isfinite(v) and v >= 0 for v in values.values())
        ):
            raise ValueError(f"incomparable held-out latents for {name}")
        mse = sum(values.values()) / len(values)
        if not math.isclose(
            mse, metrics.get("mean_band_mse", mse), rel_tol=1e-9, abs_tol=1e-9
        ):
            raise ValueError("inconsistent mean layer MSE")
        rows.append({"arm": name, "step": COMPARISON, "mean_band_mse": mse})
    eligible = [r for r in rows if "mean_band_mse" in r]
    if not eligible:
        raise RuntimeError("no candidate finished the matched latent comparison")
    # The predeclared order breaks exact ties without introducing a second metric.
    winner = min(eligible, key=lambda r: r["mean_band_mse"])
    return {
        "winner": winner["arm"],
        "rows": rows,
        "rule": "lowest mean held-out native latent MSE across layers 6-17, strength 1, 112 updates",
    }
