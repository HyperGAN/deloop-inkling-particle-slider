"""Publish measured Inkling checkpoint latents to a native HyperGAN Observatory."""

import argparse
import fcntl
import json
import time
from pathlib import Path

from hypergan.event_views import Projector
from hypergan.metrics import digest
from hypergan.run_state import EventJournal, atomic_json

RUN_ID = "inkling-loop-latents"
ATTEMPT = "selected-raw"
MEAN = "latent/mean_band_mse"


def load(path):
    return json.loads(path.read_text())


def definition(label, source, description):
    info = {
        "kind": "scalar",
        "label": label,
        "source": source,
        "description": description,
    }
    return {**info, "definition_hash": digest(info)}


def report(root, output, selection=None):
    selected = load(selection or root / "owner-selection.json")
    folder = root / selected["winner"]
    run_id = selected.get("run_id", RUN_ID)
    per_update = selected.get("measurement_interval") == 1
    catalog = {
        "schema_version": 1,
        "metrics": {
            MEAN: definition(
                "Held-out mean latent MSE",
                "mean_band_mse",
                "Stability check across layers 6–17 and 16 original prompts. No checkpoint selection.",
            ),
            "logits/teacher_kl": definition(
                "Teacher logit KL",
                "kl_to_teacher",
                "KL from the three-pass teacher to the one-pass student.",
            ),
            **{
                f"latent/layer_{i:02d}_mse": definition(
                    f"Layer {i} latent MSE",
                    f"layer_exit_mse.{i}",
                    "Raw MSE at this loop layer’s output.",
                )
                for i in range(6, 18)
            },
        },
    }
    if per_update:
        catalog["metrics"]["loss/g_total"] = definition(
            "Generator loss (g_loss)",
            "g_loss",
            "ParticleGAN’s total generator loss on this update, including the particle prior.",
        )
    revision = digest(catalog)
    atomic_json(output / "metrics" / f"catalog-{revision}.json", catalog)
    base = {
        "schema_version": 2,
        "run_id": run_id,
        "attempt_id": ATTEMPT,
        "stream_id": "training",
        "stream_generation": run_id,
        "catalog": revision,
    }
    events = output / "events.jsonl"
    journal = EventJournal(output)
    rows = (
        [json.loads(line) for line in events.read_text().splitlines() if line]
        if events.exists()
        else []
    )
    sequence = rows[-1]["sequence"] if rows else 0
    recorded = {row["step"] for row in rows if row["event"] == "train"}

    def append(event, step, **data):
        nonlocal sequence
        sequence += 1
        journal.append(
            {**base, "sequence": sequence, "event": event, "step": step, **data}
        )
        journal.sync()

    if not rows:
        append("start", 0, parent_attempt_id=None, restored_step=0)
    last_manifest = None
    with Projector(output) as projection:
        while True:
            if per_update:
                checkpoints = {
                    int(p.stem): p for p in (folder / "frames").glob("*.json")
                }
            else:
                checkpoints = {
                    int(p.stem.split("-")[1]): p for p in folder.glob("fidelity-*.json")
                }
            if (root / "fidelity-off.json").is_file():
                checkpoints[0] = root / "fidelity-off.json"
            for step in sorted(checkpoints.keys() - recorded):
                report = load(checkpoints[step])
                m = report["metrics"] if step else report
                if step and (report["prompts"] != 16 or m["strength"] != 1):
                    raise RuntimeError(
                        "expected the original 16-prompt strength-one measurement"
                    )
                if (
                    per_update
                    and step
                    and (report["step"] != step or report["seed"] != selected["seed"])
                ):
                    raise RuntimeError(
                        "metric frame belongs to a different update or seed"
                    )
                layers = m["layer_exit_mse"]
                mean = sum(layers[str(i)] for i in range(6, 18)) / 12
                append(
                    "train",
                    step,
                    metrics={
                        MEAN: mean,
                        "logits/teacher_kl": m["kl_to_teacher"],
                        **(
                            {"loss/g_total": report["g_loss"]}
                            if per_update and step
                            else {}
                        ),
                        **{
                            f"latent/layer_{i:02d}_mse": layers[str(i)]
                            for i in range(6, 18)
                        },
                    },
                )
                recorded.add(step)
            while projection.project(limit=256)["has_more"]:
                pass
            step = max(recorded, default=0)
            stops = sorted(folder.glob("STOP-*.json"))
            admission = root / "training-runtime-status.json"
            if stops and load(stops[0])["step"] in recorded:
                status = "interrupted"
            elif (folder / f"verification-{selected['budget']}.json").exists():
                status = "completed"
            elif admission.exists() and load(admission)["status"] == "waiting":
                status = "waiting"
            else:
                status = "running"
            manifest = {
                "schema_version": 1,
                "run_id": run_id,
                "attempt_id": ATTEMPT,
                "slug": run_id,
                "name": selected.get(
                    "name", f"Inkling · seed {selected['seed']} · per-update metrics"
                )
                if per_update
                else "Inkling · loop-layer latent MSE",
                "status": status,
                "steps": step,
                "total_steps": selected["budget"],
                "metrics_catalog": revision,
            }
            if stops:
                manifest["stop_reason"] = load(stops[0])["reason"]
            if manifest != last_manifest:
                atomic_json(output / "manifest.json", manifest)
                last_manifest = manifest
                print(
                    f"{status} at {step}, {len(recorded)} measured MSE points",
                    flush=True,
                )
            if status in ("completed", "interrupted"):
                return
            time.sleep(3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--selection", type=Path, help="Measured screen or continuation to graph"
    )
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out / ".writer-lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        report(args.runs, args.out, args.selection)
