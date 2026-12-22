"""Post-training Joint2 release comparison on the frozen two-panel ARC test."""

import math
import os
from hashlib import sha256
from statistics import fmean

os.environ.setdefault("USE_HUB_KERNELS", "NO")

import run_empf as runner
import torch
from compare_joint2_long import summarize
from compare_joint2_v20 import require, verify_training_state
from continue_memory_screen import verified_raw
from extend_joint2 import ARM, END, MATCHED, V20, V21
from reasoning_benchmark import paired
from run_anima_joint2 import Runtime, protocol
from run_reasoning_screen import digest, frozen_json
from score_joint2_long import BareModel, archived_cases, combine, historical_panels
from search_checkpoint_alpha import LABELS, encoded, score
from value_path_benchmark import verify

from deloop_inkling.joint2_slider import load_joint2_checkpoint
from deloop_inkling.native_inkling import MASTER

COHORTS = {"v20-896": V20, "v21-896": V21}
OUTPUT = V20.output
OLD_PLAN = "a35c99b41c44ec9d2aa105bcd36b9c23c95b88a0d193a389c3e06cec82f4b678"
ARC_MANIFEST = "a00a5e52e5401f718b1918355c792f28399227c60638e5e88703dd47e0a918c5"
PICKS = (0, 47, 95)


def matched_settings(plan):
    """Ignore only the explicitly changed training release and reporting fields."""
    excluded = {
        "core",
        "core_source",
        "particlegan",
        "pg_commit",
        "pg_source_profile",
        "pg_sources_sha256",
        "recipe",
        "response_binding",
        "hypergan_source",
        "wheel_sha256",
        "mse_role",
        "selector",
    }
    result = {k: v for k, v in plan.items() if k not in excluded}
    for section, key in (("formulation", "preset"), ("runtime", "hypergan")):
        result[section] = {k: v for k, v in plan[section].items() if k != key}
    return result


def latest(folder):
    """Use the final completed update even if an earlier metric looks better."""
    updates = {int(p.stem) for p in (folder / "frames").glob("*.json")}
    saved = {int(p.stem[4:]) for p in folder.glob("RAW-*.pt")}
    require(
        updates == set(range(1, END + 1))
        and saved
        and max(saved) == END
        and digest(folder / "FULL.pt") == digest(folder / f"FULL-{END}.pt"),
        f"missing or unmatched last update in {folder}",
    )
    return verified_raw(folder, END)


def training_draws(folder):
    """A saved order covers an entire epoch, including draws made after the save."""
    orders = {"g": {}, "d": {}}
    noise = {}
    for step in MATCHED:
        packet = torch.load(
            folder / f"FULL-{step}.pt", map_location="cpu", mmap=True, weights_only=True
        )
        epoch, last = divmod(2 * step - 1, 448)
        for side, epochs in orders.items():
            order = packet["row_orders"][side]
            cursor = packet["row_cursors"][side]
            key = str(epoch + 1)
            value = sha256(order.numpy().tobytes()).hexdigest()
            require(
                sorted(order.tolist()) == list(range(448))
                and cursor == last + 1
                and torch.equal(
                    torch.bincount(order[:cursor], minlength=448) + epoch,
                    packet["exposures"][side],
                )
                and epochs.setdefault(key, value) == value,
                f"invalid {side} prompt order at step {step}",
            )
            stream = packet["streams"][side + "_noise"]
            noise[f"{side}-{step}"] = sha256(stream.numpy().tobytes()).hexdigest()
    require(all(len(e) == 4 for e in orders.values()), "incomplete epoch coverage")
    return {"prompt_orders": orders, "noise_states": noise}


def freeze(dest):
    plans = {
        name: runner.read(r.output / "parent-protocol.json")
        for name, r in COHORTS.items()
    }
    current = protocol("joint2")
    require(
        digest(V20.origin / "protocol.json") == OLD_PLAN
        and plans["v21-896"] == current
        and matched_settings(plans["v20-896"]) == matched_settings(current)
        and current["particlegan"] == "0.19.0"
        and current["updates"] == 112
        and END == 896
        and current["mse_role"] == "stability diagnostic only",
        "release, adapter, prompt split, data or rates changed",
    )
    raws = {name: latest(r.output / ARM) for name, r in COHORTS.items()}
    require(
        digest(raws["v20-896"])
        == "5b0dd67e448be0746bfeefaa0fff6fa530a5764ce15c31953e62f4b5e0a3a98d",
        "different terminal v20 checkpoint",
    )
    frozen_json(
        dest / "selection.json",
        {
            "policy": current["selector"],
            "selected_step": END,
            "strength": 1.0,
            "student_passes": 1,
            "bridge_iterations": 1,
            "seed": current["seed"],
            "mse_used_in_selection": False,
            "arc_used_in_selection": False,
            "raw_sha256": {k: digest(v) for k, v in raws.items()},
        },
    )
    checks = {}
    for name, run in COHORTS.items():
        folder, plan = run.output / ARM, plans[name]
        proof = runner.read(folder / f"verification-{END}.json")
        execution = runner.read(folder / "execution.json")
        require(
            proof["exact_zero"]
            and proof["base_frozen"]
            and proof["bank_changed"]
            and proof["critic_changed"]
            and proof["changed_branches"] == 25
            and proof["steps"] == END
            and proof["pg_version"] == plan["particlegan"]
            and execution["generator"]
            == execution["critic"]
            == f"Unified{run.release.upper()}Optimizer"
            and execution["generator_class"]
            == f"particlegan._unified_{run.release}.loss"
            and execution["first_step_native_block_calls"]
            == [0] * 6 + [4] * 12 + [0] * 6
            and digest(run.origin / ARM / "RAW-112.pt") == run.raw_hash
            and digest(run.origin / ARM / "FULL-112.pt") == run.full_hash
            and runner.read(run.origin / "protocol.json") == plan,
            f"incomplete training verification for {name}",
        )
        report, history = summarize(run.output)
        final = report["matched"][-1]
        require(
            report["evaluated_step"] == final["step"] == END
            and final[ARM]["raw_sha256"] == digest(raws[name])
            and all(
                final["full"][side]["min_visits"]
                == final["full"][side]["max_visits"]
                == 4
                for side in ("g", "d")
            ),
            f"unmatched final state for {name}",
        )
        checks[name] = {
            "initial": runner.read(folder / "initial.json"),
            "draws": training_draws(folder),
            "parent": verify_training_state(run.origin / ARM, plan),
            "terminal": final["full"],
            "last_frame": history[-1],
            "probes": final[ARM],
        }
    for key in ("initial", "draws"):
        require(
            checks["v20-896"][key] == checks["v21-896"][key],
            f"unmatched {key} across releases",
        )
    for side in ("g", "d"):
        for key in ("parent", "terminal"):
            require(
                checks["v20-896"][key][side] == checks["v21-896"][key][side],
                f"different {side} exposures, rates or steps at {key}",
            )
    require(
        runner.read(V20.output / "fidelity-off.json")
        == runner.read(V21.output / "fidelity-off.json"),
        "different unadapted diagnostics",
    )
    frozen_json(dest / "checks.json", checks)
    return raws


def controls(rt, inputs, dest):
    """Reuse the just-scored controls after checking each file and native spot checks."""
    manifest = OUTPUT / "proof/arc-and-source.sha256"
    require(digest(manifest) == ARC_MANIFEST, "v20 ARC archive changed")
    hashes = {
        path: sha
        for sha, path in (s.split() for s in manifest.read_text().splitlines())
    }
    archived = {k: (raw, loader) for k, raw, *_, loader in archived_cases()}
    results = {}
    for name, source, depth in (
        ("t1", "t1", 1),
        ("t3", "t3", 3),
        *((key, key, 1) for key in archived),
    ):
        results[name] = {}
        adapted = name in archived
        if adapted:
            raw, loader = archived[name]
        slider = loader(raw, tower=rt.model.model)[0] if adapted else BareModel()
        try:
            for panel, (rows, sha) in inputs.items():
                runner.guard(rt.device)
                path = f"arc/{source}-{panel}.json"
                require(
                    digest(OUTPUT / path) == hashes[path], f"changed control {path}"
                )
                packet = runner.read(OUTPUT / path)
                config = {
                    "panel_sha256": sha,
                    "native_passes": depth,
                    "strength": float(adapted),
                    **(
                        {"bridge_iterations": 1, "checkpoint_sha256": digest(raw)}
                        if adapted
                        else {"model": MASTER}
                    ),
                }
                require(packet["config"] == config, "incompatible archived score")
                outcome = packet["outcome"]
                live = score(
                    rt, slider, config["strength"], [rows[i] for i in PICKS], depth
                )
                require(
                    live["items"] == [outcome["items"][i] for i in PICKS],
                    f"archived logits failed native check on {name} {panel}",
                )
                frozen_json(dest / f"{name}-{panel}.json", packet)
                results[name][panel] = outcome
        finally:
            if adapted:
                slider.close()
    frozen_json(
        dest / "controls.json",
        {
            "archive": OUTPUT.name,
            "sha256_manifest": ARC_MANIFEST,
            "native_indices_per_panel": list(PICKS),
            "exact_logits": True,
        },
    )
    return results


def log_probs(row):
    logits = row["logits"]
    require(
        len(logits) == 4
        and all(map(math.isfinite, logits))
        and row["choice"] == LABELS[logits.index(max(logits))],
        "invalid ARC logits or choice",
    )
    peak = max(logits)
    norm = math.log(math.fsum(math.exp(v - peak) for v in logits))
    return [v - peak - norm for v in logits]


def metrics(results, inputs):
    joined = {label: combine(panels) for label, panels in results.items()}
    expected = [(i, g) for k in ("separate96", "audit96") for i, g, *_ in inputs[k][0]]
    teacher = joined["t3"]["items"]
    targets = [log_probs(r) for r in teacher]
    table = {}
    for label, data in joined.items():
        items = data["items"]
        require(
            [(r["id"], r["gold"]) for r in items] == expected,
            "ARC IDs, order or answer keys differ",
        )
        scores = [log_probs(r) for r in items]
        table[label] = {
            "correct": data["correct"],
            "total": data["total"],
            "by_panel": {k: v["correct"] for k, v in results[label].items()},
            "teacher_agreement": sum(
                r["choice"] == t["choice"] for r, t in zip(items, teacher, strict=True)
            ),
            "option_kl": fmean(
                math.fsum(math.exp(t) * (t - v) for t, v in zip(a, b, strict=True))
                for a, b in zip(targets, scores, strict=True)
            ),
            "paired": {k: paired(data, v) for k, v in joined.items() if k != label},
        }
    return table


@torch.no_grad()
def run():
    dest = V21.output / "arc"
    dest.mkdir(exist_ok=True)
    raws = freeze(dest)
    panels = historical_panels()
    frozen_json(
        dest / "protocol.json",
        {
            "model": MASTER,
            "panels": {k: p[1] for k, p in panels.items()},
            "score": "ARC Challenge A-D argmax, equally weighted questions",
            "test_only": True,
            "training_updates": 0,
        },
    )
    rt = runner.runtime(runtime_class=Runtime)
    inputs = {k: (encoded(rt, rows), sha) for k, (rows, sha) in panels.items()}
    results = controls(rt, inputs, dest)
    for name, raw in raws.items():
        case = (name, raw, END, 1.0, 1, 1, load_joint2_checkpoint)
        results[name] = verify(rt, case, inputs, dest)
    for panel in panels:
        old = runner.read(OUTPUT / "arc" / f"joint2-{END}-{panel}.json")
        require(
            results["v20-896"][panel] == old["outcome"],
            "the native v20 replay changed under the v21 runtime",
        )
    table = metrics(results, inputs)
    frozen_json(dest / "scores.json", table)
    for name, row in table.items():
        print(name, row["correct"], "/192", "teacher matches", row["teacher_agreement"])


if __name__ == "__main__":
    run()
