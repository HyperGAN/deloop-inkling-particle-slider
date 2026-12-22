"""Check the actual prompt visits and states of the equal-budget data extension."""

import argparse
import json
from hashlib import sha256
from statistics import fmean

import torch
from compare_joint2_content import replay_full
from compare_joint2_long import history
from compare_joint2_rotation import read_packet
from compare_joint2_v20 import read_probe, require
from continue_memory_screen import verified_raw
from extend_joint2 import ARM, END, MATCHED
from joint2_diversity import ROOT
from run_anima_joint2 import SOURCE
from run_empf import read
from run_joint2_diversity import prepare_training, protocol
from run_reasoning_screen import digest, frozen_json
from score_joint2_content import ROOTS
from score_joint2_releases import latest

from deloop_inkling.native_inkling import set_passes


def audit_trace(folder, table, nsteps):
    rows = table["tables"]
    n = len(rows)
    require(n == 896, "wrong pool size")
    seen = {phase: [set(), set()] for phase in ("g", "d")}
    positions = {phase: set() for phase in seen}
    stats = []
    orders = []
    for when in (200, 600):
        if when <= nsteps:
            checkpoint = read_packet(folder, when)
            orders.append(
                {side: checkpoint["row_orders"][side].tolist() for side in seen}
            )
            require(
                all(sorted(order) == list(range(n)) for order in orders[-1].values()),
                "invalid saved permutation",
            )
    for t in range(1, nsteps + 1):
        frame = read(folder / f"frames/{t}.json")
        trace = frame["position_draws"]
        visit = (t - 1) // 448
        require(
            trace["visit"] == visit and frame["step"] == t, "visit or frame skipped"
        )
        for side in seen:
            offset = 2 * (t - 1) % n
            order = orders[visit][side][offset : offset + 2]
            require(
                len(order) == 2
                and trace[side] == [[j, *rows[j][visit]] for j in order],
                "unmatched recorded batch",
            )
            for j in order:
                require(
                    0 <= j < n and j not in seen[side][visit],
                    "repeated prompt within a visit",
                )
                seen[side][visit].add(j)
                positions[side].update((j, x) for x in rows[j][visit])
        if t % 224 == 0:
            if t % 448 == 0:
                require(
                    all(len(seen[s][visit]) == n for s in seen)
                    and positions["d"] == positions["g"],
                    "incomplete epoch",
                )
            stats.append(
                {
                    "step": t,
                    **{
                        s: {
                            "examples": sum(map(len, seen[s])),
                            "unique": len(set.union(*seen[s])),
                            "positions": len(positions[s]),
                        }
                        for s in seen
                    },
                }
            )
    return stats


def verify_packets(folder, parent):
    proof = []
    for tick in MATCHED:
        full = read_packet(folder, tick)
        ref = read_packet(parent, tick)
        raw = torch.load(
            verified_raw(folder, tick), map_location="cpu", mmap=True, weights_only=True
        )
        cfg = full["config"]
        names = cfg["backend"]["adapter_names"]
        require(
            full["completed_steps"] == raw["run"]["steps"] == tick
            and cfg["recipe"]["name"] == raw["run"]["recipe"] == "unified_v21"
            and cfg["recipe"]["total_steps"] == 6000
            and cfg["pg_patch_sha256"] is None
            and cfg["pg_version"] == raw["run"]["pg_version"] == "0.19.0"
            and cfg["row_count"] == 896
            and raw["run"]["ema_decay"] is None
            and len(names) == len(full["network"]) == 260
            and all(
                torch.equal(raw["slider"][name], full["network"][f"weights.{i}"])
                for i, name in enumerate(names)
            )
            and torch.equal(raw["slider"]["particles"], full["prior"]["z"])
            and json.loads(json.dumps(full["inkling_frame"]))
            == read(folder / f"frames/{tick}.json"),
            "FULL/RAW mismatch",
        )
        rec = {
            "step": tick,
            "raw_sha256": digest(folder / f"RAW-{tick}.pt"),
            "full_sha256": digest(folder / f"FULL-{tick}.pt"),
        }
        visit, cursor = divmod(tick * 2 - 1, 896)
        cursor += 1
        for phase, size in (("g", 260), ("d", 6)):
            opt = full["opt_" + phase]
            order = full["row_orders"][phase]
            exposure = full["exposures"][phase]
            stream = full["streams"][phase + "_noise"]
            require(
                sorted(order.tolist()) == list(range(896))
                and full["row_cursors"][phase] == cursor
                and torch.equal(
                    torch.bincount(order[:cursor], minlength=896) + visit, exposure
                )
                and int(exposure.sum()) == 2 * tick
                and len(opt["state"]) == size
                and {int(v["step"]) for v in opt["state"].values()} == {tick}
                and "unified_v21_equil" in opt,
                "optimizer or balanced draw mismatch",
            )
            rec[phase] = {
                "samples": int(exposure.sum()),
                "order_sha256": sha256(order.numpy().tobytes()).hexdigest(),
                "same_noise_state_as_parent": torch.equal(
                    stream, ref["streams"][phase + "_noise"]
                ),
            }
        proof.append(rec)
    return proof


def check_data(through=END):
    plan, table = protocol()
    require(
        through in plan["milestones"]
        and read(ROOT / "plan.json") == plan
        and table == read(ROOT / "positions.json"),
        "protocol changed",
    )
    parent = ROOTS[plan["parent"]] / ARM
    folder = ROOT / ARM
    for file in ("execution.json", "initial.json", "../fidelity-off.json"):
        require(read(folder / file) == read(parent / file), f"changed control {file}")
    cfg = read(folder / "signature.json")
    before = read(parent / "signature.json")
    for key in (
        "architectures",
        "runtime",
        "pg_version",
        "pg_sources_sha256",
        "backend",
        "objective",
        "optimizer_policy",
        "network_schema",
        "formulation",
        "inkling_binding",
        "basis_sha256",
        "sigma",
        "recipe",
        "response_shape",
        "sampling",
    ):
        require(cfg[key] == before[key], f"changed recipe {key}")
    require(
        cfg["row_count"] == 896
        and before["row_count"] == 448
        and cfg["rows_sha256"] != before["rows_sha256"],
        "data size mismatch",
    )
    raw = verified_raw(folder, through)
    meta = torch.load(raw, map_location="cpu", mmap=True, weights_only=True)["run"]
    require(
        meta["steps"] == through
        and meta["position_policy"] == plan["position_policy"]
        and meta["rows_sha256"] == cfg["rows_sha256"]
        and meta["formulation"] == plan["formulation"]
        and meta["ema_decay"] is None,
        "mismatched export",
    )
    out = {
        "through": through,
        "parameters": meta["parameters"],
        "raw_sha256": digest(raw),
        "parent": plan["parent"],
        "coverage": audit_trace(folder, table, through),
    }
    if through == END:
        require(latest(folder) == raw, "wrong terminal RAW")
        out["packets"] = verify_packets(folder, parent)
        series = {"data896": history(folder), "parent": history(parent)}
        out["windows"] = [
            {
                "end": i + 224,
                **{
                    label: {
                        k: fmean(r[k] for r in rows[i : i + 224])
                        for k in ("g_loss", "teacher_kl", "mse16")
                    }
                    for label, rows in series.items()
                },
            }
            for i in range(0, END, 224)
        ]
        prompts = [r["id"] for r in read(SOURCE / "data/teacher-prompts.json")["probe"]]
        out["probe32"] = {
            str(t): read_probe(
                ROOT / f"probe-{ARM}-{t}.json", digest(verified_raw(folder, t)), prompts
            )[2]
            for t in MATCHED
        }
    frozen_json(ROOT / f"proof/trace-{through}.json", out)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("through", type=int, choices=[224, 448, 672, 896])
    parser.add_argument("--check-restore", action="store_true")
    args = parser.parse_args()
    result = check_data(args.through)
    print("Verified", result["coverage"][-1], result["raw_sha256"], flush=True)
    if args.check_restore:
        require(args.through == END, "restore after completion only")
        rt, data, _, factory = prepare_training(*protocol())
        set_passes(rt.model, 1)
        replay_full(ROOT, rt, factory, lambda: data)
