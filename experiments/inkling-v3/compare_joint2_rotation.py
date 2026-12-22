"""Verify actual position coverage, matched optimizer inputs and the latest RAW."""

import argparse
import json
from hashlib import sha256
from statistics import fmean

import torch
from compare_joint2_long import history, packet_proof
from compare_joint2_v20 import read_probe, require
from continue_memory_screen import verified_raw
from extend_joint2 import ARM, END, MATCHED
from joint2_positions import POLICY, VISITS, coverage, position_table
from run_anima_joint2 import SOURCE
from run_empf import read
from run_joint2_rotation import CONTROL, EPOCH, ROOT, plan, verify_prefix
from run_reasoning_screen import digest, frozen_json
from score_joint2_releases import training_draws


def read_packet(directory, step):
    return torch.load(
        directory / f"FULL-{step}.pt", mmap=True, map_location="cpu", weights_only=True
    )


def matched_config(candidate, control, sampler_hash):
    """Allow just the new row identity and the provider's implementation hash."""
    sources = dict(candidate["implementation_sources"])
    require(
        sources.pop("joint2_positions", None) == sampler_hash, "sampler hash changed"
    )
    require(
        candidate["rows_sha256"] != control["rows_sha256"],
        "changed row law is not identified",
    )
    require(
        {
            **candidate,
            "implementation_sources": sources,
            "rows_sha256": control["rows_sha256"],
        }
        == control,
        "unexpected change in training configuration",
    )


def expected_tables():
    records = read(SOURCE / "data/teacher-prompts.json")["train"]
    tables = []
    for i, row in enumerate(records):
        packet = torch.load(
            SOURCE / f"data/native-pairs/{i:03}.pt",
            weights_only=True,
            map_location="cpu",
            mmap=True,
        )
        require(
            packet["question_id"] == row["id"] and "answerKey" not in row,
            "training row mismatch",
        )
        ids = packet["ids"]
        offset = int.from_bytes(
            sha256(torch.tensor(ids, dtype=torch.long).numpy().tobytes()).digest()[:8],
            "little",
        )
        tables.append(position_table(len(ids), offset))
    return tables


def trace_report(folder, tables, orders, through):
    total = sum(t[0][-1] for t in tables)
    n = len(tables)
    report = []
    seen = {"g": set(), "d": set()}
    for step in range(1, through + 1):
        t = read(folder / "frames" / f"{step}.json")["position_draws"]
        visit, start = divmod(2 * (step - 1), n)
        require(t["visit"] == visit, f"visit differs at {step}")
        for phase, positions in seen.items():
            ids = orders[visit][phase][start : start + 2]
            require(
                len(ids) == 2 and t[phase] == [[i, *tables[i][visit]] for i in ids],
                f"unmatched {phase} prompt or positions at step {step}",
            )
            for i, x, y, end, duplicate in t[phase]:
                require(end == duplicate == tables[i][0][-1], "lost a decision slot")
                for j in (x, y):
                    if visit:
                        require(
                            0 <= j < end and (i, j) not in positions,
                            "repeated prefix location",
                        )
                    if j != end:
                        positions.add((i, j))
        if step * 2 % n == 0:
            count = coverage(tables, visit + 1)
            require(
                seen["g"] == seen["d"] and len(seen["g"]) == count, "incomplete visits"
            )
            report.append(
                {
                    "step": step,
                    "observed_per_phase": count,
                    "fixed_per_phase": coverage(tables, 1),
                    "available": total,
                }
            )
    return report


def check(through=END):
    settings = plan()
    require(
        read(ROOT / "plan.json") == settings and through in settings["milestones"],
        "unexpected protocol or progress check",
    )
    folder, control = ROOT / ARM, CONTROL / ARM
    for name in ["initial.json", "execution.json", "../fidelity-off.json"]:
        require(
            read(folder / name) == read(control / name), f"control differs for {name}"
        )
    matched_config(
        read(folder / "signature.json"),
        read(control / "signature.json"),
        settings["source"]["joint2_positions.py"],
    )
    verify_prefix(folder, EPOCH)
    data = read(ROOT / "positions.json")
    tables = expected_tables()
    require(
        len(tables) == 448
        and json.loads(json.dumps(tables)) == data["tables"]
        and data["identity"]["position_policy"] == POLICY
        and data["identity"]["position_table_sha256"]
        == sha256(json.dumps(tables, separators=(",", ":")).encode()).hexdigest(),
        "training rows do not reproduce the saved table",
    )
    orders = []
    for step in (200, 448, 600, END):
        state = read_packet(control, step)
        orders.append({p: state["row_orders"][p].tolist() for p in ("g", "d")})
        require(
            all(sorted(order) == list(range(448)) for order in orders[-1].values()),
            "invalid control order",
        )
    report = trace_report(folder, tables, orders, through)
    require(
        len(report) == through // EPOCH
        and report[-1]["available"] == data["prefix_total"]
        and [r["observed_per_phase"] for r in report]
        == data["prefix_distinct"][: len(report)],
        "incomplete coverage record",
    )
    raw = verified_raw(folder, through)
    metadata = torch.load(raw, map_location="cpu", weights_only=True, mmap=True)["run"]
    require(
        metadata["steps"] == through
        and metadata["position_policy"] == POLICY
        and metadata["rows_sha256"] == read(folder / "signature.json")["rows_sha256"]
        and metadata["ema_decay"] is None,
        "invalid raw checkpoint",
    )
    result = {
        "through": through,
        "coverage": report,
        "matched_permutations": True,
        "matched_initialization": True,
        "common_epoch": read(ROOT / "common-epoch.json"),
        "raw_sha256": digest(raw),
    }
    if through == END:
        require(
            len(report) == VISITS
            and max(int(p.stem[4:]) for p in folder.glob("RAW-*.pt")) == END
            and digest(folder / "FULL.pt") == digest(folder / f"FULL-{END}.pt"),
            "latest RAW/FULL mismatch",
        )
        require(
            training_draws(folder) == training_draws(control),
            "noise state or prompt order changed",
        )
        result["matching_noise_states"] = True
        result["packets"] = [packet_proof(folder, t, "0.19.0") for t in MATCHED]
        prior = history(control)
        current = history(folder)
        result["windows"] = []
        for i in range(0, END, EPOCH):
            result["windows"].append(
                {
                    "end": i + EPOCH,
                    **{
                        label: {
                            k: fmean(r[k] for r in rows[i : i + EPOCH])
                            for k in ("g_loss", "teacher_kl", "mse16")
                        }
                        for label, rows in [("fixed", prior), ("rotated", current)]
                    },
                }
            )
        prompts = [r["id"] for r in read(SOURCE / "data/teacher-prompts.json")["probe"]]
        result["probe32"] = {}
        for t in MATCHED:
            _, _, p = read_probe(
                ROOT / f"probe-{ARM}-{t}.json", digest(verified_raw(folder, t)), prompts
            )
            result["probe32"][str(t)] = p
    frozen_json(ROOT / f"proof/trace-{through}.json", result)
    return result


def check_restore():
    """Restore actual optimizer states and replay the next paired draw without stepping."""
    from dataclasses import replace

    from continue_memory_screen import load_full
    from joint2_positions import RotatingJoint2Corpus
    from run_anima_joint2 import BUDGET, SEED, prepare
    from run_empf import guard
    from verify_value_resume import compare

    from deloop_inkling.native_inkling import set_passes

    rt, dataset, _, factory = prepare(plan(), checking=False, storage="resident")
    set_passes(rt.model, 1)
    original = dataset.rows
    folder = ROOT / ARM
    results = []
    for step in MATCHED:
        guard(rt.device)
        path = folder / f"FULL-{step}.pt"
        state, frame = load_full(path, step)
        require(
            json.loads(json.dumps(frame)) == read(folder / "frames" / f"{step}.json"),
            "restored observation differs",
        )
        provider = RotatingJoint2Corpus(
            original.records, original.digest, original.memory_sha, rt
        )
        native, game = factory(
            rt,
            replace(dataset, rows=provider),
            ARM,
            SEED,
            "stock",
            schedule_steps=BUDGET,
        )
        try:
            game.load_state_dict(state)
            restored = compare(game.state_dict(), state)
            receipt = {"step": step, "exact_tensors": restored, "sha256": digest(path)}
            if step < END:
                next_frame = read(folder / "frames" / f"{step + 1}.json")
                provider.begin_update(game)
                observed = {"step": step + 1}
                with torch.no_grad():
                    for phase in ("g", "d"):
                        ids, _, condition, target, _ = game._batch(phase)
                        require(
                            torch.equal(condition.chunk(2, dim=1)[0], target),
                            "the restored condition differs from its target",
                        )
                        observed[phase + "_rows"] = ids.tolist()
                drawn = provider.end_update(observed)
                require(
                    drawn == next_frame["position_draws"], "restored next draw differs"
                )
                receipt["next_draw"] = drawn
            require(game.completed_steps == step, "unexpected optimizer update")
            print("verified restore", step, restored, "tensors", flush=True)
            results.append(receipt)
        finally:
            native.slider.close()
        del game, native
    frozen_json(
        ROOT / "proof/restore.json", {"restores": results, "optimizer_updates": 0}
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("through", type=int, choices=[224, 448, 672, 896])
    parser.add_argument(
        "--check-restore",
        action="store_true",
        help="Check FULL and next batches on the device after training",
    )
    args = parser.parse_args()
    result = check(args.through)
    if args.check_restore:
        require(args.through == END, "restore check requires a completed run")
        check_restore()
    print(result["coverage"])
    print(result["common_epoch"])
    if "windows" in result:
        print(result["windows"])
