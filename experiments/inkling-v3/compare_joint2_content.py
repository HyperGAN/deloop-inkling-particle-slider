"""Verify paired draws, checkpoints and telemetry for both content arms."""

import argparse
import json
from statistics import fmean

import run_joint2_content as content
import run_joint2_wide as wide
import torch
from compare_joint2_long import history, packet_proof
from compare_joint2_rotation import read_packet
from compare_joint2_v20 import read_probe, require
from continue_memory_screen import verified_raw
from extend_joint2 import ARM, END, MATCHED
from joint2_content import POLICY, table_hash
from run_anima_joint2 import BUDGET, SEED, SOURCE, prepare
from run_empf import guard, read
from run_joint2_rotation import CONTROL, EPOCH
from run_joint2_rotation import ROOT as ROTATION
from run_reasoning_screen import digest, frozen_json
from score_joint2_releases import latest, training_draws

from deloop_inkling.native_inkling import set_passes


def verify_recipe(root, plan):
    folder, control = root / ARM, CONTROL / ARM
    for name in ["execution.json", "../fidelity-off.json"]:
        require(
            read(folder / name) == read(control / name), f"control differs for {name}"
        )
    initial = read(folder / "initial.json")
    base_init = read(control / "initial.json")
    require(initial["critic"] == base_init["critic"], "critic initialization changed")
    original = read(control / "signature.json")
    current = read(folder / "signature.json")
    require(current["formulation"] == plan["formulation"], "unexpected geometry")
    require(
        current["rows_sha256"] != original["rows_sha256"], "provider identity missing"
    )
    sources = dict(current["implementation_sources"])
    require(
        sources.pop("joint2_content", None) == plan["source"]["joint2_content.py"],
        "sampler changed",
    )
    if root == content.ROOT:
        require(initial == base_init, "expected identical initialized weights")
        require(
            {
                **current,
                "implementation_sources": sources,
                "rows_sha256": original["rows_sha256"],
            }
            == original,
            "unexpected change in training configuration",
        )
    else:
        proof = read(root / "proof/qualification.json")
        require(
            root == wide.ROOT
            and initial["slider"] != base_init["slider"]
            and proof["critic"] == initial["critic"]
            and proof["wide_trainables"] - proof["stock_trainables"]
            == plan["additional_trainables"]
            and len(proof["changed_initial_tensors"]) == 2,
            "unmatched wide initialization",
        )
        changed = {
            "architectures",
            "network_schema",
            "implementation_sources",
            "formulation",
            "inkling_binding",
            "backend",
            "rows_sha256",
        }
        for key in original.keys() - changed:
            require(
                original[key] == current[key], f"unmatched training parameter {key}"
            )
        for key in ("critic", "backend.model", "backend.runtime.model"):
            require(
                original["architectures"][key] == current["architectures"][key],
                f"changed {key}",
            )
        for key in original["backend"].keys() - {
            "fresh_initialization",
            "family",
            "targets",
        }:
            require(
                original["backend"][key] == current["backend"][key],
                f"changed backend {key}",
            )
        require(
            current["inkling_binding"]
            == current["backend"]["family"]
            == wide.wide.FAMILY
            and current["backend"]["targets"][:-1]
            == original["backend"]["targets"][:-1],
            "wide targets or family changed",
        )
        for key, value in original["implementation_sources"].items():
            if key in sources:
                require(sources[key] == value, f"changed source {key}")
        if (content.ROOT / ARM / "signature.json").exists():
            require(
                current["rows_sha256"]
                == read(content.ROOT / ARM / "signature.json")["rows_sha256"],
                "provider differs from narrow control",
            )
    return current


def trace_report(folder, data, orders, through):
    tables = data["tables"]
    n = len(tables)
    require(
        table_hash(tables) == data["sha256"] and data["policy"] == POLICY,
        "wrong sampling plan",
    )
    seen = {"g": set(), "d": set()}
    reports = []
    for step in range(1, through + 1):
        trace = read(folder / f"frames/{step}.json")["position_draws"]
        visit, start = divmod(2 * (step - 1), n)
        require(trace["visit"] == visit, "wrong visit")
        for phase, positions in seen.items():
            ids = orders[visit][phase][start : start + 2]
            require(
                len(ids) == 2 and trace[phase] == [[i, *tables[i][visit]] for i in ids],
                f"unmatched {phase} prompt or positions at step {step}",
            )
            for index, q, *opts in trace[phase]:
                a, b, c, length = data["bounds"][data["training_ids"][index]]
                require(
                    a <= q < b < c < length
                    and len(opts) == 3
                    and all(
                        b + j * (c - b) // 3 <= p < b + (j + 1) * (c - b) // 3
                        for j, p in enumerate(opts)
                    ),
                    "position outside assigned span",
                )
                for j in [q, *opts]:
                    require((index, j) not in positions, "repeated content position")
                    positions.add((index, j))
        if 2 * step % n == 0:
            require(
                seen["g"] == seen["d"] and len(seen["d"]) == 8 * step,
                "incomplete or unmatched visits",
            )
            reports.append(
                {
                    "step": step,
                    "question": step * 2,
                    "options": step * 6,
                    "distinct_per_phase": step * 8,
                    "eligible": data["eligible"],
                }
            )
    return reports


def check(root, through=END):
    plan = wide.protocol() if root == wide.ROOT else content.protocol()
    require(
        through in plan["milestones"] and read(root / "plan.json") == plan,
        "protocol changed",
    )
    folder = root / ARM
    config = verify_recipe(root, plan)
    table = read(root / "positions.json")
    require(
        len(table["tables"]) == 448
        and table == read(content.ROOT / "positions.json")
        and table["sha256"] == read(root / "proof/qualification.json")["table_sha256"],
        "content samples changed",
    )
    orders = []
    for tick in (200, 448, 600, END):
        packet = read_packet(CONTROL / ARM, tick)
        orders.append({p: packet["row_orders"][p].tolist() for p in ("g", "d")})
        require(
            all(sorted(x) == list(range(448)) for x in orders[-1].values()),
            "control permutations invalid",
        )
    report = trace_report(folder, table, orders, through)
    require(len(report) == through // EPOCH, "incomplete coverage")
    raw = verified_raw(folder, through)
    meta = torch.load(raw, mmap=True, map_location="cpu", weights_only=True)["run"]
    require(
        meta["steps"] == through
        and meta["position_policy"] == POLICY
        and meta["ema_decay"] is None
        and meta["rows_sha256"] == config["rows_sha256"]
        and meta["formulation"] == plan["formulation"]
        and meta["response_binding"] == plan["response_binding"],
        "unmatched checkpoint",
    )
    result = {
        "through": through,
        "coverage": report,
        "matched_permutations": True,
        "parameters": meta["parameters"],
        "raw_sha256": digest(raw),
    }
    if through == END:
        require(
            latest(folder) == raw
            and training_draws(folder) == training_draws(CONTROL / ARM),
            "noise, traversal or final packet mismatch",
        )
        result["matched_noise"] = True
        result["packets"] = [packet_proof(folder, t, "0.19.0") for t in MATCHED]
        controls = {"fixed": CONTROL, "rotated": ROTATION, "current": root}
        if (
            root == wide.ROOT
            and (content.ROOT / ARM / f"verification-{END}.json").exists()
        ):
            controls["content"] = content.ROOT
        series = {name: history(loc / ARM) for name, loc in controls.items()}
        result["windows"] = [
            {
                "end": i + EPOCH,
                **{
                    tag: {
                        k: fmean(r[k] for r in rows[i : i + EPOCH])
                        for k in ("g_loss", "teacher_kl", "mse16")
                    }
                    for tag, rows in series.items()
                },
            }
            for i in range(0, END, EPOCH)
        ]
        prompts = [r["id"] for r in read(SOURCE / "data/teacher-prompts.json")["probe"]]
        result["probe32"] = {
            str(t): read_probe(
                root / f"probe-{ARM}-{t}.json", digest(verified_raw(folder, t)), prompts
            )[2]
            for t in MATCHED
        }
    frozen_json(root / f"proof/trace-{through}.json", result)
    return result


def check_restore(root):
    """Verify FULL restoration and the following paired draws with zero updates."""
    if root != wide.ROOT:
        return restore_from_entrypoint(root, None)

    # The release pins backend type names and hashes their actual defining
    # modules. WideResponse was defined in the training entry point itself.
    # Load the unchanged file as __main__ in stage mode, with no fit or
    # remapping of the checkpoint signature, then run the read-only proof.
    import subprocess
    import sys
    from pathlib import Path

    source = Path(wide.__file__).resolve()
    pinned = read(root / ARM / "signature.json")["implementation_sources"]["__main__"]
    require(digest(source) == pinned, "changed wide entry point")
    code = (
        "import sys\n"
        "from compare_joint2_content import restore_from_entrypoint\n"
        "restore_from_entrypoint(ROOT,sys.modules['__main__'])\n"
        "print('Matched original wide entry point',flush=True)\n"
    )
    result = subprocess.run(
        [sys.executable, "-i", "-m", "run_joint2_wide", "stage"],
        input=f"exec({code!r})\n",
        cwd=source.parent,
        text=True,
        stdout=subprocess.PIPE,
        check=True,
    )
    print(result.stdout, flush=True)
    require(
        "Matched original wide entry point" in result.stdout
        and (root / "proof/restore.json").exists(),
        "wide restoration incomplete",
    )


def restore_from_entrypoint(root, entry):
    if root == wide.ROOT:
        from pathlib import Path

        require(
            entry.__name__ == "__main__"
            and Path(entry.__file__).resolve() == Path(wide.__file__).resolve()
            and entry.WideResponse.__module__ == "__main__",
            "expected original training entry point",
        )
    rt, base, _, factory = prepare(
        read(root / "plan.json"), checking=False, storage="resident"
    )
    set_passes(rt.model, 1)
    if root == wide.ROOT:
        factory = entry.make_factory(factory)
    replay_full(
        root,
        rt,
        factory,
        lambda: content.dataset(rt, base, read(root / "positions.json")),
    )


def replay_full(root, rt, factory, provider):
    from continue_memory_screen import load_full
    from verify_value_resume import compare

    folder = root / ARM
    receipts = []
    paused = []
    for receipt in sorted((root / "proof").glob("stop-at-*.sha256")):
        tick = int(receipt.stem.split("-")[-1])
        for line in receipt.read_text().splitlines():
            sha, name = line.split()
            require(
                name in (f"FULL-{tick}.pt", f"frames/{tick}.json")
                and digest(folder / name) == sha,
                "paused state was replaced",
            )
        paused.append(tick)
    for step in sorted(set(MATCHED) | set(paused)):
        guard(rt.device)
        path = folder / f"FULL-{step}.pt"
        state, frame = load_full(path, step)
        require(
            json.loads(json.dumps(frame)) == read(folder / f"frames/{step}.json"),
            "restored frame differs",
        )
        data = provider()
        native, game = factory(rt, data, ARM, SEED, "stock", schedule_steps=BUDGET)
        try:
            game.load_state_dict(state)
            receipt = {
                "step": step,
                "exact_tensors": compare(game.state_dict(), state),
                "sha256": digest(path),
            }
            if step < END:
                data.rows.begin_update(game)
                observed = {"step": step + 1}
                with torch.no_grad():
                    for phase in ("g", "d"):
                        ids, _, condition, target, _ = game._batch(phase)
                        require(
                            torch.equal(condition.chunk(2, dim=1)[0], target),
                            "unmatched restore condition",
                        )
                        observed[phase + "_rows"] = ids.tolist()
                drawn = data.rows.end_update(observed)
                require(
                    drawn == read(folder / f"frames/{step + 1}.json")["position_draws"],
                    "restored next draw differs",
                )
                receipt["next_draw"] = drawn
            require(game.completed_steps == step, "unexpected optimizer update")
            receipts.append(receipt)
        finally:
            native.slider.close()
        del native, game, state
    frozen_json(
        root / "proof/restore.json", {"restores": receipts, "optimizer_updates": 0}
    )
    print("Verified optimizer restores", len(receipts), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("through", type=int, choices=[224, 448, 672, 896])
    parser.add_argument("--wide", action="store_true")
    parser.add_argument("--check-restore", action="store_true")
    args = parser.parse_args()
    root = wide.ROOT if args.wide else content.ROOT
    result = check(root, args.through)
    print(
        "Verified",
        result["coverage"][-1],
        result["parameters"],
        result["raw_sha256"],
        flush=True,
    )
    if args.check_restore:
        require(args.through == END, "restore requires training completion")
        check_restore(root)
