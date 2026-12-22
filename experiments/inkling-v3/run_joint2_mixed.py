"""Controlled test of keeping one decision target among the four sampled positions."""

import argparse
import fcntl
from dataclasses import replace
from pathlib import Path

import joint2_mixed as mixed
import run_joint2_content as content
import run_joint2_diversity as matched
import torch
from compare_joint2_content import replay_full
from compare_joint2_long import history, packet_proof
from compare_joint2_rotation import read_packet
from compare_joint2_v20 import require
from continue_memory_screen import verified_raw
from extend_joint2 import ARM, END, MATCHED
from run_anima_joint2 import BUDGET, SEED, prepare, verify
from run_empf import read
from run_joint2_rotation import CONTROL
from run_reasoning_screen import digest, frozen_json
from score_joint2_releases import latest, training_draws

from deloop_inkling.native_inkling import set_passes

ROOT = content.ROOT.with_name("inkling-joint2-v21-content3last-896")


def protocol():
    base = content.protocol()
    require(read(content.ROOT / "plan.json") == base, "wrong content baseline")
    table = mixed.planned(read(content.ROOT / "positions.json"))
    return {
        **base,
        "position_policy": mixed.POLICY,
        "position_table": table["sha256"],
        "source": {
            **base["source"],
            **{
                p.name: digest(p)
                for p in (Path(__file__), Path(mixed.__file__), Path(matched.__file__))
            },
        },
        "slot_allocation": "One question token and two of the same option tokens as content4, plus the final colon once per visit. Cycle the omitted third with an ID-seeded starting index.",
        "primary": "Compare one pass at the latest step 896 RAW, strength 1, against content4 and rotation. Freeze this candidate before the disjoint confirmation.",
        "motivation": "The content-only narrow checkpoint improved cosine on the options and reduced it at the last token. Test retaining one decision slot without changing G, D, data or rates.",
    }, table


def stage():
    plan, table = protocol()
    require(
        not (content.ROOT / "confirmation/frozen.json").exists()
        or (ROOT / "plan.json").exists(),
        "confirmation already opened",
    )
    ROOT.mkdir(exist_ok=True)
    (ROOT / "proof").mkdir(exist_ok=True)
    frozen_json(ROOT / "plan.json", plan)
    frozen_json(ROOT / "positions.json", table)
    frozen_json(
        ROOT / "graph.json",
        {
            **read(content.ROOT / "graph.json"),
            "run_id": ROOT.name,
            "name": "Inkling · v21 · three content tokens plus decision",
        },
    )
    print("Verified mixed training-only positions", table["sha256"], flush=True)
    return plan, table


def provider(rt, base, table):
    old = base.rows
    rows = mixed.MixedCorpus(
        old.records, old.digest, old.memory_sha, rt, table["bounds"]
    )
    require(
        all(
            r["question_id"] == table["training_ids"][i]
            and rows.tables[i] == tuple(map(tuple, table["tables"][i]))
            for i, r in enumerate(rows.records)
        ),
        "mixed locations changed",
    )
    return replace(base, rows=rows)


def qualification(plan, table):
    rt, base, _, factory = prepare(plan, checking=True, storage="resident")
    receipt = verify(rt, provider(rt, base, table), factory, ARM, SEED, BUDGET)
    frozen_json(
        ROOT / "proof/qualification.json",
        {"table_sha256": table["sha256"], "verification": receipt},
    )
    print(
        "Verified native mixed gradients", receipt["nonzero_up_gradients"], flush=True
    )


def setup(plan, table):
    receipt = read(ROOT / "proof/qualification.json")
    require(
        receipt["table_sha256"] == table["sha256"]
        and receipt["verification"]["optimizer_updates"] == 0,
        "wrong qualification",
    )
    rt, base, probes, factory = prepare(plan, checking=False, storage="resident")
    data = provider(rt, base, table)
    require(
        data.rows.table_sha == table["sha256"], "mixed provider did not reproduce table"
    )
    return rt, data, probes, factory


def check_mixed(through=END):
    plan, table = protocol()
    folder = ROOT / ARM
    ref = content.ROOT / ARM
    require(
        through in plan["milestones"]
        and read(ROOT / "plan.json") == plan
        and read(ROOT / "positions.json") == table,
        "changed protocol",
    )
    for f in ("initial.json", "execution.json", "../fidelity-off.json"):
        require(
            read(folder / f) == read(ref / f),
            f"changed initialization or execution {f}",
        )
    cfg = read(folder / "signature.json")
    before = read(ref / "signature.json")
    engine_sources = dict(cfg["implementation_sources"])
    require(
        engine_sources.pop("joint2_mixed", None) == plan["source"]["joint2_mixed.py"],
        "unbound sampler",
    )
    for key, value in engine_sources.items():
        require(
            before["implementation_sources"].get(key) == value,
            f"unmatched engine source {key}",
        )
    require(
        set(before["implementation_sources"]) - set(engine_sources)
        <= {"joint2_content"}
        and cfg["rows_sha256"] != before["rows_sha256"]
        and {
            **cfg,
            "implementation_sources": before["implementation_sources"],
            "rows_sha256": before["rows_sha256"],
        }
        == before,
        "unexpected training difference",
    )
    coverage = []
    distinct = {side: set() for side in ("g", "d")}
    for visit, tick in enumerate((200, 448, 600, END)):
        if tick > through:
            break
        expected = read_packet(CONTROL / ARM, tick)["row_orders"]
        for j in range(224):
            step = visit * 224 + j + 1
            frame = read(folder / f"frames/{step}.json")
            trace = frame["position_draws"]
            require(trace["visit"] == visit and frame["step"] == step, "visit changed")
            for phase, seen in distinct.items():
                ids = expected[phase][2 * j : 2 * j + 2].tolist()
                require(
                    trace[phase] == [[i, *table["tables"][i][visit]] for i in ids],
                    "unmatched positions",
                )
                for i in ids:
                    row = table["tables"][i][visit]
                    require(
                        row[-1] == table["bounds"][table["training_ids"][i]][-1] - 1,
                        "decision missing",
                    )
                    seen.update((i, k) for k in row)
        require(
            distinct["g"] == distinct["d"] and len(distinct["g"]) == 448 + step * 6,
            "incomplete visit",
        )
        coverage.append(
            {
                "step": step,
                "distinct_per_phase": len(distinct["g"]),
                "content": step * 6,
                "decision_appearances": 2 * step,
            }
        )
    require(coverage[-1]["step"] == through, "missing trace")
    raw = verified_raw(folder, through)
    meta = torch.load(raw, mmap=True, map_location="cpu", weights_only=True)["run"]
    require(
        meta["steps"] == through
        and meta["ema_decay"] is None
        and meta["position_policy"] == mixed.POLICY
        and meta["rows_sha256"] == cfg["rows_sha256"]
        and meta["formulation"] == plan["formulation"],
        "wrong terminal RAW",
    )
    proof = {
        "through": through,
        "coverage": coverage,
        "parameters": meta["parameters"],
        "raw_sha256": digest(raw),
    }
    if through == END:
        require(
            latest(folder) == raw
            and training_draws(folder) == training_draws(ref)
            and len(history(folder)) == END,
            "training draws changed",
        )
        proof["packets"] = [packet_proof(folder, t, "0.19.0") for t in MATCHED]
        proof["matched_noise"] = True
    frozen_json(ROOT / f"proof/trace-{through}.json", proof)
    return proof


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=("stage", "qualify", "train", "check", "restore")
    )
    parser.add_argument("--through", type=int, default=END)
    args = parser.parse_args()
    if args.action in ("check", "restore"):
        print("Verified", check_mixed(args.through)["coverage"][-1], flush=True)
        if args.action == "restore":
            rt, data, _, factory = setup(*protocol())
            set_passes(rt.model, 1)
            replay_full(ROOT, rt, factory, lambda: data)
    else:
        with (ROOT.parent / f".{ROOT.name}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            plan, table = stage()
            if args.action == "qualify":
                qualification(plan, table)
            if args.action == "train":
                matched.train(
                    plan, table, root=ROOT, setup=setup, loader_name="content"
                )
