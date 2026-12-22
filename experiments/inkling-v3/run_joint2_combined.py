"""Cross decision-inclusive supervision and the 896-question training pool."""

import argparse
import fcntl
from pathlib import Path
from types import SimpleNamespace

import joint2_mixed as mixed
import qualify_joint2_cached as cached
import run_joint2_content as content
import run_joint2_diversity as data
import run_joint2_mixed as small
import torch
from compare_joint2_content import replay_full
from compare_joint2_diversity import audit_trace, verify_packets
from compare_joint2_long import history
from compare_joint2_rotation import read_packet
from compare_joint2_v20 import require
from continue_memory_screen import verified_raw
from empf_band import BandPairs
from extend_joint2 import ARM, END, MATCHED
from joint2_content import positions_for_content, table_hash
from joint2_diversity import N
from run_anima_joint2 import prepare
from run_empf import read
from run_reasoning_screen import digest, frozen_json
from score_joint2_releases import latest

from deloop_inkling.native_inkling import MASTER, save, set_passes

ROOT = small.ROOT.with_name("inkling-joint2-v21-content3last-data896-896")
STORE = ROOT / "data"
MANIFEST = STORE / "complete.json"


def combined_table(rows, spans):
    """Compile four possible visits, of which the matched run uses two."""
    ids = [r["id"] for r in rows]
    require(
        len(set(ids)) == len(rows) == len(spans) == 2 * N
        and all("answerKey" not in q for q in rows),
        "wrong combined pool",
    )
    tables = [
        list(
            map(
                list,
                mixed.substitute(
                    positions_for_content(**spans[k]), k, spans[k]["bounds"][-1]
                ),
            )
        )
        for k in ids
    ]
    return {
        "ids": ids,
        "bounds": {k: spans[k]["bounds"] for k in ids},
        "tables": tables,
        "sha256": table_hash(tables),
        "visits_in_budget": 2,
        "policy": mixed.POLICY,
    }


def protocol():
    parent, _ = data.protocol()
    base, reference = small.protocol()
    require(
        parent["parent"] == "rotated"
        and parent == read(data.ROOT / "plan.json")
        and base == read(small.ROOT / "plan.json")
        and all(
            parent[k] == base[k]
            for k in (
                "formulation",
                "recipe_overrides",
                "seed",
                "updates",
                "base_sha256",
            )
        ),
        "different controls",
    )
    table = combined_table(
        read(data.DATA / "teacher-prompts.json")["train"],
        read(data.DATA / "spans.json"),
    )
    require(
        table["tables"][:N] == reference["tables"]
        and table["ids"][:N] == reference["training_ids"],
        "first half diverged",
    )
    plan = {
        **base,
        "parent": "data896",
        "training_rows": 2 * N,
        "visit_steps": N,
        "visits": 2,
        "position_table": table["sha256"],
        "original_corpus_sha256": base["corpus_sha256"],
        "corpus_sha256": parent["corpus_sha256"],
        "reference_cache_sha256": digest(data.DATA / "complete.json"),
        "expansion_sources": parent["expansion_sources"],
        "source": {
            **base["source"],
            **{p.name: digest(p) for p in (Path(__file__), Path(cached.__file__))},
        },
        "primary": "Compare the last RAW at step 896 and strength one with the 896-question rotation and 448-question mixed controls, using the same one-pass answer test.",
        "motivation": "Test whether the benefit from more distinct teacher questions depends on retaining one decision token instead of two.",
        "position_source": "Use the same two visits as the first half of the mixed trial on the original 448 rows. Apply the identical rule to the other 448. Keep visits three and four unused.",
    }
    return plan, table


def stage():
    plan, table = protocol()
    require(
        (ROOT / "plan.json").exists()
        or not any(
            (content.ROOT / x).exists()
            for x in ("confirmation/frozen.json", "scalar-strength/plan.json")
        ),
        "selection already frozen",
    )
    ROOT.mkdir(exist_ok=True)
    for folder in ("data", "proof", "source"):
        (ROOT / folder).mkdir(exist_ok=True)
    frozen_json(ROOT / "plan.json", plan)
    frozen_json(ROOT / "positions.json", table)
    frozen_json(
        ROOT / "graph.json",
        {
            **read(small.ROOT / "graph.json"),
            "run_id": ROOT.name,
            "name": "Inkling · v21 · 896 prompts · three content tokens plus decision",
        },
    )
    print("Verified combined positions", table["sha256"], flush=True)
    return plan, table


def validate_overlap(original, expanded):
    """Recapturing a token subset may change storage, never the native states."""
    require(
        all(
            original[k] == expanded[k]
            for k in ("ids", "question_id", "labels", "master", "teacher_passes")
        )
        and torch.equal(original["entry"][0], expanded["entry"][0])
        and torch.equal(original["target_margins"], expanded["target_margins"]),
        "prefix or answer mismatch",
    )
    common = sorted(set(original["locations"]) & set(expanded["locations"]))
    require(
        common and common[-1] == len(original["ids"]) - 1,
        "missing shared decision state",
    )
    for field in ("neutral", "target", "loop_memory"):
        for token in common:
            require(
                torch.equal(
                    original[field][original["locations"].index(token)],
                    expanded[field][expanded["locations"].index(token)],
                ),
                f"recaptured {field} changed",
            )
    return len(common)


def checksums():
    return {str(i): digest(STORE / f"{i}.pt") for i in range(N, 2 * N)}


def load_pair(i):
    return torch.load(
        STORE / f"{i}.pt", map_location="cpu", weights_only=True, mmap=True
    )


def assemble(rt, reference, table, plan, *, checking):
    saved = read(MANIFEST)
    require(
        saved["sha256"] == checksums()
        and saved["master"] == MASTER
        and saved["pool"] == plan["corpus_sha256"]
        and saved["locations"] == plan["position_table"]
        and saved["reference"] == plan["reference_cache_sha256"],
        "changed paired targets",
    )
    prompts = read(data.DATA / "teacher-prompts.json")["train"]
    indices = [0, N] if checking else list(range(2 * N))
    records = [
        reference.rows.records[i]
        if i < N
        else data.compact(load_pair(i), prompts[i], table, i)
        for i in indices
    ]
    rows = mixed.MixedCorpus(
        records, plan["corpus_sha256"], digest(MANIFEST), rt, table["bounds"]
    )
    require(
        all(
            records[j]["question_id"] == table["ids"][i]
            and rows.tables[j] == tuple(map(tuple, table["tables"][i]))
            for j, i in enumerate(indices)
        )
        and (checking or rows.table_sha == plan["position_table"]),
        "provider disagrees with plan",
    )
    entries = {r["row"].neutral_ids: r["entry"] for r in records}
    require(len(entries) == len(indices), "duplicate input sequence")
    return BandPairs(entries, rows, None)


def cache(plan, table):
    require(not (ROOT / ARM / "FULL.pt").exists(), "already trained")
    prompts = read(data.DATA / "teacher-prompts.json")["train"]
    require(
        data.checksums() == read(data.DATA / "complete.json")["sha256"],
        "reference cache changed",
    )
    if not MANIFEST.exists():
        rt, original, _, factory = prepare(
            content.protocol(), checking=True, storage="resident"
        )
        overlap = 0
        for i in range(N, 2 * N):
            path = STORE / f"{i}.pt"
            if not path.exists():
                save(path, data.capture_pair(rt, prompts[i], data.sites(table, i)))
            rec = load_pair(i)
            data.compact(rec, prompts[i], table, i)
            overlap += validate_overlap(data.load_pair(i), rec)
            if (i + 1) % 112 == 0:
                print("Verified additional targets", i + 1 - N, flush=True)
        frozen_json(
            MANIFEST,
            {
                "master": MASTER,
                "pool": plan["corpus_sha256"],
                "locations": plan["position_table"],
                "reference": plan["reference_cache_sha256"],
                "new_prompts": N,
                "shared_positions_checked": overlap,
                "sha256": checksums(),
            },
        )
        del rt, original, factory, rec
        import gc

        gc.collect()
        torch.cuda.empty_cache()
    # The reference verifier loads the original teacher corpus first. Swap in a
    # two-row provider only after the original cache hash has been checked.
    cached.qualify(
        SimpleNamespace(
            ROOT=ROOT,
            stage=lambda: (content.protocol(), table),
            provider=lambda rt, base, t: assemble(rt, base, t, plan, checking=True),
        )
    )
    frozen_json(
        ROOT / "proof/cache.json",
        {
            "manifest": digest(MANIFEST),
            "verification": digest(ROOT / "proof/qualification.json"),
        },
    )


def setup(plan, table):
    record = read(ROOT / "proof/qualification.json")
    require(
        read(ROOT / "proof/cache.json")
        == {
            "manifest": digest(MANIFEST),
            "verification": digest(ROOT / "proof/qualification.json"),
        }
        and record["table_sha256"] == table["sha256"]
        and record["verification"]["optimizer_updates"] == 0
        and record["verification"]["full_native_fresh_identity"]
        and record["verification"]["cached_prefix_logits_exact"],
        "unverified qualification",
    )
    rt, base, probes, factory = prepare(
        content.protocol(), checking=False, storage="resident"
    )
    return rt, assemble(rt, base, table, plan, checking=False), probes, factory


def check_combined(through=END):
    plan, table = protocol()
    folder, ref = ROOT / ARM, data.ROOT / ARM
    require(
        through in plan["milestones"]
        and read(ROOT / "plan.json") == plan
        and read(ROOT / "positions.json") == table,
        "changed plan",
    )
    for f in ("initial.json", "execution.json", "../fidelity-off.json"):
        require(read(folder / f) == read(ref / f), f"changed {f}")
    cfg = read(folder / "signature.json")
    before = read(ref / "signature.json")
    sources = dict(cfg["implementation_sources"])
    require(
        sources.pop("joint2_mixed", None) == plan["source"]["joint2_mixed.py"],
        "changed sampling module",
    )
    require(
        all(before["implementation_sources"].get(k) == v for k, v in sources.items())
        and set(before["implementation_sources"]) - set(sources) <= {"joint2_diversity"}
        and cfg["rows_sha256"] != before["rows_sha256"]
        and {
            **cfg,
            "rows_sha256": before["rows_sha256"],
            "implementation_sources": before["implementation_sources"],
        }
        == before,
        "unexpected change in engine",
    )
    raw = verified_raw(folder, through)
    meta = torch.load(raw, map_location="cpu", mmap=True, weights_only=True)["run"]
    require(
        meta["steps"] == through
        and meta["position_policy"] == mixed.POLICY
        and meta["rows_sha256"] == cfg["rows_sha256"]
        and meta["formulation"] == plan["formulation"]
        and meta["ema_decay"] is None,
        "wrong RAW",
    )
    proof = {
        "through": through,
        "coverage": audit_trace(folder, table, through),
        "parameters": meta["parameters"],
        "raw_sha256": digest(raw),
    }
    for tick in MATCHED:
        if tick > through:
            break
        a, b = read_packet(folder, tick), read_packet(ref, tick)
        for phase in ("g", "d"):
            require(
                torch.equal(a["row_orders"][phase], b["row_orders"][phase])
                and torch.equal(
                    a["streams"][phase + "_noise"], b["streams"][phase + "_noise"]
                ),
                "unmatched PG stream",
            )
    if through == END:
        require(
            latest(folder) == raw
            and len(history(folder)) == END
            and proof["coverage"][-1]["g"]["positions"] == 2 * N * 7,
            "incomplete terminal coverage",
        )
        proof["packets"] = verify_packets(folder, ref)
        proof["matched_noise"] = True
    frozen_json(ROOT / f"proof/trace-{through}.json", proof)
    return proof


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=("stage", "cache", "train", "check", "restore")
    )
    parser.add_argument("--through", type=int, default=END)
    args = parser.parse_args()
    if args.action in ("check", "restore"):
        print("Verified", check_combined(args.through)["coverage"][-1], flush=True)
        if args.action == "restore":
            require(args.through == END, "restore only after fitting")
            rt, ds, _, factory = setup(*protocol())
            set_passes(rt.model, 1)
            replay_full(ROOT, rt, factory, lambda: ds)
    else:
        with (ROOT.parent / f".{ROOT.name}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            plan, table = stage()
            if args.action == "cache":
                cache(plan, table)
            if args.action == "train":
                data.train(plan, table, root=ROOT, setup=setup, loader_name="content")
