"""Double the number of unlabeled teacher problems with unchanged total training work."""

import argparse
import fcntl
import json
import os
from pathlib import Path

import joint2_diversity as pool
import run_empf as runner
import run_joint2_content as content
import run_joint2_wide as wide
import torch
from arc_benchmark import encode
from audit_loop_memory import native
from compare_joint2_v20 import require
from continue_memory_screen import load_full, verified_raw
from empf_band import BandPairs, capture_prompt
from empf_tokens import stack_states
from extend_joint2 import ARM, END, MATCHED
from joint2_content import table_hash
from joint2_diversity import (
    ROOT,
    N,
    SelectedStates,
    TwoVisitCorpus,
    development_leader,
    get_table,
    offset_of,
)
from particle_sliders.audio import AudioRow
from reasoning_teacher import to_device
from run_anima_joint2 import BUDGET, SEED, prepare, verify
from run_empf import guard, read
from run_reasoning_screen import digest, frozen_json, measure
from score_joint2_content import CONFIRM, case, loader

from deloop_inkling.native_inkling import BAND, MASTER, capture, save, set_passes

DATA = ROOT / "data"
PACKS = DATA / "additional"
PROOF = ROOT / "proof"


def protocol():
    design = read(DATA / "design.json")
    previous = read(wide.ROOT / "arc/scores.json")
    scores = {
        label: [previous[split][label]["correct"] for split in ("test", "validation")]
        for label in pool.POLICIES
    }
    winner = development_leader(scores)
    base = wide.protocol() if winner == "wide" else content.protocol()
    require(
        design["data_sha256"] == digest(DATA / "teacher-prompts.json")
        and design["spans_sha256"] == digest(DATA / "spans.json")
        and read(DATA / "teacher-prompts.json") == pool.pool()
        and len(read(DATA / "teacher-prompts.json")["train"]) == 896,
        "changed inputs",
    )
    table = get_table(winner)
    plan = {
        **base,
        "training_rows": 896,
        "visit_steps": 448,
        "updates": END,
        "parent": winner,
        "parent_raw": digest(case(winner)[1]),
        "development_correct": scores,
        "decision": design["selection"],
        "primary": design["criterion"],
        "original_corpus_sha256": base["corpus_sha256"],
        "corpus_sha256": design["data_sha256"],
        "position_policy": f"data896-{winner}-first-two-visits-v1",
        "position_table": table["sha256"],
        "slot_allocation": f"The first two visits of {winner} per problem",
        "visits": 2,
        "position_source": "Two matched draws per new or existing prompt. No stimulus is repeated within an epoch.",
        "expansion_sources": {
            p.name: digest(p)
            for p in (
                Path(__file__),
                Path(pool.__file__),
                Path(__file__).with_name("audit_loop_memory.py"),
            )
        },
    }
    return plan, table


def stage():
    plan, table = protocol()
    require(
        not (CONFIRM / "frozen.json").exists() or (ROOT / "plan.json").exists(),
        "confirmation panel already opened",
    )
    frozen_json(ROOT / "plan.json", plan)
    frozen_json(ROOT / "positions.json", table)
    frozen_json(
        ROOT / "graph.json",
        {
            "winner": ARM,
            "run_id": ROOT.name,
            "name": f"Inkling · v21 · 896 training prompts · {plan['parent']}",
            "budget": END,
            "seed": SEED,
            "measurement_interval": 1,
        },
    )
    print(
        "Verified new data design",
        plan["parent"],
        plan["development_correct"],
        flush=True,
    )
    return plan, table


def parent_plan(plan):
    return wide.protocol() if plan["parent"] == "wide" else content.protocol()


def recipe(base, plan):
    return wide.make_factory(base) if plan["parent"] == "wide" else base


def sites(table, index):
    return sorted({p for visit in table["tables"][index] for p in visit})


@torch.no_grad()
def capture_pair(rt, q, locations):
    guard(rt.device)
    tokens, labels = encode(rt.tokenizer, q)
    ids = tokens.to(rt.device)
    with capture(rt.model) as (states, counts):
        last, entry = capture_prompt(rt, ids, 1)
    neutral = stack_states(states)
    require(
        counts == dict.fromkeys(BAND, 1)
        and torch.equal(last, neutral[-1].reshape(1, -1).float()),
        "inexact T1 capture",
    )
    margins, final, memory, _ = native(rt, ids, labels, 3)
    target = stack_states(final)
    require(
        target.shape == neutral.shape == (ids.shape[-1], 12, 2304)
        and memory[1][0].shape == (ids.shape[-1], 2304),
        "unexpected native states",
    )
    set_passes(rt.model, 1)
    record = {
        "question_id": q["id"],
        "ids": ids[0].tolist(),
        "labels": list(labels),
        "entry": to_device(entry, torch.device("cpu")),
        "locations": locations,
        "target_margins": margins.cpu(),
        "master": MASTER,
        "teacher_passes": 3,
        "neutral": neutral[locations].contiguous().cpu(),
        "target": target[locations].contiguous().cpu(),
        "loop_memory": memory[1][0, locations].contiguous().cpu(),
    }
    return record


def load_pair(i):
    return torch.load(
        PACKS / f"{i}.pt", weights_only=True, map_location="cpu", mmap=True
    )


def compact(pair, q, table, i):
    ids = tuple(pair["ids"])
    loc = sites(table, i)
    require(
        q["id"] == pair["question_id"] == table["ids"][i]
        and "answerKey" not in q
        and pair["teacher_passes"] == 3
        and pair["master"] == MASTER
        and loc == pair["locations"]
        and pair["entry"][0].shape == (1, len(ids), 2304)
        and pair["target"].shape == pair["neutral"].shape == (len(loc), 12, 2304)
        and pair["loop_memory"].shape == (len(loc), 2304),
        "unexpected packed data",
    )
    return {
        **pair,
        "row": AudioRow(ids, ids),
        "offset": offset_of(ids),
        **{
            name: SelectedStates(loc, pair[name])
            for name in ("neutral", "target", "loop_memory")
        },
    }


def checksums():
    return {str(i): digest(PACKS / f"{i}.pt") for i in range(N, 2 * N)}


def assemble(rt, reference, table, plan, *, checking):
    prompts = read(DATA / "teacher-prompts.json")["train"]
    manifest = DATA / "complete.json"
    stored = read(manifest)
    require(
        stored["sha256"] == checksums()
        and stored["pool"] == plan["corpus_sha256"]
        and stored["locations"] == plan["position_table"],
        "changed teacher tensors",
    )
    order = [0, N] if checking else list(range(2 * N))
    if checking:
        table = {
            **table,
            **{
                field: [table[field][i] for i in order]
                for field in ("tables", "bounds", "ids")
            },
        }
        table["sha256"] = table_hash(table["tables"])
    rows = [
        reference.rows.records[i]
        if i < N
        else compact(load_pair(i), prompts[i], table, j)
        for j, i in enumerate(order)
    ]
    data = TwoVisitCorpus(
        rows, plan["corpus_sha256"], digest(manifest), rt, table, checking=checking
    )
    return BandPairs({r["row"].neutral_ids: r["entry"] for r in rows}, data, None)


def cache(plan, table):
    require(
        not (ROOT / ARM / "FULL.pt").exists(),
        "cannot prepare new targets after fitting starts",
    )
    PACKS.mkdir(exist_ok=True)
    prompts = read(DATA / "teacher-prompts.json")["train"]
    rt, original, _, factory = prepare(
        parent_plan(plan), checking=True, storage="resident"
    )
    identity = {
        "master": MASTER,
        "pool": plan["corpus_sha256"],
        "locations": plan["position_table"],
        "original_memory": plan["memory_manifest_sha256"],
        "new_prompts": N,
        "format": "Complete prefix and exact native neutral, target and second-pass layer-17 values at the union of the two actual visit sets.",
    }
    frozen_json(DATA / "inputs.json", identity)
    # Verify the sparse representation against all three arrays for an original prompt.
    first = capture_pair(rt, prompts[0], sites(table, 0))
    ref = original.rows.records[0]
    for field in ("neutral", "target", "loop_memory"):
        require(
            torch.equal(first[field], ref[field][first["locations"]]),
            f"changed original {field}",
        )
    for i in range(N, 2 * N):
        path = PACKS / f"{i}.pt"
        if not path.exists():
            save(path, capture_pair(rt, prompts[i], sites(table, i)))
        rec = load_pair(i)
        compact(rec, prompts[i], table, i)
        if i in (N, N + 223, 2 * N - 1):
            replay = capture_pair(rt, prompts[i], sites(table, i))
            for name in ("neutral", "target", "loop_memory", "target_margins"):
                require(
                    torch.equal(replay[name], rec[name]), "teacher recapture differs"
                )
            require(
                torch.equal(rec["entry"][0], replay["entry"][0]),
                "prefix replay differs",
            )
        if (i + 1) % 112 == 0:
            print("Verified additional targets", i + 1 - N, flush=True)
    frozen_json(DATA / "complete.json", {**identity, "sha256": checksums()})
    data = assemble(rt, original, table, plan, checking=True)
    verified = verify(rt, data, recipe(factory, plan), ARM, SEED, BUDGET)
    frozen_json(
        PROOF / "qualification.json",
        {
            "table_sha256": table["sha256"],
            "verification": verified,
            "recaptured": [0, N, N + 223, 2 * N - 1],
            "provenance": digest(DATA / "complete.json"),
        },
    )
    print(
        "Verified gradient and identity checks on old and new pairs",
        verified["nonzero_up_gradients"],
        flush=True,
    )


def prepare_training(plan, table):
    receipt = read(PROOF / "qualification.json")
    require(
        receipt["verification"]["optimizer_updates"] == 0
        and receipt["provenance"] == digest(DATA / "complete.json")
        and receipt["table_sha256"] == table["sha256"],
        "different no-update proof",
    )
    rt, base, probes, factory = prepare(
        parent_plan(plan), checking=False, storage="resident"
    )
    data = assemble(rt, base, table, plan, checking=False)
    require(
        len(data.rows) == len(data.entries) == 896
        and data.rows.position_policy == plan["position_policy"],
        "missing training rows",
    )
    return rt, data, probes, recipe(factory, plan)


def train(plan, table, *, root=ROOT, setup=prepare_training, loader_name=None):
    folder = root / ARM
    require(
        not (folder / f"verification-{END}.json").exists(), "trial already complete"
    )
    if (folder / "FULL.pt").exists():
        packet = torch.load(
            folder / "FULL.pt", map_location="cpu", weights_only=True, mmap=True
        )
        tick = packet["completed_steps"]
        last = max((int(p.stem) for p in (folder / "frames").glob("*.json")), default=0)
        require(
            0 < tick <= END and tick - 1 <= last <= tick, "FULL and frames disagree"
        )
        state, frame = load_full(folder / "FULL.pt", tick)
        if last == tick:
            require(
                json.loads(json.dumps(frame)) == read(folder / f"frames/{tick}.json"),
                "unmatched resume",
            )
        del packet, state, frame
    rt, data, probes, factory = setup(plan, table)

    def observe(runtime, slider, directory, tick):
        with torch.random.fork_rng(devices=[runtime.device]):
            measure(
                runtime,
                root,
                f"{ARM}-{tick}",
                probes,
                verified_raw(directory, tick),
                attached_slider=slider,
            )

    runner.OUT = root
    runner.train(
        rt,
        data,
        ARM,
        END,
        SEED,
        per_update=True,
        schedule_steps=BUDGET,
        game_factory=factory,
        checkpoint_observer=observe,
        position_sampler=data.rows,
        observation_steps=plan["reply_steps"],
    )
    proof = read(folder / f"verification-{END}.json")
    require(
        proof["steps"] == END
        and proof["changed_branches"] == 25
        and all(
            proof[k]
            for k in ("base_frozen", "exact_zero", "bank_changed", "critic_changed")
        ),
        "failed training checks",
    )
    if not (folder / f"FULL-{END}.pt").exists():
        os.link(folder / "FULL.pt", folder / f"FULL-{END}.pt")
    for t in MATCHED:
        measure(
            rt,
            root,
            f"{ARM}-{t}",
            probes,
            verified_raw(folder, t),
            loader=loader(loader_name if loader_name is not None else plan["parent"]),
        )
    print("Verified training through", END, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("stage", "cache", "train"))
    action = parser.parse_args().action
    with (ROOT.parent / f".{ROOT.name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan, table = stage()
        if action == "cache":
            cache(plan, table)
        if action == "train":
            train(plan, table)
