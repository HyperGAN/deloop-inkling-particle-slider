"""Reconstruct the unmodified, pinned Joint2 game with a larger prompt provider."""

import fcntl
from pathlib import Path

import anima_joint2 as stock
import capture_joint2_scale as capture
import compact_joint2_training as compact
import joint2_scale as design
import joint2_split_scoring as stage
import run_empf as runner
import run_joint2_diversity as data
import torch
from compare_joint2_v20 import require
from empf_band import BandPairs
from joint2_scale import ARM, BASE, DATA, END, OLD, ROOT, ScaleCorpus
from run_anima_joint2 import BUDGET, PROMPTS, SEED, verify
from run_empf import guard, read
from run_reasoning_screen import digest, frozen_json

from deloop_inkling.native_inkling import BAND, MASTER

CHECK = ROOT / "proof/qualification.json"


def setup():
    plan, table = design.verified()
    stock.check_release()
    capture.verify(plan, table)
    require(
        runner.MASTER == MASTER
        and SEED == plan["seed"]
        and BUDGET == plan["schedule_steps"]
        and plan["ema_decay"] is None,
        "inconsistent game",
    )
    old_plan = read(OLD / "plan.json")
    previous_table = read(OLD / "positions.json")
    questions = read(DATA / "teacher-prompts.json")["train"]
    require(
        questions[:BASE] == read(OLD / "data/teacher-prompts.json")["train"]
        and table["tables"][:BASE] == previous_table["tables"]
        and table["ids"][:BASE] == previous_table["ids"],
        "older training subset reordered",
    )
    dispatch, proof = stage.execution()
    require(proof["method"] == "ordered-16", "no approved exact dispatch")
    rt, original, probes, make = compact.matched(old_plan, previous_table)
    require(
        rt.identity["files"]["model-00001-of-00001.safetensors"] == MASTER
        and rt.loaded.issuperset(set(range(6, 24)))
        and all(not p.requires_grad for p in rt.model.parameters()),
        "unverified master or training layers",
    )
    rt.identity["expert_activation"] = proof
    records = list(original.rows.records)
    records.extend(
        data.compact(capture.load(i), questions[i], table, i) for i in range(BASE, END)
    )
    entries = {}
    prefix = rt.model.model.layers[0].cache.entries
    for item in records:
        tokens = tuple(item["ids"])
        h, blocks, _ = item["entry"]
        require(
            h.shape == (1, len(tokens), 2304)
            and h.stride() == (len(tokens) * 2304, 1, len(tokens))
            and blocks.shape == (1, len(tokens), 1, 2304)
            and tokens == item["row"].neutral_ids,
            "incorrect T1 pass entry layout",
        )
        entries[tokens] = item["entry"]
        if tokens in prefix:
            require(torch.equal(h, prefix[tokens]), "inconsistent layer 6 input")
        prefix[tokens] = h
    provider = ScaleCorpus(
        records, plan["corpus_sha256"], digest(capture.PROOF), rt, table
    )
    ds = BandPairs(entries, provider, None)
    require(
        len(entries) == len(provider) == END
        and len(probes) == 32
        and runner.PROMPTS == PROMPTS,
        "non-unique training or probe keys",
    )
    runner.OUT = ROOT
    guard(rt.device)
    return rt, ds, make, dispatch


def identity():
    files = [
        Path(m.__file__) for m in (stock, design, runner, data, compact, stage, capture)
    ]
    files.extend([Path(__file__), Path(__file__).with_name("verify_anima_joint2.py")])
    return {
        "plan": digest(ROOT / "plan.json"),
        "training_targets": digest(capture.PROOF),
        "dispatch": stage.execution()[1],
        "diagnostic_set": digest(PROMPTS),
        "master": MASTER,
        "source": {p.name: digest(p) for p in files},
    }


def checked():
    receipt = read(CHECK)
    q = receipt["verification"]
    require(
        receipt["inputs"] == identity()
        and q["optimizer_updates"] == 0
        and all(
            q[k]
            for k in (
                "base_frozen",
                "teacher_cache_exact",
                "fresh_identity",
                "zero_bypass",
                "unchanged_weights",
            )
        )
        and q["nonzero_up_gradients"] == 25
        and q["nonzero_message_gain_gradients"] == 12
        and q["generator_layer_calls"] == [2 if i in BAND else 0 for i in range(24)]
        and receipt["match_reference"],
        "unqualified game or changed inputs",
    )


def qualify():
    require(not CHECK.exists(), "previously qualified")
    rt, ds, make, dispatch = setup()
    # One ordinary no-step control and one ordered dispatch trial on the exact same draw.
    # Both also compare logits at strength 0 and 1 to the plain one-pass model.
    ordinary = verify(rt, ds, make, ARM, SEED, BUDGET)
    guard(rt.device)
    with dispatch(rt.model.model):
        report = verify(rt, ds, make, ARM, SEED, BUDGET)
        native, game = make(rt, ds, ARM, SEED, "stock", schedule_steps=BUDGET)
        try:
            initial = {
                k: runner.render_hash(module.state_dict())
                for k, module in (("slider", native.slider), ("critic", game.critic))
            }
            require(
                initial == read(OLD / ARM / "initial.json")
                and game.signature["pg_version"] == "0.19.0"
                and game.signature["row_count"] == END
                and game.signature["pg_patch_sha256"] is None,
                "changed initial weights or objective implementation",
            )
        finally:
            native.slider.close()
    require(
        {k: v for k, v in ordinary.items() if k != "peak_cuda_allocated_bytes"}
        == {k: v for k, v in report.items() if k != "peak_cuda_allocated_bytes"},
        "changed stock PG control",
    )
    frozen_json(
        CHECK,
        {
            "inputs": identity(),
            "verification": report,
            "initial": initial,
            "match_reference": True,
            "stock": ordinary,
        },
    )
    checked()
    print(
        "Zero-update stock and ordered checks passed",
        report["logits_shape"],
        report["nonzero_up_gradients"],
        report["nonzero_message_gain_gradients"],
        flush=True,
    )


if __name__ == "__main__":
    with (ROOT.parent / f".{ROOT.name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        qualify()
