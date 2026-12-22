"""Precommit a data × duration comparison for the v21 two-visit learner."""

import fcntl
from collections import Counter
from pathlib import Path

import freeze_joint2_confirmation as reserve
import joint2_diversity as parent
import joint2_gain_study as gains
import pyarrow.parquet as pq
from anima_joint2 import Joint2Corpus
from arc_benchmark import encode
from compare_joint2_v20 import require
from extend_joint2 import ARM
from joint2_content import table_hash
from joint2_positions import RotatingJoint2Corpus, position_table
from run_empf import MODEL, read
from run_reasoning_screen import digest, frozen_json
from transformers import AutoTokenizer

from deloop_inkling.native_inkling import MASTER

ROOT = parent.ROOT.with_name("inkling-joint2-v21-data1792-1792")
DATA = ROOT / "data"
FOLDER = ROOT / ARM
OLD = parent.ROOT
EASY = DATA / "arc-easy-train.parquet"
EASY_SHA = "b315db8a4be597dc7daa50a4e70d48dd7c990c32085629e6ccd8c926beaa80b5"
EASY_URL = "https://huggingface.co/datasets/allenai/ai2_arc/resolve/210d026faf9955653af8916fad021475a3f00453/ARC-Easy/train-00000-of-00001.parquet"
TEST = reserve.ARCHIVE / "inkling-v3-arc-challenge-24/arc-challenge-test.parquet"
VAL = parent.ROTATION / "transfer/validation.json"
PANELS = [parent.CONTENT / "confirmation/panel.json", gains.ROOT / "panel.json"]
FRESH = DATA / "final174.json"
BASE = 896
END = 1792
SCREEN = 112
SELECTION_STEPS = (BASE, END)
POLICY = "data1792-rotated-first-two-visits-v1"
# Standard scalar acts on attention, the memory readout and the message blend.
ALPHAS = (
    0.5,
    0.46875,
    0.53125,
    0.4375,
    0.5625,
    0.375,
    0.625,
    0.3125,
    0.6875,
    0.25,
    0.75,
    0.125,
    0.875,
    1.0,
    1.125,
    1.25,
    1.5,
    0.0,
)


def select(counts):
    require(
        set(counts) == set(ALPHAS)
        and all(type(v) is int and 0 <= v <= 247 for v in counts.values()),
        "incomplete validation grid",
    )
    return max(ALPHAS, key=counts.get)


def excluded(original):
    history = read(reserve.ARCHIVE / "inkling-v3-empf-loop-shortcuts/panels.json")
    old = reserve.historical_panels()
    known = (
        original["train"]
        + original["probe"]
        + history["original24"]
        + history["dev48"]
        + old["separate96"][0]
        + old["audit96"][0]
        + read(VAL)
        + read(PANELS[0])
        + read(PANELS[1])
    )
    require(
        len({x["id"] for x in known})
        == len({reserve.key(q) for q in known})
        == len(known)
        == 2207,
        "overlap among the existing panels",
    )
    return known


def unlabeled(source):
    return (
        pq.ParquetFile(source)
        .read(columns=["id", "question", "choices"], use_threads=False)
        .to_pylist()
    )


def split():
    original = parent.pool()
    previous = OLD / "data/teacher-prompts.json"
    baseline = read(OLD / "plan.json")
    require(
        original == read(previous)
        and digest(previous) == baseline["corpus_sha256"]
        and digest(TEST) == reserve.TEST_SHA
        and digest(VAL) == baseline["validation_sha256"]
        and digest(PANELS[0]) == gains.core.PANEL_SHA
        and digest(PANELS[1]) == read(gains.ROOT / "reserve.json")["panel"]
        and digest(EASY) == EASY_SHA,
        "changed ARC splits",
    )
    known = excluded(original)
    # Hold back all remaining unused Challenge test questions before adding to training.
    test_rows = pq.ParquetFile(TEST).read(use_threads=False).to_pylist()
    final = reserve.disjoint(test_rows, known, 174)
    challenge = parent.extend_pool(
        unlabeled(reserve.SOURCE / "data/arc-train.parquet"), known + final, 184
    )
    easy = parent.extend_pool(unlabeled(EASY), known + final + challenge, 712)
    ids = known + final + challenge + easy
    rows = original["train"] + challenge + easy
    require(
        len(rows) == END
        and len({q["id"] for q in ids})
        == len({reserve.key(q) for q in ids})
        == len(ids)
        and all(set(q) == {"id", "question", "choices"} for q in rows),
        "split leak or answer key",
    )
    return {
        "train": rows,
        "probe": original["probe"],
        "challenge": 1080,
        "easy": 712,
        "original": digest(previous),
        "challenge_train": parent.SOURCE_SHA,
        "easy_train": EASY_SHA,
        "easy_source": EASY_URL,
        "salt": parent.SALT,
    }, final


def positions(prompts, tokenizer):
    rows, bounds, ids = [], [], []
    for q in prompts:
        toks, _ = encode(tokenizer, q)
        tokens = toks[0].tolist()
        rows.append(
            list(map(list, position_table(len(tokens), parent.offset_of(tokens))[:2]))
        )
        bounds.append([len(tokens)])
        ids.append(q["id"])
    ref = read(OLD / "positions.json")
    require(
        ref["tables"] == rows[:BASE]
        and ref["ids"] == ids[:BASE]
        and len(set(ids)) == END,
        "sampling changed",
    )
    return {
        "tables": rows,
        "bounds": bounds,
        "ids": ids,
        "sha256": table_hash(rows),
        "visits": 2,
        "parent": "rotated",
    }


def plan(table):
    old = read(OLD / "plan.json")
    require(
        old["particlegan"] == old["core"] == "0.19.0"
        and old["recipe"] == "unified_v21"
        and old["base_sha256"] == MASTER
        and old["ema_decay"] is old["formulation"]["ema_decay"] is None
        and old["seed"] == 18
        and old["schedule_steps"] == 6000
        and old["batch_size"] == 2
        and old["parent"] == "rotated"
        and old["formulation"]["critic"] == "joint2",
        "different reference",
    )
    keys = (
        "base_sha256",
        "seed",
        "teacher_passes",
        "student_passes",
        "heldout_rows",
        "fixed_memory_basis_sha256",
        "schedule_steps",
        "recipe_overrides",
        "effective_lrs",
        "sigma_shared_noise",
        "ema_decay",
        "origin",
        "recipe",
        "use_hub_kernels",
        "transport_weight",
        "hypergan_source",
        "inkling_source",
        "runtime",
        "response_binding",
        "formulation",
        "anima_source",
        "core",
        "core_source",
        "particlegan",
        "pg_source_profile",
        "pg_commit",
        "wheel_sha256",
        "pg_sources_sha256",
        "batch_size",
        "band",
        "attention",
        "memory_basis_width",
        "message_gains",
        "sites",
        "transport_response_width",
        "transport_context",
        "transport_context_width",
        "selector",
        "mse_role",
    )
    return {
        **{k: old[k] for k in keys},
        "control": OLD.name,
        "control_plan": digest(OLD / "plan.json"),
        "control_raw_sha256": digest(OLD / ARM / "RAW-896.pt"),
        "reader": digest(Path(__file__)),
        "corpus_sha256": digest(DATA / "teacher-prompts.json"),
        "position_policy": POLICY,
        "position_table": table["sha256"],
        "visits": 2,
        "visit_steps": BASE,
        "training_rows": END,
        "updates": END,
        "safety_screen": SCREEN,
        "reply_steps": list(range(200, END + 1, 200)),
        "training": "Fresh winner recipe, unchanged wall-independent step schedule. Continue this one run after safety checks at 112. No selection by MSE, KL, replies or ARC during optimization.",
        "comparison": "ARC-Challenge A-D accuracy, one serial example per forward. At alpha 0.5 and 1 compare earlier 896 prompts × 896 steps vs 1792 prompts × 896 steps, then 1792 × 896 vs 1792 × 1792. First comparison includes a source-mix change and fewer draws per training question. No smaller-pool long arm.",
        "alpha": {
            "steps": list(SELECTION_STEPS),
            "grid": list(ALPHAS),
            "on": digest(VAL),
            "rule": "After training, maximize number correct on the same 247 validation questions separately at each saved step and on the old RAW. Exact ties go to the first listed. Constant shared multiplier. Include zero as plain T1.",
            "primary": "Compare the terminal validation winner and the previously locked 896-prompt alpha 0.5 on the untouched 174. Additional matched-grid and fixed-strength comparisons are secondary.",
            "fresh": digest(FRESH),
            "fresh_count": 174,
            "test_source": reserve.TEST_SHA,
            "known_replications": [digest(p) for p in PANELS],
            "uncertainty": "Paired answer gains and losses, percentage-point differences, paired 95% intervals. No test-dependent strength choice or checkpoint choice.",
        },
    }


def verified():
    table = read(ROOT / "positions.json")
    config = read(ROOT / "plan.json")
    require(
        config == plan(table)
        and table["sha256"] == table_hash(table["tables"])
        and len(table["tables"]) == END,
        "plan drift",
    )
    return config, table


class ScaleCorpus(RotatingJoint2Corpus):
    """Balanced G and D each see every example once during each of two visits."""

    position_policy = POLICY

    def __init__(self, records, corpus_sha, memory_sha, rt, table):
        Joint2Corpus.__init__(self, records, corpus_sha, memory_sha, rt)
        self.tables = tuple(tuple(map(tuple, row)) for row in table["tables"])
        self.table_sha = table_hash(self.tables)
        require(
            self.table_sha == table["sha256"]
            and len(records) == len(self.tables) == END
            and all(
                r["question_id"] == table["ids"][i]
                and len(r["ids"]) == table["bounds"][i][-1]
                and self.tables[i] == position_table(len(r["ids"]), r["offset"])[:2]
                for i, r in enumerate(records)
            ),
            "incorrect paired states",
        )
        self._active = None
        self._reads = Counter()

    def identity(self):
        return {
            **super().identity(),
            "visits": 2,
            "position_policy": self.position_policy,
        }

    def begin_update(self, game):
        require(
            game.completed_steps < END and game.batch_size == 2,
            "exhausted or changed two-visit sampler",
        )
        super().begin_update(game)


def stage():
    (ROOT / "proof").mkdir(parents=True, exist_ok=True)
    data, held = split()
    frozen_json(FRESH, held)
    frozen_json(DATA / "teacher-prompts.json", data)
    table = positions(
        data["train"], AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    )
    frozen_json(ROOT / "positions.json", table)
    frozen_json(ROOT / "plan.json", plan(table))
    frozen_json(
        ROOT / "graph.json",
        {
            "winner": ARM,
            "run_id": ROOT.name,
            "name": "Inkling · v21 · 1792 training questions · two visits",
            "budget": END,
            "seed": 18,
            "measurement_interval": 1,
        },
    )
    verified()
    print(
        "Frozen",
        END,
        "training questions",
        len(held),
        "final questions",
        len(ALPHAS),
        "scalar strengths",
        digest(ROOT / "plan.json"),
    )


if __name__ == "__main__":
    with (ROOT.parent / f".{ROOT.name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        stage()
