"""Use file-backed frozen examples and only the resident experts needed for training."""

from functools import partial
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import anima_joint2 as stock
import native_joint2_layout as prefix
import run_empf as runner
import run_joint2_diversity as data
import stream_joint2_history as stream
import torch
from cache_joint2_history import ROOT
from compare_joint2_v20 import require
from narrow_joint2_targets import Unused
from particle_sliders.audio import AudioRow
from run_anima_joint2 import BASIS, PROMPTS, SOURCE
from run_empf import guard, read
from run_reasoning_screen import digest

from deloop_inkling.native_inkling import BAND


def original_records(questions):
    training = []
    for i in range(data.N):
        row = stream.original(i)
        require(
            row["question_id"] == questions[i]["id"],
            "unexpected original training order",
        )
        ids = tuple(row["ids"])
        row.update(row=AudioRow(ids, ids), offset=data.offset_of(ids))
        training.append(row)
    split = read(SOURCE / "data/teacher-prompts.json")
    probes = []
    for i, q in enumerate(split["probe"], start=data.N):
        sample = torch.load(
            SOURCE / f"data/native-pairs/{i:03}.pt",
            weights_only=True,
            map_location="cpu",
            mmap=True,
        )
        require(sample["question_id"] == q["id"], "changed frozen probe order")
        probes.append(sample)
    require(len(probes) == 32 and len(training) == 448, "wrong splits")
    return training, probes


def matched(plan, table, *, band_only=False, checking=False):
    """Exactly the reference row order, IDs, offsets and targets. No CPU model math."""
    check = read(data.PROOF / "qualification.json")
    require(
        check["verification"]["optimizer_updates"] == 0
        and check["provenance"] == digest(data.DATA / "complete.json")
        and check["table_sha256"] == table["sha256"]
        and plan["parent"] == "rotated"
        and digest(BASIS) == plan["fixed_memory_basis_sha256"],
        "wrong reference or training basis",
    )
    questions = stream.verify_inputs(plan)
    train, probes = original_records(questions)
    rt = prefix.dense(12 if band_only else 30)
    experts = BAND if band_only else range(BAND.start, 24)
    rt.identity.update(
        host_transformers_reference=rt.identity["transformers"],
        transformers=version("transformers"),
        inkling_source=stock.INKLING_SOURCE,
        storage="resident",
        training_experts=list(experts),
        training_prefix=list(range(BAND.start)),
        prefix_reader=digest(Path(prefix.__file__)),
        record_reader=digest(Path(__file__)),
    )
    runner.PROMPTS = PROMPTS
    diagnostic = [
        rt.tokenizer(p, return_tensors="pt").input_ids for p in read(PROMPTS)["heldout"]
    ]
    require(len(diagnostic) == 16, "wrong telemetry set")
    if checking:
        inputs = [
            torch.as_tensor([questions_record["ids"]], dtype=torch.long)
            for questions_record in (train[0], stream.record(data.N, table, questions))
        ]
        entries = prefix.collect(rt, ROOT / "check-prefix", inputs + diagnostic)
        train = train[:1]
        probes = []
    else:
        entries = prefix.collect(rt, ROOT / "diagnostic-prefix", diagnostic)
    for row in train + probes:
        tokens = tuple(row["ids"])
        h, blocks, _ = row["entry"]
        require(
            h.shape == (1, len(tokens), 2304)
            and h.stride() == (len(tokens) * 2304, 1, len(tokens))
            and blocks.shape[:3] == (1, len(tokens), 1),
            "wrong native training prefix",
        )
        if tokens in entries:
            require(torch.equal(entries[tokens], h), "mismatched duplicate prefix")
        entries[tokens] = h
    rt.release_prefix(entries)
    if band_only:
        rt.model.lm_head = torch.nn.Identity()
        for j in range(BAND.stop, 24):
            rt.model.model.layers[j] = Unused(rt.model.model.layers[j])
        torch.cuda.empty_cache()
    rt.load_experts(experts)
    guard(rt.device)
    print(
        "Verified compact training runtime",
        round(torch.cuda.memory_allocated(rt.device) / 2**30, 3),
        "GiB",
        flush=True,
    )
    base = SimpleNamespace(rows=SimpleNamespace(records=train))
    pairs = data.assemble(rt, base, table, plan, checking=checking)
    if checking:
        for ids, entry in pairs.entries.items():
            require(
                torch.equal(entries[tuple(ids)], entry[0]), "pre-loop state changed"
            )

    require(
        len(pairs.rows) == len(pairs.entries) == (2 if checking else 896)
        and pairs.rows.position_policy == plan["position_policy"],
        "unmatched reference rows",
    )
    directions = torch.load(BASIS, map_location="cpu", weights_only=True)["absolute128"]
    factory = partial(
        stock.create_game,
        directions=directions,
        rates=plan["recipe_overrides"],
        form=plan["formulation"]["critic"],
    )
    return rt, pairs, probes, factory
