"""Keep the data ablation disjoint and the paired response exactly indexed."""

import importlib
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def pool(monkeypatch):
    pytest.importorskip("particle_sliders.joint2_game")
    pytest.importorskip("inkling2_sliders.paired_runtime")
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "experiments/inkling-v3")
    )
    return importlib.import_module("joint2_diversity")


def test_extension_excludes_normalized_questions_and_never_copies_answer_keys(pool):
    def q(i, text, length=4):
        return {
            "id": str(i),
            "question": text,
            "choices": {
                "text": list("12345"[:length]),
                "label": list("ABCDE"[:length]),
            },
            "answerKey": "B",
        }

    old = [q(1, "An original?")]
    extra = [
        q(2, "fresh"),
        q(3, "Other question"),
        q(4, "aN-orIGinal!!!"),
        q(1, "Different"),
        q(5, "Bad count", 5),
    ]
    got = pool.extend_pool(extra, old, 2)
    assert {r["id"] for r in got} == {"2", "3"}
    assert not any("answerKey" in q for q in got)
    assert got == pool.extend_pool(reversed(extra), old, 2)
    with pytest.raises(ValueError):
        pool.extend_pool(extra, old, 3)


def test_development_leader_counts_each_question_once(pool):
    scores = {
        "content": [150, 171],
        "fixed": [140, 179],
        "wide": [138, 186],
        "rotated": [148, 178],
    }
    assert pool.development_leader(scores) == "rotated"
    scores["wide"] = [154, 173]
    assert pool.development_leader(scores) == "wide"
    scores["fixed"] = [142, 185]
    assert pool.development_leader(scores) == "fixed"
    with pytest.raises(ValueError):
        pool.development_leader({**scores, "confirmation": [384, 384]})


@pytest.mark.parametrize("parent", ["fixed", "rotated", "content", "wide"])
def test_compact_cache_preserves_duplicate_reads_and_conditions(
    pool, monkeypatch, parent
):
    teacher = importlib.import_module("reasoning_teacher")
    memory = importlib.import_module("run_loop_exit_memory_screen")
    monkeypatch.setattr(teacher, "LAYER_WIDTH", 6)
    monkeypatch.setattr(memory, "MEMORY_SIZE", 12)
    monkeypatch.setattr(memory, "HIDDEN", 24)
    host = SimpleNamespace(message_input=SimpleNamespace(norm=torch.nn.Identity()))
    rt = SimpleNamespace(device="cpu", model=SimpleNamespace(model=host))
    bounds = [33, 38, 59, 64]
    records = []
    tables = []
    samples = []
    for index in range(2):
        ids = tuple(range(index, 64 + index))
        off = pool.offset_of(ids)
        table = pool.two_visits(parent, bounds, off)
        tables.append(table)
        used = sorted({p for row in table for p in row})
        x = torch.arange(64 * 6).reshape(64, 2, 3) + 3000 * index
        samples.append(x)

        def packed(value, locations=used):
            return pool.SelectedStates(locations, value[locations])

        records.append(
            {
                "ids": ids,
                "offset": off,
                "question_id": str(index),
                "row": teacher.AudioRow(ids, ids),
                "labels": [1, 2, 3, 4],
                "neutral": packed(x),
                "target": packed(x + 10),
                "entry": (x[None, :, 0, :],),
                "loop_memory": packed(x[:, 1, :] + 20),
            }
        )
    plan = {
        "parent": parent,
        "bounds": [bounds, bounds],
        "tables": tables,
        "ids": ["0", "1"],
        "sha256": pool.table_hash(tables),
    }
    rows = pool.TwoVisitCorpus(records, "rows", "memory", rt, plan, checking=True)
    assert rows.identity()["visits"] == 2
    for tick in (1, 2):
        game = SimpleNamespace(
            provider=rows, batch_size=2, completed_steps=tick - 1, sampling="balanced"
        )
        rows.begin_update(game)
        for phase in ([0, 1], [1, 0]):
            batch = [rows[i] for i in phase]
            cond = rows.conditions(torch.tensor(phase))
            for i, item, c in zip(phase, batch, cond, strict=True):
                idx = list(tables[i][tick - 1])
                x = samples[i]
                actual = torch.cat(
                    [(x[idx] + 10).flatten(), (x[idx, 1, :] + 20).flatten()]
                ).float()
                neutral = torch.cat([x[idx].flatten(), x[idx, 0, :].flatten()]).float()
                assert torch.equal(item.target.flatten(), actual)
                assert torch.equal(c, torch.cat([actual, neutral]))
        trace = rows.end_update({"step": tick, "g_rows": [0, 1], "d_rows": [1, 0]})
        assert trace["g"] == trace["d"][::-1] and trace["visit"] == tick - 1
    with pytest.raises(ValueError):
        pool.TwoVisitCorpus(records, "r", "m", rt, plan)
    with pytest.raises(ValueError):
        rows.begin_update(SimpleNamespace(completed_steps=896))


def test_unused_locations_are_never_read(pool):
    subset = pool.SelectedStates([3, 4, 5], torch.tensor([1, 2, 3]))
    assert subset[[5, 5, 3]].tolist() == [3, 3, 1]
    with pytest.raises(KeyError):
        subset[[0]]
    with pytest.raises(ValueError):
        pool.SelectedStates([4, 4, 5], torch.ones(3))
