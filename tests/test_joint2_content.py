"""Validate the content sampler, confirmation split and memory diagnostic."""

import importlib
from pathlib import Path
from types import SimpleNamespace as Host

import pytest
import torch


@pytest.fixture
def content(monkeypatch):
    pytest.importorskip("particle_sliders.joint2_game")
    pytest.importorskip("inkling2_sliders.paired_runtime")
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "experiments/inkling-v3")
    )
    return importlib.import_module("joint2_content")


def test_position_membership_and_determinism(content):
    for width in (4, 5, 11, 55, 127):
        for span in (12, 13, 14, 35, 83):
            first = 33 + width
            last = first + span
            bounds = [33, first, last, last + 5]
            for seed in [0, 1, 13, 2**64 - 1]:
                t = content.positions_for_content(bounds, seed)
                assert t == content.positions_for_content(bounds, seed)
                assert len(t) == 4 and len({p for row in t for p in row}) == 16
                for q, *opts in t:
                    assert 33 <= q < first
                    assert len(opts) == 3
                    for i, p in enumerate(opts):
                        assert first + i * span // 3 <= p < first + (i + 1) * span // 3
    for short in [[33, 36, 80, 85], [33, 50, 61, 66], [33, 50, 70, 70]]:
        with pytest.raises(ValueError, match="visits"):
            content.positions_for_content(short, 33)


def test_provider_samples_and_restores_both_phases(content, monkeypatch):
    teacher = importlib.import_module("reasoning_teacher")
    memory = importlib.import_module("run_loop_exit_memory_screen")
    monkeypatch.setattr(teacher, "LAYER_WIDTH", 6)
    monkeypatch.setattr(memory, "MEMORY_SIZE", 12)
    monkeypatch.setattr(memory, "HIDDEN", 24)
    host = Host(message_input=Host(norm=torch.nn.Identity()))
    rt = Host(device="cpu", model=Host(model=host))
    records = []
    bounds = {}
    for i in range(4):
        n = 55 + i
        ids = tuple(range(n))
        x = torch.arange(n * 6).reshape(n, 2, 3) + 1000 * i
        records.append(
            {
                "ids": ids,
                "offset": 12 * i,
                "question_id": str(i),
                "row": teacher.AudioRow(ids, ids),
                "labels": [1, 2, 3, 4],
                "neutral": x,
                "target": x + 10,
                "entry": (x[None, :, 0, :],),
                "loop_memory": x[:, 1, :] + 20,
            }
        )
        bounds[str(i)] = [33, 38, n - 5, n]

    def fresh():
        return content.ContentCorpus(records, "train", "memory", rt, bounds)

    def fetch(rows, tick):
        game = Host(
            provider=rows, completed_steps=tick - 1, sampling="balanced", batch_size=2
        )
        assert rows[0].indices == rows.tables[0][0]
        rows.begin_update(game)
        for batch in [[0, 1], [3, 1]]:
            sample = [rows[i] for i in batch]
            condition = rows.conditions(torch.tensor(batch))
            for i, item, cond in zip(batch, sample, condition, strict=True):
                r = records[i]
                assert item.indices == rows.tables[i][(tick - 1) // 2]
                idx = list(item.indices)
                actual = torch.cat(
                    [r["target"][idx].flatten(), r["loop_memory"][idx].flatten()]
                ).float()
                neutral = torch.cat(
                    [r["neutral"][idx].flatten(), r["entry"][0][0, idx].flatten()]
                ).float()
                assert torch.equal(item.target.flatten(), actual)
                assert torch.equal(item.neutral.flatten(), neutral)
                assert torch.equal(cond, torch.cat([actual, neutral]))
        return rows.end_update({"step": tick, "g_rows": [0, 1], "d_rows": [3, 1]})

    rows = fresh()
    assert rows.identity()["position_policy"] == content.POLICY
    assert rows.identity()["position_table_sha256"] == content.table_hash(rows.tables)
    for tick in range(1, 9):
        a = fetch(rows, tick)
        assert a == fetch(fresh(), tick)
        assert a["g"][1] == a["d"][1]
    bounds["1"][-1] += 1
    with pytest.raises(ValueError, match="token count"):
        fresh()


def test_confirmation_no_earlier_id_or_normalized_stem(content):
    disjoint = importlib.import_module("freeze_joint2_confirmation").disjoint

    def example(key, question, labels="ABCD"):
        return {
            "id": key,
            "question": question,
            "choices": {"label": list(labels), "text": list(labels)},
            "answerKey": "C",
        }

    excluded = [example("used", "First example?")]
    valid = [example("a", "Fresh question"), example("b", "A different one.")]
    pool = [
        *valid,
        example("used", "Other text"),
        example("c", "First... EXAMPLE!"),
        example("bad", "Five", "ABCDE"),
    ]
    got = disjoint(pool, excluded, 2)
    assert got == disjoint(reversed(pool), excluded, 2)
    assert sorted(got, key=lambda q: q["id"]) == valid
    with pytest.raises(ValueError, match="too few"):
        disjoint([*pool, example("d", "Fresh QUESTION?!")], excluded, 3)


def test_relaxed_span_bound_includes_only_feasible_directions(content):
    best = importlib.import_module("audit_joint2_memory").best_cosine
    eye = torch.eye(6, dtype=torch.float64)
    x = (eye[1] + eye[4]).expand(6, -1)
    head, wide = best(x, eye, eye[:, :1], eye[:, :3])
    assert head.tolist() == [1, 1, 0, 0, 1, 0]
    assert wide.tolist() == [1, 1, 1, 0, 1, 0]


def test_realized_trace_requires_every_position_and_order(content, tmp_path):
    import json

    verify = importlib.import_module("compare_joint2_content").trace_report
    bounds = [33, 38, 56, 61]
    tables = [content.positions_for_content(bounds, x) for x in range(2)]
    data = {
        "tables": tables,
        "bounds": {"a": bounds, "b": bounds},
        "training_ids": ["a", "b"],
        "sha256": content.table_hash(tables),
        "policy": content.POLICY,
        "eligible": 46,
    }
    orders = [{"g": [1, 0], "d": [0, 1]}] * 4
    (tmp_path / "frames").mkdir()
    for i, both in enumerate(orders):
        trace = {
            "visit": i,
            **{k: [[j, *tables[j][i]] for j in v] for k, v in both.items()},
        }
        file = tmp_path / f"frames/{i + 1}.json"
        file.write_text(json.dumps({"position_draws": trace}))
    report = verify(tmp_path, data, orders, 4)
    assert [r["distinct_per_phase"] for r in report] == [8, 16, 24, 32]
    assert all(r["options"] == r["question"] * 3 for r in report)
    trace["g"][0][1] = 0
    file.write_text(json.dumps({"position_draws": trace}))
    with pytest.raises(ValueError, match="unmatched g"):
        verify(tmp_path, data, orders, 4)


def test_evaluation_counts_teacher_errors_separately(content):
    report = importlib.import_module("score_joint2_content").report
    rows = [
        {"id": i, "choices": {"label": list("1234")}, "answerKey": "2"}
        for i in range(3)
    ]

    def result(answers):
        return {
            "items": [
                {
                    "id": i,
                    "choice": a,
                    "gold": "B",
                    "logits": [int(a == b) for b in "ABCD"],
                }
                for i, a in enumerate(answers)
            ],
            "correct": answers.count("B"),
            "total": 3,
        }

    table = report(
        rows, {"t3": result("BBA"), "fixed": result("ABB"), "wide": result("BBB")}
    )
    assert table["wide"]["correct"] == 3
    assert table["wide"]["teacher_agreement"] == 2
    assert table["wide"]["paired"]["fixed"]["net"] == 1
    assert table["wide"]["paired"]["t3"]["lost"] == 0
