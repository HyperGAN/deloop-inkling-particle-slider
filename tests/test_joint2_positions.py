"""Check the controlled sampler with small, uniquely numbered tensor coordinates."""

import importlib
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def locations(monkeypatch):
    pytest.importorskip("particle_sliders.joint2_game")
    pytest.importorskip("inkling2_sliders.paired_runtime")
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "experiments/inkling-v3")
    )
    return importlib.import_module("joint2_positions")


def test_no_repeat_and_matched_first_visit(locations):
    for length in [9, 10, 11, 12, 13, 23, 32, 53, 88, 95, 100, 101, 130, 293]:
        for off in range(length):
            table = locations.position_table(length, off)
            first = locations.positions(length, 0, off)
            assert table[0] == (first[0], first[2], length - 1, length - 1)
            assert table == locations.position_table(length, off + length * 55)
            for j, row in enumerate(table):
                assert row[-2:] == (length - 1, length - 1)
                assert all(0 <= k < length for k in row)
                if j:
                    assert len(set(row[:2])) == 2
                    assert not set(row[:2]) & {x for prev in table[:j] for x in prev}
            assert locations.coverage([table], 4) == locations.coverage([table], 1) + 6
    with pytest.raises(ValueError):
        locations.position_table(8, 1)


def corpus(locations, monkeypatch):
    teacher = importlib.import_module("reasoning_teacher")
    memory = importlib.import_module("run_loop_exit_memory_screen")
    monkeypatch.setattr(teacher, "LAYER_WIDTH", 6)
    monkeypatch.setattr(memory, "MEMORY_SIZE", 12)
    monkeypatch.setattr(memory, "HIDDEN", 24)
    records = []
    for i in range(4):
        n = 15 + i
        ids = tuple(range(n))
        hidden = torch.arange(n * 6).reshape(n, 2, 3) + 1000 * i
        records.append(
            {
                "ids": ids,
                "offset": 41 + i,
                "row": teacher.AudioRow(ids, ids),
                "labels": [1, 2, 3, 4],
                "neutral": hidden,
                "target": hidden + 10,
                "entry": (hidden[None, :, 0, :],),
                "loop_memory": hidden[:, 1, :] + 20,
            }
        )
    host = SimpleNamespace(message_input=SimpleNamespace(norm=torch.nn.Identity()))
    rt = SimpleNamespace(device="cpu", model=SimpleNamespace(model=host))
    return locations.RotatingJoint2Corpus(records, "test", "frozen", rt)


def test_queries_are_pure_and_actual_draws_replay_after_restore(locations, monkeypatch):
    rows = corpus(locations, monkeypatch)
    identity = rows.identity()

    def sample(data, tick):
        game = SimpleNamespace(
            completed_steps=tick - 1, batch_size=2, provider=data, sampling="balanced"
        )
        # An arbitrary probe read outside the step never advances the clock.
        assert data[0].indices == data.tables[0][0]
        data.begin_update(game)
        visit = (tick - 1) // 2
        for batch in ([1, 3], [0, 1]):
            items = [data[i] for i in batch]
            cond = data.conditions(torch.tensor(batch))
            for item, k, q in zip(items, batch, cond, strict=True):
                idx = list(data.tables[k][visit])
                assert item.indices == tuple(idx)
                r = data.records[k]
                expected = torch.cat(
                    (r["target"][idx].flatten(), r["loop_memory"][idx].flatten())
                ).float()
                neutral = torch.cat(
                    (r["neutral"][idx].flatten(), r["entry"][0][0, idx].flatten())
                ).float()
                assert torch.equal(item.target.flatten(), expected)
                assert torch.equal(item.neutral.flatten(), neutral)
                assert torch.equal(q, torch.cat((expected, neutral)))
        return data.end_update({"step": tick, "g_rows": [1, 3], "d_rows": [0, 1]})

    for tick in range(1, 9):
        logged = sample(rows, tick)
        assert logged["visit"] == (tick - 1) // 2
        assert logged["g"][0] == logged["d"][1]
        fresh = corpus(locations, monkeypatch)
        assert sample(fresh, tick) == logged
        assert fresh.identity() == rows.identity() == identity
    with pytest.raises(ValueError, match="exhausted"):
        sample(rows, 9)


def test_reject_replacement_partial_epochs_or_unmatched_reads(locations, monkeypatch):
    rows = corpus(locations, monkeypatch)
    game = SimpleNamespace(
        completed_steps=2, batch_size=2, provider=rows, sampling="replacement"
    )
    with pytest.raises(ValueError, match="balanced"):
        rows.begin_update(game)
    game.sampling = "balanced"
    game.batch_size = 3
    with pytest.raises(ValueError, match="balanced"):
        rows.begin_update(game)
    game.batch_size = 2
    rows.begin_update(game)
    rows[0]
    with pytest.raises(ValueError, match="observed"):
        rows.end_update({"step": 3, "g_rows": [0, 1], "d_rows": [0, 1]})


@pytest.mark.parametrize("labels", ["ABCD", "1234"])
def test_teacher_order_control_preserves_gold_text(locations, labels):
    roll = importlib.import_module("score_joint2_rotation").roll_choices
    choices = {"text": ["four", "six", "two", "one"], "label": list(labels)}
    for i, label in enumerate(labels):
        row = {"answerKey": label, "choices": choices}
        for shift in (1, 2, 3):
            changed = roll(row, shift)
            index = labels.index(changed["answerKey"])
            assert i != index
            assert changed["choices"]["text"][index] == choices["text"][i]
            assert roll(changed, 4 - shift) == row


def test_only_sampler_may_change(locations):
    check = importlib.import_module("compare_joint2_rotation").matched_config
    control = {
        "rows_sha256": "control",
        "implementation_sources": {"engine": "base"},
        "rate": 1,
    }
    new = {
        **control,
        "rows_sha256": "new",
        "implementation_sources": {"engine": "base", "joint2_positions": "same"},
    }
    check(new, control, "same")
    with pytest.raises(ValueError, match="training configuration"):
        check({**new, "rate": 2}, control, "same")
    with pytest.raises(ValueError, match="sampler hash"):
        check(new, control, "changed")


def test_verify_trace_checks_both_draws_and_locations(locations, tmp_path):
    import json

    trace = importlib.import_module("compare_joint2_rotation").trace_report
    tables = [locations.position_table(31, off) for off in (1, 2)]
    orders = [{"d": [0, 1], "g": [1, 0]} for _ in range(4)]
    (tmp_path / "frames").mkdir()
    for v, order in enumerate(orders):
        stored = {
            "visit": v,
            **{p: [[i, *tables[i][v]] for i in xs] for p, xs in order.items()},
        }
        path = tmp_path / "frames" / f"{v + 1}.json"
        path.write_text(json.dumps({"position_draws": stored}))
    rep = trace(tmp_path, tables, orders, 4)
    assert [r["observed_per_phase"] for r in rep] == [4, 8, 12, 16]
    assert rep[-1]["available"] == 60
    stored["d"][1][2] = stored["d"][1][1]
    path.write_text(json.dumps({"position_draws": stored}))
    with pytest.raises(ValueError, match="unmatched d prompt"):
        trace(tmp_path, tables, orders, 4)


def test_validation_excludes_known_text_and_ids(locations):
    unused = importlib.import_module("transfer_joint2_rotation").unused

    def row(key, question, labels="ABCD"):
        return {
            "id": key,
            "question": question,
            "answerKey": labels[-1],
            "choices": {"label": list(labels), "text": list("12345"[: len(labels)])},
        }

    prior = [row(1, "What is this?")]
    new = row(8, "Fresh", "1234")
    rejected = [
        row(2, "WHAT is-this!!!"),
        row(1, "Different wording"),
        row(3, "Extra choice", "ABCDE"),
        row(4, "Short", "ABC"),
    ]
    assert unused([*rejected, new], prior) == [new]
    with pytest.raises(ValueError, match="duplicate validation question"):
        unused([new, row(9, "Fresh!")], prior)


def test_validation_keeps_accuracy_separate_from_imitation(locations):
    summary = importlib.import_module("transfer_joint2_rotation").summarize
    rows = [
        {"id": 1, "choices": {"label": list("ABCD")}, "answerKey": "B"},
        {"id": 2, "choices": {"label": list("1234")}, "answerKey": "2"},
    ]

    def responses(answers):
        return {
            "total": 2,
            "correct": answers.count("B"),
            "items": [
                {
                    "id": i,
                    "gold": "B",
                    "choice": a,
                    "logits": [int(a == s) for s in "ABCD"],
                }
                for i, a in enumerate(answers, 1)
            ],
        }

    data = {"t3": responses("AB"), "fixed": responses("AA"), "rotated": responses("BB")}
    metrics = summary(rows, data)
    assert metrics["rotated"]["correct"] == 2
    assert metrics["rotated"]["teacher_agreement"] == 1
    assert metrics["rotated"]["paired_vs_fixed"]["net"] == 2
    assert metrics["rotated"]["option_kl"] > metrics["t3"]["option_kl"] == 0
    data["fixed"]["items"].reverse()
    with pytest.raises(ValueError, match="mismatch|alignment"):
        summary(rows, data)


def test_message_masks_restore_ungated_values_exactly(locations):
    select = importlib.import_module("teacher_message_check").select_tokens
    source = torch.arange(30).view(2, 5, 3).to(torch.bfloat16)
    gated = source.float() + 100
    original = gated.clone()
    assert torch.equal(select("bypass", source, gated), source.float())
    decision = select("decision_only", source, gated)
    prefix = select("prefix_only", source, gated)
    assert torch.equal(decision[:, :-1], source[:, :-1])
    assert torch.equal(decision[:, -1], gated[:, -1])
    assert torch.equal(prefix[:, :-1], gated[:, :-1])
    assert torch.equal(prefix[:, -1], source[:, -1])
    assert torch.equal(gated, original)
    for tag, bounds in [("decision_only", (4, 5)), ("prefix_only", (0, 4))]:
        assert torch.equal(select(bounds, source, gated), select(tag, source, gated))
    expected = source.float()
    expected[:, 1:3] = original[:, 1:3]
    assert torch.equal(select((1, 3), source, gated), expected)
    with pytest.raises(ValueError, match="invalid token interval"):
        select((1, 6), source, gated)
    with pytest.raises(ValueError, match="gate intervention"):
        select("none", source, gated)


def test_message_regions_partition_prompt(locations):
    regions = importlib.import_module("teacher_message_check").region_masks
    parts = regions((33, 50, 88), 93)
    assert parts["question"] == (33, 50)
    assert parts["options"] == (50, 88)
    assert parts["trailer"] == (88, 93)
    assert parts["content"] == (33, 88)
    assert parts["prefix_only"] == (0, 92)
    assert parts["decision_only"] == (92, 93)


def test_intervention_cleans_up_after_failure(locations):
    check = importlib.import_module("teacher_message_check")
    layer = torch.nn.Identity()
    for name in check.GATES:
        setattr(layer, name, torch.nn.Identity())
    model = SimpleNamespace(layers=[torch.nn.Identity() for _ in range(6)] + [layer])
    with (
        pytest.raises(RuntimeError, match="simulated"),
        check.at_receivers(model, "decision_only") as (layers, gates),
    ):
        x = torch.ones(1, 3, 2)
        layer(layer.q_message_gate(x))
        assert layers[layer] == gates[layer.q_message_gate] == 1
        raise RuntimeError("simulated")
    layer(layer.q_message_gate(x))
    assert layers[layer] == gates[layer.q_message_gate] == 1
