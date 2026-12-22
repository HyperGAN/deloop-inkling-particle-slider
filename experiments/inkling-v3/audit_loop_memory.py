"""Measure which previous-pass tensors Inkling needs for its native messages."""

import argparse
import fcntl
from pathlib import Path
from statistics import mean

import torch
from experiment_paths import RUN_LOG
from reasoning_cache import centered
from reasoning_message_oracle import ROLES, inject, measure
from run_empf import guard, read, runtime
from run_reasoning_screen import digest

from deloop_inkling.native_inkling import BAND, MASTER, capture, set_passes, write_json


def native(rt, ids, labels, depth):
    inputs = []
    native_messages = {}

    def record(_module, args, output):
        if args[2] == 0:
            inputs.append(args[:2])
        native_messages[BAND[args[2]]] = output

    set_passes(rt.model, depth)
    message_input = rt.model.model.message_input
    with (
        capture(rt.model) as (states, counts),
        message_input.register_forward_hook(record),
    ):
        logits = rt.model(input_ids=ids, use_cache=False, logits_to_keep=1).logits
    if counts != dict.fromkeys(BAND, depth) or len(inputs) != depth - 1:
        raise ValueError("native memory capture changed loop execution")
    return centered(logits, labels), states, inputs[-1], native_messages


def answer_states(captured):
    return torch.stack([captured[i][0, -1] for i in BAND])


def read_memory(rt, previous):
    message_input = rt.model.model.message_input
    return {layer: message_input(*previous, j) for j, layer in enumerate(BAND)}


def decoder_memories(rt, ids, labels, previous):
    return inject(rt, ids, labels, read_memory(rt, previous), ROLES)


def exact_tuple(actual, expected):
    return all(torch.equal(a, b) for a, b in zip(actual, expected, strict=True))


def native_layout(pair, layout):
    formatted = []
    # The sliced residual-history view changes numerics in the native message attention.
    # Copy only the proposed values into the original shape, strides and storage offset.
    for values, template in zip(pair, layout, strict=True):
        if values.shape != template.shape or values.dtype != template.dtype:
            raise ValueError("a proposed memory has the wrong native shape or dtype")
        strides = template.stride()
        offset = template.storage_offset()
        extent = 1 + sum(
            (n - 1) * s for n, s in zip(template.shape, strides, strict=True)
        )
        storage = values.new_empty(offset + extent)
        view = storage.as_strided(template.shape, strides, offset)
        view.copy_(values)
        formatted.append(view)
    return tuple(formatted)


def measure_question(rt, cached):
    ids, labels = rt.tensor(cached["ids"]), cached["labels"]
    one = cached["neutral"].to(rt.device)
    teacher_logits, teacher_states, actual_teacher_memory, teacher_messages = native(
        rt, ids, labels, 3
    )
    reference = (teacher_logits, answer_states(teacher_states))
    if not exact_tuple(
        reference,
        (cached["target_margins"].to(rt.device), cached["target"][-1].to(rt.device)),
    ):
        raise ValueError("the native teacher differs from the frozen probe")

    two_logits, two_states, actual_two_memory, _ = native(rt, ids, labels, 2)
    hidden, blocks, _ = cached["entry"]
    hidden, blocks = hidden.to(rt.device), blocks.to(rt.device)
    if blocks.shape[-2] != 1:
        raise ValueError("expected a single historical residual at loop entry")
    first = native_layout(
        (one[:, BAND.index(11)][None, :, None], one[:, BAND.index(17)][None]),
        actual_two_memory,
    )
    second = native_layout(
        (two_states[11].unsqueeze(-2), two_states[17]), actual_teacher_memory
    )
    if not exact_tuple(first, actual_two_memory) or not exact_tuple(
        second, actual_teacher_memory
    ):
        raise ValueError("expected exactly the previous pass's layer 11 and 17 exits")
    t2 = (two_logits, answer_states(two_states))
    if not exact_tuple(t2, decoder_memories(rt, ids, labels, first)):
        raise ValueError("previous-pass memory failed to replay T2 exactly")
    recomputed = read_memory(rt, second)
    second_replay = inject(rt, ids, labels, recomputed, ROLES)
    if not exact_tuple(reference, second_replay):
        from_captured = inject(rt, ids, labels, teacher_messages, ROLES)
        from_native_layout = read_memory(rt, actual_teacher_memory)
        detail = {
            "question": cached["question_id"],
            "captured_messages_replay_is_exact": exact_tuple(reference, from_captured),
            "max_recomputed_message_delta": max(
                (recomputed[i] - teacher_messages[i]).abs().max().item() for i in BAND
            ),
            "max_native_layout_message_delta": max(
                (from_native_layout[i] - teacher_messages[i]).abs().max().item()
                for i in BAND
            ),
            "max_option_delta": (reference[0] - second_replay[0]).abs().max().item(),
            "max_latent_delta": (reference[1] - second_replay[1]).abs().max().item(),
            "same_teacher_choice": bool(
                reference[0].argmax() == second_replay[0].argmax()
            ),
        }
        raise ValueError(f"previous-pass memory failed to replay T3 exactly: {detail}")

    pre_loop = hidden.unsqueeze(-2)
    alternatives = {
        "loop_entry_both": (pre_loop, hidden),
        "embedding_and_loop_entry": (blocks, hidden),
        "true_layer11_only": (second[0], hidden),
        "true_layer17_only": (pre_loop, second[1]),
    }
    predictions = {
        "plain_t1": (cached["neutral_margins"].to(rt.device), one[-1]),
        "native_t2": t2,
        **{
            name: decoder_memories(
                rt, ids, labels, native_layout(pair, actual_teacher_memory)
            )
            for name, pair in alternatives.items()
        },
        "true_both": second_replay,
    }
    return {name: measure(*value, *reference) for name, value in predictions.items()}


@torch.no_grad()
def run(source, output):
    split_path = source / "data/teacher-prompts.json"
    split = read(split_path)
    cache = source / "data/native-pairs"
    split_hash = digest(split_path)
    if (
        read(cache / "complete.json")["corpus_sha256"] != split_hash
        or len(split["probe"]) != 32
    ):
        raise ValueError("expected the reserved reasoning probes")
    rt = runtime()
    rows = []
    for i, question in enumerate(split["probe"], start=len(split["train"])):
        guard(rt.device)
        cached = torch.load(cache / f"{i:03}.pt", map_location="cpu", weights_only=True)
        if cached["question_id"] != question["id"] or "answerKey" in question:
            raise ValueError("wrong unlabeled probe")
        rows.append({"id": question["id"], "results": measure_question(rt, cached)})
        if len(rows) % 8 == 0:
            print(f"Measured native memories for {len(rows)}/32 questions", flush=True)
    summary = {
        case: {
            "latent_mse": mean(row["results"][case]["mse"] for row in rows),
            "option_kl": mean(row["results"][case]["kl"] for row in rows),
            "agree": sum(row["results"][case]["agree"] for row in rows),
        }
        for case in rows[0]["results"]
    }
    write_json(
        output / "memory-audit.json",
        {
            "weights_sha256": MASTER,
            "corpus_sha256": split_hash,
            "teacher_summary_layers": [11, 17],
            "exact_replays": [2, 3],
            "summary": summary,
            "items": rows,
        },
    )
    labels = {
        "plain_t1": "Plain one pass",
        "native_t2": "Native two passes",
        "loop_entry_both": "Loop-entry hidden state in both memory slots",
        "embedding_and_loop_entry": "Input embedding and loop-entry hidden state",
        "true_layer11_only": "True previous layer 11 state plus loop-entry hidden state",
        "true_layer17_only": "Loop-entry hidden state plus true previous layer 17 state",
        "true_both": "Both true previous-pass states",
    }
    lines = [
        "# What the native Inkling loop reads from its previous pass",
        "",
        "The native controller receives the previous pass’s layer 11 and 17 exits. Rebuilding the native residual-history layout with those two tensors reconstructed all 12 answer-position states and the answer logits of native T2 and T3 bit for bit on all 32 probes.",
        "",
        "| Source for native controller | Mean band MSE to T3 | Answer-option KL to T3 | Teacher choice agreement /32 |",
        "| --- | ---: | ---: | ---: |",
    ]
    for key, row in summary.items():
        lines.append(
            f"| {labels[key]} | {row['latent_mse']:.4f} | {row['option_kl']:.4f} | {row['agree']} |"
        )
    lines.extend(
        [
            "",
            "The two loop-entry controls used only tensors available before the loop. Each intervention ran the loop band once. The true-memory conditions used tensors from native passes as diagnostic controls. The 32 probes have no answer keys and did not enter training.",
            "",
            "[Per-question and layer measurements](memory-audit.json)",
        ]
    )
    report = output / "RESULTS.md"
    pending = report.with_suffix(".tmp")
    pending.write_text("\n".join(lines) + "\n")
    pending.replace(report)
    log = RUN_LOG
    heading = "## Inkling native loop-memory replay"
    with log.open("a+") as journal:
        fcntl.flock(journal, fcntl.LOCK_EX)
        journal.seek(0)
        if heading not in journal.read():
            journal.write(
                f"\n{heading}\n\nLayer 11 and 17 exits exactly recovered the native teacher through the frozen message gates. At one native pass, feeding the loop-entry state in both slots agreed with the teacher on {summary['loop_entry_both']['agree']}/32 probes, with one exact previous-pass exit at a time measured separately. [Replay evidence]({report})\n"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.source, args.output)
