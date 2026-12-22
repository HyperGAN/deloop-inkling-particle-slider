"""Test whether learning both controller inputs helps on the same 896-prompt stream."""

import argparse
import fcntl
import json
from contextlib import ExitStack
from dataclasses import replace
from itertools import pairwise
from pathlib import Path
from statistics import median

import cache_joint2_history as cache
import compact_joint2_training as compact
import joint2_expert_groups as groups
import joint2_history_game as history
import run_empf as runner
import run_joint2_diversity as data
import screen_joint2_combined as fast
import torch
import verify_joint2_history as verifier
from compare_joint2_content import replay_full
from compare_joint2_diversity import audit_trace, verify_packets
from compare_joint2_long import history as checked_frames
from compare_joint2_rotation import read_packet
from compare_joint2_v20 import require
from continue_memory_screen import verified_raw
from extend_joint2 import ARM, END
from joint2_content import table_hash
from joint2_diversity import SelectedStates
from run_anima_joint2 import BUDGET, SCREEN, SEED, prepare
from run_empf import read
from run_reasoning_screen import digest, frozen_json, measure

from deloop_inkling import history_joint2 as dual
from deloop_inkling import native_inkling

ROOT = cache.ROOT
FOLDER = ROOT / ARM
CONTROL = data.ROOT / ARM
VERIFY = ROOT / "proof/qualification.json"
BASIS = ROOT / "history-basis.pt"
CACHE = ROOT / "complete.json"
METHOD = fast.metrics.DEST / "timed-telemetry.json"


def stage():
    plan, table = cache.stage()
    receipt = read(CACHE)
    require(
        receipt["source"] == digest(ROOT / "cache-plan.json")
        and digest(BASIS) == receipt["basis"]
        and receipt["sites"] == sum(len(data.sites(table, i)) for i in range(896))
        and len(receipt["rows"]) == 896
        and plan["base_sha256"] == native_inkling.MASTER
        and (ROOT / "proof/master.sha256").read_text().split()[0]
        == native_inkling.MASTER
        and (
            not (data.CONFIRM / "frozen.json").exists() or (ROOT / "plan.json").exists()
        ),
        "stale history records, missing master verification or confirmation started",
    )
    metrics = read(METHOD)
    require(
        metrics["no_rng_draws"]
        and metrics["optimizer_updates"] == 0
        and metrics["source"] == digest(Path(fast.metrics.__file__)),
        "unaudited batched measurements",
    )
    proof = fast.metrics.DEST / "experts/results.json"
    audit = read(proof)
    probe = read(proof.with_name("plan.json"))
    require(
        audit["exact"]
        and audit["source"] == digest(proof.with_name("plan.json"))
        and probe["implementation"] == digest(Path(groups.__file__))
        and probe["raw"] == digest(verified_raw(CONTROL, 896))
        and all(r["backward"]["gradients"] == 260 for r in audit["results"])
        and len(audit["results"]) == 5,
        "unverified expert grouping",
    )
    variant = {
        **plan,
        "parent_plan": digest(data.ROOT / "plan.json"),
        "control": "data896",
        "change": "Retain the layer-17 memory head and add a layer-11 readout from the same rank-16 route. Supply both to the native controller. Append four predicted and paired layer-11 states to Joint2.",
        "primary": "One pass, strength 1.0, latest RAW. Compare 439 development answers to data896 at the same step. No answer keys enter training.",
        "decision": "Screen at 112 with the same 6000-step schedule. A strict improvement in correct answers versus data896 at 112 qualifies for exact continuation to 896. Otherwise retain the control.",
        "response_binding": dual.FAMILY,
        "formulation": dual.geometry(),
        "sites": history.SITES,
        "additional_trainables": dual.HEAD * 16,
        "history_cache": digest(CACHE),
        "capture_receipts": {
            p.name: digest(p)
            for p in (ROOT / "streaming.json", ROOT / "narrow.json")
            if p.exists()
        },
        "stage_1": SCREEN,
        "stage_2_if_selected": END,
        "telemetry_qualification": digest(METHOD),
        "expert_activation_proof": digest(proof),
        "expert_activation": "Combine only independent pointwise SwiGLUs in each native eight-expert group on layers 6 through 17. Preserve every matrix shape and the order of summation. Require identical forward, backward and PG gradient checks.",
        "readouts": "Serial at every saved RAW and bypass. Batched 16-prompt diagnostics on other iterations. No diagnostic gradients, stopping or ranking.",
        "history_sources": {
            p.name: digest(p)
            for p in (
                Path(__file__),
                Path(dual.__file__),
                Path(dual.__file__).with_name("train.py"),
                Path(history.__file__),
                Path(groups.__file__),
                Path(cache.__file__),
                Path(verifier.__file__),
                Path(fast.__file__),
                Path(native_inkling.__file__),
                Path(runner.__file__),
                Path(compact.__file__),
                Path(compact.stream.__file__),
                Path(compact.prefix.__file__),
                Path(compact.prefix.original.__file__),
                Path(compact.__file__).with_name("narrow_joint2_targets.py"),
            )
        },
    }
    frozen_json(ROOT / "plan.json", variant)
    frozen_json(ROOT / "positions.json", table)
    for tag, budget in (("-screen", SCREEN), ("", END)):
        frozen_json(
            ROOT / f"graph{tag}.json",
            {
                "winner": ARM,
                "run_id": ROOT.name + tag,
                "name": f"Inkling · v21 · two memories · {budget} steps",
                "budget": budget,
                "seed": SEED,
                "measurement_interval": 1,
            },
        )
    return variant, table


def paired(rt, base, table, *, checking=False):
    rows = base.rows
    indices = [0, 448] if checking else list(range(896))
    packets = read(CACHE)["rows"]
    records = []
    for i, record in zip(indices, rows.records, strict=True):
        require(
            digest(cache.STORE / f"{i}.pt") == packets[i], "training history changed"
        )
        extra = cache.load_record(i)
        cache.verify_row(extra, record, table, i)
        records.append(
            {
                **record,
                "history11": SelectedStates(extra["locations"], extra["history"]),
            }
        )
    if checking:
        table = {
            **table,
            **{k: [table[k][i] for i in indices] for k in ("tables", "ids", "bounds")},
        }
        table["sha256"] = table_hash(table["tables"])
    corpus = history.HistoryCorpus(
        records,
        rows.digest,
        rows.memory_sha,
        rt,
        table,
        history_sha=digest(CACHE),
        checking=checking,
    )
    require(
        rows.tables == corpus.tables and rows.position_policy == corpus.position_policy,
        "changed positions",
    )
    return replace(base, rows=corpus)


def factory(original):
    return history.make_factory(
        original, torch.load(BASIS, map_location="cpu", weights_only=True)["basis"]
    )


def qualify():
    plan, table = stage()
    parent = read(data.ROOT / "plan.json")
    rt, original, _, old = prepare(
        data.parent_plan(parent), checking=True, storage="resident"
    )
    control = data.assemble(rt, original, table, parent, checking=True)
    ds = paired(rt, control, table, checking=True)
    result = verifier.verify(rt, ds, factory(old), old, control)
    require(
        result["added_parameters"] == plan["additional_trainables"]
        and result["response_width"] == 56 * 2304
        and result["condition_width"] == 112 * 2304,
        "unexpected history dimensions",
    )
    frozen_json(
        VERIFY,
        {
            "verification": result,
            "plan": digest(ROOT / "plan.json"),
            "table_sha256": table["sha256"],
        },
    )
    print("Verified native two-memory identity and gradients", result, flush=True)


def setup(plan, table):
    receipt = read(VERIFY)
    require(
        receipt["plan"] == digest(ROOT / "plan.json")
        and plan["history_cache"] == digest(CACHE)
        and receipt["verification"]["optimizer_updates"] == 0
        and receipt["verification"]["grouped_pg_gradients_exact"]
        and receipt["verification"]["fresh_identity"]
        and receipt["verification"]["zero_bypass"]
        and not receipt["verification"]["direct_logits_pending"]
        and receipt["table_sha256"] == table["sha256"],
        "unaudited history binding",
    )
    rt, control, probes, old = compact.matched(read(data.ROOT / "plan.json"), table)
    rt.identity["expert_activation"] = plan["expert_activation_proof"]
    return rt, paired(rt, control, table), probes, factory(old)


class Readout(fast.LiveReadout):
    def __init__(self):
        super().__init__()
        self.scopes = ExitStack()

    def setup(self, plan, table):
        rt, ds, probes, make = setup(plan, table)
        self.scopes.enter_context(groups.grouped(rt.model.model))

        def start(*args, **kwargs):
            native, game = make(*args, **kwargs)
            self.game = game
            self.slider = native.slider
            return native, game

        return rt, ds, probes, start


def screen_proof(table):
    raw = verified_raw(FOLDER, SCREEN)
    packet = read_packet(FOLDER, SCREEN)
    reference = read_packet(CONTROL, SCREEN)
    initial = read(FOLDER / "initial.json")
    boot = read(CONTROL / "initial.json")
    execution = read(FOLDER / "execution.json")
    export = torch.load(raw, weights_only=True, map_location="cpu", mmap=True)
    names = packet["config"]["backend"]["adapter_names"]
    proof = read(FOLDER / f"verification-{SCREEN}.json")
    require(
        packet["completed_steps"] == export["run"]["steps"] == proof["steps"] == SCREEN
        and export["run"]["ema_decay"] is None
        and export["run"]["pg_version"] == "0.19.0"
        and export["run"]["recipe"] == "unified_v21"
        and export["run"]["formulation"] == dual.geometry()
        and packet["config"]["recipe"]["total_steps"] == BUDGET
        and proof["changed_branches"] == 25
        and all(
            proof[k]
            for k in ("base_frozen", "exact_zero", "bank_changed", "critic_changed")
        )
        and len(names) == 260
        and all(
            torch.equal(export["slider"][k], packet["network"][f"weights.{j}"])
            for j, k in enumerate(names)
        )
        and torch.equal(export["slider"]["particles"], packet["prior"]["z"])
        and json.loads(json.dumps(packet["inkling_frame"]))
        == read(FOLDER / f"frames/{SCREEN}.json")
        and initial["critic"] == boot["critic"]
        and initial["slider"] != boot["slider"]
        and execution
        == {**read(CONTROL / "execution.json"), "critic_architecture": "HistoryCritic"}
        and read(ROOT / "fidelity-off.json") == read(data.ROOT / "fidelity-off.json"),
        "unmatched screen, initialization or training state",
    )
    streams = {}
    for side, n in (("g", 260), ("d", 6)):
        states = packet[f"opt_{side}"]["state"]
        require(
            torch.equal(packet["row_orders"][side], reference["row_orders"][side])
            and torch.equal(packet["exposures"][side], reference["exposures"][side])
            and len(states) == n
            and all(int(v["step"]) == SCREEN for v in states.values()),
            "mismatched prompt order or optimizer step",
        )
        streams[side] = torch.equal(
            packet["streams"][side + "_noise"], reference["streams"][side + "_noise"]
        )
    times = []
    for step in range(1, SCREEN + 1):
        frame = read(FOLDER / f"frames/{step}.json")
        output = frame["metrics"]
        require(
            frame["step"] == step
            and frame["prompts"] == 16
            and output.get("diagnostic_batch_size", 1)
            == (1 if fast.serial_step(step) else 16)
            and frame["position_draws"]
            == read(CONTROL / f"frames/{step}.json")["position_draws"],
            "mismatched sampling or telemetry",
        )
        if fast.serial_step(step):
            require(
                output == read(FOLDER / f"fidelity-{step}.json")["metrics"],
                "checkpoint not serial",
            )
        else:
            times.append(output["diagnostic_seconds"])
    timing = {}
    split_receipt = ROOT / "split-training" / "timing-112.json"
    for label, folder in (("batched", FOLDER), ("serial", CONTROL)):
        if label == "batched" and split_receipt.exists():
            timing["staged"] = read(split_receipt)
            continue
        stamps = [
            (folder / f"frames/{s}.json").stat().st_mtime_ns
            for s in range(1, SCREEN + 1)
        ]
        dt = [(b - a) / 1e9 for a, b in pairwise(stamps)]
        usable = [
            t for i, t in enumerate(dt, start=2) if not fast.serial_step(i) and i != 75
        ]
        timing[label] = {
            "median_seconds": median(usable),
            "ordinary_steps": len(usable),
            "wall_1_to_112_seconds": sum(dt),
        }
    result = {
        "step": SCREEN,
        "frames": SCREEN,
        "batched": len(times),
        "median_diagnostic_seconds": median(times),
        "timing": timing,
        "raw_sha256": digest(raw),
        "same_noise_state": streams,
        "same_prompts_and_positions": True,
        "table": table["sha256"],
    }
    frozen_json(ROOT / "proof/screen.json", result)
    return result


def check_history(through=END):
    _, table = stage()
    require(through in (224, 448, 672, END), "incorrect milestone")
    screen_proof(table)
    coverage = audit_trace(FOLDER, table, through)
    for step in range(1, through + 1):
        frame = read(FOLDER / f"frames/{step}.json")
        require(
            frame["position_draws"]
            == read(CONTROL / f"frames/{step}.json")["position_draws"]
            and frame["metrics"].get("diagnostic_batch_size", 1)
            == (1 if fast.serial_step(step) else 16),
            "differing schedule",
        )
    packet = torch.load(
        verified_raw(FOLDER, through), map_location="cpu", weights_only=True, mmap=True
    )
    result = {
        "coverage": coverage,
        "parameters": packet["run"]["parameters"],
        "raw_sha256": digest(verified_raw(FOLDER, through)),
    }
    if through == END:
        result.update(
            matched=verify_packets(FOLDER, CONTROL), frames=len(checked_frames(FOLDER))
        )
    frozen_json(ROOT / f"proof/trace-{through}.json", result)
    return result


def train(through):
    plan, table = stage()
    live = Readout()
    require(
        not (FOLDER / f"verification-{through}.json").exists(), "stage already complete"
    )
    with live.scopes, native_inkling.interim_metrics(live):
        if through == END:
            record = screen_proof(table)
            decision = read(ROOT / "proof/decision.json")
            require(
                decision["raw_sha256"] == record["raw_sha256"]
                and decision["promoted"]
                and decision["counts"]["history"] > decision["counts"]["data896"],
                "only a winning screen can continue",
            )
            data.train(plan, table, root=ROOT, setup=live.setup, loader_name="history")
            return
        rt, ds, probes, make = live.setup(plan, table)
        runner.OUT = ROOT
        runner.train(
            rt,
            ds,
            ARM,
            SCREEN,
            SEED,
            per_update=True,
            schedule_steps=BUDGET,
            game_factory=make,
            position_sampler=ds.rows,
            observation_steps=[],
        )
    result = screen_proof(table)
    print("Verified 112-step history screen", result, flush=True)
    measure(
        rt,
        ROOT,
        f"{ARM}-{SCREEN}",
        probes,
        verified_raw(FOLDER, SCREEN),
        loader=dual.load_history_checkpoint,
    )
    print("Verified serial screen replay", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "mode", choices=("stage", "qualify", "screen", "train", "check", "restore")
    )
    cli.add_argument("--through", type=int, default=END)
    args = cli.parse_args()
    with (ROOT.parent / f".{ROOT.name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.mode == "stage":
            stage()
        elif args.mode == "qualify":
            qualify()
        elif args.mode == "check":
            print(
                "Verified",
                screen_proof(stage()[1])
                if args.through == SCREEN
                else check_history(args.through),
                flush=True,
            )
        elif args.mode == "restore":
            rt, ds, _, make = setup(*stage())
            with groups.grouped(rt.model.model):
                replay_full(ROOT, rt, make, lambda: ds)
        else:
            train(SCREEN if args.mode == "screen" else END)
