"""Screen matched ParticleGAN rates, then continue only the accepted winner to 6,000."""

import argparse
import fcntl
import hashlib
import os
from pathlib import Path
from statistics import median

import run_empf as runner
from empf_band import prepare_band
from empf_rates import factors

from deloop_inkling.latent_selection import select_rate
from deloop_inkling.native_inkling import write_json

SEED = 18
SCREEN = 112
BUDGET = 6000
TIERS = (
    ("stock", "g0p73_c0p61_b1p37", "g1p21_c0p83_b0p69"),
    ("g0p43_c0p33_b0p57", "g0p31_c0p19_b0p23"),
)
ACCEPT = "Endpoint and median of updates 85–112 both improve on plain T1 mean held-out latent MSE."


def train_arm(rt, data, root, arm, budget):
    if budget > SCREEN:
        policy = runner.read(root / "HOLD_LONG_RUN.json")
        if arm != policy["selected_arm"] or budget > policy["selected_max_updates"]:
            raise ValueError("only the selected candidate may pass 112")
    directory = root / arm
    directory.mkdir(exist_ok=True)
    if (directory / f"verification-{budget}.json").exists():
        return
    with (directory / ".training.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        runner.train(
            rt, data, arm, budget, SEED, per_update=True, schedule_steps=BUDGET
        )


def select(root, arms):
    board = select_rate(root, arms)
    off = runner.read(root / "fidelity-off.json")["mean_band_mse"]
    for row in board["rows"]:
        if "mean_band_mse" not in row:
            continue
        frames = root / row["arm"] / "frames"
        recent = [
            runner.read(frames / f"{n}.json")["metrics"]["mean_band_mse"]
            for n in range(85, 113)
        ]
        row["last_quarter_median"] = median(recent)
        row["acceptable"] = row["mean_band_mse"] < off and median(recent) < off
    eligible = [row for row in board["rows"] if row.get("acceptable")]
    board.update(
        off=off,
        acceptance_rule=ACCEPT,
        winner=min(eligible, key=lambda r: r["mean_band_mse"])["arm"]
        if eligible
        else None,
    )
    return board


def run(root):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        raise ValueError("use GPU 0 only")
    runner.OUT = root
    original = runner.read(runner.PROMPTS)
    runner.PROMPTS = root / "data" / "prompts-448.json"
    split = runner.read(runner.PROMPTS)
    corpus_hash = hashlib.sha256(runner.PROMPTS.read_bytes()).hexdigest()
    if (
        len(set(split["train"])) != 448
        or len(split["train"]) != 448
        or split["train"][:56] != original["train"]
        or any(split[k] != v for k, v in original.items() if k != "train")
        or set(split["train"]) & set(split["heldout"])
        or corpus_hash != runner.read(root / "data/corpus.json")["prompts_sha256"]
    ):
        raise ValueError("invalid expanded split")
    protocol = dict(
        seed=SEED,
        search_tiers=[list(x) for x in TIERS],
        screen=SCREEN,
        budget=BUDGET,
        schedule_steps=BUDGET,
        train_rows=448,
        heldout=16,
        prompt_sha256=corpus_hash,
        selector="lowest strength-one endpoint mean held-out latent MSE among eligible candidates",
        acceptance=ACCEPT,
        model_sha256=runner.MASTER,
        device=0,
        objective="Inkling ParticleGAN EMPF adversarial objective and public particle prior",
        measurement_interval=1,
        checkpoint_reply_interval=200,
    )
    path = root / "protocol.json"
    if path.exists() and runner.read(path) != protocol:
        raise ValueError("campaign protocol changed")
    write_json(path, protocol)
    policy = root / "HOLD_LONG_RUN.json"
    if not policy.exists():
        write_json(policy, dict(max_updates=SCREEN, device=0))
    rt = runner.runtime()
    print(
        "Verified master SHA-256; capturing 448 prompt-paired training targets.",
        flush=True,
    )
    data = prepare_band(rt, split["train"])
    print(f"Captured {len(data.entries)} unique prompt pairs.", flush=True)
    selected = root / "owner-selection.json"
    if not selected.exists():
        arms = []
        for tier in TIERS:
            for arm in tier:
                train_arm(rt, data, root, arm, SCREEN)
                arms.append(arm)
            board = select(root, arms)
            write_json(root / "screen-leaderboard.json", board)
            if board["winner"]:
                break
        if not board["winner"]:
            raise RuntimeError("no rate met the predeclared latent criterion")
        arm = board["winner"]
        g, d, b = factors(arm)
        write_json(
            selected,
            dict(
                **board,
                seed=SEED,
                budget=BUDGET,
                device=0,
                measurement_interval=1,
                generator_lr=0.012 * g,
                critic_lr=0.018 * d,
                bank_lr=0.030 * b,
                run_id="inkling-paired-448-6000-seed18",
                name="Inkling · 448 prompts · 6,000 updates · seed 18",
            ),
        )
    arm = runner.read(selected)["winner"]
    write_json(
        policy,
        dict(
            max_updates=SCREEN, device=0, selected_arm=arm, selected_max_updates=BUDGET
        ),
    )
    train_arm(rt, data, root, arm, BUDGET)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    with (args.root / ".campaign.lock").open("a") as ledger:
        fcntl.flock(ledger, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.root)
