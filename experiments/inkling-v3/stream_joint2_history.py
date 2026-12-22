"""Keep only one training record resident while capturing the missing history."""

import fcntl
from pathlib import Path

import cache_joint2_history as cache
import run_joint2_diversity as data
import torch
from activation_prefix import FrozenPrefix
from cache_joint2_history import ROOT, STORE, load_record
from compare_joint2_v20 import require
from run_anima_joint2 import MEMORY_CACHE, SOURCE
from run_empf import guard, read
from run_reasoning_screen import digest, frozen_json

from deloop_inkling.native_inkling import save


def original(i):
    rec = torch.load(
        SOURCE / f"data/native-pairs/{i:03}.pt",
        map_location="cpu",
        mmap=True,
        weights_only=True,
    )
    old = torch.load(
        MEMORY_CACHE / f"data/memories/{i:03}.pt",
        map_location="cpu",
        mmap=True,
        weights_only=True,
    )
    n = len(rec["ids"])
    require(
        old["id"] == rec["question_id"]
        and old["tokens"] == n
        and old["layer17"].shape == (n, 2304),
        "wrong stored exit",
    )
    rec["loop_memory"] = old["layer17"]
    return rec


def record(i, table, questions):
    r = (
        original(i)
        if i < data.N
        else data.compact(data.load_pair(i), questions[i], table, i)
    )
    n = len(r["ids"])
    require(
        questions[i]["id"] == r["question_id"] == table["ids"][i]
        and n == table["bounds"][i][-1]
        and r["entry"][0].shape == (1, n, 2304)
        and r["entry"][1].shape[:3] == (1, n, 1),
        "wrong prompt or prefix",
    )
    return r


def verify_inputs(plan):
    original_sha = read(SOURCE / "data/native-pairs/complete.json")["corpus_sha256"]
    extra = read(data.DATA / "complete.json")
    require(
        digest(SOURCE / "data/teacher-prompts.json")
        == original_sha
        == plan["original_corpus_sha256"]
        and digest(MEMORY_CACHE / "data/complete.json")
        == plan["memory_manifest_sha256"]
        and extra["sha256"] == data.checksums()
        and extra["locations"] == plan["position_table"]
        and extra["pool"] == plan["corpus_sha256"],
        "changed pairs",
    )
    return read(data.DATA / "teacher-prompts.json")["train"]


@torch.no_grad()
def collect():
    plan, table = cache.stage()
    questions = verify_inputs(plan)
    frozen_json(
        ROOT / "streaming.json",
        {
            "plan": digest(ROOT / "cache-plan.json"),
            "source": digest(Path(__file__)),
            "change": "Use memory-mapped frozen training records one at a time. Preserve the native band, selection, existing captures, guards and per-row checks.",
            "training_updates": 0,
        },
    )
    rt = cache.band_runtime()
    prefix = FrozenPrefix(rt, {})
    prefix.enter()
    prefix.keep_training_prefix_only()
    guard(rt.device)
    print(
        "Verified streamed prefix runtime",
        round(torch.cuda.memory_allocated(rt.device) / 2**30, 3),
        "GiB",
        flush=True,
    )
    for i in range(len(questions)):
        guard(rt.device)
        row = record(i, table, questions)
        path = STORE / f"{i}.pt"
        if not path.exists():
            prefix.entries[tuple(row["ids"])] = row["entry"][0]
            try:
                save(path, cache.extract(rt, row, data.sites(table, i)))
            finally:
                prefix.entries.clear()
        cache.verify_row(load_record(i), row, table, i)
        del row
        if (i + 1) % 224 == 0:
            print("Verified previous-pass memory", i + 1, flush=True)
    guard(rt.device)
    all_hist = torch.cat([load_record(i)["history"] for i in range(896)]).to(
        rt.device, torch.float64
    )
    x = torch.nn.functional.normalize(all_hist, dim=1)
    eigen, dirs = torch.linalg.eigh(x.T @ x)
    basis = dirs[:, -128:].flip(1).float().contiguous()
    require(
        torch.isfinite(basis).all()
        and torch.allclose(
            basis.T @ basis, torch.eye(128, device=rt.device), atol=1e-5
        ),
        "invalid training span",
    )
    out = ROOT / "history-basis.pt"
    if not out.exists():
        save(out, {"basis": basis.cpu()})
    else:
        old = torch.load(out, weights_only=True, map_location=rt.device)["basis"]
        require(torch.equal(old, basis), "PCA recomputation changed")
    frozen_json(
        ROOT / "complete.json",
        {
            "source": digest(ROOT / "cache-plan.json"),
            "basis": digest(out),
            "sites": x.size(0),
            "captured_energy": (eigen[-128:].sum() / eigen.sum()).item(),
            "rows": [digest(STORE / f"{i}.pt") for i in range(896)],
            "peak_gib": torch.cuda.max_memory_allocated(rt.device) / 2**30,
        },
    )
    print("Verified train-only history directions", x.shape, flush=True)


if __name__ == "__main__":
    with (ROOT.parent / f".{ROOT.name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        collect()
