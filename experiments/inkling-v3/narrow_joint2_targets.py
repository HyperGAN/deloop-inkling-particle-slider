"""Cache the two native memory inputs with unused dense suffix weights released."""

import fcntl
from pathlib import Path

import cache_joint2_history as cache
import resident_joint2_prefix as loader
import run_joint2_diversity as data
import stream_joint2_history as stream
import torch
from cache_joint2_history import ROOT, STORE, load_record
from compare_joint2_v20 import require
from run_empf import guard
from run_reasoning_screen import digest, frozen_json
from stream_joint2_history import record
from torch import nn

from deloop_inkling.native_inkling import BAND, save


class Unused(nn.Module):
    def __init__(self, block):
        super().__init__()
        self.attention_type = block.attention_type
        self.is_block_boundary = block.is_block_boundary

    def forward(self, *args, **kwargs):
        raise ValueError("suffix reached during band-only capture")


def runtime():
    rt = loader.dense(12)
    rt.model.lm_head = nn.Identity()
    for j in range(BAND.stop, 24):
        rt.model.model.layers[j] = Unused(rt.model.model.layers[j])
    prefix = rt.release_prefix({})
    rt.load_experts(BAND)
    guard(rt.device)
    print(
        "Verified compact loop runtime",
        round(torch.cuda.memory_allocated(rt.device) / 2**30, 3),
        "GiB",
        flush=True,
    )
    return rt, prefix


@torch.no_grad()
def collect():
    plan, table = cache.stage()
    questions = stream.verify_inputs(plan)
    frozen_json(
        ROOT / "narrow.json",
        {
            "plan": digest(ROOT / "cache-plan.json"),
            "source": digest(Path(__file__)),
            "reuse": digest(Path(stream.__file__)),
            "loader": digest(Path(loader.__file__)),
            "change": "Release unused dense suffix weights and vocabulary readout before loading the 12 loop experts. Preserve the native embedding, layer-5 cache, 12-layer band and two passes.",
            "optimizer_updates": 0,
        },
    )
    rt, prefix = runtime()
    for j in (0, 131):
        guard(rt.device)
        prior = record(j, table, questions)
        prefix.entries[tuple(prior["ids"])] = prior["entry"][0]
        actual = cache.extract(rt, prior, data.sites(table, j))
        prefix.entries.clear()
        cache.verify_row(actual, prior, table, j)
        require(
            torch.equal(load_record(j)["history"], actual["history"]),
            "historical layer 11 changed",
        )
    print("Verified layer-11 replay against the original loader", flush=True)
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
