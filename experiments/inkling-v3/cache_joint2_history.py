"""Capture the missing layer-11 history with only the loop experts resident on CUDA."""

import argparse
import fcntl
from pathlib import Path
from types import SimpleNamespace

import run_joint2_diversity as data
import torch
from activation_prefix import prepare_prefix
from capture_native_values import AfterBand, at_suffix
from compare_joint2_v20 import require
from inkling2_sliders import paired_runtime as host
from reasoning_teacher import records_from_cache
from run_anima_joint2 import MEMORY_CACHE, SOURCE, attach_memories
from run_empf import MODEL, guard, read
from run_reasoning_screen import digest, frozen_json
from safetensors import safe_open

from deloop_inkling.native_inkling import BAND, MASTER, capture, save, set_passes

ROOT = data.ROOT.with_name("inkling-joint2-v21-history11-data896-896")
STORE = ROOT / "layer11"
W = 2304


def stage():
    for folder in (ROOT, ROOT / "proof", STORE, ROOT / "source"):
        folder.mkdir(exist_ok=True)
    plan, table = data.protocol()
    require(
        plan == read(data.ROOT / "plan.json")
        and table == read(data.ROOT / "positions.json")
        and plan["parent"] == "rotated",
        "wrong data control",
    )
    frozen_json(
        ROOT / "cache-plan.json",
        {
            "master": MASTER,
            "teacher_memory": "pass 2 block 11, available to block 6 at the start of pass 3",
            "examples": 896,
            "corpus": plan["corpus_sha256"],
            "position_table": plan["position_table"],
            "site_selection": "Only the sites used in the two balanced visits of the 896-question rotation run.",
            "proof": "Compare T2 block 17 with the previous verified T3 controller input on every stored site. Cross-check block 11 against the actual controller on full native prompts before fitting.",
            "basis": "Leading 128 uncentered directions of normalized layer 11 on the selected training sites. CUDA float64 eigenvectors cast to float32.",
            "source": digest(Path(__file__)),
            "optimizer_updates": 0,
        },
    )
    return plan, table


def band_runtime():
    device = torch.device("cuda:0")
    identity = host.verify_snapshot(MODEL)
    require(identity["files"][host.SHARD] == MASTER, "wrong master")
    guard(device)
    free, total = torch.cuda.mem_get_info(device)
    torch.cuda.set_per_process_memory_fraction(
        min(12 * 2**30, free - 5 * 2**30) / total, device
    )
    cfg = host.Inkling2LoopTextConfig.from_dict(
        read(MODEL / "config.json")["text_config"]
    )
    cfg.pad_token_id = read(MODEL / "generation_config.json")["pad_token_id"]
    require(
        (cfg.num_hidden_layers, cfg.hidden_size, cfg.loop_num_passes) == (24, W, 3),
        "wrong model",
    )
    with safe_open(MODEL / host.SHARD, framework="pt", device="cpu") as shard:
        names = shard.keys()
        dense = {
            k: shard.get_tensor(k)
            for k in names
            if k.startswith("model.llm.") and not host.EXPERT_PREFIX.match(k)
        }
        model, report = host.Inkling2PackedText.from_pretrained(
            None,
            config=cfg,
            state_dict=dense,
            dtype=torch.bfloat16,
            device_map={"": str(device)},
            attn_implementation="eager",
            output_loading_info=True,
        )
        require(
            not any(
                report.get(k)
                for k in (
                    "missing_keys",
                    "unexpected_keys",
                    "mismatched_keys",
                    "error_msgs",
                )
            ),
            "inexact dense weight load",
        )
        del dense
        for i in BAND:
            guard(device)
            model.model.layers[i].mlp.experts.load_packed(
                shard, f"model.llm.layers.{i}.mlp.experts", device, resident=True
            )
    require(
        all(t.device == device for t in (*model.parameters(), *model.buffers())),
        "a model tensor is not on GPU",
    )
    model.eval().requires_grad_(False)
    return SimpleNamespace(model=model, device=device)


def load_record(i):
    return torch.load(STORE / f"{i}.pt", map_location="cpu", weights_only=True)


def verify_row(rec, record, table, i):
    visible = data.sites(table, i)
    require(
        rec["id"] == table["ids"][i] == record["question_id"]
        and rec["locations"] == visible
        and rec["history"].shape == (len(visible), W)
        and torch.equal(rec["exit"], record["loop_memory"][visible]),
        "mismatched frozen sites",
    )


def extract(rt, record, sites):
    ids = torch.tensor([record["ids"]], device=rt.device)
    set_passes(rt.model, 2)
    with (
        capture(rt.model) as (states, counts),
        rt.model.model.layers[18].register_forward_pre_hook(at_suffix),
    ):
        try:
            rt.model(input_ids=ids, use_cache=False, logits_to_keep=1)
        except AfterBand:
            pass
        else:
            raise ValueError("suffix unexpectedly ran")
    require(counts == dict.fromkeys(BAND, 2), "wrong teacher depth")
    return {
        "id": record["question_id"],
        "locations": sites,
        "history": states[11][0, sites].cpu(),
        "exit": states[17][0, sites].cpu(),
    }


@torch.no_grad()
def run(plan, table, limit):
    rt = band_runtime()
    records, sha = records_from_cache(SOURCE)
    require(sha == plan["original_corpus_sha256"], "old frozen set mismatch")
    original = records[:448]
    attach_memories(MEMORY_CACHE, original)
    base = SimpleNamespace(rows=SimpleNamespace(records=original))
    pairs = data.assemble(rt, base, table, plan, checking=False)
    rows = pairs.rows.records
    prefix = prepare_prefix(rt, rows, [])
    prefix.enter()
    prefix.keep_training_prefix_only()
    guard(rt.device)
    print(
        "Verified band-only runtime",
        round(torch.cuda.memory_allocated(rt.device) / 2**30, 3),
        "GiB",
        flush=True,
    )
    for i, r in enumerate(rows[:limit]):
        path = STORE / f"{i}.pt"
        if not path.exists():
            guard(rt.device)
            save(path, extract(rt, r, data.sites(table, i)))
        rec = load_record(i)
        verify_row(rec, r, table, i)
        if (i + 1) % 224 == 0:
            print("Verified previous-pass memory", i + 1, flush=True)
    if limit < 896:
        print("Verified first", limit, "teacher histories", flush=True)
        return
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("stage", "qualify", "cache"))
    args = parser.parse_args()
    with (ROOT.parent / f".{ROOT.name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan, table = stage()
        if args.phase != "stage":
            run(plan, table, 2 if args.phase == "qualify" else 896)
