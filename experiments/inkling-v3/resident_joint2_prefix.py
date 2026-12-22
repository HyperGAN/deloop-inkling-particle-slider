"""Reuse native six-layer prefix outputs for repeatable serial evaluations on one GPU."""

from hashlib import sha256
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import torch
from activation_prefix import FrozenPrefix
from compare_joint2_v20 import require
from inkling2_sliders import paired_runtime as host
from run_empf import MODEL, guard, read
from run_reasoning_screen import digest, frozen_json
from safetensors import safe_open

from deloop_inkling.native_inkling import BAND, MASTER, save, set_passes


def tokens_sha(ids):
    return sha256(
        torch.as_tensor(ids, dtype=torch.long, device="cpu").numpy().tobytes()
    ).hexdigest()


class EntryFound(Exception):
    pass


@torch.no_grad()
def prelude(model, ids):
    found = []

    def before(_module, args):
        hidden, blocks = args
        require(
            blocks.shape[:-1] == (*ids.shape, 1) and hidden.shape == (*ids.shape, 2304),
            "unexpected band entry",
        )
        found.append(hidden.detach().clone().contiguous())
        raise EntryFound

    set_passes(model, 1)
    with model.model.layers[BAND.start].register_forward_pre_hook(before):
        try:
            model(input_ids=ids, use_cache=False, logits_to_keep=1)
        except EntryFound:
            pass
    require(len(found) == 1, "failed to capture the native prefix")
    return found[0]


class Runtime(SimpleNamespace):
    def tensor(self, ids):
        return torch.tensor([ids], device=self.device, dtype=torch.long)

    def release_prefix(self, entries):
        prefix = FrozenPrefix(self, entries)
        prefix.enter()
        prefix.keep_training_prefix_only()
        self.frozen_prefix_layers = tuple(range(BAND.start))
        return prefix

    def load_experts(self, indices):
        with safe_open(MODEL / host.SHARD, framework="pt", device="cpu") as shard:
            for i in indices:
                guard(self.device)
                layer = self.model.model.layers[i]
                require(i not in self.loaded, "experts already loaded")
                layer.mlp.experts.load_packed(
                    shard,
                    f"model.llm.layers.{i}.mlp.experts",
                    self.device,
                    resident=True,
                )
                self.loaded.add(i)
        require(
            all(
                t.device == self.device
                for t in (*self.model.parameters(), *self.model.buffers())
            ),
            "non-GPU model tensor",
        )
        self.model.eval().requires_grad_(False)
        guard(self.device)


def dense(cap_gib):
    device = torch.device("cuda:0")
    guard(device)
    identity = host.verify_snapshot(MODEL)
    require(identity["files"][host.SHARD] == MASTER, "wrong verified model")
    guard(device)
    free, total = torch.cuda.mem_get_info(device)
    torch.cuda.set_per_process_memory_fraction(
        min(cap_gib * 2**30, free - 5 * 2**30) / total, device
    )
    config = host.Inkling2LoopTextConfig.from_dict(
        read(MODEL / "config.json")["text_config"]
    )
    generation = read(MODEL / "generation_config.json")
    config.pad_token_id = generation["pad_token_id"]
    config.eos_token_id = generation["eos_token_id"]
    require(
        (config.num_hidden_layers, config.hidden_size, config.loop_num_passes)
        == (24, 2304, 3),
        "unexpected model",
    )
    with safe_open(MODEL / host.SHARD, framework="pt", device="cpu") as shard:
        keys = shard.keys()
        weights = {
            k: shard.get_tensor(k)
            for k in keys
            if k.startswith("model.llm.") and not host.EXPERT_PREFIX.match(k)
        }
        model, report = host.Inkling2PackedText.from_pretrained(
            None,
            config=config,
            state_dict=weights,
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
            "dense weights changed",
        )
        del weights
    model.eval().requires_grad_(False)
    return Runtime(
        identity=identity,
        path=MODEL,
        device=device,
        model=model,
        storage="resident",
        tokenizer=host.AutoTokenizer.from_pretrained(MODEL, local_files_only=True),
        loaded=set(),
    )


def load_entry(path, ids):
    rec = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    require(
        torch.equal(rec["ids"], ids.cpu())
        and rec["master"] == MASTER
        and rec["hidden"].dtype == torch.bfloat16
        and rec["hidden"].shape == (*ids.shape, 2304)
        and rec["hidden"].is_contiguous(),
        "wrong prefix",
    )
    return rec["hidden"]


@torch.no_grad()
def collect(rt, folder, inputs):
    """Run 0..5 once per prompt. Never read or cache a teacher feature or label."""
    folder.mkdir(parents=True, exist_ok=True)
    keys = [tokens_sha(ids) for ids in inputs]
    require(
        len(set(keys)) == len(inputs) and all(ids.shape[0] == 1 for ids in inputs),
        "expected distinct serial prompts",
    )
    frozen_json(
        folder / "plan.json",
        {
            "master": MASTER,
            "tokens": keys,
            "layer": 5,
            "depth": 1,
            "use_cache": False,
            "storage": "bfloat16, exact native layer 5 exit",
            "source": digest(Path(__file__)),
            "updates": 0,
        },
    )
    if not (folder / "manifest.json").exists():
        rt.load_experts(range(BAND.start))
        for key, ids in zip(keys, inputs, strict=True):
            guard(rt.device)
            path = folder / f"{key}.pt"
            if not path.exists():
                x = prelude(rt.model, ids.to(rt.device))
                save(path, {"ids": ids.cpu(), "hidden": x.cpu(), "master": MASTER})
            load_entry(path, ids)
        controls = sorted({0, len(inputs) // 2, len(inputs) - 1})
        for j in controls:
            guard(rt.device)
            require(
                torch.equal(
                    prelude(rt.model, inputs[j].to(rt.device)).cpu(),
                    load_entry(folder / f"{keys[j]}.pt", inputs[j]),
                ),
                "prefix replay changed",
            )
        frozen_json(
            folder / "manifest.json",
            {
                "sha256": {key: digest(folder / f"{key}.pt") for key in keys},
                "controls": controls,
                "plan": digest(folder / "plan.json"),
            },
        )
    manifest = read(folder / "manifest.json")
    require(
        manifest["plan"] == digest(folder / "plan.json")
        and manifest["sha256"] == {k: digest(folder / f"{k}.pt") for k in keys},
        "prefix cache changed",
    )
    return {
        tuple(ids[0].tolist()): load_entry(folder / f"{key}.pt", ids)
        for key, ids in zip(keys, inputs, strict=True)
    }


@torch.no_grad()
def open_panel(rows, folder, *, only_prefix=False):
    from search_checkpoint_alpha import encoded

    start = perf_counter()
    rt = dense(10 if only_prefix else 21)
    inputs = encoded(rt, rows)
    entries = collect(rt, folder, [item[2] for item in inputs])
    print(
        "Verified",
        len(rows),
        "prefix records in",
        round(perf_counter() - start, 2),
        "s including model verification",
        flush=True,
    )
    if only_prefix:
        return None, None
    rt.release_prefix(entries)
    rt.load_experts(range(BAND.start, 24))
    print(
        "Verified on-GPU suffix",
        round(torch.cuda.memory_allocated(rt.device) / 2**30, 3),
        "GiB",
        flush=True,
    )
    return rt, inputs
