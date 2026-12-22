"""Write only the tensors used at 0 then 0.75 from the new step-896 RAW.

The file is local and intended solely for the second native traversal. The
original 272-tensor RAW, including both memory predictors, remains untouched.
"""

import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save

from verify_controller_oracle import ROOT, read, sha, verify

RAW_SHA = "90a82959f446f03806a981f920f457fa1e3e5f2507dd9598ba4a622b3674982f"
MASTER = "88e78b0126722a99dcecf26dd7b6cf242860d415f4f74b651e57b18d6abf3b88"
LOCK = "79a3e561d930274685b61a815927a1a3a774410cd8e2037de7fbef95ceaabd9f"
MEMORY = "projections.loop_exit_memory."
DEST = ROOT / "two-pass/late"
OUT = DEST / "separate-896-late.safetensors"


def extract(state):
    """Keep 24 query/output adapters, their mixer and bank, and the 12 gains."""
    tensors = {
        k: v.detach().contiguous()
        for k, v in state.items()
        if not k.startswith(MEMORY) or k == MEMORY + "message_gains"
    }
    hosts = {f"layer_{i}_{p}_proj" for i in range(6, 18) for p in "qo"}
    verify(
        len(tensors) == 250
        and sum(t.numel() for t in tensors.values()) == 2396540
        and {k.split(".")[1] for k in tensors if k.endswith(".up.weight")} == hosts
        and all(
            t.dtype == torch.float32 and torch.isfinite(t).all()
            for t in tensors.values()
        )
        and tensors[MEMORY + "message_gains"].shape == (12,)
        and tensors["particles"].shape == (256, 4),
        "unrecognized late-only configuration",
    )
    return tensors


def main():
    path = ROOT / "separate/anima-joint2/RAW-896.pt"
    decision = ROOT / "two-pass/strengths.json"
    verify(
        sha(path) == RAW_SHA == read(ROOT / "final-decision.json")["raw"]
        and sha(decision) == LOCK
        and read(decision)["selected"]["separate"]["any"] == "0-0.75",
        "wrong RAW or schedule",
    )
    packet = torch.load(path, weights_only=True, map_location="cpu")
    run, state = packet["run"], packet["slider"]
    verify(
        set(packet) == {"slider", "run"}
        and run["steps"] == 896
        and run["weights_sha256"] == MASTER
        and run["pg_version"] == "0.19.0"
        and run["parameters"] == 2476164
        and run["ema_decay"] is None
        and len(state) == 272,
        "unexpected provenance",
    )
    data = extract(state)
    serialized = save(data, metadata={"format": "pt"})
    DEST.mkdir(exist_ok=True)
    if not OUT.exists():
        with OUT.open("xb") as stream:
            stream.write(serialized)
    replay = load_file(OUT)
    verify(
        sha(OUT) == hashlib.sha256(serialized).hexdigest()
        and replay.keys() == data.keys()
        and all(
            torch.equal(t.view(torch.uint8), replay[k].view(torch.uint8))
            for k, t in data.items()
        ),
        "tensor round trip failed",
    )
    receipt = {
        "raw": RAW_SHA,
        "master": MASTER,
        "decision": LOCK,
        "exporter": sha(Path(__file__)),
        "file": OUT.name,
        "sha256": sha(OUT),
        "bytes": OUT.stat().st_size,
        "parameters": sum(t.numel() for t in data.values()),
        "tensors": len(data),
        "removed": sorted(set(state) - set(data)),
        "native_passes": 2,
        "strengths": [0, 0.75],
    }
    target = DEST / "export.json"
    if target.exists():
        verify(read(target) == receipt, "changed export")
    else:
        with target.open("x") as stream:
            json.dump(receipt, stream, indent=2)
            stream.write("\n")
    print(OUT.name, receipt["tensors"], receipt["bytes"], receipt["sha256"])


if __name__ == "__main__":
    main()
