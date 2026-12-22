"""Run requested independent observations without touching optimizer state."""

import argparse
import fcntl
from pathlib import Path

import torch
from replay_arc_checkpoint import evaluate
from run_empf import MASTER, MODEL, Runtime, guard, read, runtime
from sample_saved_checkpoint import sample

from deloop_inkling.native_inkling import write_json


def observe(rt, root):
    with (root / ".read-only-observations.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        for name in ("arc", "sampling"):
            request = root / f"checkpoint-{name}-request.json"
            if not request.exists():
                continue
            job = read(request)
            try:
                if name == "arc":
                    evaluate(rt, root, job["arm"], job["step"])
                else:
                    sample(rt, root / job["arm"], job["step"])
            except Exception as error:
                write_json(
                    root / f"checkpoint-{name}-error.json", dict(error=repr(error))
                )
                print(f"{name} observation interrupted: {error}", flush=True)
                torch.cuda.empty_cache()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--storage", choices=("resident", "mmap"), default="resident")
    args = p.parse_args()
    if args.storage == "mmap":
        dev = torch.device("cuda:0")
        guard(dev)
        free, total = torch.cuda.mem_get_info(dev)
        cap = min(free - 6 * 2**30, 12 * 2**30)
        if cap < 10 * 2**30:
            raise RuntimeError(
                "insufficient headroom for the verified mapped audit profile"
            )
        torch.cuda.set_per_process_memory_fraction(cap / total, dev)
        rt = Runtime(MODEL, str(dev), storage="mmap")
        if rt.identity["files"]["model-00001-of-00001.safetensors"] != MASTER:
            raise ValueError("wrong reconstruction")
    else:
        rt = runtime()
    observe(rt, args.root)
