"""Run checkpoint_controller with a tighter CUDA budget on shared hardware.

Return idle cached allocations to the driver between an update and the 16-prompt
measurement, then again after the measurement. Keep the guard, graph, optimizer,
checkpoints and evaluation routines unchanged. This wrapper lives for one job.
"""

from contextlib import contextmanager
from functools import wraps
from pathlib import Path

import torch

import checkpoint_controller as worker
from compare_joint2_v20 import require
from run_empf import guard
from run_reasoning_screen import digest


@contextmanager
def bounded_measurements(commit):
    original = commit.observe
    first = True

    @wraps(original)
    def observe(rt, *args, **kwargs):
        nonlocal first
        torch.cuda.empty_cache()
        guard(rt.device)
        if first:
            free, total = torch.cuda.mem_get_info(rt.device)
            used = torch.cuda.memory_reserved(rt.device)
            limit = min(
                torch.cuda.get_per_process_memory_fraction(rt.device),
                (used + free - 5376 * 2**20) / total,
            )
            require(0 < used < limit * total, "insufficient shared GPU capacity")
            torch.cuda.set_per_process_memory_fraction(limit, rt.device)
            print(
                "GPU capacity MiB",
                round(limit * total / 2**20),
                "reserved",
                round(used / 2**20),
                "qualification peak",
                round(torch.cuda.max_memory_allocated(rt.device) / 2**20),
                flush=True,
            )
            first = False
        try:
            return original(rt, *args, **kwargs)
        finally:
            torch.cuda.empty_cache()

    commit.observe = observe
    try:
        yield
    finally:
        commit.observe = original


if __name__ == "__main__":
    with worker.trial.lease(), bounded_measurements(worker.train.commit):
        print("Bounded execution", digest(Path(__file__)), flush=True)
        worker.run()
