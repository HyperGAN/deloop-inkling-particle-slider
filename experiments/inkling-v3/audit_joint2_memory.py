"""A frozen, teacher-assisted capacity check for the Joint2 memory path.

This diagnostic uses only cached pass-two memory and loop entry states. It has
no optimizer, cannot affect a checkpoint and does not measure answer quality.
"""

import argparse
from statistics import fmean

import torch
from arc_benchmark import encode
from compare_joint2_v20 import require
from continue_memory_screen import verified_raw
from extend_joint2 import ARM, END
from loop_exit_memory_slider import MEMORY
from particle_sliders import joint2
from run_anima_joint2 import MEMORY_CACHE, SOURCE
from run_empf import MODEL, guard, read
from run_joint2_content import CONTROL, ROOT, ROTATION
from run_reasoning_screen import digest, frozen_json
from teacher_message_check import split_regions
from torch.nn.functional import normalize
from transformers import AutoTokenizer

from deloop_inkling.joint2_slider import MemoryProjection, basis_hash
from deloop_inkling.wide_joint2 import PROFILE, WideMemoryProjection, geometry


def ortho(x):
    return torch.linalg.qr(x.double(), mode="reduced").Q


def project(x, basis):
    return x @ basis @ basis.T


def best_cosine(x, teacher, small, large):
    """Relax the actual branch to arbitrary coefficients in the spanned directions.

    Decompose the input orthogonally into its components inside the learned
    output span, inside the 128-space but orthogonal to that span, and outside
    the 128-space. The latter two have only scalar degrees of freedom.
    """
    inside = project(x, large)
    outside = normalize(x - inside, dim=-1)
    remainder = normalize(inside - project(inside, small), dim=-1)
    outer = (outside * teacher).sum(-1).square()
    shared = (teacher @ small).square().sum(-1)
    fixed = (teacher @ large).square().sum(-1)
    head = shared + (remainder * teacher).sum(-1).square() + outer
    wide = fixed + outer
    if small.shape[1] == large.shape[1]:
        # The two subspaces coincide. A normalized numerical remainder would be spurious.
        head = wide
    return head.clamp(0, 1).sqrt(), wide.clamp(0, 1).sqrt()


def branch(raw, dev):
    packet = torch.load(raw, mmap=True, weights_only=True, map_location="cpu")
    state = packet["slider"]
    prefix = f"projections.{MEMORY}."
    bundle = {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}
    require(
        packet["run"]["basis_sha256"] == basis_hash(bundle["directions"])
        and packet["run"]["ema_decay"] is None,
        "unverified directions or smoothed model",
    )
    net = joint2.shared_net(device=dev)
    net.load_state_dict({k[4:]: v for k, v in state.items() if k.startswith("net.")})
    z = state["particles"].to(dev)
    head = MemoryProjection(2304, z, net, bundle["directions"].to(dev))
    if packet["run"]["formulation"]["formulation"] == PROFILE:
        require(packet["run"]["formulation"] == geometry(), "wide geometry changed")
        head = WideMemoryProjection(head)
    head.load_state_dict(bundle)
    head.eval()
    head.multiplier = 1.0
    basis = head.directions.double()
    linear = basis @ head.up.weight[:-1].double()
    return head, ortho(linear), ortho(basis)


def token_variation(x, y):
    """Cosine of the flattened residual vectors after centering the unit directions by token."""
    u = x - x.mean(0, keepdim=True)
    v = y - y.mean(0, keepdim=True)
    return float((normalize(u.flatten(), dim=0) * normalize(v.flatten(), dim=0)).sum())


@torch.no_grad()
def run(roots, output):
    device = torch.device("cuda:0")
    guard(device)
    _, total = torch.cuda.mem_get_info(device)
    torch.cuda.set_per_process_memory_fraction(2 * 2**30 / total, device)
    file = SOURCE / "data/teacher-prompts.json"
    require(digest(file) == read(ROOT / "plan.json")["corpus_sha256"], "wrong split")
    split = read(file)
    require(
        len(split["probe"]) == 32 and len(split["train"]) == 448, "wrong probe count"
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    cases = []
    for i, q in enumerate(split["probe"], start=448):
        p = torch.load(
            SOURCE / f"data/native-pairs/{i:03}.pt",
            map_location="cpu",
            weights_only=True,
            mmap=True,
        )
        m = torch.load(
            MEMORY_CACHE / f"data/memories/{i:03}.pt",
            map_location="cpu",
            weights_only=True,
            mmap=True,
        )
        require(
            p["question_id"] == q["id"] == m["id"]
            and "answerKey" not in q
            and encode(tokenizer, q)[0][0].tolist() == p["ids"],
            "unaligned memory",
        )
        start, options, end = split_regions(tokenizer, q, p["ids"])
        cases.append(
            (
                q["id"],
                p["entry"][0][0].to(device),
                m["layer17"].to(device),
                {
                    "header": slice(0, start),
                    "question": slice(start, options),
                    "choices": slice(options, end),
                    "content": slice(start, end),
                    "trailer": slice(end, None),
                    "decision": slice(-1, None),
                },
            )
        )
    full = {
        "probes": len(cases),
        "training_steps": 0,
        "quantity": "mean cosine of memory to true second-pass layer 17. Per-prompt means. Bounds use true targets, free coefficients and ideal direction normalization.",
        "checkpoints": {},
    }
    for root in roots:
        raw = verified_raw(root / ARM, END)
        head, small, large = branch(raw, device)
        sv = torch.linalg.svdvals(head.up.weight[:-1].double())
        report = {
            "sha256": digest(raw),
            "gains": head.message_gains.tanh().tolist(),
            "up_singular_values": sv.tolist(),
            "memory_rank": head.rank,
            "up_stable_rank": float(sv.square().sum() / sv[0].square()),
            "up_energy_first16": float(sv[:16].square().sum() / sv.square().sum()),
            "items": [],
        }
        for ident, x, t, spans in cases:
            guard(device)
            z = normalize(t.double(), dim=-1)
            y = normalize(head(x.float()).to(x.dtype).double(), dim=-1)
            a, b = best_cosine(x.double(), z, small, large)
            metrics = {
                "identity": (normalize(x.double(), dim=-1) * z).sum(-1),
                "actual": (y * z).sum(-1),
                "learned_span_bound": a,
                "wide_span_bound": b,
            }
            require(
                (a <= b + 1e-7).all().item()
                and ((y * z).sum(-1) <= a + 0.003).all().item(),
                "invalid ordering of the memory bounds",
            )
            report["items"].append(
                {
                    "id": ident,
                    "token_variation": {
                        r: token_variation(y[spans[r]], z[spans[r]])
                        for r in ("content", "question", "choices")
                    },
                    "by_region": {
                        k: {
                            field: float(val[sl].mean())
                            for field, val in metrics.items()
                        }
                        for k, sl in spans.items()
                    },
                }
            )
        summary = {
            region: {
                k: fmean(r["by_region"][region][k] for r in report["items"])
                for k in metrics
            }
            for region in spans
        }
        report["summary"] = summary
        report["token_variation"] = {
            k: fmean(i["token_variation"][k] for i in report["items"])
            for k in ("content", "question", "choices")
        }
        print(
            root.name,
            summary["content"],
            "gains",
            [round(v, 2) for v in report["gains"]],
        )
        full["checkpoints"][root.name] = report
    full["peak_device_memory"] = torch.cuda.max_memory_allocated(device)
    frozen_json(output, full)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-content", action="store_true")
    parser.add_argument("--include-wide", action="store_true")
    parser.add_argument("--include-data", action="store_true")
    parser.add_argument("--include-mixed", action="store_true")
    parser.add_argument("--include-combined", action="store_true")
    args = parser.parse_args()
    roots = [CONTROL, ROTATION]
    if args.include_content or args.include_wide or args.include_data:
        roots.append(ROOT)
    if args.include_wide or args.include_data:
        from run_joint2_wide import ROOT as WIDE

        roots.append(WIDE)
    if args.include_data:
        from joint2_diversity import ROOT as EXTRA

        roots.append(EXTRA)
    if args.include_mixed:
        from run_joint2_mixed import ROOT as MIXED

        roots.append(MIXED)
    if args.include_combined:
        from run_joint2_combined import ROOT as COMBINED

        roots.append(COMBINED)
    run(
        roots,
        roots[-1] / "proof/memory-variation.json"
        if len(roots) > 2
        else ROOT / "proof/memory-archive-variation.json",
    )
