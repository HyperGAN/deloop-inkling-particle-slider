"""One native T3 traversal per new question, retaining only the sites used for training.

Do not project vocabulary logits. The game never consumes the training labels or
margins. Verify the pass-one states and the exact layer kwargs against independent
T1 calls, and all consumed tensors against archived serial training controls.
"""

import fcntl
import shutil
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from time import perf_counter

import joint2_scale as design
import joint2_split_scoring as stage
import native_joint2_layout as layout
import run_joint2_diversity as data
import torch
from arc_benchmark import encode
from capture_native_values import AfterBand
from compare_joint2_v20 import require
from empf_tokens import stack_states
from joint2_scale import BASE, DATA, END, ROOT
from narrow_joint2_targets import Unused
from reasoning_teacher import to_device
from run_empf import guard, read
from run_reasoning_screen import digest, frozen_json

from deloop_inkling.native_inkling import BAND, MASTER, save, set_passes

CACHE = DATA / "additional"
CHECKS = (448, 612, 895)
PROOF = DATA / "complete.json"


def path(i):
    return CACHE / f"{i}.pt"


def checksums():
    return {str(i): digest(path(i)) for i in range(BASE, END)}


def inspect(a, b):
    if torch.is_tensor(a):
        require(
            a.dtype == b.dtype
            and a.shape == b.shape
            and a.stride() == b.stride()
            and torch.equal(a, b),
            "native tensor or stride diverged",
        )
    elif isinstance(a, dict):
        require(a.keys() == b.keys(), "kwargs changed")
        for k, v in a.items():
            inspect(v, b[k])
    elif isinstance(a, (tuple, list)):
        for x, y in zip(a, b, strict=True):
            inspect(x, y)
    else:
        require(a == b, "native metadata changed")


@torch.no_grad()
def capture(rt, ids, loc, depth):
    guard(rt.device)
    set_passes(rt.model, depth)
    tower = rt.model.model
    initial = []
    kw = {}
    states = {i: [] for i in BAND}
    previous = []

    def before(layer, args, kwargs, *, index):
        if index not in kw:
            kw[index] = dict(kwargs)
            if index == 6:
                initial.extend(args[:2])

    def after(layer, args, out, *, index):
        states[index].append(out)

    def controller(module, args, out):
        if args[2] == 0:
            previous.append(args[1])

    def finish(module, args):
        require(
            torch.equal(args[0], states[17][-1])
            and torch.equal(args[1][:, :, 2], states[11][-1]),
            "incorrect band output",
        )
        raise AfterBand

    with ExitStack() as hooks:
        for j in BAND:
            layer = tower.layers[j]
            hooks.enter_context(
                layer.register_forward_pre_hook(
                    partial(before, index=j), with_kwargs=True
                )
            )
            hooks.enter_context(layer.register_forward_hook(partial(after, index=j)))
        hooks.enter_context(tower.message_input.register_forward_hook(controller))
        hooks.enter_context(tower.layers[18].register_forward_pre_hook(finish))
        try:
            rt.model(input_ids=ids, use_cache=False, logits_to_keep=1)
        except AfterBand:
            pass
        else:
            raise RuntimeError("did not intercept suffix")
    require(
        all(len(rows) == depth for rows in states.values())
        and len(previous) == depth - 1
        and len(initial) == 2,
        "wrong native trace",
    )

    def sparse(v):
        return stack_states({i: states[i][v] for i in BAND})[loc].contiguous().cpu()

    values = {
        "entry": to_device((*initial, kw), torch.device("cpu")),
        "neutral": sparse(0),
    }
    if depth == 3:
        require(
            torch.equal(previous[-1], states[17][1]), "previous pass memory changed"
        )
        values.update(
            target=sparse(-1), loop_memory=previous[-1][0, loc].contiguous().cpu()
        )
    return values


def capture_record(rt, questions, table, i, inputs, *, check=False):
    tokens, letters = inputs[i]
    ids = tokens.to(rt.device)
    loc = data.sites(table, i)
    full = capture(rt, ids, loc, 3)
    if check:
        native = capture(rt, ids, loc, 1)
        inspect({k: full[k] for k in native}, native)
    out = {
        "question_id": questions[i]["id"],
        "ids": tokens[0].tolist(),
        "labels": list(letters),
        "locations": loc,
        "master": MASTER,
        "teacher_passes": 3,
        **full,
    }
    data.compact(out, questions[i], table, i)
    if i in CHECKS:
        ref = data.load_pair(i)
        require(
            digest(data.PACKS / f"{i}.pt")
            == read(data.DATA / "complete.json")["sha256"][str(i)],
            "changed control cache",
        )
        inspect(out, {k: ref[k] for k in out})
    return out


def load(i):
    return torch.load(path(i), weights_only=True, map_location="cpu", mmap=True)


def verify(plan, table):
    receipt = read(PROOF)
    require(
        receipt["sha256"] == checksums()
        and receipt["master"] == MASTER
        and receipt["pool"] == plan["corpus_sha256"]
        and receipt["source"] == digest(Path(__file__))
        and receipt["position_table"] == table["sha256"]
        and receipt["controls"] == list(CHECKS)
        and receipt["prior"] == digest(data.DATA / "complete.json")
        and receipt["new_prompts"] == BASE
        and receipt["optimizer_updates"] == 0
        and receipt["dispatch"] == stage.execution()[1],
        "changed inputs or teacher",
    )


def run():
    plan, table = design.verified()
    CACHE.mkdir(exist_ok=True)
    questions = read(DATA / "teacher-prompts.json")["train"]
    run_experts, proof = stage.execution()
    require(proof["method"] == "ordered-16", "missing dispatcher proof")
    stamp = {
        "master": MASTER,
        "source": digest(Path(__file__)),
        "plan": digest(ROOT / "plan.json"),
        "pool": plan["corpus_sha256"],
        "prior": digest(data.DATA / "complete.json"),
        "position_table": table["sha256"],
        "dispatch": proof,
        "controls": list(CHECKS),
        "new_prompts": BASE,
        "optimizer_updates": 0,
        "capture": "Cached, stride-preserving frozen prefix. Native no-cache T3. T1 and T3 exits, previous pass layer 17, first-pass arguments. No training logits.",
    }
    frozen_json(DATA / "capture.json", stamp)
    rt = layout.dense(12)
    indices = list(CHECKS) + list(range(BASE, END))
    inputs = {i: encode(rt.tokenizer, questions[i]) for i in indices}
    require(
        all(len(inputs[i][0][0]) == table["bounds"][i][-1] for i in indices),
        "stale tokenization",
    )
    audits = sorted(
        {
            BASE,
            1079,
            1080,
            END - 1,
            max(indices[3:], key=lambda i: inputs[i][0].size(1)),
        }
    )
    rt.model.lm_head = torch.nn.Identity()
    for j in range(18, 24):
        rt.model.model.layers[j] = Unused(rt.model.model.layers[j])
    torch.cuda.empty_cache()
    entries = layout.collect(rt, DATA / "prefix", [inputs[i][0] for i in indices])
    rt.release_prefix(entries)
    rt.load_experts(BAND)
    start = perf_counter()
    with run_experts(rt.model.model):
        for i in CHECKS:
            capture_record(rt, questions, table, i, inputs, check=True)
        print(
            "Archived examples and independent native T1 verified", CHECKS, flush=True
        )
        for i in range(BASE, END):
            if i in audits or not path(i).is_file():
                require(shutil.disk_usage(CACHE).free > 10 * 2**30, "storage guard")
                pair = capture_record(
                    rt, questions, table, i, inputs, check=i in audits
                )
                if not path(i).is_file():
                    save(path(i), pair)
                inspect(pair, load(i))
            data.compact(load(i), questions[i], table, i)
            if (i + 1 - BASE) % 224 == 0:
                print(
                    "Native teacher pairs",
                    i + 1 - BASE,
                    round(perf_counter() - start, 2),
                    flush=True,
                )
    frozen_json(
        PROOF,
        {
            **stamp,
            "sha256": checksums(),
            "independent_t1": audits,
            "prefix": digest(DATA / "prefix/manifest.json"),
        },
    )
    verify(plan, table)
    print("Verified 1792 training rows", digest(PROOF), flush=True)


if __name__ == "__main__":
    with (ROOT.parent / f".{ROOT.name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run()
