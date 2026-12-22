"""Reproduce the 448-prompt Inkling training split from pinned Dolly instructions."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

from inkling2_sliders.native import Runtime
from transformers import AutoTokenizer

from deloop_inkling.native_inkling import write_json

REVISION = "bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a"
SOURCE_SHA = "2df9083338b4abd6bceb5635764dab5d833b393b55759dffb0959b6fcbf794ec"
QUOTA = 49


def sha(data):
    return hashlib.sha256(data).hexdigest()


def build(source, baseline, model, output):
    if sha(source.read_bytes()) != SOURCE_SHA:
        raise ValueError("unexpected Dolly source file")
    split = json.loads(baseline.read_text())
    if len(split["train"]) != 56 or len(split["heldout"]) != 16:
        raise ValueError("unexpected original split")
    rt = SimpleNamespace(
        tokenizer=AutoTokenizer.from_pretrained(model, local_files_only=True)
    )
    original = list(split["train"])
    reserved = [p for group in split.values() for p in group]
    tokens = {Runtime.encode(rt, p) for p in reserved}
    text_keys = {" ".join(p.casefold().split()) for p in reserved}
    groups = defaultdict(list)
    for line, raw in enumerate(source.read_text().splitlines(), 1):
        row = json.loads(raw)
        prompt = "\n\n".join(
            x.strip() for x in (row["instruction"], row["context"]) if x.strip()
        )
        key = sha(("inkling-paired-448-v1\0" + prompt).encode())
        groups[row["category"]].append((key, line, prompt))

    chosen = []
    for category, candidates in sorted(groups.items()):
        count = 0
        for key, line, prompt in sorted(candidates):
            norm = " ".join(prompt.casefold().split())
            if norm in text_keys or len(prompt) > 850:
                continue
            try:
                ids = Runtime.encode(rt, prompt)
            except ValueError:
                continue
            if len(ids) > 128 or ids in tokens:
                continue
            text_keys.add(norm)
            tokens.add(ids)
            chosen.append(
                (
                    key,
                    prompt,
                    dict(category=category, line=line, encoded_length=len(ids)),
                )
            )
            count += 1
            if count == QUOTA:
                break
        if count != QUOTA:
            raise ValueError(f"insufficient eligible prompts for {category}")
    chosen.sort()
    split["train"] = original + [prompt for _, prompt, _ in chosen]
    if (
        len(split["train"]) != 448
        or len({Runtime.encode(rt, p) for p in split["train"]}) != 448
    ):
        raise ValueError("expected 448 distinct tokenized training prompts")
    output.mkdir(exist_ok=True, parents=True)
    write_json(output / "prompts-448.json", split)
    write_json(
        output / "corpus.json",
        dict(
            source=f"https://huggingface.co/datasets/databricks/databricks-dolly-15k/tree/{REVISION}",
            attribution="Databricks, Inc. and contributors; databricks-dolly-15k",
            license="CC BY-SA 3.0",
            license_url="https://creativecommons.org/licenses/by-sa/3.0/",
            source_sha256=SOURCE_SHA,
            baseline_sha256=sha(baseline.read_bytes()),
            prompts_sha256=sha((output / "prompts-448.json").read_bytes()),
            original_count=56,
            added_count=len(chosen),
            heldout_count=len(split["heldout"]),
            changes="Use instruction plus context only, without provided responses. Original 56 precede the additions.",
            additions=[
                dict(training_index=i, **row)
                for i, (_, _, row) in enumerate(chosen, 56)
            ],
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.source, args.baseline, args.model, args.output)
