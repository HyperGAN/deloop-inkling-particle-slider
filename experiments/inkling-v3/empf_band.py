"""Inkling's prompt-paired response game on the raw exits of its native loop band."""

from contextlib import ExitStack
from dataclasses import dataclass
from functools import partial

import torch
from empf_shortcut import BAND, WIDTH, passes
from deloop_inkling.attention import Slider
from particle_sliders.audio import (
    ARLastHiddenResponseAdapter,
    AudioRow,
    PreparedAudioResponse,
    audio_conditions,
)

from deloop_inkling.native_inkling import capture


@dataclass
class BandPairs:
    entries: dict
    rows: list
    conditions: torch.Tensor


def band_response(runtime, entry):
    """Run the live native blocks, retaining both hidden-state and block-history gradients."""
    hidden, blocks, kwargs = entry
    exits = []
    for i in BAND:
        layer = runtime.model.model.layers[i]
        output = layer(hidden, blocks, **kwargs[i])
        if layer.is_block_boundary:
            blocks = torch.cat((blocks, hidden.unsqueeze(-2)), dim=-2)
        exits.append(output[:, -1, :].float())
        hidden = output
    return torch.cat(exits, dim=-1)


def capture_prompt(runtime, ids, depth):
    passes(runtime, depth)
    prefix, kwargs = [], {}

    def keep_inputs(layer, args, inputs, *, index):
        kwargs[index] = dict(inputs)
        if index == BAND[0]:
            prefix.extend(args[:2])

    with ExitStack() as hooks, capture(runtime.model) as (states, counts):
        if depth == 1:
            for i in BAND:
                hooks.enter_context(
                    runtime.model.model.layers[i].register_forward_pre_hook(
                        partial(keep_inputs, index=i), with_kwargs=True
                    )
                )
        runtime.model.model(input_ids=ids, use_cache=False)
    if counts != dict.fromkeys(BAND, depth):
        raise RuntimeError(f"unexpected native loop firings: {counts}")
    exits = torch.cat([states[i][:, -1, :].float() for i in BAND], dim=-1)
    return exits, (*prefix, kwargs) if depth == 1 else None


@torch.no_grad()
def prepare_pair(runtime, row, entries):
    if row.neutral_ids != row.positive_ids:
        raise ValueError("deloop uses one prompt at two native depths")
    ids = runtime.tensor(row.neutral_ids)
    try:
        neutral, entry = capture_prompt(runtime, ids, 1)
        if not torch.equal(neutral, band_response(runtime, entry)):
            raise RuntimeError("cached band differs from native one-pass exits")
        target, _ = capture_prompt(runtime, ids, 3)
        entries[row.neutral_ids] = entry
        return PreparedAudioResponse(row, target, neutral)
    finally:
        passes(runtime, 1)


def prepare_band(runtime, prompts):
    entries, rows = {}, []
    for prompt in prompts:
        tokens = tuple(runtime.encode(prompt))
        rows.append(prepare_pair(runtime, AudioRow(tokens, tokens), entries))
    return BandPairs(entries, rows, audio_conditions(rows))


class PairedBandResponse(ARLastHiddenResponseAdapter):
    family = "inkling-deloop-raw-paired-band"

    def __init__(self, runtime, entries):
        self.runtime = runtime
        self.entries = entries
        self.initialization = None
        slider = Slider(runtime.model.model, BAND)
        try:
            super().__init__(
                runtime.model.model,
                slider,
                model_identity=runtime.identity,
                penalty_input_domain="continuous",
            )
        except BaseException:
            slider.close()
            raise

    def prepare(self, row):
        with self.network.scaled(0.0):
            return prepare_pair(self.runtime, row, self.entries)

    def _response(self, ids, *, scale):
        with self.network.scaled(scale):
            return band_response(self.runtime, self.entries[ids])

    def metadata(self):
        return {
            **super().metadata(),
            "family": self.family,
            "response_width": len(BAND) * WIDTH,
            "targets": self.slider.names,
            "response_coordinates": "raw last-token exits of native layers 6 through 17",
            "teacher": "native T3 final firing for each band layer",
            "student": "native T1 with gradients through the complete loop band",
            "condition": "Inkling audio_conditions on frozen T1 band exits",
            "initialization": self.initialization,
        }
