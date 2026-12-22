"""Train Inkling q/o sliders on matched native text positions with ParticleGAN EMPF."""

import hashlib
import math
from dataclasses import dataclass
from importlib.metadata import version

import torch
from empf_band import BandPairs, PairedBandResponse, band_response, capture_prompt
from empf_rates import factors, rate_options
from empf_shortcut import BAND, WIDTH, passes
from inkling2_sliders.slider import _initialize
from particle_sliders.audio import AudioResponseCritic, AudioRow
from particle_sliders.engine import ConditionalParticleGAN
from particle_sliders.field_critic import seed_initialization_rng
from particlegan import get_recipe
from torch import nn

from deloop_inkling.native_inkling import capture

POSITIONS = 4
LAYER_WIDTH = WIDTH * len(BAND)


def positions(length, visit, offset):
    """Evenly spaced samples whose rotating origin visits every token once per cycle."""
    stride = max(1, length // 2)
    while math.gcd(stride, length) != 1:
        stride += 1
    start = (offset + visit * stride) % length
    return tuple((start + k * length // POSITIONS) % length for k in range(POSITIONS))


def stack_states(states):
    return torch.stack([states[i][0] for i in BAND], dim=1)


def live_positions(rt, entry, indices):
    with capture(rt.model) as (states, counts):
        band_response(rt, entry)
    if counts != dict.fromkeys(BAND, 1):
        raise RuntimeError("student did not run all 12 native blocks once")
    return (
        torch.stack([states[i][0, list(indices)] for i in BAND], dim=1)
        .reshape(1, -1)
        .float()
    )


@dataclass
class Prompt:
    row: AudioRow
    neutral: torch.Tensor
    target: torch.Tensor
    offset: int


@dataclass
class TokenSample:
    row: AudioRow
    indices: tuple
    neutral: torch.Tensor
    target: torch.Tensor


class TokenCorpus:
    response_shape = (1, POSITIONS * LAYER_WIDTH)

    def __init__(self, prompts, digest):
        self.prompts, self.digest = prompts, digest

    def __len__(self):
        return len(self.prompts)

    def identity(self):
        return dict(
            frozen_tokens_and_states_sha256=self.digest,
            positions_per_prompt=POSITIONS,
            format="plain text using the held-out tokenizer convention",
        )

    def __getitem__(self, index):
        return self.sample(index, 0)

    def sample(self, index, visit):
        p = self.prompts[index]
        indices = positions(len(p.row.neutral_ids), visit, p.offset)
        return TokenSample(
            p.row,
            indices,
            p.neutral[list(indices)].reshape(1, -1).float(),
            p.target[list(indices)].reshape(1, -1).float(),
        )

    @staticmethod
    def condition(sample):
        length = len(sample.row.neutral_ids)
        meta = sample.neutral.new_tensor(
            [[length, length, pos, 1] for pos in sample.indices]
        )
        return torch.cat(
            (sample.neutral.reshape(POSITIONS, LAYER_WIDTH), meta), dim=1
        ).reshape(1, -1)

    def conditions(self, ids):
        return torch.cat([self.condition(self[int(i)]) for i in ids])


@torch.no_grad()
def prepare_tokens(rt, texts, guard=None):
    entries, prompts, digest = {}, [], hashlib.sha256()
    for index, text in enumerate(texts):
        if guard and index % 28 == 0:
            guard(rt.device)
        ids = tuple(rt.tokenizer(text)["input_ids"])
        if not ids or ids in entries:
            raise ValueError("duplicate or empty native training token sequence")
        frozen = []
        for depth in (1, 3):
            with capture(rt.model) as (states, counts):
                _, entry = capture_prompt(rt, rt.tensor(ids), depth)
            if counts != dict.fromkeys(BAND, depth):
                raise RuntimeError("invalid frozen teacher or student capture")
            all_tokens = stack_states(states).contiguous()
            frozen.append(all_tokens)
            if depth == 1:
                entries[ids] = entry
                check = positions(len(ids), 0, 0)
                if not torch.equal(
                    live_positions(rt, entry, check),
                    all_tokens[list(check)].reshape(1, -1).float(),
                ):
                    raise RuntimeError(
                        "cached band has different token-position states"
                    )
        id_bytes = torch.tensor(ids, dtype=torch.long).numpy().tobytes()
        offset = int.from_bytes(hashlib.sha256(id_bytes).digest()[:8], "little")
        digest.update(len(ids).to_bytes(4, "little"))
        digest.update(id_bytes)
        for value in frozen:
            digest.update(value.cpu().view(torch.uint8).numpy().tobytes())
        prompts.append(Prompt(AudioRow(ids, ids), *frozen, offset))
    passes(rt, 1)
    return BandPairs(entries, TokenCorpus(prompts, digest.hexdigest()), None)


class TokenResponse(PairedBandResponse):
    family = "inkling-deloop-paired-text-positions"

    def __init__(self, rt, entries, binding):
        super().__init__(rt, entries)
        self.binding = binding

    def generated(self, prepared):
        with self.network.scaled(prepared.row.scale):
            return live_positions(
                self.runtime, self.entries[prepared.row.neutral_ids], prepared.indices
            )

    def metadata(self):
        return {
            **super().metadata(),
            "response_width": POSITIONS * LAYER_WIDTH,
            "response_coordinates": "four rotating plain-text positions; all 12 raw native layer exits",
            "target_convention": "matched original text, position and layer, final native teacher pass",
            "condition": "frozen plain T1 states and token positions",
            "binding": self.binding,
        }


class TokenCritic(nn.Module):
    def __init__(self, layerwise):
        super().__init__()
        self.layerwise = layerwise
        if layerwise:
            self.layers = nn.ModuleList(
                AudioResponseCritic(WIDTH, WIDTH + 4) for _ in BAND
            )
        else:
            self.band = AudioResponseCritic(LAYER_WIDTH, LAYER_WIDTH + 4)

    def forward(self, response, condition):
        batch = response.shape[0]
        x = response.reshape(batch * POSITIONS, LAYER_WIDTH)
        c = condition.reshape(batch * POSITIONS, LAYER_WIDTH + 4)
        if not self.layerwise:
            return self.band(x, c).reshape(batch, POSITIONS).mean(1)
        x = x.reshape(batch * POSITIONS, len(BAND), WIDTH)
        frozen = c[:, :LAYER_WIDTH].reshape_as(x)
        meta = c[:, LAYER_WIDTH:]
        scores = [
            critic(x[:, i], torch.cat((frozen[:, i], meta), dim=1))
            for i, critic in enumerate(self.layers)
        ]
        return (
            torch.stack(scores, dim=-1)
            .reshape(batch, POSITIONS, len(BAND))
            .mean((1, 2))
        )


class TokenGame(ConditionalParticleGAN):
    """Reuse the product update and checkpoint contract; bind paired rows at live positions."""

    def _batch(self, phase):
        ids = self._sample_ids(phase)
        selected = {
            i: self.provider.sample(i, int(self.exposures[phase][i]))
            for i in sorted(set(ids.tolist()))
        }
        for row in selected.values():
            self._validate_response(row)
        target = torch.cat([selected[i].target for i in ids.tolist()])
        condition = torch.cat(
            [self.provider.condition(selected[i]) for i in ids.tolist()]
        )
        self._validate_conditions(condition, len(ids))
        if self.backend.binding == "residual":
            real = (
                torch.randn(target.shape, generator=self.streams[phase + "_noise"]).to(
                    target.device
                )
                * self.sigma
            )
        else:
            # In the stock step fake = real + (student - target) / response_scale.
            # With real=teacher and scale=1 this is the student's native state.
            if self.response_scale != 1.0:
                raise ValueError(
                    "native teacher/student comparison requires unit response scale"
                )
            real = target
        return ids, real, condition, target, selected


def make_token_game(rt, data, arm, seed, critic_kind, *, schedule_steps):
    if (
        version("particlegan") != "0.12.0"
        or version("particle-sliders-core") != "0.15.3"
    ):
        raise RuntimeError("requires the pinned Inkling EMPF product releases")
    architecture, rate = arm.split("--")
    if architecture not in {"token-residual", "layer-residual", "layer-native"}:
        raise ValueError("unknown token game")
    recipe = get_recipe("empf", batch_size=2, total_steps=schedule_steps)
    seed_initialization_rng(seed, [rt.device.index])
    native = TokenResponse(rt, data.entries, architecture.rsplit("-", 1)[1])
    try:
        critic = TokenCritic(architecture.startswith("layer-")).to(rt.device)
        native.initialization = _initialize(
            native, critic, seed, "inkling-v3-deloop-band-empf-common-start"
        )
        game = TokenGame(
            native,
            data.rows,
            critic,
            conditions=None,
            particles=native.particles,
            preset="empf",
            optimizer_dense_profile="recipe",
            response_domain="continuous_vector",
            penalty_input_domain="continuous",
            total_steps=schedule_steps,
            seed=seed,
            batch_size=2,
            recipe_overrides=rate_options(recipe, factors(rate)),
        )
        if (
            game.recipe.ema_decay != 0
            or game.prior.z is not native.particles
            or game.recipe.effective_critic_formulation != "empf"
        ):
            raise RuntimeError("unexpected EMA, optimizer recipe or bank")
        return native, game
    except BaseException:
        native.slider.close()
        raise
