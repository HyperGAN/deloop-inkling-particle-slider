"""Matched ARC training-only arms for raw band states and native A–D margins."""

import hashlib
from dataclasses import dataclass

import torch
from empf_band import BandPairs
from empf_rates import factors, rate_options
from empf_shortcut import BAND
from empf_teacher_critic import TeacherPairCritic, TeacherPairGame, TeacherPairResponse
from empf_tokens import LAYER_WIDTH, POSITIONS, live_positions, positions
from inkling2_sliders.slider import _initialize
from particle_sliders.audio import AudioRow
from particle_sliders.field_critic import seed_initialization_rng
from particlegan import get_recipe
from reasoning_cache import centered
from run_empf import read

from deloop_inkling.native_inkling import capture


@dataclass
class DecisionSample:
    row: AudioRow
    indices: tuple
    neutral: torch.Tensor
    target: torch.Tensor
    labels: tuple


class DecisionCorpus:
    def __init__(self, records, digest, mode, device):
        self.records, self.digest, self.mode, self.device = (
            records,
            digest,
            mode,
            device,
        )
        self.with_margins = mode in ("decision-margin", "decision-recurrent-margin")
        self.response_shape = (
            1,
            POSITIONS * LAYER_WIDTH + (4 if self.with_margins else 0),
        )

    def identity(self):
        return dict(
            source=self.digest,
            format="native ARC choice prompt, training partition",
            position_policy=self.mode,
            targets="frozen native T3; gold keys excluded",
        )

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        return self.sample(i, 0)

    def indices(self, i, visit):
        record = self.records[i]
        length = len(record["ids"])
        idx = positions(length, visit, record["offset"])
        if self.mode != "rotating":
            idx = (idx[0], idx[2], length - 1, length - 1)
        return idx

    def sample(self, i, visit):
        record = self.records[i]
        idx = self.indices(i, visit)

        def response(key):
            states = (
                record[key][list(idx)]
                .reshape(1, -1)
                .to(device=self.device, dtype=torch.float32)
            )
            if self.with_margins:
                states = torch.cat(
                    (states, record[key + "_margins"].to(self.device)), dim=1
                )
            return states

        return DecisionSample(
            record["row"],
            idx,
            response("neutral"),
            response("target"),
            tuple(record["labels"]),
        )

    def condition(self, sample):
        width = POSITIONS * LAYER_WIDTH
        hidden = sample.neutral[:, :width]
        n = len(sample.row.neutral_ids)
        meta = hidden.new_tensor([[n, n, p, 1] for p in sample.indices])
        base = torch.cat((hidden.reshape(POSITIONS, LAYER_WIDTH), meta), dim=1).reshape(
            1, -1
        )
        return (
            torch.cat((base, sample.neutral[:, width:]), dim=1)
            if self.with_margins
            else base
        )

    def conditions(self, ids):
        return torch.cat([self.condition(self[int(i)]) for i in ids])


def to_device(value, device):
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {k: to_device(v, device) for k, v in value.items()}
    if isinstance(value, tuple):
        return tuple(to_device(v, device) for v in value)
    if isinstance(value, list):
        return [to_device(v, device) for v in value]
    return value


def records_from_cache(root, *, limit=None):
    dest = root / "data/native-pairs"
    manifest = read(dest / "complete.json")
    split = read(root / "data/teacher-prompts.json")
    if (
        manifest["corpus_sha256"]
        != hashlib.sha256((root / "data/teacher-prompts.json").read_bytes()).hexdigest()
    ):
        raise ValueError("wrong cache corpus")
    records = []
    for i, row in enumerate((split["train"] + split["probe"])[:limit]):
        v = torch.load(dest / f"{i:03}.pt", weights_only=True, map_location="cpu")
        if v["question_id"] != row["id"]:
            raise ValueError("cache reordered")
        ids = tuple(v["ids"])
        v["row"] = AudioRow(ids, ids)
        v["offset"] = int.from_bytes(
            hashlib.sha256(
                torch.tensor(ids, dtype=torch.long).numpy().tobytes()
            ).digest()[:8],
            "little",
        )
        records.append(v)
    return records, manifest["corpus_sha256"]


class DecisionResponse(TeacherPairResponse):
    family = "inkling-deloop-decision-paired"

    def __init__(self, rt, entries, mode):
        super().__init__(rt, entries, "native")
        self.mode = mode
        self.with_margins = mode in ("decision-margin", "decision-recurrent-margin")
        self.optimizer_blocks = tuple(range(24)) if self.with_margins else BAND

    def generated(self, prepared):
        from contextlib import nullcontext

        from arc_benchmark import repeat_bridges

        with (
            self.network.scaled(prepared.row.scale),
            (
                repeat_bridges(self.slider, BAND, 3)
                if self.mode == "decision-recurrent-margin"
                else nullcontext()
            ),
        ):
            if not self.with_margins:
                return live_positions(
                    self.runtime,
                    self.entries[prepared.row.neutral_ids],
                    prepared.indices,
                )
            with capture(self.runtime.model) as (states, counts):
                logits = self.runtime.model(
                    input_ids=self.runtime.tensor(prepared.row.neutral_ids),
                    use_cache=False,
                    logits_to_keep=1,
                ).logits
            if counts != dict.fromkeys(BAND, 1):
                raise RuntimeError("student is not native T1")
            h = (
                torch.stack([states[i][0, list(prepared.indices)] for i in BAND], dim=1)
                .reshape(1, -1)
                .float()
            )
            return torch.cat((h, centered(logits, prepared.labels)), dim=1)

    def metadata(self):
        return {
            **super().metadata(),
            "position_policy": self.mode,
            "training_set": "ARC-Challenge official training split, unlabeled",
            "response_coordinates": "four matched native positions across layers 6–17"
            + ("; four centered native A–D logits" if self.with_margins else ""),
            "response_width": POSITIONS * LAYER_WIDTH + (4 if self.with_margins else 0),
            "optimizer_blocks": list(self.optimizer_blocks),
        }


class MarginCritic(TeacherPairCritic):
    def __init__(self):
        super().__init__()
        self.choice = TeacherPairCritic(layers=1, width=4, tile=4)

    def forward(self, response, condition):
        width = POSITIONS * LAYER_WIDTH
        base_width = POSITIONS * (LAYER_WIDTH + 4)
        base, off_options, target, teacher_options = condition.split(
            (base_width, 4, width, 4), dim=1
        )
        hidden, options = response.split((width, 4), dim=1)
        band_score = super().forward(hidden, torch.cat((base, target), dim=1))
        batch = options.shape[0]
        neutral = off_options[:, None, :].expand(-1, POSITIONS, -1)
        meta = options.new_zeros((batch, POSITIONS, 4))
        choice_condition = torch.cat(
            (
                torch.cat((neutral, meta), dim=2).reshape(batch, -1),
                teacher_options.repeat(1, POSITIONS),
            ),
            dim=1,
        )
        option_score = self.choice(options.repeat(1, POSITIONS), choice_condition)
        return (band_score + option_score) * 0.5


def make_decision_game(rt, data, arm, seed, critic_kind, *, schedule_steps):
    mode, rate = arm.split("--")
    if mode != data.rows.mode or critic_kind != "stock":
        raise ValueError("unexpected mode")
    recipe = get_recipe("empf", batch_size=2, total_steps=schedule_steps)
    seed_initialization_rng(seed, [rt.device.index])
    native = DecisionResponse(rt, data.entries, mode)
    try:
        critic = (MarginCritic() if native.with_margins else TeacherPairCritic()).to(
            rt.device
        )
        native.initialization = _initialize(
            native, critic, seed, "inkling-v3-deloop-band-empf-common-start"
        )
        game = TeacherPairGame(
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
        if game.recipe.ema_decay != 0 or game.prior.z is not native.particles:
            raise ValueError("unexpected bank or EMA")
        return native, game
    except BaseException:
        native.slider.close()
        raise


def data_for(rt, records, digest, mode):
    corpus = DecisionCorpus(records, digest, mode, rt.device)
    # The frozen host model stays on CUDA. Reuse native positional kwargs and prefix states.
    entries = (
        {}
        if corpus.with_margins
        else {v["row"].neutral_ids: to_device(v["entry"], rt.device) for v in records}
    )
    return BandPairs(entries, corpus, None)
