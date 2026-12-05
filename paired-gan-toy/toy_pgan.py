"""Paired-GAN toy v2 — trained ONLY through the production ParticleGAN core.

Amendment (Mikkel, 2026-12-04): all campaign training runs through the
real ParticleGAN — `particle_sliders.engine.ConditionalParticleGAN`,
ParticleGAN 0.16.0 / particle-sliders-core 0.16.0. Correction
(2026-12-04 11:56 MT, go confirmed 18:17 MT): the formulation is the
released base formulation, preset "unified_v17" (the package
DEFAULT_RECIPE), optimizer_dense_profile "recipe" — NOT EMPF (the
EMPF board measured earlier is superseded). The v1 hand-rolled loop
(toy.py) is superseded; its entries are diagnostics only.

How the toy maps onto the core's contract (same shape as the GLiDE
product binding):
  row        = one input sequence: target = teacher response
               y_t flattened [1,768], neutral = y_n flattened,
               payload = the frozen band-exit states n [12,64].
               (Per-position rows were tried first: the engine calls
               backend.generated() once per row, and 3072 tiny rows made
               a step ~0.85 s of pure Python overhead. Sequence rows
               carry the same pairing information — the condition is
               the full per-position context, flattened.)
  backend    = ToyResponse: .network holds ONLY the adapter trainables
               (particle slider, + memory head for the memory variant);
               .generated(prepared) recomputes the candidate response
               through the frozen position-local coda
  conditions = [rows, 1536] frozen context = per-position
               [token embedding, n] flattened over the sequence
               (context_from(input, neutral) for every position)
  critic     = (response, condition) -> raw logits, per formulation:
               direct   : generic MLP on [response, condition]
               anchored : bias - learned_distance(response, condition)
                          (bounded full-rank distance, v2 form)
               memory   : anchored with two distance heads over the
                          augmented response [y (64), m_hat (64)]

The core's game is residual-based: the critic sees fixed Gaussian
noise (real) vs noise + (generated - target)/response_scale (fake),
conditioned on the row's context. Formulations differ in critic
design and conditioning only — the engine, recipe and game are the
production ones for every entry.

v2 toy change vs v1: the coda block is position-local (LayerNorm +
MLP, no attention) so a per-position response is exact under the
core's per-row contract. The loop band keeps self-attention, so the
loop gain is still sequence-mixing. Everything else (backbone seed,
slider geometry, data, metrics) is as in PROBLEM.md.

Run in the Train-0 env (core 0.15.3 + particlegan 0.12.0):
  ~/workspace/particlegan-upgrade-path/.venv-t0/bin/python toy_pgan.py --all
"""
from __future__ import annotations

import argparse, json, math, time
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

SEED = 20261204
D = 64
VOCAB = 48
SEQ = 12
N_TRAIN = 256
N_HELDOUT = 128
RANK = 8
N_PARTICLES = 128
PARTICLE_DIM = 4
ALPHA = 8.0
COND_DIM = SEQ * 2 * D
RESP_DIM = SEQ * D

# ---------------------------------------------------------------- backbone

class AttnBlock(nn.Module):
    def __init__(self, d=D):
        super().__init__()
        self.ln1 = nn.LayerNorm(d); self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.attn_out = nn.Linear(d, d, bias=False)
        self.ln2 = nn.LayerNorm(d); self.fc1 = nn.Linear(d, 2 * d); self.fc2 = nn.Linear(2 * d, d)
        self.heads = 4

    def forward(self, h):
        B, S, _ = h.shape
        x = self.ln1(h)
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        def split(t): return t.view(B, S, self.heads, D // self.heads).transpose(1, 2)
        q, k, v = split(q), split(k), split(v)
        att = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(D // self.heads), dim=-1)
        h = h + self.attn_out((att @ v).transpose(1, 2).reshape(B, S, D))
        return h + self.fc2(F.gelu(self.fc1(self.ln2(h))))


class LocalBlock(nn.Module):
    """Position-local block (no attention): the v2 coda."""
    def __init__(self, d=D):
        super().__init__()
        self.ln = nn.LayerNorm(d); self.fc1 = nn.Linear(d, 2 * d); self.fc2 = nn.Linear(2 * d, d)

    def forward(self, h):
        return h + self.fc2(F.gelu(self.fc1(self.ln(h))))


class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, D)
        self.pos = nn.Embedding(64, D)
        self.band = nn.ModuleList([AttnBlock(), AttnBlock()])
        self.coda = LocalBlock()

    def band_run(self, h, passes):
        m2 = None
        for p in range(passes):
            for blk in self.band:
                h = blk(h)
            if p == 1:
                m2 = h
        return h, m2

    def forward_all(self, ids):
        B, S = ids.shape
        h0 = self.emb(ids) + self.pos(torch.arange(S, device=ids.device))[None]
        n, _ = self.band_run(h0, 1)
        t_band, m_t = self.band_run(h0, 3)
        return {"tok_emb": self.emb(ids), "n": n, "t_band": t_band, "m_t": m_t,
                "y_t": self.coda(t_band), "y_n": self.coda(n)}


def harvest(seed=SEED):
    torch.manual_seed(seed)
    net = Backbone()
    for p in net.parameters():
        p.requires_grad_(False)
    net.eval()
    g = torch.Generator().manual_seed(seed + 1)
    def make(nseq):
        ids = torch.randint(3, VOCAB, (nseq, SEQ), generator=g)
        with torch.no_grad():
            out = net.forward_all(ids)
        out["ids"] = ids
        return out
    return make(N_TRAIN), make(N_HELDOUT), net

# ---------------------------------------------------------------- adapter

class ParticleSlider(nn.Module):
    def __init__(self, rank=RANK):
        super().__init__()
        self.rank = rank
        self.particles = nn.Parameter(torch.randn(N_PARTICLES, PARTICLE_DIM))
        self.down = nn.Linear(D, rank, bias=False)
        self.router = nn.Linear(rank, N_PARTICLES, bias=False)
        self.mix = nn.Linear(PARTICLE_DIM, rank, bias=False)
        self.up = nn.Linear(rank, D, bias=False)
        nn.init.zeros_(self.up.weight)

    def delta(self, h):
        z = self.down(h)
        w = torch.softmax(self.router(z), dim=-1)
        return (ALPHA / self.rank) * self.up(self.mix(w @ self.particles))

    def forward(self, h):
        return h + self.delta(h)


class MemoryHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(D, D), nn.GELU(), nn.Linear(D, D))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)

    def forward(self, n):
        return n + self.net(n)


class StudentNet(nn.Module):
    """backend.network: ONLY adapter trainables live here."""
    def __init__(self, memory=False, rank=RANK):
        super().__init__()
        self.slider = ParticleSlider(rank=rank)
        self.memory_head = MemoryHead() if memory else None

    def band_candidate(self, n):
        if self.memory_head is None:
            return self.slider(n), None
        m_hat = self.memory_head(n)
        return n + self.slider.delta(0.5 * (n + m_hat)), m_hat

# ---------------------------------------------------------------- core binding

@dataclass(frozen=True)
class ToyRow:
    payload: torch.Tensor   # frozen band-exit states n [SEQ, D]
    target: torch.Tensor    # [1, R] teacher response (memory: [y_t, m_t])
    neutral: torch.Tensor   # [1, R] neutral response (memory: [y_n, n])


class ToyResponse:
    """Plain backend object (cf. GLiDE's NativeReadoutResponse)."""
    def __init__(self, net_student: StudentNet, coda: LocalBlock, memory=False):
        self.network = net_student
        self.particles = net_student.slider.particles
        self._coda = coda
        self._memory = memory

    def generated(self, prepared: ToyRow):
        band_g, m_hat = self.network.band_candidate(prepared.payload)
        y = self._coda(band_g)
        if self._memory:
            return torch.cat([y.reshape(1, -1), m_hat.reshape(1, -1)], dim=-1)
        return y.reshape(1, -1)

    def metadata(self):
        return dict(protocol="paired-gan-toy-v2", response_domain="continuous_vector",
                    response_shape=[1, 1536 if self._memory else 768],
                    generator_arm="routed_particle_gan", frozen_backbone=True,
                    memory_augmented=self._memory)


def make_rows(data, memory=False, cond_mode="std"):
    rows, conds = [], []
    n, yt, yn = data["n"], data["y_t"], data["y_n"]
    mt, tok = data["m_t"], data["tok_emb"]
    B = n.shape[0]
    for i in range(B):
        if memory:
            target = torch.cat([yt[i].reshape(-1), mt[i].reshape(-1)]).reshape(1, -1)
            neutral = torch.cat([yn[i].reshape(-1), n[i].reshape(-1)]).reshape(1, -1)
        else:
            target = yt[i].reshape(1, -1)
            neutral = yn[i].reshape(1, -1)
        rows.append(ToyRow(payload=n[i].clone(), target=target.clone(), neutral=neutral.clone()))
        if cond_mode == "pair":
            # Paired-form methods: the condition IS the reference pair
            # [target, neutral] (same 1536 dims as the std condition).
            conds.append(torch.cat([yt[i].reshape(-1), yn[i].reshape(-1)]))
        else:
            conds.append(torch.cat([tok[i], n[i]], dim=-1).reshape(-1))
    return rows, torch.stack(conds).float()

# ---------------------------------------------------------------- critics

class DirectCritic(nn.Module):
    score_bound = 0
    def __init__(self, resp_dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(resp_dim + COND_DIM, 512), nn.GELU(),
                                 nn.Linear(512, 512), nn.GELU(), nn.Linear(512, 1))

    def forward(self, response, condition):
        return self.net(torch.cat([response, condition], dim=-1)).squeeze(-1)


class _LocalBase(nn.Module):
    """Shared per-position scoring: reshape to positions, run self.head
    on [response_pos, context_pos] slices, mean the logits."""
    score_bound = 0

    def forward(self, response, condition):
        B = response.shape[0]
        r = response.view(B, SEQ, D)
        c = condition.view(B, SEQ, 2 * D)
        return self.head(torch.cat([r, c], dim=-1)).squeeze(-1).mean(dim=-1)


class LocalCritic(_LocalBase):
    """Candidate (LITERATURE #9): PatchGAN-style local critic —
    pix2pix, Isola et al., arXiv:1611.07004, mapped to sequences: a
    shared per-position head scores each (response position, context
    position) slice; the logit is the mean over positions, so every
    wrong position keeps a live gradient instead of being washed out
    by one global logit."""
    def __init__(self, width=128):
        super().__init__()
        self.head = nn.Sequential(nn.Linear(D + 2 * D, width), nn.GELU(),
                                  nn.Linear(width, width), nn.GELU(), nn.Linear(width, 1))


class LocalCriticSN(_LocalBase):
    """LITERATURE #7 (expressible half): spectral norm on every linear
    of the local critic — bounds the critic's Lipschitz constant so it
    cannot sharpen into a separating step function (Miyato et al.,
    arXiv:1802.05957; hinge half is NOT expressible through the core)."""
    def __init__(self, width=128):
        super().__init__()
        sn = nn.utils.spectral_norm
        self.head = nn.Sequential(sn(nn.Linear(D + 2 * D, width)), nn.GELU(),
                                  sn(nn.Linear(width, width)), nn.GELU(),
                                  sn(nn.Linear(width, 1)))


class _SNScaleLinear(nn.Module):
    """Spectral-normalized linear with a LEARNABLE per-layer gain:
    y = exp(log_g) * SN(W) x. Flexible-Lipschitz round, arm 1 — the
    Lipschitz budget is set by the game (log_g is trained by the
    critic's own optimizer), not fixed at 1.0 per layer by fiat."""
    def __init__(self, in_f, out_f):
        super().__init__()
        self.lin = nn.utils.spectral_norm(nn.Linear(in_f, out_f))
        self.log_g = nn.Parameter(torch.zeros(()))

    def forward(self, x):
        return torch.exp(self.log_g) * self.lin(x)


class LocalCriticSNScale(_LocalBase):
    """Arm 1: SN local critic with learnable spectral scaling."""
    def __init__(self, width=128):
        super().__init__()
        self.head = nn.Sequential(_SNScaleLinear(D + 2 * D, width), nn.GELU(),
                                  _SNScaleLinear(width, width), nn.GELU(),
                                  _SNScaleLinear(width, 1))


class LocalCriticSoftBand(_LocalBase):
    """Arm 2 (architectural form): soft Lipschitz targeting. A free
    (non-SN) local critic whose per-position logits pass through a
    learnable soft clamp, logit = g*tanh(raw/g) with g = softplus
    trained by the game (init ~5). D's confidence is held in a band
    whose width the game chooses — a soft target, not a hard cap.
    (The penalty form of band targeting — a loss term on d_loss
    deviation — is NOT expressible through the stock engine: the
    caller owns no loss surface; see LEDGER, flexible-Lipschitz
    round.)"""
    def __init__(self, width=128):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(D + 2 * D, width), nn.GELU(),
                                  nn.Linear(width, width), nn.GELU(),
                                  nn.Linear(width, 1))
        self.raw_g = nn.Parameter(torch.tensor(1.6))  # softplus(1.6)+0.1 ≈ 5.0

    def forward(self, response, condition):
        B = response.shape[0]
        r = response.view(B, SEQ, D)
        c = condition.view(B, SEQ, 2 * D)
        raw = self.body(torch.cat([r, c], dim=-1)).squeeze(-1)
        g = F.softplus(self.raw_g) + 0.1
        return (g * torch.tanh(raw / g)).mean(dim=-1)


class _Bound(nn.Module):
    def __init__(self, bound=5.0):
        super().__init__()
        self.bound = bound

    def forward(self, x):
        return self.bound * torch.tanh(x / self.bound)


class LocalCriticBounded(_LocalBase):
    """Bounded-logit local critic: per-position logits pass through
    bound*tanh(x/bound), so no position's score can run away — the
    critic can rank but cannot saturate the generator's gradient by
    scale alone."""
    def __init__(self, width=128, bound=5.0):
        super().__init__()
        self.head = nn.Sequential(nn.Linear(D + 2 * D, width), nn.GELU(),
                                  nn.Linear(width, width), nn.GELU(),
                                  nn.Linear(width, 1), _Bound(bound))


class LocalCriticFiLM(_LocalBase):
    """LITERATURE #8: FiLM conditioning (Perez et al.,
    arXiv:1709.07871) — the context position produces per-layer
    (gamma, beta) that affinely modulate the response trunk, instead
    of entering only by concatenation. FiLM heads are zero-init, so
    the critic starts as an unmodulated trunk (gamma=0, beta=0)."""
    def __init__(self, width=128):
        super().__init__()
        self.inp = nn.Linear(D, width)
        self.mid = nn.Linear(width, width)
        self.out = nn.Linear(width, 1)
        self.film1 = nn.Linear(2 * D, 2 * width)
        self.film2 = nn.Linear(2 * D, 2 * width)
        for f in (self.film1, self.film2):
            nn.init.zeros_(f.weight); nn.init.zeros_(f.bias)
        # _LocalBase.forward calls self.head(cat([r, c])); FiLM needs the
        # two streams separate, so it overrides forward and ignores head.
        self.head = nn.Identity()

    def forward(self, response, condition):
        B = response.shape[0]
        r = response.view(B, SEQ, D)
        c = condition.view(B, SEQ, 2 * D)
        g1, b1 = self.film1(c).chunk(2, dim=-1)
        h = F.gelu(self.inp(r)) * (1 + g1) + b1
        g2, b2 = self.film2(c).chunk(2, dim=-1)
        h = F.gelu(self.mid(h)) * (1 + g2) + b2
        return self.out(h).squeeze(-1).mean(dim=-1)


def make_local_critic(kind):
    if kind == "local":
        return LocalCritic()
    if kind == "local-sn":
        return LocalCriticSN()
    if kind == "local-sn-w256":
        return LocalCriticSN(width=256)
    if kind == "local-film":
        return LocalCriticFiLM()
    if kind == "local-w64":
        return LocalCritic(width=64)
    if kind == "local-w256":
        return LocalCritic(width=256)
    if kind == "local-bounded":
        return LocalCriticBounded()
    if kind == "local-snscale":
        return LocalCriticSNScale()
    if kind == "local-softband":
        return LocalCriticSoftBand()
    raise ValueError(f"unknown local critic kind {kind!r}")


class LearnedDistance(nn.Module):
    """Bounded full-rank learned distance (v2 form from the v1 ledger):
    dist(x, cond) = 0.5*mean(a(cond)*x^2) + 0.5*mean(b(cond)*(W x)^2),
    a in (0,2)^R, b in (0,2)^16 learned, W fixed orthonormal."""
    def __init__(self, resp_dim):
        super().__init__()
        w = torch.empty(16, resp_dim); nn.init.orthogonal_(w)
        self.register_buffer("W", w)
        self.cond_a = nn.Linear(COND_DIM, resp_dim)
        self.cond_b = nn.Linear(COND_DIM, 16)
        for lin in (self.cond_a, self.cond_b):
            nn.init.zeros_(lin.weight); nn.init.zeros_(lin.bias)

    def forward(self, x, cond):
        a = 2.0 * torch.sigmoid(self.cond_a(cond))
        b = 2.0 * torch.sigmoid(self.cond_b(cond))
        v = x @ self.W.T
        return 0.5 * (a * x * x).mean(dim=-1) + 0.5 * (b * v * v).mean(dim=-1)


class AnchoredCritic(nn.Module):
    score_bound = 0
    def __init__(self, resp_dim):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(()))
        self.dist = LearnedDistance(resp_dim)

    def forward(self, response, condition):
        return self.bias - self.dist(response, condition)


class MemoryAnchoredCritic(nn.Module):
    score_bound = 0
    def __init__(self):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(()))
        self.dist_resp = LearnedDistance(RESP_DIM)
        self.dist_mem = LearnedDistance(RESP_DIM)

    def forward(self, response, condition):
        d = 0.5 * (self.dist_resp(response[:, :RESP_DIM], condition)
                   + self.dist_mem(response[:, RESP_DIM:], condition))
        return self.bias - d

# ================================================================
# REVIEWED CORE ARM — relativistic paired host (authorized by
# Mikkel, 2026-12-04 23:27 MT). ADDITIVE and separable: nothing in
# the stock-engine path above changes. This host implements the
# formulation Mikkel specified — D([G(neutral), neutral],
# [target, neutral]): the critic scores a (sample, neutral) PAIR,
# and the loss is relativistic over the two pairs of the SAME row
# (paired RpGAN form): the fake pair is judged against its own
# row's real pair. No residual, no difference term, no noise
# reference law; the target appears only as the real sample.
# Spec'd from Anima's relativistic-paired production critic minus
# the normalised residual. Optimizers: Adam(lr, betas=(0.0, 0.999))
# — lr 0.012 mirrors the unified_v17 recipe's headline rate; the
# host's optimizer law is its own and is documented as such.
# ================================================================

class _PairLocalBase(nn.Module):
    """Per-position pair critic: head over [sample_pos, neutral_pos]
    slices, mean over positions (winner's local geometry, pair input)."""
    score_bound = 0

    def forward(self, sample, neutral):
        B = sample.shape[0]
        P = sample.shape[-1] // D  # 12 positions; 24 for the memory variant ([y, m])
        s = sample.view(B, P, D)
        n = neutral.view(B, P, D)
        return self.head(torch.cat([s, n], dim=-1)).squeeze(-1).mean(dim=-1)


class PairLocal(_PairLocalBase):
    def __init__(self, width=128):
        super().__init__()
        self.head = nn.Sequential(nn.Linear(2 * D, width), nn.GELU(),
                                  nn.Linear(width, width), nn.GELU(), nn.Linear(width, 1))


class PairLocalSN(_PairLocalBase):
    def __init__(self, width=128):
        super().__init__()
        sn = nn.utils.spectral_norm
        self.head = nn.Sequential(sn(nn.Linear(2 * D, width)), nn.GELU(),
                                  sn(nn.Linear(width, width)), nn.GELU(),
                                  sn(nn.Linear(width, 1)))


class PairLocalSNScale(_PairLocalBase):
    def __init__(self, width=128):
        super().__init__()
        self.head = nn.Sequential(_SNScaleLinear(2 * D, width), nn.GELU(),
                                  _SNScaleLinear(width, width), nn.GELU(),
                                  _SNScaleLinear(width, 1))


class PairLocalSoftBand(_PairLocalBase):
    def __init__(self, width=128):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(2 * D, width), nn.GELU(),
                                  nn.Linear(width, width), nn.GELU(), nn.Linear(width, 1))
        self.raw_g = nn.Parameter(torch.tensor(1.6))

    def forward(self, sample, neutral):
        B = sample.shape[0]
        P = sample.shape[-1] // D
        s = sample.view(B, P, D)
        n = neutral.view(B, P, D)
        raw = self.body(torch.cat([s, n], dim=-1)).squeeze(-1)
        g = F.softplus(self.raw_g) + 0.1
        return (g * torch.tanh(raw / g)).mean(dim=-1)


class PairGlobal(nn.Module):
    """Pair critic over the flattened [sample, neutral] (global form)."""
    score_bound = 0

    def __init__(self, resp_dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2 * resp_dim, 512), nn.GELU(),
                                 nn.Linear(512, 512), nn.GELU(), nn.Linear(512, 1))

    def forward(self, sample, neutral):
        return self.net(torch.cat([sample, neutral], dim=-1)).squeeze(-1)


PAIR_CRITICS = {
    "pair-local": PairLocal,
    "pair-local-sn": PairLocalSN,
    "pair-local-snscale": PairLocalSNScale,
    "pair-local-softband": PairLocalSoftBand,
}

# method -> host config overrides (lr applies to G; d_lr to D)
PAIR_CFG = {
    "pair-local": {},
    "pair-local-sn": {},
    "pair-local-snscale": {},
    "pair-local-softband": {},
    "pair-global": {},
    "pair-local-ragan": {"ragan": True},
    "pair-local-sn-lr006": {"lr": 0.006},
    "pair-local-sn-lr024": {"lr": 0.024},
    "pair-local-sn-dlr05": {"d_lr_mult": 0.5},
    "pair-local-sn-dsteps2": {"d_steps": 2},
    "pair-local-sn-noise01": {"noise": 0.1},
    "pair-local-sn-mem": {"memory": True},
    # Research arms (round-2 research addendum, LEDGER): R3GAN
    # (arXiv:2501.05441) pairs the RpGAN loss with zero-centered
    # R1+R2 gradient penalties — the host owns its loss, so the
    # penalty the stock engine forbids is expressible HERE.
    "pair-local-r1r2": {"r1r2": 0.5},
    "pair-local-sn-r1r2": {"r1r2": 0.5},
    # Contrastive pairing pressure (GAN-CLS mismatched negatives,
    # LITERATURE #2, host-side): the real pair must also beat a
    # MISMATCHED real pair (another row's target, same neutral).
    "pair-local-con": {"cross": 0.5},
    "pair-local-sn-con": {"cross": 0.5},
    # Night-round axes (2026-12-04 extension): loss shape, the
    # neutral's role, mismatched-neutral negatives, ablation.
    "pair-local-hinge": {"loss": "hinge"},
    "pair-local-sn-hinge": {"loss": "hinge"},
    "pair-local-band": {"neutral": "band"},
    "pair-local-sn-band": {"neutral": "band"},
    "pair-zero": {"neutral": "zero"},
    "pair-local-xneut": {"cross_neutral": 0.5},
    # Round-2 wave-3 dose/timescale probes on the r1r2 arm (T13
    # follow-ups, LEDGER): stronger penalty, slower critic.
    "pair-local-r1r2-l2": {"r1r2": 2.0},
    "pair-local-r1r2-dlr05": {"r1r2": 0.5, "d_lr_mult": 0.5},
    # Hinge dead-zone probe (wave-2 finding): margin 1.0 is flat at
    # this game's initial gap scale (~0.01); margin 0.1 tests
    # whether the loss-shape axis lives at a matched scale.
    "pair-local-hinge-m01": {"loss": "hinge", "margin": 0.1},
    "pair-local-sn-hinge-m01": {"loss": "hinge", "margin": 0.1},
    # Round-2 wave-4 (LEDGER): dose continuation + compositions
    # of the measured wins (r1r2 dose, dsteps2, con).
    "pair-local-r1r2-l5": {"r1r2": 5.0},
    "pair-local-r1r2-l2-dsteps2": {"r1r2": 2.0, "d_steps": 2},
    "pair-local-sn-r1r2-l2": {"r1r2": 2.0},
    "pair-local-r1r2-l2-con": {"r1r2": 2.0, "cross": 0.5},
    # Round-2 wave-5 (LEDGER): compose dose + pairing pressure;
    # G-timescale pair on the best form; dose endpoint.
    "pair-local-r1r2-l5-con": {"r1r2": 5.0, "cross": 0.5},
    "pair-local-sn-r1r2-con": {"r1r2": 0.5, "cross": 0.5},
    "pair-local-r1r2-l2-xneut": {"r1r2": 2.0, "cross_neutral": 0.5},
    "pair-local-r1r2-l2-con-lr024": {"r1r2": 2.0, "cross": 0.5, "lr": 0.024},
    "pair-local-r1r2-l2-con-lr006": {"r1r2": 2.0, "cross": 0.5, "lr": 0.006},
    "pair-local-r1r2-l10": {"r1r2": 10.0},
    # Round-2 wave-6 (LEDGER): con dose bracket, both pairing
    # slots, dose fine point, hold-the-peak probes.
    "pair-local-r1r2-l2-con-w10": {"r1r2": 2.0, "cross": 1.0},
    "pair-local-r1r2-l2-con-w025": {"r1r2": 2.0, "cross": 0.25},
    "pair-local-r1r2-l2-both": {"r1r2": 2.0, "cross": 0.5, "cross_neutral": 0.5},
    "pair-local-r1r2-l35-con": {"r1r2": 3.5, "cross": 0.5},
    "pair-local-r1r2-l2-con-dlr01": {"r1r2": 2.0, "cross": 0.5, "d_lr_mult": 0.1},
    "pair-local-r1r2-l2-con-noise01": {"r1r2": 2.0, "cross": 0.5, "noise": 0.1},
    # Round-2 wave-7 (LEDGER): compose the three measured hold
    # mechanisms (dose / slow-D / fake-noise) on the con forms.
    "pair-local-r1r2-l35-con-noise01": {"r1r2": 3.5, "cross": 0.5, "noise": 0.1},
    "pair-local-r1r2-l2-con-dlr01-noise01": {"r1r2": 2.0, "cross": 0.5, "d_lr_mult": 0.1, "noise": 0.1},
    "pair-local-r1r2-l2-con-dlr003": {"r1r2": 2.0, "cross": 0.5, "d_lr_mult": 0.03},
    "pair-local-r1r2-l2-con-dlr003-dsteps2": {"r1r2": 2.0, "cross": 0.5, "d_lr_mult": 0.03, "d_steps": 2},
    "pair-local-r1r2-l35-con-dlr01": {"r1r2": 3.5, "cross": 0.5, "d_lr_mult": 0.1},
    "pair-local-r1r2-l2-con-noise02": {"r1r2": 2.0, "cross": 0.5, "noise": 0.2},
    # Round-2 wave-8 (LEDGER): the D-timescale axis around the
    # dlr003 discovery — edge, floor, and ablations of con/dose.
    "pair-local-r1r2-l2-con-dlr006": {"r1r2": 2.0, "cross": 0.5, "d_lr_mult": 0.06},
    "pair-local-r1r2-l2-con-dlr0015": {"r1r2": 2.0, "cross": 0.5, "d_lr_mult": 0.015},
    "pair-local-r1r2-l35-con-dlr003": {"r1r2": 3.5, "cross": 0.5, "d_lr_mult": 0.03},
    "pair-local-r1r2-l2-con-dlr003-noise01": {"r1r2": 2.0, "cross": 0.5, "d_lr_mult": 0.03, "noise": 0.1},
    "pair-local-r1r2-l2-dlr003": {"r1r2": 2.0, "d_lr_mult": 0.03},
    # Round-2 wave-9 (LEDGER): slow-D generality — SN critic,
    # global critic, memory channel, cliff edge.
    "pair-local-sn-dlr003": {"d_lr_mult": 0.03},
    "pair-local-r1r2-l2-dlr003-mem": {"r1r2": 2.0, "d_lr_mult": 0.03, "memory": True},
    "pair-local-r1r2-l2-con-dlr0045": {"r1r2": 2.0, "cross": 0.5, "d_lr_mult": 0.045},
    "pair-global-r1r2-dlr003": {"r1r2": 2.0, "d_lr_mult": 0.03},
    # Round-2 wave-10 (LEDGER): timescale fine points + dose at
    # slow D.
    "pair-local-r1r2-l2-con-dlr002": {"r1r2": 2.0, "cross": 0.5, "d_lr_mult": 0.02},
    "pair-local-r1r2-l2-con-dlr003-lr006": {"r1r2": 2.0, "cross": 0.5, "d_lr_mult": 0.03, "lr": 0.006},
    "pair-local-r1r2-l5-con-dlr003": {"r1r2": 5.0, "cross": 0.5, "d_lr_mult": 0.03},
}
PAIR_BASE_CRITIC = {"pair-local-ragan": PairLocal, "pair-global": PairGlobal,
                    "pair-local-sn-lr006": PairLocalSN, "pair-local-sn-lr024": PairLocalSN,
                    "pair-local-sn-dlr05": PairLocalSN, "pair-local-sn-dsteps2": PairLocalSN,
                    "pair-local-sn-noise01": PairLocalSN, "pair-local-sn-mem": PairLocalSN,
                    "pair-local-r1r2": PairLocal, "pair-local-sn-r1r2": PairLocalSN,
                    "pair-local-con": PairLocal, "pair-local-sn-con": PairLocalSN,
                    "pair-local-hinge": PairLocal, "pair-local-sn-hinge": PairLocalSN,
                    "pair-local-band": PairLocal, "pair-local-sn-band": PairLocalSN,
                    "pair-zero": PairLocal, "pair-local-xneut": PairLocal,
                    "pair-local-r1r2-l2": PairLocal, "pair-local-r1r2-dlr05": PairLocal,
                    "pair-local-hinge-m01": PairLocal, "pair-local-sn-hinge-m01": PairLocalSN,
                    "pair-local-r1r2-l5": PairLocal, "pair-local-r1r2-l2-dsteps2": PairLocal,
                    "pair-local-sn-r1r2-l2": PairLocalSN, "pair-local-r1r2-l2-con": PairLocal,
                    "pair-local-r1r2-l5-con": PairLocal, "pair-local-sn-r1r2-con": PairLocalSN,
                    "pair-local-r1r2-l2-xneut": PairLocal,
                    "pair-local-r1r2-l2-con-lr024": PairLocal,
                    "pair-local-r1r2-l2-con-lr006": PairLocal,
                    "pair-local-r1r2-l10": PairLocal,
                    "pair-local-r1r2-l2-con-w10": PairLocal,
                    "pair-local-r1r2-l2-con-w025": PairLocal,
                    "pair-local-r1r2-l2-both": PairLocal,
                    "pair-local-r1r2-l35-con": PairLocal,
                    "pair-local-r1r2-l2-con-dlr01": PairLocal,
                    "pair-local-r1r2-l2-con-noise01": PairLocal,
                    "pair-local-r1r2-l35-con-noise01": PairLocal,
                    "pair-local-r1r2-l2-con-dlr01-noise01": PairLocal,
                    "pair-local-r1r2-l2-con-dlr003": PairLocal,
                    "pair-local-r1r2-l2-con-dlr003-dsteps2": PairLocal,
                    "pair-local-r1r2-l35-con-dlr01": PairLocal,
                    "pair-local-r1r2-l2-con-noise02": PairLocal,
                    "pair-local-r1r2-l2-con-dlr006": PairLocal,
                    "pair-local-r1r2-l2-con-dlr0015": PairLocal,
                    "pair-local-r1r2-l35-con-dlr003": PairLocal,
                    "pair-local-r1r2-l2-con-dlr003-noise01": PairLocal,
                    "pair-local-r1r2-l2-dlr003": PairLocal,
                    "pair-local-sn-dlr003": PairLocalSN,
                    "pair-local-r1r2-l2-dlr003-mem": PairLocal,
                    "pair-local-r1r2-l2-con-dlr0045": PairLocal,
                    "pair-global-r1r2-dlr003": PairGlobal,
                    "pair-local-r1r2-l2-con-dlr002": PairLocal,
                    "pair-local-r1r2-l2-con-dlr003-lr006": PairLocal,
                    "pair-local-r1r2-l5-con-dlr003": PairLocal}


def train_pairwise(method, steps, seed=SEED, batch_size=32, eval_at=(), verbose=True, device=None):
    """One pairwise formulation, trained by the relativistic paired
    host (reviewed core arm — NOT the stock engine)."""
    cfg = dict(PAIR_CFG[method])
    memory = bool(cfg.get("memory"))
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(seed + sum(method.encode()) % 1000)
    train, heldout, net = harvest(seed)
    net.coda.to(device)
    n_tr = train["n"].to(device)
    yt = train["y_t"].to(device)
    yn = train["y_n"].to(device)
    mt = train["m_t"].to(device)
    heldout = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in heldout.items()}
    student = StudentNet(memory=memory).to(device)
    critic_cls = PAIR_CRITICS.get(method) or PAIR_BASE_CRITIC[method]
    critic = (critic_cls(RESP_DIM) if method.startswith("pair-global") else critic_cls()).to(device)
    lr = cfg.get("lr", 0.012)
    opt_g = torch.optim.Adam(student.parameters(), lr=lr, betas=(0.0, 0.999))
    opt_d = torch.optim.Adam(critic.parameters(), lr=lr * cfg.get("d_lr_mult", 1.0), betas=(0.0, 0.999))
    bce = F.binary_cross_entropy_with_logits
    n_rows = n_tr.shape[0]
    evals = {}
    t0 = time.time()
    last = {}

    def gen(idx):
        band_g, m_hat = student.band_candidate(n_tr[idx])
        y = net.coda(band_g)
        if memory:
            return torch.cat([y.reshape(len(idx), -1), m_hat.reshape(len(idx), -1)], dim=-1)
        return y.reshape(len(idx), -1)

    def pairs(idx):
        if memory:
            real = torch.cat([yt[idx].reshape(len(idx), -1), mt[idx].reshape(len(idx), -1)], dim=-1)
            neut = torch.cat([yn[idx].reshape(len(idx), -1), n_tr[idx].reshape(len(idx), -1)], dim=-1)
        else:
            real = yt[idx].reshape(len(idx), -1)
            src = cfg.get("neutral", "yn")
            if src == "band":
                neut = n_tr[idx].reshape(len(idx), -1)
            elif src == "zero":
                neut = torch.zeros_like(real)
            else:
                neut = yn[idx].reshape(len(idx), -1)
        return real, neut

    def rel_terms(s_r, s_f):
        """(d_loss, g_loss) for the configured relativistic loss shape."""
        if cfg.get("loss") == "hinge":
            mg = cfg.get("margin", 1.0)
            d = s_r - s_f
            return (F.relu(mg - d).mean() + F.relu(mg + d).mean(),
                    F.relu(mg + d).mean() + F.relu(mg - d).mean())
        return (bce(s_r - s_f, torch.ones_like(s_r)) + bce(s_f - s_r, torch.zeros_like(s_f)),
                bce(s_f - s_r, torch.ones_like(s_f)) + bce(s_r - s_f, torch.zeros_like(s_r)))

    for s in range(1, steps + 1):
        idx = torch.randint(0, n_rows, (batch_size,), device=device)
        real, neut = pairs(idx)
        noise = cfg.get("noise", 0.0)
        for _ in range(cfg.get("d_steps", 1)):
            with torch.no_grad():
                fake = gen(idx)
            if noise:
                fake_d = fake + noise * torch.randn_like(fake)
            else:
                fake_d = fake
            s_r = critic(real, neut)
            s_f = critic(fake_d, neut)
            if cfg.get("ragan"):
                d_loss = (bce(s_r - s_f.mean(), torch.ones_like(s_r))
                          + bce(s_f - s_r.mean(), torch.zeros_like(s_f)))
            else:
                d_loss, _ = rel_terms(s_r, s_f)
            if cfg.get("cross_neutral"):
                perm = torch.randperm(real.shape[0], device=device)
                s_fn = critic(fake_d, neut[perm])
                d_loss = d_loss + cfg["cross_neutral"] * (
                    bce(s_r - s_fn, torch.ones_like(s_r)) + bce(s_fn - s_r, torch.zeros_like(s_fn)))
            if cfg.get("cross"):
                perm = torch.randperm(real.shape[0], device=device)
                s_x = critic(real[perm], neut)
                d_loss = d_loss + cfg["cross"] * (bce(s_r - s_x, torch.ones_like(s_r))
                                                  + bce(s_x - s_r, torch.zeros_like(s_x)))
            if cfg.get("r1r2"):
                real_g = real.detach().clone().requires_grad_(True)
                fake_g = fake_d.detach().clone().requires_grad_(True)
                gr = torch.autograd.grad(critic(real_g, neut).sum(), real_g, create_graph=True)[0]
                gf = torch.autograd.grad(critic(fake_g, neut).sum(), fake_g, create_graph=True)[0]
                pen = 0.5 * (gr.flatten(1).pow(2).sum(1).mean() + gf.flatten(1).pow(2).sum(1).mean())
                d_loss = d_loss + cfg["r1r2"] * pen
            opt_d.zero_grad(); d_loss.backward(); opt_d.step()
        fake = gen(idx)
        if noise:
            fake = fake + noise * torch.randn_like(fake)
        s_r = critic(real, neut).detach()
        s_f = critic(fake, neut)
        if cfg.get("ragan"):
            g_loss = (bce(s_f - s_r.mean(), torch.ones_like(s_f))
                      + bce(s_r - s_f.mean(), torch.zeros_like(s_r)))
        else:
            _, g_loss = rel_terms(s_r, s_f)
        opt_g.zero_grad(); g_loss.backward(); opt_g.step()
        last = {"d_loss": float(d_loss), "g_loss": float(g_loss),
                "score_gap": float((s_r - s_f).mean())}
        if s in eval_at:
            evals[s] = evaluate(student, net.coda, heldout, memory=memory)
            evals[s]["losses"] = dict(last)
            if verbose:
                print(f"  [{method}] step {s}: paired_mse {evals[s]['paired_mse']:.4f} "
                      f"d_loss {last['d_loss']:.3f} gap {last['score_gap']:.3f}", flush=True)
    metrics = evaluate(student, net.coda, heldout, memory=memory)
    metrics.update({"method": method, "engine": "RelativisticPairedHost",
                    "preset": "pairwise-relativistic (reviewed core arm; additive, not unified_v17)",
                    "pg_version": _pkg_version("particlegan"), "core_version": _pkg_version("particle-sliders-core"),
                    "seed": seed, "steps": steps, "batch_size": batch_size,
                    "recipe_overrides": cfg, "wall_seconds": round(time.time() - t0, 2),
                    "trainable_params": sum(p.numel() for p in student.parameters()),
                    "final_losses": last,
                    "eval_at": {str(k): v for k, v in evals.items()}})
    return metrics


class PairedFormCritic(nn.Module):
    """D([G(x), neutral], [target, neutral]) as a critic ARCHITECTURE
    hosted by the stock engine (Mikkel's final form, 2026-12-05
    06:49 MT: the paired shape is mandatory; the formulation stays
    ParticleGAN's). The engine hands the critic (sample, cond) with
    cond = [target, neutral] and sample = sigma*eps on the real
    branch, sigma*eps + (G(x) - target)/response_scale on the fake
    branch — the SAME eps on both branches (the engine builds the
    fake from the real draw). candidate := target + rs*sample
    therefore reconstructs target + rs*sigma*eps (real) resp.
    G(x) + rs*sigma*eps (fake): a paired comparison under common
    noise. A SHARED per-position pair encoder E maps a pair to a
    scalar psi; score = psi([candidate, neutral]) - psi([target,
    neutral]). No raw candidate-target difference exists anywhere
    in the module: the comparison lives in the learned pair-
    relation space (the relativistic mechanism), so the anchored
    b - dist(y - t, n) form is excluded by construction. Training
    is 100% the stock ConditionalParticleGAN (unified_v17, recipe
    penalty, recipe optimizers); sigma / d_lr_mult move only
    through the engine's own knobs."""
    score_bound = 0

    def __init__(self, response_scale=1.0, width=128, sn=False, depth=2):
        super().__init__()
        self.rs = float(response_scale)
        wrap = nn.utils.spectral_norm if sn else (lambda m: m)
        layers = [wrap(nn.Linear(2 * D, width)), nn.GELU()]
        for _ in range(int(depth) - 1):
            layers += [wrap(nn.Linear(width, width)), nn.GELU()]
        layers.append(wrap(nn.Linear(width, 1)))
        self.enc = nn.Sequential(*layers)

    def psi(self, sample, neutral):
        B = sample.shape[0]
        s = sample.view(B, SEQ, D)
        n = neutral.view(B, SEQ, D)
        return self.enc(torch.cat([s, n], dim=-1)).squeeze(-1).mean(dim=-1)

    def forward(self, response, condition):
        target = condition[:, :RESP_DIM]
        neutral = condition[:, RESP_DIM:2 * RESP_DIM]
        candidate = target + self.rs * response
        return self.psi(candidate, neutral) - self.psi(target, neutral)


class PairedFormGmixCritic(nn.Module):
    """PairedFormCritic with the pair encoder E in the arch
    winner's per-position GMIX geometry (composition wave,
    2026-12-05): per position, [candidate_pos, neutral_pos]
    (2D) is mixed into 4 tokens x width 32, run through the
    _ArchSetBlock stack, mean+max pooled, and scored by a
    scalar head; psi = mean over positions. Same siamese
    structure (score = psi([cand, n]) - psi([target, n])),
    same cond = [target, neutral] construction, stock engine
    untouched. No spectral norm: the geometry carries RMSNorm
    throughout (as in the arch critic)."""
    score_bound = 0

    def __init__(self, response_scale=1.0, tokens=4, width=32):
        super().__init__()
        self.rs = float(response_scale)
        self.tokens = int(tokens)
        self.width = int(width)
        self.mix = nn.Linear(2 * D, tokens * width)
        self.pos = nn.Parameter(torch.zeros(1, 1, tokens, width))
        nn.init.normal_(self.pos, std=0.02)
        self.block = _ArchSetBlock(width, 4)
        self.out_norm = nn.RMSNorm(width, eps=1e-3)
        self.head = nn.Linear(2 * width, 1)
        _arch_xavier(self)

    def psi(self, sample, neutral):
        B = sample.shape[0]
        s = sample.view(B, SEQ, D)
        n = neutral.view(B, SEQ, D)
        x = torch.cat([s, n], dim=-1)
        t = self.mix(x).view(B, SEQ, self.tokens, self.width) + self.pos
        t = self.block(t.reshape(B * SEQ, self.tokens, self.width))
        t = t.view(B, SEQ, self.tokens, self.width)
        mean = self.out_norm(t.mean(dim=2))
        peak = self.out_norm(t.amax(dim=2))
        return self.head(torch.cat((mean, peak), dim=-1)).squeeze(-1).mean(dim=-1)

    def forward(self, response, condition):
        target = condition[:, :RESP_DIM]
        neutral = condition[:, RESP_DIM:2 * RESP_DIM]
        candidate = target + self.rs * response
        return self.psi(candidate, neutral) - self.psi(target, neutral)


PAIRFORM_GMIX = {"pairform-arch", "pairform-arch-s05", "pairform-arch-s035"}
PAIRFORM_ARCHG = {"pairform-archg-s05", "pairform-archg",
                  "pairform-archg-s035", "pairform-archg-s025",
                  "pairform-archg-s035-w256", "pairform-archg-s05-dlr03",
                  "pairform-archg-s02", "pairform-archg-s015",
                  "pairform-archg-s025-w256", "pairform-archg-s02-w256",
                  "pairform-archg-s01", "pairform-archg-s015-w256",
                  "pairform-archg-s0075", "pairform-archg-s01-w256",
                  "pairform-archg-s015-deep", "pairform-archg-s015-rs2"}  # arch G, MLP SN encoder


PAIRFORM_SN = {"pairform-sn", "pairform-sn-s05", "pairform-sn-dlr03",
               "pairform-sn-s05-dlr03", "pairform-sn-s05-dlr01",
               "pairform-sn-s05-dlr003", "pairform-sn-dlr01",
               "pairform-sn-s05-lr05", "pairform-sn-s035",
               "pairform-sn-s075", "pairform-sn-s05-w256",
               "pairform-sn-s05-w64", "pairform-sn-s035-w256",
               "pairform-sn-s025", "pairform-sn-s025-w256",
               "pairform-sn-s035-w384", "pairform-archg-s05",
               "pairform-archg", "pairform-archg-s035", "pairform-archg-s025",
               "pairform-archg-s035-w256", "pairform-archg-s05-dlr03",
               "pairform-archg-s02", "pairform-archg-s015",
               "pairform-archg-s025-w256", "pairform-archg-s02-w256",
               "pairform-archg-s01", "pairform-archg-s015-w256",
               "pairform-archg-s0075", "pairform-archg-s01-w256",
               "pairform-archg-s015-deep", "pairform-archg-s015-rs2"}


# ================================================================
# ARCHITECTURE PORT — the arch lane's cycle28 winner, adapted to
# this toy (Mikkel, 2026-12-05 06:47 MT: "take the winner and
# adapt it to your toy along with particlegan newest").
# Formulation is untouched: these methods run through the STOCK
# ConditionalParticleGAN (unified_v17) via train_pgan — only the
# G/D architecture changes. G: the Anima Branch geometry (down ->
# router MLP -> q@P.T attention over the shared cloud -> branch
# MLP -> zero-init up) in this toy's band-exit form (their toy
# places branches inside attention blocks; this toy's adapter
# site is the band exit — same branch math, same dims D=64/SEQ=12).
# D: their gmix critic classes, ported verbatim (dims identical).
# Configs: ARCH_BASE = the Anima base; ARCH_WINNER = cycle28
# dperpos (rank 16, bank 256x4, f_width 96, critic tokens 16,
# per-position critic scoring; everything else base).
# ================================================================

def _arch_mlp(inp, out, width):
    layers = []
    for n in (inp, width, width):
        layers.extend((nn.Linear(n, width), nn.LeakyReLU(0.2)))
    layers.append(nn.Linear(width, out))
    return nn.Sequential(*layers)


class BranchSlider(nn.Module):
    """Anima Branch (arch toy form) as a band-exit adapter."""
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        rank, pdim = cfg["rank"], cfg["particle_dim"]
        self.particles = nn.Parameter(torch.randn(cfg["n_particles"], pdim))
        self.down = nn.Linear(D, rank, bias=False)
        nn.init.kaiming_uniform_(self.down.weight, a=5 ** 0.5)
        self.router = _arch_mlp(rank, pdim, cfg["router_width"])
        self.net = _arch_mlp(rank + pdim, rank, cfg["f_width"])
        self.up = nn.Linear(rank, D, bias=False)
        nn.init.zeros_(self.up.weight)

    def delta(self, h):
        cfg = self.cfg
        u = self.down(h)
        q = self.router(u)
        logits = q @ self.particles.T / math.sqrt(self.particles.shape[1])
        a = torch.softmax(logits / float(cfg["temp"]), dim=-1)
        z = a @ self.particles
        return (float(cfg["alpha"]) / float(cfg["rank"])) * self.up(
            self.net(torch.cat((u, z), dim=-1)))

    def forward(self, h):
        return h + self.delta(h)


class ArchStudentNet(nn.Module):
    """StudentNet interface (slider + band_candidate) over BranchSlider."""
    def __init__(self, cfg):
        super().__init__()
        self.slider = BranchSlider(cfg)
        self.memory_head = None

    def band_candidate(self, n):
        return self.slider(n), None


class _ArchSetBlock(nn.Module):
    """Pre-norm self-attention + SiLU FFN block (core _SetBlock form)."""
    def __init__(self, width, n_heads, ffn_mult=2.0):
        super().__init__()
        self.n_heads = int(n_heads)
        self.norm1 = nn.RMSNorm(width, eps=1e-3)
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.norm2 = nn.RMSNorm(width, eps=1e-3)
        hidden = max(1, int(round(width * ffn_mult)))
        self.ffn = nn.Sequential(nn.Linear(width, hidden), nn.SiLU(),
                                 nn.Linear(hidden, width))

    def forward(self, h):
        bsz, seq, width = h.shape
        heads, dh = self.n_heads, width // self.n_heads
        q, k, v = self.qkv(self.norm1(h)).chunk(3, dim=-1)
        q = q.view(bsz, seq, heads, dh).transpose(1, 2)
        k = k.view(bsz, seq, heads, dh).transpose(1, 2)
        v = v.view(bsz, seq, heads, dh).transpose(1, 2)
        scores = (q @ k.transpose(-2, -1)) / (dh ** 0.5)
        a = torch.softmax(scores.float(), dim=-1).to(dtype=h.dtype) @ v
        a = a.transpose(1, 2).reshape(bsz, seq, width)
        h = h + self.out(a)
        return h + self.ffn(self.norm2(h))


def _arch_xavier(module):
    for m in module.modules():
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)


class ArchGlobalMixCritic(nn.Module):
    """Anima gmix critic (arch toy GlobalMixCritic, verbatim dims)."""
    score_bound = 0

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        tokens, width = int(cfg["d_tokens"]), int(cfg["d_width"])
        in_dim = RESP_DIM
        self.cond_proj = None
        if cfg["d_cond"] == "concat":
            self.cond_proj = nn.Linear(COND_DIM, 128)
            in_dim += 128
        self.mix = nn.Linear(in_dim, tokens * width)
        self.pos = nn.Parameter(torch.zeros(1, tokens, width)) if cfg["d_pos"] else None
        if self.pos is not None:
            nn.init.normal_(self.pos, std=0.02)
        self.blocks = nn.ModuleList(
            [_ArchSetBlock(width, int(cfg["d_heads"]), ffn_mult=float(cfg["d_ffn_mult"]))
             for _ in range(int(cfg["d_layers"]))])
        self.out_norm = (nn.RMSNorm(width, eps=1e-3) if cfg["d_out_norm"]
                         else nn.Identity())
        pooled = 2 * width if cfg["d_pool"] == "meanmax" else width
        self.head = nn.Linear(pooled, 1)
        _arch_xavier(self)
        nn.init.normal_(self.mix.bias, std=0.02)

    def forward(self, response, condition):
        x = response
        if self.cond_proj is not None:
            x = torch.cat([x, self.cond_proj(condition)], dim=-1)
        bsz = x.shape[0]
        tokens = self.mix(x).view(bsz, self.cfg["d_tokens"], self.cfg["d_width"])
        if self.pos is not None:
            tokens = tokens + self.pos
        for blk in self.blocks:
            tokens = blk(tokens)
        mean = self.out_norm(tokens.mean(dim=1))
        if self.cfg["d_pool"] == "meanmax":
            peak = self.out_norm(tokens.amax(dim=1))
            return self.head(torch.cat((mean, peak), dim=-1)).squeeze(-1)
        return self.head(mean).squeeze(-1)


class ArchPerPositionCritic(nn.Module):
    """Arch toy PerPositionCritic, verbatim: per-position gmix scoring."""
    score_bound = 0

    def __init__(self, cfg):
        super().__init__()
        width, tokens = 32, 4
        self.mix = nn.Linear(D, tokens * width)
        self.pos = nn.Parameter(torch.zeros(1, 1, tokens, width))
        nn.init.normal_(self.pos, std=0.02)
        self.block = _ArchSetBlock(width, 4)
        self.out_norm = nn.RMSNorm(width, eps=1e-3)
        self.head = nn.Linear(2 * width, 1)
        _arch_xavier(self)

    def forward(self, response, condition):
        B = response.shape[0]
        r = response.view(B * SEQ, D)
        tokens = self.mix(r).view(B, SEQ, 4, 32) + self.pos
        tokens = self.block(tokens.reshape(B * SEQ, 4, 32)).view(B, SEQ, 4, 32)
        mean = self.out_norm(tokens.mean(dim=2))
        peak = self.out_norm(tokens.amax(dim=2))
        scores = self.head(torch.cat((mean, peak), dim=-1)).squeeze(-1)
        return scores.mean(dim=-1)


ARCH_BASE = dict(rank=8, n_particles=128, particle_dim=4, alpha=8.0,
                 temp=1.0, router_width=16, f_width=48,
                 d_tokens=8, d_width=48, d_layers=1, d_heads=4,
                 d_cond="none", d_per_position=False, d_pool="meanmax",
                 d_pos=True, d_ffn_mult=2.0, d_out_norm=True)
ARCH_WINNER = dict(ARCH_BASE, rank=16, n_particles=256, f_width=96,
                   d_tokens=16, d_per_position=True)
ARCH_CFG = {"arch-base": ARCH_BASE, "arch-winner": ARCH_WINNER}


def make_arch_critic(cfg):
    return ArchPerPositionCritic(cfg) if cfg["d_per_position"] else ArchGlobalMixCritic(cfg)


def _pkg_version(name):
    try:
        from importlib.metadata import version
        return version(name)
    except Exception:
        return "unknown"

# ---------------------------------------------------------------- metrics (diagnostics only)

@torch.no_grad()
def evaluate(student: StudentNet | None, coda, data, memory=False):
    n, y_t = data["n"], data["y_t"]
    if student is None:
        y_g = data["y_n"]; m_hat = None
    else:
        band_g, m_hat = student.band_candidate(n)
        y_g = coda(band_g)
    paired_mse = float(F.mse_loss(y_g, y_t))
    paired_cos = float(F.cosine_similarity(y_g.reshape(-1, D), y_t.reshape(-1, D), dim=-1).mean())
    flat_g = y_g.reshape(-1, D); flat_t = y_t.reshape(-1, D); flat_n = n.reshape(-1, D)
    dn = torch.cdist(flat_n, flat_n); dn.fill_diagonal_(float("inf"))
    nbrs = dn.topk(7, largest=False).indices
    cand_idx = torch.cat([torch.arange(flat_t.shape[0], device=flat_t.device)[:, None], nbrs], dim=1)
    dmat = ((flat_g[:, None, :] - flat_t[cand_idx]) ** 2).mean(dim=-1)
    pair_id = float((dmat.argmin(dim=1) == 0).float().mean())
    pooled = float((flat_g.mean(0) - flat_t.mean(0)).pow(2).mean()
                   + (flat_g.std(0) - flat_t.std(0)).pow(2).mean())
    out = {"paired_mse": paired_mse, "paired_cosine": paired_cos,
           "pair_id_accuracy": pair_id, "pooled_meanstd_dist": pooled,
           "baseline_paired_mse": float(F.mse_loss(data["y_n"], y_t))}
    out["paired_mse_ratio_vs_baseline"] = paired_mse / out["baseline_paired_mse"]
    if memory and m_hat is not None:
        out["memory_paired_mse"] = float(F.mse_loss(m_hat, data["m_t"]))
        out["memory_baseline_mse"] = float(F.mse_loss(n, data["m_t"]))
    return out


@torch.no_grad()
def swap_diagnostic(data):
    y_t = data["y_t"]
    perm = torch.randperm(y_t.shape[0])
    return {"paired_mse": float(F.mse_loss(y_t[perm], y_t)), "pooled_meanstd_dist": 0.0,
            "note": "pooled-perfect, pair-destroyed"}


def analytic_ceiling():
    _, heldout, _ = harvest()
    delta = (heldout["t_band"] - heldout["n"]).reshape(-1, D)
    sv = torch.linalg.svdvals(delta - delta.mean(0))
    e = sv ** 2
    return {"top8_energy_fraction": float(e[:RANK].sum() / e.sum()), "rank": RANK, "width": D}

# ---------------------------------------------------------------- training via the core

# Phase-2 iteration configs: method name -> recipe_overrides.
# Each entry changes exactly ONE lever vs its base method (see LEDGER.md).
METHOD_RATES = {
    # Iter 1: TTUR — slow the local critic (d_lr_mult 0.25) so it stays in
    # the informative regime instead of separating and destroying the peak.
    "direct-local-dlr025": {"d_lr_mult": 0.25},
    # Iter 4: TTUR dose-response — d_lr_mult 0.1 (curve: 1.0 / 0.25 / 0.1).
    "direct-local-dlr01": {"d_lr_mult": 0.1},
    # Iter 7 (vs standing best SN): TTUR on the SN critic — d_lr_mult 0.25.
    "direct-local-sn-dlr025": {"d_lr_mult": 0.25},
    # Iter 12 (vs standing best SN): halve the base lr (0.014 -> 0.007).
    "direct-local-sn-lr05": {"lr": 0.007},
    # Round-2 wave-9 CONTROL: the pointwise winner's recipe at the
    # pair form's winning timescale (d_lr_mult 0.03; sigma 0.5 via
    # METHOD_ENGINE). Tests whether slow-D is pair-specific.
    "direct-local-sn-sigma05-dlr003": {"d_lr_mult": 0.03},
    # Paired-form campaign: d_lr_mult / lr are RECIPE overrides
    # (the engine constructor rejects d_lr_mult as a kwarg;
    # sigma belongs in METHOD_ENGINE only — a duplicated sigma
    # block briefly sat here shadowed by the dlr entries below
    # and crashed the wave-3 arms that had no dlr entry; removed
    # 2026-12-05. Wave-2 results unaffected: the later dlr keys
    # shadowed the stray sigma keys, verified in their JSONs.)
    # Wave 2 combos: SN + sigma 0.5 (METHOD_ENGINE) + slow D.
    "pairform-sn-s05-dlr03": {"d_lr_mult": 0.3},
    "pairform-sn-s05-dlr01": {"d_lr_mult": 0.1},
    "pairform-sn-s05-dlr003": {"d_lr_mult": 0.03},
    "pairform-sn-dlr01": {"d_lr_mult": 0.1},
    # Restored 2026-12-05 (were eaten by the wave-2 double-
    # replace; their earlier runs silently used overrides {}
    # — see the wave-2 correction in LEDGER.md).
    "pairform-dlr01": {"d_lr_mult": 0.1},
    "pairform-dlr003": {"d_lr_mult": 0.03},
    "pairform-sn-dlr03": {"d_lr_mult": 0.3},
    # Wave 3: halve the base lr (G-side orbit settling; cf.
    # direct-local-sn-lr05) on the wave-1 winner.
    "pairform-sn-s05-lr05": {"lr": 0.007},
    "pairform-archg-s05-dlr03": {"d_lr_mult": 0.3},
}

# Phase-2: method name -> extra ConditionalParticleGAN kwargs (ONE lever).
METHOD_ENGINE = {
    # Iter 2: sigma 2.0 — double the residual game's noise level.
    "direct-local-sigma2": {"sigma": 2.0},
    # Iter 3: response_scale 2.0 — halve the residual gain in critic space.
    "direct-local-rs2": {"response_scale": 2.0},
    # Iter 11 (vs standing best SN): sigma 0.5 — sharpen the residual game.
    "direct-local-sn-sigma05": {"sigma": 0.5},
    "pairform-s05": {"sigma": 0.5},
    "pairform-s025": {"sigma": 0.25},
    "pairform-sn-s05": {"sigma": 0.5},
    # Paired-form campaign (2026-12-05): D([G(x), neutral],
    # [target, neutral]) as a critic architecture in the stock
    # engine. dlr levers are recipe overrides; sigma via METHOD_ENGINE.
    "pairform-sn-s05-dlr03": {"sigma": 0.5},
    "pairform-sn-s05-dlr01": {"sigma": 0.5},
    "pairform-sn-s05-dlr003": {"sigma": 0.5},
    "pairform-sn-s05-lr05": {"sigma": 0.5},
    "pairform-sn-s035": {"sigma": 0.35},
    "pairform-sn-s075": {"sigma": 0.75},
    "pairform-sn-s05-w256": {"sigma": 0.5},
    "pairform-sn-s05-w64": {"sigma": 0.5},
    "pairform-sn-s035-w256": {"sigma": 0.35},
    "pairform-sn-s025": {"sigma": 0.25},
    "pairform-sn-s025-w256": {"sigma": 0.25},
    "pairform-sn-s035-w384": {"sigma": 0.35},
    "pairform-arch-s05": {"sigma": 0.5},
    "pairform-arch-s035": {"sigma": 0.35},
    "pairform-archg-s05": {"sigma": 0.5},
    "pairform-archg-s035": {"sigma": 0.35},
    "pairform-archg-s025": {"sigma": 0.25},
    "pairform-archg-s035-w256": {"sigma": 0.35},
    "pairform-archg-s05-dlr03": {"sigma": 0.5},
    "pairform-archg-s02": {"sigma": 0.2},
    "pairform-archg-s015": {"sigma": 0.15},
    "pairform-archg-s025-w256": {"sigma": 0.25},
    "pairform-archg-s02-w256": {"sigma": 0.2},
    "pairform-archg-s01": {"sigma": 0.1},
    "pairform-archg-s015-w256": {"sigma": 0.15},
    "pairform-archg-s0075": {"sigma": 0.075},
    "pairform-archg-s01-w256": {"sigma": 0.1},
    "pairform-archg-s015-deep": {"sigma": 0.15},
    "pairform-archg-s015-rs2": {"sigma": 0.15, "response_scale": 2.0},
    # Wave 3 (vs standing best sn-sigma05, iters 13-18). Entries that
    # build on sn-sigma05 carry sigma 0.5 as inherited context; the ONE
    # change per entry is named in its comment.
    # Iter 13: sigma dose — 0.25 (sharpen further).
    "direct-local-sn-sigma025": {"sigma": 0.25},
    # Iter 14: + slider rank 16 on sn-sigma05.
    "direct-local-sn-sigma05-rank16": {"sigma": 0.5},
    # Iter 15: + critic width 256 on sn-sigma05.
    "direct-local-sn-sigma05-w256": {"sigma": 0.5},
    # Iter 16: + memory head on sn-sigma05.
    "direct-local-sn-sigma05-mem": {"sigma": 0.5},
    # Iter 17: sigma dose — 0.75 (bracket 0.5 vs 1.0).
    "direct-local-sn-sigma075": {"sigma": 0.75},
    # Iter 18: + response_scale 0.5 on sn-sigma05 (sharpen via gain).
    "direct-local-sn-sigma05-rs05": {"sigma": 0.5, "response_scale": 0.5},
    # Flexible-Lipschitz round: arms 1-2 inherit the winner's sigma 0.5
    # (the ONE change is the critic's Lipschitz mechanism); arm 3
    # starts at stock sigma 1.0 and the harness controller moves it.
    "direct-local-snscale": {"sigma": 0.5},
    "direct-local-softband": {"sigma": 0.5},
    "direct-local-adapsigma": {"sigma": 1.0},
    # Round-2 wave-9 control: winner's sigma for the dlr003 A/B.
    "direct-local-sn-sigma05-dlr003": {"sigma": 0.5},
}

# Flexible-Lipschitz arm 3: adaptive coupling. The harness owns the
# step loop; between steps it adjusts the engine's sigma attribute
# (a plain float the engine reads per batch) with a band controller
# on the measured d_loss: keep the critic in the [0.40, 0.60] band
# where the SN winner lives — d_loss below band (critic separating)
# softens the game (sigma up), above band sharpens it (sigma down).
ADAPTIVE_SIGMA_METHODS = {"direct-local-adapsigma"}
ADAPTIVE_SIGMA_BAND = (0.40, 0.60)
ADAPTIVE_SIGMA_WINDOW = 50
ADAPTIVE_SIGMA_CLAMP = (0.25, 2.0)

# Phase-2: method name -> local-critic kind (see make_local_critic).
METHOD_CRITIC = {
    # Iter 5: spectral-norm local critic.
    "direct-local-sn": "local-sn",
    # Iter 6: FiLM-conditioned local critic.
    "direct-local-film": "local-film",
    # Iter 7: narrower local critic (width 64 vs 128).
    "direct-local-w64": "local-w64",
    # Iter 8: wider local critic (width 256 vs 128).
    "direct-local-w256": "local-w256",
    # Iter 9: bounded-logit local critic.
    "direct-local-bounded": "local-bounded",
    # Wave 2 (vs standing best SN, iters 7-12): SN-family kinds.
    "direct-local-sn-dlr025": "local-sn",
    "direct-local-sn-lr05": "local-sn",
    "direct-local-sn-sigma05": "local-sn",
    "direct-local-sn-sigma05-dlr003": "local-sn",
    "direct-local-sn-w256": "local-sn-w256",
    "direct-local-sn-mem": "local-sn",
    "direct-local-sn-rank16": "local-sn",
    # Wave 3 kinds.
    "direct-local-sn-sigma025": "local-sn",
    "direct-local-sn-sigma05-rank16": "local-sn",
    "direct-local-sn-sigma05-w256": "local-sn-w256",
    "direct-local-sn-sigma05-mem": "local-sn",
    "direct-local-sn-sigma075": "local-sn",
    "direct-local-sn-sigma05-rs05": "local-sn",
    # Flexible-Lipschitz round (Mikkel, 2026-12-04 23:19 MT).
    "direct-local-snscale": "local-snscale",
    "direct-local-softband": "local-softband",
    "direct-local-adapsigma": "local-sn",
}

# Phase-2: method name -> StudentNet kwargs (ONE lever).
METHOD_STUDENT = {
    # Iter 10: memory-prediction head on a DIRECT variant — the student
    # predicts pass-2 memory and mixes it into the slider control, but
    # the critic stays the plain local critic on the response only:
    # no teacher state (m_t) ever reaches the critic or any loss.
    "direct-local-mem": {"memory": True},
    # Iter 11: adapter capacity — slider rank 16 vs 8.
    "direct-local-rank16": {"rank": 16},
    # Iter 12: adapter capacity — slider rank 4 vs 8.
    "direct-local-rank4": {"rank": 4},
    # Wave 2 (vs standing best SN): memory head / rank on the SN critic.
    "direct-local-sn-mem": {"memory": True},
    "direct-local-sn-rank16": {"rank": 16},
    # Wave 3 (vs standing best sn-sigma05): rank / memory additions.
    "direct-local-sn-sigma05-rank16": {"rank": 16},
    "direct-local-sn-sigma05-mem": {"memory": True},
}


def _seed_key(method):
    """Seed derivation key: iteration variants share their base method's
    seed so comparisons against the seeded entry are apples-to-apples."""
    for base in ("direct-local", "direct", "anchored", "memory"):
        if method == base or method.startswith(base + "-"):
            return base
    return method


PAIRFORM_DEPTH = {"pairform-archg-s015-deep": 3}


PAIRFORM_WIDTH = {"pairform-sn-s05-w256": 256, "pairform-sn-s05-w64": 64,
                  "pairform-sn-s035-w256": 256, "pairform-sn-s025-w256": 256,
                  "pairform-sn-s035-w384": 384,
                  "pairform-archg-s035-w256": 256,
                  "pairform-archg-s025-w256": 256,
                  "pairform-archg-s02-w256": 256,
                  "pairform-archg-s015-w256": 256,
                  "pairform-archg-s01-w256": 256}


def train_pgan(method, steps, seed=SEED, batch_size=32, eval_at=(),
               rates=None, verbose=True, device=None):
    """One formulation, trained end-to-end by ConditionalParticleGAN."""
    from particle_sliders.engine import ConditionalParticleGAN
    memory = (method == "memory")
    if rates is None:
        rates = METHOD_RATES.get(method, {})
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(seed + sum(_seed_key(method).encode()) % 1000)
    train, heldout, net = harvest(seed)
    rows, conds = make_rows(train, memory=memory,
                            cond_mode="pair" if method.startswith("pairform") else "std")
    rows = [ToyRow(payload=r.payload.to(device), target=r.target.to(device),
                   neutral=r.neutral.to(device)) for r in rows]
    conds = conds.to(device)
    heldout = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in heldout.items()}
    net.coda.to(device)
    student_kw = METHOD_STUDENT.get(method, {})
    if method in ARCH_CFG:
        student = ArchStudentNet(ARCH_CFG[method]).to(device)
    elif method in PAIRFORM_GMIX or method in PAIRFORM_ARCHG:
        student = ArchStudentNet(ARCH_WINNER).to(device)
    else:
        student = StudentNet(memory=memory or bool(student_kw.get("memory")),
                             rank=student_kw.get("rank", RANK)).to(device)
    backend = ToyResponse(student, net.coda, memory=memory)
    if method in ARCH_CFG:
        critic = make_arch_critic(ARCH_CFG[method]).to(device)
    elif method in PAIRFORM_GMIX:
        critic = PairedFormGmixCritic(
            response_scale=METHOD_ENGINE.get(method, {}).get("response_scale", 1.0)).to(device)
    elif method.startswith("pairform"):
        critic = PairedFormCritic(
            response_scale=METHOD_ENGINE.get(method, {}).get("response_scale", 1.0),
            width=PAIRFORM_WIDTH.get(method, 128),
            depth=PAIRFORM_DEPTH.get(method, 2),
            sn=method in PAIRFORM_SN).to(device)
    elif method == "direct":
        critic = DirectCritic(2 * RESP_DIM if memory else RESP_DIM).to(device)
    elif method.startswith("direct-local") or method.startswith("direct-mem"):
        critic = make_local_critic(METHOD_CRITIC.get(method, "local")).to(device)
    elif method == "memory":
        critic = MemoryAnchoredCritic().to(device)
    else:
        critic = AnchoredCritic(RESP_DIM).to(device)
    game = ConditionalParticleGAN(
        backend, rows, critic, conditions=conds, particles=backend.particles,
        preset="unified_v17", optimizer_dense_profile="recipe",
        response_domain="continuous_vector", penalty_input_domain="continuous",
        total_steps=steps, seed=seed + sum(_seed_key(method).encode()) % 1000,
        batch_size=batch_size, recipe_overrides=rates or {},
        **METHOD_ENGINE.get(method, {}),
    )
    evals = {}
    t0 = time.time()
    last = None
    dloss_window = []
    sigma_traj = {}
    for s in range(1, steps + 1):
        last = game.step()
        if method in ADAPTIVE_SIGMA_METHODS:
            dloss_window.append(float(last["d_loss"]))
            if s % ADAPTIVE_SIGMA_WINDOW == 0 and dloss_window:
                m = sum(dloss_window) / len(dloss_window)
                lo, hi = ADAPTIVE_SIGMA_BAND
                if m > hi:
                    game.sigma = max(ADAPTIVE_SIGMA_CLAMP[0], game.sigma * 0.87)
                elif m < lo:
                    game.sigma = min(ADAPTIVE_SIGMA_CLAMP[1], game.sigma * 1.15)
                dloss_window = []
        if s in eval_at:
            evals[s] = evaluate(student, net.coda, heldout, memory=memory)
            evals[s]["losses"] = {k: float(last[k]) for k in ("d_loss", "g_loss", "d_adv", "d_pen")}
            if method in ADAPTIVE_SIGMA_METHODS:
                sigma_traj[str(s)] = game.sigma
            if verbose:
                print(f"  [{method}] step {s}: paired_mse {evals[s]['paired_mse']:.4f} "
                      f"ratio {evals[s]['paired_mse_ratio_vs_baseline']:.3f} "
                      f"d_loss {last['d_loss']:.3f} g_loss {last['g_loss']:.3f}", flush=True)
    metrics = evaluate(student, net.coda, heldout, memory=memory)
    metrics.update({"method": method, "engine": "ConditionalParticleGAN",
                    "preset": "unified_v17", "pg_version": _pkg_version("particlegan"), "core_version": _pkg_version("particle-sliders-core"),
                    "seed": seed, "steps": steps, "batch_size": batch_size,
                    "recipe_overrides": rates or {},
                    "wall_seconds": round(time.time() - t0, 2),
                    "trainable_params": sum(p.numel() for p in student.parameters()),
                    "final_losses": {k: last[k] for k in ("g_loss", "d_loss", "g_adv", "d_adv", "d_pen")},
                    "sigma_trajectory": sigma_traj,
                    "eval_at": {str(k): v for k, v in evals.items()}})
    return metrics


ALL_METHODS = ["baseline", "direct", "direct-local", "anchored", "memory", "swap",
               "direct-local-dlr025", "direct-local-dlr01",
               "direct-local-sigma2", "direct-local-rs2",
               "direct-local-sn", "direct-local-film",
               "direct-local-w64", "direct-local-w256", "direct-local-bounded",
               "direct-local-mem", "direct-local-rank16", "direct-local-rank4",
               "direct-local-sn-dlr025", "direct-local-sn-lr05", "direct-local-sn-sigma05",
               "direct-local-sn-w256", "direct-local-sn-mem", "direct-local-sn-rank16",
               "direct-local-sn-sigma025", "direct-local-sn-sigma05-rank16",
               "direct-local-sn-sigma05-w256", "direct-local-sn-sigma05-mem",
               "direct-local-sn-sigma075", "direct-local-sn-sigma05-rs05",
               "direct-local-snscale", "direct-local-softband", "direct-local-adapsigma",
               "pair-local", "pair-local-sn", "pair-local-snscale", "pair-local-softband",
               "pair-global", "pair-local-ragan", "pair-local-sn-lr006", "pair-local-sn-lr024",
               "pair-local-sn-dlr05", "pair-local-sn-dsteps2", "pair-local-sn-noise01",
               "pair-local-sn-mem", "pair-local-r1r2", "pair-local-sn-r1r2",
               "pair-local-con", "pair-local-sn-con", "pair-local-hinge",
               "pair-local-sn-hinge", "pair-local-band", "pair-local-sn-band",
               "pair-zero", "pair-local-xneut", "pair-local-r1r2-l2",
               "pair-local-r1r2-dlr05", "pair-local-hinge-m01",
               "pair-local-sn-hinge-m01", "pair-local-r1r2-l5",
               "pair-local-r1r2-l2-dsteps2", "pair-local-sn-r1r2-l2",
               "pair-local-r1r2-l2-con", "pair-local-r1r2-l5-con",
               "pair-local-sn-r1r2-con", "pair-local-r1r2-l2-xneut",
               "pair-local-r1r2-l2-con-lr024", "pair-local-r1r2-l2-con-lr006",
               "pair-local-r1r2-l10", "pair-local-r1r2-l2-con-w10",
               "pair-local-r1r2-l2-con-w025", "pair-local-r1r2-l2-both",
               "pair-local-r1r2-l35-con", "pair-local-r1r2-l2-con-dlr01",
               "pair-local-r1r2-l2-con-noise01", "pair-local-r1r2-l35-con-noise01",
               "pair-local-r1r2-l2-con-dlr01-noise01", "pair-local-r1r2-l2-con-dlr003", "pair-local-r1r2-l2-con-dlr003-dsteps2",
               "pair-local-r1r2-l35-con-dlr01", "pair-local-r1r2-l2-con-noise02",
               "pair-local-r1r2-l2-con-dlr006", "pair-local-r1r2-l2-con-dlr0015",
               "pair-local-r1r2-l35-con-dlr003", "pair-local-r1r2-l2-con-dlr003-noise01",
               "pair-local-r1r2-l2-dlr003", "pair-local-sn-dlr003",
               "pair-local-r1r2-l2-dlr003-mem", "pair-local-r1r2-l2-con-dlr0045",
               "pair-global-r1r2-dlr003", "direct-local-sn-sigma05-dlr003",
               "pair-local-r1r2-l2-con-dlr002", "pair-local-r1r2-l2-con-dlr003-lr006",
               "pair-local-r1r2-l5-con-dlr003", "arch-base", "arch-winner",
               "pairform", "pairform-s05", "pairform-s025", "pairform-sn",
               "pairform-sn-s05", "pairform-dlr025", "pairform-dlr01",
               "pairform-dlr003", "pairform-sn-dlr03",
               "pairform-sn-s05-dlr03", "pairform-sn-s05-dlr01",
               "pairform-sn-s05-dlr003", "pairform-sn-dlr01",
               "pairform-sn-s05-lr05", "pairform-sn-s035", "pairform-sn-s075",
               "pairform-sn-s05-w256", "pairform-sn-s05-w64",
               "pairform-sn-s035-w256", "pairform-sn-s025",
               "pairform-sn-s025-w256", "pairform-sn-s035-w384",
               "pairform-arch", "pairform-arch-s05", "pairform-arch-s035",
               "pairform-archg-s05", "pairform-archg", "pairform-archg-s035",
               "pairform-archg-s025", "pairform-archg-s035-w256",
               "pairform-archg-s05-dlr03", "pairform-archg-s02",
               "pairform-archg-s015", "pairform-archg-s025-w256",
               "pairform-archg-s02-w256", "pairform-archg-s01",
               "pairform-archg-s015-w256", "pairform-archg-s0075",
               "pairform-archg-s01-w256", "pairform-archg-s015-deep",
               "pairform-archg-s015-rs2"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=ALL_METHODS)
    ap.add_argument("--tag", default=None, help="output filename stem (default: method name)")
    ap.add_argument("--seed", type=int, default=SEED,
                    help="campaign seed (drives harvest + training RNG); default is the frozen campaign seed")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--eval-at", default="500,1000,2000,3000")
    ap.add_argument("--outdir", default="results-pgan")
    args = ap.parse_args()
    eval_at = tuple(int(x) for x in args.eval_at.split(",") if int(x) <= args.steps)
    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)

    def save(obj, name):
        p = outdir / f"{name}.json"
        p.write_text(json.dumps(obj, indent=2))
        print(json.dumps({k: v for k, v in obj.items() if k != "eval_at"}, indent=2))
        print(f"-> {p}", flush=True)

    if args.all:
        _, heldout, net = harvest()
        base = evaluate(None, net.coda, heldout); base["method"] = "baseline_no_adapter"
        save(base, "baseline")
        save(swap_diagnostic(heldout), "swap")
        save(analytic_ceiling(), "ceiling_analytic")
        for m in ["direct", "anchored", "memory"]:
            save(train_pgan(m, steps=args.steps, eval_at=eval_at, seed=args.seed), m)
        return
    if args.method == "baseline":
        _, heldout, net = harvest(args.seed)
        m = evaluate(None, net.coda, heldout); m["method"] = "baseline_no_adapter"; save(m, "baseline")
    elif args.method == "swap":
        _, heldout, _ = harvest(args.seed); save(swap_diagnostic(heldout), "swap")
    elif args.method.startswith("pair-"):
        save(train_pairwise(args.method, steps=args.steps, eval_at=eval_at, seed=args.seed),
             args.tag or args.method)
    else:
        save(train_pgan(args.method, steps=args.steps, eval_at=eval_at, seed=args.seed),
             args.tag or args.method)


if __name__ == "__main__":
    main()
