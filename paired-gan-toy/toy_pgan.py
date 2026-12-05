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
    def __init__(self):
        super().__init__()
        self.particles = nn.Parameter(torch.randn(N_PARTICLES, PARTICLE_DIM))
        self.down = nn.Linear(D, RANK, bias=False)
        self.router = nn.Linear(RANK, N_PARTICLES, bias=False)
        self.mix = nn.Linear(PARTICLE_DIM, RANK, bias=False)
        self.up = nn.Linear(RANK, D, bias=False)
        nn.init.zeros_(self.up.weight)

    def delta(self, h):
        z = self.down(h)
        w = torch.softmax(self.router(z), dim=-1)
        return (ALPHA / RANK) * self.up(self.mix(w @ self.particles))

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
    def __init__(self, memory=False):
        super().__init__()
        self.slider = ParticleSlider()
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


def make_rows(data, memory=False):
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


class LocalCritic(nn.Module):
    """Candidate (LITERATURE #9): PatchGAN-style local critic —
    pix2pix, Isola et al., arXiv:1611.07004, mapped to sequences: a
    shared per-position head scores each (response position, context
    position) slice; the logit is the mean over positions, so every
    wrong position keeps a live gradient instead of being washed out
    by one global logit."""
    score_bound = 0
    def __init__(self):
        super().__init__()
        self.head = nn.Sequential(nn.Linear(D + 2 * D, 128), nn.GELU(),
                                  nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 1))

    def forward(self, response, condition):
        B = response.shape[0]
        r = response.view(B, SEQ, D)
        c = condition.view(B, SEQ, 2 * D)
        return self.head(torch.cat([r, c], dim=-1)).squeeze(-1).mean(dim=-1)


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
}


def _seed_key(method):
    """Seed derivation key: iteration variants share their base method's
    seed so comparisons against the seeded entry are apples-to-apples."""
    for base in ("direct-local", "direct", "anchored", "memory"):
        if method == base or method.startswith(base + "-"):
            return base
    return method


def train_pgan(method, steps, seed=SEED, batch_size=32, eval_at=(),
               rates=None, verbose=True, device=None):
    """One formulation, trained end-to-end by ConditionalParticleGAN."""
    from particle_sliders.engine import ConditionalParticleGAN
    memory = (method == "memory")
    if rates is None:
        rates = METHOD_RATES.get(method, {})
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(seed + sum(_seed_key(method).encode()) % 1000)
    train, heldout, net = harvest()
    rows, conds = make_rows(train, memory=memory)
    rows = [ToyRow(payload=r.payload.to(device), target=r.target.to(device),
                   neutral=r.neutral.to(device)) for r in rows]
    conds = conds.to(device)
    heldout = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in heldout.items()}
    net.coda.to(device)
    student = StudentNet(memory=memory).to(device)
    backend = ToyResponse(student, net.coda, memory=memory)
    if method == "direct":
        critic = DirectCritic(2 * RESP_DIM if memory else RESP_DIM).to(device)
    elif method.startswith("direct-local"):
        critic = LocalCritic().to(device)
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
    )
    evals = {}
    t0 = time.time()
    last = None
    for s in range(1, steps + 1):
        last = game.step()
        if s in eval_at:
            evals[s] = evaluate(student, net.coda, heldout, memory=memory)
            if verbose:
                print(f"  [{method}] step {s}: paired_mse {evals[s]['paired_mse']:.4f} "
                      f"ratio {evals[s]['paired_mse_ratio_vs_baseline']:.3f} "
                      f"d_loss {last['d_loss']:.3f} g_loss {last['g_loss']:.3f}", flush=True)
    metrics = evaluate(student, net.coda, heldout, memory=memory)
    metrics.update({"method": method, "engine": "ConditionalParticleGAN",
                    "preset": "unified_v17", "pg_version": "0.16.0", "core_version": "0.16.0",
                    "steps": steps, "batch_size": batch_size,
                    "recipe_overrides": rates or {},
                    "wall_seconds": round(time.time() - t0, 2),
                    "trainable_params": sum(p.numel() for p in student.parameters()),
                    "final_losses": {k: last[k] for k in ("g_loss", "d_loss", "g_adv", "d_adv", "d_pen")},
                    "eval_at": {str(k): v for k, v in evals.items()}})
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["baseline", "direct", "direct-local", "direct-local-dlr025", "anchored", "memory", "swap"])
    ap.add_argument("--tag", default=None, help="output filename stem (default: method name)")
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
            save(train_pgan(m, steps=args.steps, eval_at=eval_at), m)
        return
    if args.method == "baseline":
        _, heldout, net = harvest()
        m = evaluate(None, net.coda, heldout); m["method"] = "baseline_no_adapter"; save(m, "baseline")
    elif args.method == "swap":
        _, heldout, _ = harvest(); save(swap_diagnostic(heldout), "swap")
    else:
        save(train_pgan(args.method, steps=args.steps, eval_at=eval_at), args.tag or args.method)


if __name__ == "__main__":
    main()
