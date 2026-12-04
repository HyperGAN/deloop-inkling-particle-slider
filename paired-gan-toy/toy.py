"""Paired-GAN toy: looped teacher (T=3) vs one-pass student + particle slider.

Faithful miniature of the deloop-Inkling problem (see PROBLEM.md):

  neutral   = frozen_network(input) at T=1, band exit          -> n
  target    = frozen_network(input) at T=3, through the coda    -> y_t
  memory    = teacher band state after pass 2                   -> m_t
  candidate = coda( n + slider(n) )                             -> y_g
  context   = context_from(input, neutral) = [token emb, n]

The backbone (embedding + entry + 2-block loop band + 1-block coda,
self-attention + MLP blocks) is frozen and seeded. The band is looped
T times with shared weights, exactly like the real loop core. Because
the backbone is frozen and the slider sits at the band exit, n / y_t /
m_t are harvested ONCE and training operates on harvested states; the
generator gradient still flows through the frozen coda block to the
slider parameters, which is the part of the real gradient path that
matters here (the backbone below the slider is frozen in both).

Methods (all adversarial; MSE/KL/cosine appear ONLY as eval diagnostics
and in the clearly-labelled, ineligible ceiling probe):
  baseline  no adapter (y_g = coda(n))
  direct    D(y, context) MLP critic, vanilla BCE GAN
  anchored  D(y | n, t) = bias - learned_distance(y - t, n)
  memory    anchored, two scores (band response + predicted pass-2
            memory); the student predicts m_hat and feeds it into the
            slider's input, mirroring the real memory variant
  swap      diagnostic: candidate = another input's teacher response
            (pooled distribution identical, pairing destroyed)
  oracle    DIAGNOSTIC ONLY: slider trained by direct regression to
            bound the adapter's reachable floor. Ineligible as a
            method; never used by the hill-climbing campaign.

Usage:
  python toy.py --method direct --out results/direct.json
  python toy.py --all --outdir results
"""
from __future__ import annotations

import argparse, json, math, time
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

SEED = 20261204
D = 64            # hidden width
VOCAB = 48
SEQ = 12
N_TRAIN = 256     # sequences
N_HELDOUT = 128
RANK = 8
N_PARTICLES = 128
PARTICLE_DIM = 4
ALPHA = 8.0

# ---------------------------------------------------------------- backbone

class Block(nn.Module):
    """Frozen transformer-ish block: self-attention + MLP, residuals."""
    def __init__(self, d=D):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.attn_out = nn.Linear(d, d, bias=False)
        self.ln2 = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, 2 * d)
        self.fc2 = nn.Linear(2 * d, d)
        self.heads = 4

    def forward(self, h):  # h: (B, S, D)
        B, S, _ = h.shape
        x = self.ln1(h)
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        def split(t):
            return t.view(B, S, self.heads, D // self.heads).transpose(1, 2)
        q, k, v = split(q), split(k), split(v)
        att = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(D // self.heads), dim=-1)
        o = (att @ v).transpose(1, 2).reshape(B, S, D)
        h = h + self.attn_out(o)
        h = h + self.fc2(F.gelu(self.fc1(self.ln2(h))))
        return h


class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, D)
        self.pos = nn.Embedding(64, D)
        self.band = nn.ModuleList([Block(), Block()])
        self.coda = Block()

    def band_run(self, h, passes):
        """Return (exit, pass2_exit_or_None)."""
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
        return {
            "tok_emb": self.emb(ids),
            "n": n,
            "t_band": t_band,
            "m_t": m_t,
            "y_t": self.coda(t_band),
            "y_n": self.coda(n),
        }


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
    """House geometry: 128x4 bank, rank-8 routed projection, zero-init up.
    delta(h) lies in the rank-8 column space of `up` -- the reachability
    ceiling is structural, not a training failure."""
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
        lifted = self.mix(w @ self.particles)
        return (ALPHA / RANK) * self.up(lifted)

    def forward(self, h):
        return h + self.delta(h)


class MemoryHead(nn.Module):
    """Predicts the teacher's pass-2 band state from the neutral state.
    Starts at identity: m_hat = n + MLP(n), MLP zero-init at the output."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(D, D), nn.GELU(), nn.Linear(D, D))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)

    def forward(self, n):
        return n + self.net(n)


class Student(nn.Module):
    def __init__(self, memory=False):
        super().__init__()
        self.slider = ParticleSlider()
        self.memory = MemoryHead() if memory else None

    def forward(self, n):
        """Returns (band_candidate, m_hat_or_None)."""
        if self.memory is None:
            return self.slider(n), None
        m_hat = self.memory(n)
        ctrl = 0.5 * (n + m_hat)          # predicted memory feeds the slider input
        return n + self.slider.delta(ctrl), m_hat

# ---------------------------------------------------------------- critics

class DirectCritic(nn.Module):
    """D(y, context): context = MLP([token emb, neutral]). No teacher
    state is ever shown to this critic -- that is the direct game."""
    def __init__(self):
        super().__init__()
        self.ctx = nn.Sequential(nn.Linear(2 * D, 64), nn.GELU(), nn.Linear(64, 32))
        self.net = nn.Sequential(nn.Linear(D + 32, 128), nn.GELU(),
                                 nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 1))

    def forward(self, y, tok_emb, n):
        c = self.ctx(torch.cat([tok_emb, n], dim=-1))
        return self.net(torch.cat([y, c], dim=-1)).squeeze(-1)


class LearnedDistance(nn.Module):
    """dist(d, n) >= 0 with dist(0, n) = 0 by construction. v2 (seed-time
    calibration, logged in LEDGER): the v1 form -- a free 64->16 linear
    projection with unbounded softplus scales -- failed two ways:
    (a) the critic raced the distance scale up ~30x in the first 100
    steps (fastest route to separation), after which the generator's
    metric gradient thrashing *increased* paired MSE; (b) a 16-dim
    projection leaves a 48-dim null space the generator can drift in
    invisibly. v2 keeps the distance learned but bounded and full-rank:
      dist = 0.5 * mean( a(n) * d^2 ) + 0.5 * mean( b(n) * (W d)^2 )
    a(n) in (0,2)^64 and b(n) in (0,2)^16 are learned per-dimension
    scales (2*sigmoid of an MLP on n, zero-init so a=b=1 at start);
    W is a FIXED orthonormal random projection (16x64). Scale is
    bounded by construction, every dimension of d counts, and the
    metric starts as plain MSE and is then re-weighted by context."""
    def __init__(self):
        super().__init__()
        w = torch.empty(16, D)
        nn.init.orthogonal_(w)
        self.register_buffer("W", w)
        self.cond_a = nn.Linear(D, D)
        self.cond_b = nn.Linear(D, 16)
        nn.init.zeros_(self.cond_a.weight); nn.init.zeros_(self.cond_a.bias)
        nn.init.zeros_(self.cond_b.weight); nn.init.zeros_(self.cond_b.bias)

    def forward(self, dvec, n):
        a = 2.0 * torch.sigmoid(self.cond_a(n))
        b = 2.0 * torch.sigmoid(self.cond_b(n))
        v = dvec @ self.W.T
        return 0.5 * (a * dvec * dvec).mean(dim=-1) + 0.5 * (b * v * v).mean(dim=-1)


class AnchoredCritic(nn.Module):
    """D(y | n, t) = bias - learned_distance(y - t, n). Real (y == t)
    scores exactly `bias`. The generator's adversarial loss is therefore
    a learned paired distance -- a different signal from the direct
    game, which is Mikkel's objection, preserved faithfully here."""
    def __init__(self, memory=False):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(()))
        self.dist = LearnedDistance()
        self.dist_mem = LearnedDistance() if memory else None

    def score(self, y, t, n, m_hat=None, m_t=None):
        s = self.bias - self.dist(y - t, n)
        if self.dist_mem is not None:
            s = self.bias - 0.5 * (self.dist(y - t, n) + self.dist_mem(m_hat - m_t, n))
        return s

# ---------------------------------------------------------------- metrics

@torch.no_grad()
def evaluate(student, coda, data):
    """Paired metrics primary; pooled diagnostics labelled as such."""
    n, y_t = data["n"], data["y_t"]
    if student is None:
        y_g = data["y_n"]; m_hat = None
    else:
        band_g, m_hat = student(n)
        y_g = coda(band_g)
    paired_mse = float(F.mse_loss(y_g, y_t))
    paired_cos = float(F.cosine_similarity(y_g.reshape(-1, D), y_t.reshape(-1, D), dim=-1).mean())
    # pair identification, HARD version: is the paired teacher the nearest
    # of 8 candidates, where the 7 rivals are the teacher responses of the
    # positions whose NEUTRAL states are closest to this one? Random rivals
    # saturate at 1.0 even for the no-adapter baseline (responses of
    # unrelated inputs are far away); neutral-nearest rivals share context
    # and differ mainly in the pairing -- which is the trap that matters.
    flat_g = y_g.reshape(-1, D); flat_t = y_t.reshape(-1, D)
    flat_n = n.reshape(-1, D)
    if not hasattr(evaluate, "_nbrs") or evaluate._nbrs.shape[0] != flat_n.shape[0] \
            or evaluate._nbrs_data is not data:
        with torch.no_grad():
            dn = torch.cdist(flat_n, flat_n)
            dn.fill_diagonal_(float("inf"))
            evaluate._nbrs = dn.topk(7, largest=False).indices
            evaluate._nbrs_data = data
    cand_idx = torch.cat([torch.arange(flat_t.shape[0])[:, None], evaluate._nbrs], dim=1)
    dmat = ((flat_g[:, None, :] - flat_t[cand_idx]) ** 2).mean(dim=-1)
    pair_id = float((dmat.argmin(dim=1) == 0).float().mean())
    # pooled diagnostics (diagnostics only): mean + covariance distance
    pooled = float((flat_g.mean(0) - flat_t.mean(0)).pow(2).mean()
                   + (flat_g.std(0) - flat_t.std(0)).pow(2).mean())
    out = {"paired_mse": paired_mse, "paired_cosine": paired_cos,
           "pair_id_accuracy": pair_id, "pooled_meanstd_dist": pooled,
           "baseline_paired_mse": float(F.mse_loss(data["y_n"], y_t))}
    out["paired_mse_ratio_vs_baseline"] = paired_mse / out["baseline_paired_mse"]
    if m_hat is not None:
        out["memory_paired_mse"] = float(F.mse_loss(m_hat, data["m_t"]))
        out["memory_baseline_mse"] = float(F.mse_loss(n, data["m_t"]))
    return out


@torch.no_grad()
def swap_diagnostic(data):
    """Candidate = a different input's teacher response. Pooled stats are
    the teacher's own (perfect); the paired metric must fail it."""
    y_t = data["y_t"]
    perm = torch.randperm(y_t.shape[0])
    y_swap = y_t[perm]
    return {"paired_mse": float(F.mse_loss(y_swap, y_t)),
            "pooled_meanstd_dist": 0.0,
            "note": "pooled-perfect, pair-destroyed: any pooled-primary leaderboard would rank this #1"}


def grad_alignment(gen_loss_fn, student, batch):
    """Cosine between d(generator loss)/d(y_g) and the paired direction
    (y_t - y_g): does the critic's gradient actually point at the pair's
    target? Diagnostic only."""
    n, tok, y_t = batch["n"], batch["tok_emb"], batch["y_t"]
    band_g, m_hat = student(n)
    return None  # computed inside training loops where the coda is in scope

# ---------------------------------------------------------------- training

def train_method(method, steps=500, seed=SEED, lr_g=1e-2, lr_d=3e-3,
                 d_steps=2, batch_seqs=32, log_every=100):
    torch.manual_seed(seed + sum(method.encode()) % 1000)  # deterministic across processes (not hash())
    train, heldout, net = harvest()
    coda = net.coda
    student = Student(memory=(method == "memory"))
    if method == "direct":
        critic = DirectCritic()
    else:
        critic = AnchoredCritic(memory=(method == "memory"))
    opt_g = torch.optim.Adam(student.parameters(), lr=lr_g)
    opt_d = torch.optim.Adam(critic.parameters(), lr=lr_d)
    gtr = torch.Generator().manual_seed(seed + 7)
    traj = []
    t0 = time.time()
    for step in range(1, steps + 1):
        idx = torch.randint(0, N_TRAIN, (batch_seqs,), generator=gtr)
        b = {k: v[idx] for k, v in train.items() if isinstance(v, torch.Tensor)}
        n, y_t, tok = b["n"], b["y_t"], b["tok_emb"]
        # --- critic update(s)
        for _ in range(d_steps):
            band_g, m_hat = student(n)
            with torch.no_grad():
                y_g_det = coda(band_g)
            if method == "direct":
                real = critic(y_t, tok, n)
                fake = critic(y_g_det, tok, n)
            else:
                real = critic.score(y_t, y_t, n, b["m_t"], b["m_t"]) if method == "memory" \
                    else critic.score(y_t, y_t, n)
                fake = critic.score(y_g_det, y_t, n, m_hat.detach() if m_hat is not None else None, b["m_t"]) \
                    if method == "memory" else critic.score(y_g_det, y_t, n)
            if method == "direct":
                loss_d = F.binary_cross_entropy_with_logits(real, torch.ones_like(real)) \
                       + F.binary_cross_entropy_with_logits(fake, torch.zeros_like(fake))
            else:
                # Anchored critic is a *score*, not a classifier: hinge loss.
                # BCE on an unbounded (bias - distance) score races the
                # distance scale to infinity and destroys the generator's
                # metric -- measured at seed time (anchored ratio 1.77,
                # worse than no adapter). Hinge bounds the race at the
                # margin, which is how score critics are trained in the
                # EMPF/ParticleGAN recipe family.
                loss_d = F.relu(1.0 - real).mean() + F.relu(1.0 + fake).mean()
            opt_d.zero_grad(); loss_d.backward(); opt_d.step()
        # --- generator update (adversarial only)
        band_g, m_hat = student(n)
        y_g = coda(band_g)
        if method == "direct":
            score = critic(y_g, tok, n)
        elif method == "memory":
            score = critic.score(y_g, y_t, n, m_hat, b["m_t"])
        else:
            score = critic.score(y_g, y_t, n)
        if method == "direct":
            loss_g = F.binary_cross_entropy_with_logits(score, torch.ones_like(score))
        else:
            loss_g = -score.mean()   # maximise the anchored score == minimise learned paired distance
        opt_g.zero_grad(); loss_g.backward(); opt_g.step()
        if step % log_every == 0 or step == 1:
            with torch.no_grad():
                if method == "direct":
                    acc = float(((critic(y_t, tok, n) > 0).float().mean()
                                 + (critic(y_g, tok, n) < 0).float().mean()) / 2)
                else:
                    r = critic.score(y_t, y_t, n, b["m_t"], b["m_t"]) if method == "memory" else critic.score(y_t, y_t, n)
                    f = score
                    acc = float(((r > 0).float().mean() + (f < 0).float().mean()) / 2)
                pm = float(F.mse_loss(y_g, y_t))
            traj.append({"step": step, "critic_acc_batch": acc, "train_paired_mse": pm,
                         "loss_g": float(loss_g), "loss_d": float(loss_d)})
    # final diagnostics: critic accuracy + gradient alignment on heldout batch
    b = {k: v[:32] for k, v in heldout.items() if isinstance(v, torch.Tensor)}
    band_g, m_hat = student(b["n"])
    y_g = coda(band_g)
    y_g_req = y_g.detach().clone().requires_grad_(True)
    if method == "direct":
        sc = critic(y_g_req, b["tok_emb"], b["n"])
    elif method == "memory":
        sc = critic.score(y_g_req, b["y_t"], b["n"], m_hat, b["m_t"])
    else:
        sc = critic.score(y_g_req, b["y_t"], b["n"])
    gl = F.binary_cross_entropy_with_logits(sc, torch.ones_like(sc)) if method == "direct" else -sc.mean()
    grad_y, = torch.autograd.grad(gl, y_g_req)
    direction = b["y_t"] - y_g.detach()
    align = float(F.cosine_similarity((-grad_y).reshape(-1, D), direction.reshape(-1, D), dim=-1).mean())
    with torch.no_grad():
        if method == "direct":
            acc_h = float(((critic(b["y_t"], b["tok_emb"], b["n"]) > 0).float().mean()
                           + (critic(y_g, b["tok_emb"], b["n"]) < 0).float().mean()) / 2)
        else:
            r = critic.score(b["y_t"], b["y_t"], b["n"], b["m_t"], b["m_t"]) if method == "memory" else critic.score(b["y_t"], b["y_t"], b["n"])
            f = critic.score(y_g, b["y_t"], b["n"], m_hat, b["m_t"]) if method == "memory" else critic.score(y_g, b["y_t"], b["n"])
            acc_h = float(((r > 0).float().mean() + (f < 0).float().mean()) / 2)
    metrics = evaluate(student, coda, heldout)
    metrics.update({"method": method, "steps": steps, "d_steps": d_steps,
                    "lr_g": lr_g, "lr_d": lr_d, "critic_acc_heldout": acc_h,
                    "grad_alignment_cosine": align,
                    "wall_seconds": round(time.time() - t0, 2),
                    "trajectory": traj,
                    "trainable_params": sum(p.numel() for p in student.parameters())})
    return metrics


def oracle_ceiling(steps=500, seed=SEED):
    """DIAGNOSTIC ONLY -- regression-trained slider bounding reachability.
    Not a campaign method, not leaderboard-eligible."""
    torch.manual_seed(seed + 99)
    train, heldout, net = harvest()
    student = Student(memory=False)
    opt = torch.optim.Adam(student.parameters(), lr=1e-2)
    gtr = torch.Generator().manual_seed(seed + 11)
    for step in range(steps):
        idx = torch.randint(0, N_TRAIN, (32,), generator=gtr)
        b = {k: v[idx] for k, v in train.items() if isinstance(v, torch.Tensor)}
        band_g, _ = student(b["n"])
        loss = F.mse_loss(net.coda(band_g), b["y_t"])
        opt.zero_grad(); loss.backward(); opt.step()
    m = evaluate(student, net.coda, heldout)
    m.update({"method": "oracle_ceiling_DIAGNOSTIC_ONLY", "steps": steps})
    return m


def analytic_ceiling():
    """Top-RANK energy fraction of the teacher band delta: the slider's
    output lives in an 8-dim subspace, so this bounds what any training
    method can recover at the band exit (pre-coda). Pure measurement."""
    train, heldout, _ = harvest()
    delta = (heldout["t_band"] - heldout["n"]).reshape(-1, D)
    sv = torch.linalg.svdvals(delta - delta.mean(0))
    energy = sv ** 2
    return {"top8_energy_fraction": float(energy[:RANK].sum() / energy.sum()),
            "rank": RANK, "width": D}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["baseline", "direct", "anchored", "memory", "swap", "oracle"])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--out", default=None)
    ap.add_argument("--outdir", default="results")
    args = ap.parse_args()

    def save(obj, name):
        p = Path(args.outdir) / f"{name}.json" if not args.out else Path(args.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(obj, indent=2))
        print(json.dumps({k: v for k, v in obj.items() if k != "trajectory"}, indent=2))
        print(f"-> {p}")

    if args.all:
        train0, heldout, net = harvest()
        base = evaluate(None, net.coda, heldout)
        base.update({"method": "baseline_no_adapter"})
        save(base, "baseline")
        save(swap_diagnostic(heldout), "swap")
        save(analytic_ceiling(), "ceiling_analytic")
        for m in ["direct", "anchored", "memory"]:
            save(train_method(m, steps=args.steps), m)
        save(oracle_ceiling(steps=args.steps), "oracle")
        return
    if args.method == "baseline":
        _, heldout, net = harvest()
        m = evaluate(None, net.coda, heldout); m["method"] = "baseline_no_adapter"
        save(m, "baseline")
    elif args.method == "swap":
        _, heldout, _ = harvest(); save(swap_diagnostic(heldout), "swap")
    elif args.method == "oracle":
        save(oracle_ceiling(steps=args.steps), "oracle")
    else:
        save(train_method(args.method, steps=args.steps), args.method)


if __name__ == "__main__":
    main()
