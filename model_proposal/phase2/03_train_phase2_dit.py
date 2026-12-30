"""Phase 2 — Step 3: Controlled A/B Training — Bidirectional vs. Block-Causal (683 ms) Flow DiT on 5 Hz -> codi_pca_k256.

Both models share the EXACT same architecture (~40M params), frozen K-means centroid lookup (60 bps discrete bottleneck),
2-layer bidirectional semantic encoder, continuous-time physical-second RoPE cross-attention, dataset, optimizer, and budget.
The ONLY difference is the self-attention mask on the acoustic coarse latents:
  - Model A (--mode bidir):  Full bidirectional self-attention over 45 chunks (30.72 s), single shared noise level t.
  - Model B (--mode causal): Teacher-forced block-causal self-attention at 1 chunk = 683 ms (exact teacher_mask),
                             independent per-chunk noise t_i, plus clean-history noise augmentation t_hist ~ U(0, 0.08)
                             on 75% of batches to prevent autoregressive exposure-bias drift.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SR = 48000.0
CODI_HOP = 32768.0
SEM_HOP = 9600.0
CHUNK_SEC = CODI_HOP / SR      # 0.6826667 s
SEM_SEC = SEM_HOP / SR         # 0.2000000 s

CROP_CHUNKS = 30               # 20.480 s (generalizes cleanly to 30.72 s via continuous-time RoPE)
MAX_SEM_LEN = math.ceil(CROP_CHUNKS * CODI_HOP / SEM_HOP) + 1  # 104
K_COARSE = 256
K_SEM = 4096
NULL_SEM_ID = K_SEM            # 4096 = unconditional CFG null token

RUN_DIR = Path("/home/daniel/Projects/codec_bench/runs/phase2_causality")
CACHE_DIR = RUN_DIR / "cache"
PREP_DIR = RUN_DIR / "prep"
CKPT_DIR = RUN_DIR / "checkpoints"


# ---------------------------------------------------------------------------
# Continuous-Time Physical-Second RoPE
# ---------------------------------------------------------------------------

def apply_continuous_rope(x: torch.Tensor, pos_sec: torch.Tensor, base: float = 10000.0, scale: float = 5.0) -> torch.Tensor:
    """Apply rotary embeddings keyed by continuous physical timestamps in seconds.

    Args:
        x: [B, H, L, D_head]
        pos_sec: [B, L] physical time in seconds (scaled by `scale=5.0` -> 1 unit = 200 ms)
    """
    d = x.shape[-1]
    half = d // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, device=x.device, dtype=torch.float32) / half))
    angles = (pos_sec.float() * scale).unsqueeze(-1) * inv_freq.view(1, 1, half)  # [B, L, half]
    cos = angles.cos().unsqueeze(1).to(x.dtype)  # [B, 1, L, half]
    sin = angles.sin().unsqueeze(1).to(x.dtype)
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps).to(x.dtype) * self.weight


class TimestepEmbedder(nn.Module):
    def __init__(self, hidden: int, freq_dim: int = 256) -> None:
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(
            nn.Linear(freq_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """t: [...] in [0, 1] -> [..., hidden]."""
        half = self.freq_dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
        args = (t.float() * 1000.0).unsqueeze(-1) * freqs
        emb = torch.cat([args.cos(), args.sin()], dim=-1)
        return self.mlp(emb.to(self.mlp[0].weight.dtype))


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.w12 = nn.Linear(dim, hidden * 2, bias=False)
        self.w3 = nn.Linear(hidden, dim, bias=False)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.drop(self.w3(F.silu(a) * b))


class SemanticEncoderBlock(nn.Module):
    """Bidirectional self-attention block with continuous-time RoPE for the 5 Hz semantic stream."""

    def __init__(self, dim: int, n_heads: int, ffn_hidden: int, dropout: float = 0.05) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.norm1 = RMSNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.norm2 = RMSNorm(dim)
        self.ffn = SwiGLU(dim, ffn_hidden, dropout=dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, pos_sec: torch.Tensor, key_valid: torch.Tensor | None = None) -> torch.Tensor:
        b, l, d = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = apply_continuous_rope(q.view(b, l, self.n_heads, self.head_dim).transpose(1, 2), pos_sec)
        k = apply_continuous_rope(k.view(b, l, self.n_heads, self.head_dim).transpose(1, 2), pos_sec)
        v = v.view(b, l, self.n_heads, self.head_dim).transpose(1, 2)
        attn_mask = key_valid[:, None, None, :] if key_valid is not None else None
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        x = x + self.drop(self.proj(out.transpose(1, 2).reshape(b, l, d)))
        x = x + self.ffn(self.norm2(x))
        return x


class DiTBlock(nn.Module):
    """Flow DiT block with bottlenecked per-token adaLN-Zero, continuous-time RoPE self-attn, and bidirectional semantic cross-attn."""

    def __init__(self, dim: int, n_heads: int, ffn_hidden: int, dropout: float = 0.15) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.attn_drop = dropout * 0.65

        # Bottlenecked adaLN-Zero (cuts memorization parameters ~3x while keeping full modulation expressivity)
        ada_mid = min(128, dim // 2)
        self.ada_ln = nn.Sequential(nn.SiLU(), nn.Linear(dim, ada_mid), nn.SiLU(), nn.Linear(ada_mid, dim * 6))
        nn.init.zeros_(self.ada_ln[3].weight)
        nn.init.zeros_(self.ada_ln[3].bias)

        self.norm1 = RMSNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj1 = nn.Linear(dim, dim, bias=False)

        self.norm_cross_q = RMSNorm(dim)
        self.norm_cross_kv = RMSNorm(dim)
        self.cross_q = nn.Linear(dim, dim, bias=False)
        self.cross_kv = nn.Linear(dim, dim * 2, bias=False)
        self.proj_cross = nn.Linear(dim, dim, bias=False)

        self.norm2 = RMSNorm(dim)
        self.ffn = SwiGLU(dim, ffn_hidden, dropout=dropout)
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        t_emb: torch.Tensor,
        ac_pos: torch.Tensor,
        sem_h: torch.Tensor,
        sem_pos: torch.Tensor,
        self_mask: torch.Tensor | None = None,
        sem_valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, l, d = x.shape
        p_drop = self.attn_drop if self.training else 0.0
        s1, sc1, g1, s2, sc2, g2 = self.ada_ln(t_emb).chunk(6, dim=-1)

        # 1. Self-attention (bidirectional or block-causal via self_mask)
        h = self.norm1(x) * (1.0 + sc1) + s1
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = apply_continuous_rope(q.view(b, l, self.n_heads, self.head_dim).transpose(1, 2), ac_pos)
        k = apply_continuous_rope(k.view(b, l, self.n_heads, self.head_dim).transpose(1, 2), ac_pos)
        v = v.view(b, l, self.n_heads, self.head_dim).transpose(1, 2)
        out1 = F.scaled_dot_product_attention(q, k, v, attn_mask=self_mask, dropout_p=p_drop)
        x = x + g1 * self.drop(self.proj1(out1.transpose(1, 2).reshape(b, l, d)))

        # 2. Bidirectional timestamp-aware cross-attention to complete 5 Hz semantic sequence
        ls = sem_h.shape[1]
        cq = self.cross_q(self.norm_cross_q(x))
        ck, cv = self.cross_kv(self.norm_cross_kv(sem_h)).chunk(2, dim=-1)
        cq = apply_continuous_rope(cq.view(b, l, self.n_heads, self.head_dim).transpose(1, 2), ac_pos)
        ck = apply_continuous_rope(ck.view(b, ls, self.n_heads, self.head_dim).transpose(1, 2), sem_pos)
        cv = cv.view(b, ls, self.n_heads, self.head_dim).transpose(1, 2)
        c_mask = sem_valid[:, None, None, :] if sem_valid is not None else None
        out_c = F.scaled_dot_product_attention(cq, ck, cv, attn_mask=c_mask, dropout_p=p_drop)
        x = x + self.drop(self.proj_cross(out_c.transpose(1, 2).reshape(b, l, d)))

        # 3. FFN
        h2 = self.norm2(x) * (1.0 + sc2) + s2
        x = x + g2 * self.ffn(h2)
        return x


class Phase2FlowDiT(nn.Module):
    """Unified Flow DiT supporting identical Bidirectional (Model A) and Block-Causal 683 ms (Model B) variants."""

    def __init__(
        self,
        centroids_np: np.ndarray,
        coarse_dim: int = K_COARSE,
        d_model: int = 512,
        n_layers: int = 12,
        n_heads: int = 8,
        ffn_hidden: int = 1536,
        n_sem_layers: int = 2,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.coarse_dim = coarse_dim
        self.d_model = d_model

        # Frozen 4096-entry MERT-v2 K-means centroid lookup (strictly 60 bps discrete token IDs) + learnable null row
        n_tok, sem_in_dim = centroids_np.shape
        self.register_buffer("sem_centroids", torch.from_numpy(centroids_np.astype(np.float32)))  # [4096, 1024]
        self.null_sem_vec = nn.Parameter(torch.zeros(1, sem_in_dim))

        self.sem_in = nn.Sequential(
            nn.LayerNorm(sem_in_dim),
            nn.Linear(sem_in_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.sem_blocks = nn.ModuleList([
            SemanticEncoderBlock(d_model, n_heads, ffn_hidden, dropout=dropout) for _ in range(n_sem_layers)
        ])

        self.t_embed = TimestepEmbedder(d_model)
        self.x_in = nn.Linear(coarse_dim, d_model)
        self.blocks = nn.ModuleList([
            DiTBlock(d_model, n_heads, ffn_hidden, dropout=dropout) for _ in range(n_layers)
        ])

        self.final_ada = nn.Sequential(nn.SiLU(), nn.Linear(d_model, d_model * 2))
        nn.init.zeros_(self.final_ada[1].weight)
        nn.init.zeros_(self.final_ada[1].bias)
        self.final_norm = RMSNorm(d_model)
        self.x_out = nn.Linear(d_model, coarse_dim)
        nn.init.zeros_(self.x_out.weight)
        nn.init.zeros_(self.x_out.bias)

    def encode_semantics(self, sem_ids: torch.Tensor, sem_pos: torch.Tensor, sem_valid: torch.Tensor | None = None) -> torch.Tensor:
        """sem_ids: [B, L_sem] in [0..4096] where 4096 = null CFG token."""
        table = torch.cat([self.sem_centroids, self.null_sem_vec], dim=0)  # [4097, 1024]
        h = self.sem_in(table[sem_ids])
        for blk in self.sem_blocks:
            h = blk(h, sem_pos, key_valid=sem_valid)
        return h

    def forward_with_sem(
        self,
        x_ac: torch.Tensor,
        t_ac: torch.Tensor,
        ac_pos: torch.Tensor,
        sem_h: torch.Tensor,
        sem_pos: torch.Tensor,
        self_mask: torch.Tensor | None = None,
        sem_valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run DiT backbone given pre-encoded semantic states (fast during ODE/SDE sampling)."""
        h = self.x_in(x_ac)
        t_emb = self.t_embed(t_ac)
        for blk in self.blocks:
            h = blk(h, t_emb, ac_pos, sem_h, sem_pos, self_mask=self_mask, sem_valid=sem_valid)
        shift, scale = self.final_ada(t_emb).chunk(2, dim=-1)
        h = self.final_norm(h) * (1.0 + scale) + shift
        return self.x_out(h)

    def forward(
        self,
        x_ac: torch.Tensor,
        t_ac: torch.Tensor,
        ac_pos: torch.Tensor,
        sem_ids: torch.Tensor,
        sem_pos: torch.Tensor,
        self_mask: torch.Tensor | None = None,
        sem_valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        sem_h = self.encode_semantics(sem_ids, sem_pos, sem_valid=sem_valid)
        return self.forward_with_sem(x_ac, t_ac, ac_pos, sem_h, sem_pos, self_mask=self_mask, sem_valid=sem_valid)


def make_teacher_mask(n_chunks: int, device: torch.device) -> torch.Tensor:
    """Exact boolean SDPA mask for [clean_0..N-1, noisy_0..N-1] with 1 chunk (683 ms) per causal block."""
    idx = torch.arange(n_chunks, device=device)
    q, k = idx[:, None], idx[None, :]
    tl = k <= q
    tr = torch.zeros((n_chunks, n_chunks), dtype=torch.bool, device=device)
    bl = k < q
    br = k == q
    top = torch.cat([tl, tr], dim=1)
    bot = torch.cat([bl, br], dim=1)
    return torch.cat([top, bot], dim=0)  # [2N, 2N]


class CorpusSampler:
    """Fast RAM-backed random crop sampler returning exact aligned (c_256, sem_ids, sem_pos, sem_valid)."""

    def __init__(self, c256: np.ndarray, sem: np.ndarray, track_index: list[dict], crop_chunks: int = CROP_CHUNKS) -> None:
        self.c256 = c256
        self.sem = sem
        self.tracks = [t for t in track_index if t["n_chunks"] >= crop_chunks]
        self.crop_chunks = crop_chunks
        # Weight tracks proportional to available crop windows so long tracks are sampled fairly
        weights = np.array([t["n_chunks"] - crop_chunks + 1 for t in self.tracks], dtype=np.float64)
        self.probs = weights / weights.sum()
        self.ac_pos_base = ((np.arange(crop_chunks, dtype=np.float32) + 0.5) * CHUNK_SEC)

    def sample_batch(self, batch_size: int, rng: np.random.Generator, cfg_drop_prob: float = 0.10, tok_drop_prob: float = 0.15):
        t_idxs = rng.choice(len(self.tracks), size=batch_size, p=self.probs)
        c_batch = np.empty((batch_size, self.crop_chunks, K_COARSE), dtype=np.float32)
        s_ids = np.full((batch_size, MAX_SEM_LEN), NULL_SEM_ID, dtype=np.int64)
        s_pos = np.zeros((batch_size, MAX_SEM_LEN), dtype=np.float32)
        s_val = np.zeros((batch_size, MAX_SEM_LEN), dtype=bool)

        for b, ti in enumerate(t_idxs):
            tr = self.tracks[ti]
            c_rel = int(rng.integers(0, tr["n_chunks"] - self.crop_chunks + 1))
            c_abs = tr["chunk_start"] + c_rel
            c_batch[b] = self.c256[c_abs : c_abs + self.crop_chunks].astype(np.float32)

            start_samp = c_rel * int(CODI_HOP)
            end_samp = (c_rel + self.crop_chunks) * int(CODI_HOP)
            sem_first = start_samp // int(SEM_HOP)
            sem_end = min(tr["n_sem"], math.ceil(end_samp / SEM_HOP))
            m = min(MAX_SEM_LEN, sem_end - sem_first)

            s_abs = tr["sem_start"] + sem_first
            if rng.random() < cfg_drop_prob:
                s_ids[b, :m] = NULL_SEM_ID
            else:
                toks = self.sem[s_abs : s_abs + m].astype(np.int64).copy()
                if tok_drop_prob > 0.0:
                    drop_m = rng.random(m) < tok_drop_prob
                    toks[drop_m] = NULL_SEM_ID
                s_ids[b, :m] = toks
            # Exact physical timestamp of each 5 Hz semantic token relative to crop start (0.0 s)
            s_pos[b, :m] = ((sem_first + np.arange(m, dtype=np.float32) + 0.5) * SEM_HOP - start_samp) / SR
            s_val[b, :m] = True

        ac_pos = np.broadcast_to(self.ac_pos_base[None, :], (batch_size, self.crop_chunks)).copy()
        return c_batch, ac_pos, s_ids, s_pos, s_val


def sample_logit_normal(shape: tuple[int, ...], device: torch.device) -> torch.Tensor:
    return torch.sigmoid(torch.randn(shape, device=device, dtype=torch.float32))


def compute_batch_loss(
    model: Phase2FlowDiT,
    mode: str,
    c0: torch.Tensor,
    ac_pos: torch.Tensor,
    s_ids: torch.Tensor,
    s_pos: torch.Tensor,
    s_val: torch.Tensor,
    t_mask_causal: torch.Tensor | None,
    hist_noise_max: float = 0.08,
    deterministic_eval: bool = False,
) -> torch.Tensor:
    b, n_c, _ = c0.shape
    eps = torch.randn_like(c0)

    if mode == "bidir":
        t = sample_logit_normal((b, 1), c0.device).expand(b, n_c)  # shared noise per example
        x_t = (1.0 - t.unsqueeze(-1)) * c0 + t.unsqueeze(-1) * eps
        v_target = eps - c0
        v_pred = model(x_t, t, ac_pos, s_ids, s_pos, self_mask=None, sem_valid=s_val)
        return F.mse_loss(v_pred, v_target)
    elif mode == "causal":
        t_noisy = sample_logit_normal((b, n_c), c0.device)  # independent per 683 ms chunk
        x_noisy = (1.0 - t_noisy.unsqueeze(-1)) * c0 + t_noisy.unsqueeze(-1) * eps
        v_target = eps - c0

        # Clean-history noise augmentation (Diffusion Forcing style) to eliminate exposure-bias drift
        if deterministic_eval:
            t_clean = torch.zeros((b, n_c), device=c0.device)
            x_clean = c0
        else:
            use_noise = (torch.rand((b, 1), device=c0.device) < 0.75).float()
            t_clean = torch.rand((b, n_c), device=c0.device) * hist_noise_max * use_noise
            eps_h = torch.randn_like(c0)
            x_clean = (1.0 - t_clean.unsqueeze(-1)) * c0 + t_clean.unsqueeze(-1) * eps_h

        x_in = torch.cat([x_clean, x_noisy], dim=1)      # [B, 2N, 256]
        t_in = torch.cat([t_clean, t_noisy], dim=1)      # [B, 2N]
        pos_in = torch.cat([ac_pos, ac_pos], dim=1)      # [B, 2N] identical physical timestamps!

        v_all = model(x_in, t_in, pos_in, s_ids, s_pos, self_mask=t_mask_causal, sem_valid=s_val)
        v_pred = v_all[:, n_c:]
        return F.mse_loss(v_pred, v_target)
    else:
        raise ValueError(f"Unknown mode: {mode}")


@torch.no_grad()
def evaluate_val(
    model: Phase2FlowDiT,
    mode: str,
    val_sampler: CorpusSampler,
    t_mask_causal: torch.Tensor | None,
    device: torch.device,
    n_batches: int = 16,
    batch_size: int = 32,
) -> float:
    model.eval()
    rng = np.random.default_rng(12345)
    torch.manual_seed(12345)
    losses = []
    for _ in range(n_batches):
        c0, ac_pos, s_ids, s_pos, s_val = val_sampler.sample_batch(batch_size, rng, cfg_drop_prob=0.0, tok_drop_prob=0.0)
        c0_t = torch.from_numpy(c0).to(device)
        ac_pos_t = torch.from_numpy(ac_pos).to(device)
        s_ids_t = torch.from_numpy(s_ids).to(device)
        s_pos_t = torch.from_numpy(s_pos).to(device)
        s_val_t = torch.from_numpy(s_val).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss = compute_batch_loss(
                model, mode, c0_t, ac_pos_t, s_ids_t, s_pos_t, s_val_t, t_mask_causal, deterministic_eval=True
            )
        losses.append(float(loss.item()))
    return float(np.mean(losses))


def train_one(mode: str, steps: int = 12000, batch_size: int = 64, lr: float = 3e-4, seed: int = 42) -> dict:
    assert mode in ("bidir", "causal")
    t0 = time.time()
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(seed)
    np.random.seed(seed)

    manifest = json.loads((CACHE_DIR / "manifest.json").read_text())
    c_tr = np.load(PREP_DIR / "c256_train.npy")
    c_va = np.load(PREP_DIR / "c256_val.npy")
    s_tr = np.load(PREP_DIR / "sem_train.npy")
    s_va = np.load(PREP_DIR / "sem_val.npy")
    centroids = np.load(PREP_DIR / "kmeans_4096.npz")["centroids"]

    train_sampler = CorpusSampler(c_tr, s_tr, manifest["train"], crop_chunks=CROP_CHUNKS)
    val_sampler = CorpusSampler(c_va, s_va, manifest["val"], crop_chunks=CROP_CHUNKS)

    cfg = {
        "coarse_dim": K_COARSE,
        "d_model": 384,
        "n_layers": 8,
        "n_heads": 6,
        "ffn_hidden": 1024,
        "n_sem_layers": 1,
        "dropout": 0.15,
    }
    model = Phase2FlowDiT(centroids_np=centroids, **cfg).to(device)
    ema = deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    print(f"\n================ Training Phase 2 DiT [{mode.upper()}] ({n_params:.2f}M trainable params, max {steps} steps, B={batch_size}) ================", flush=True)

    t_mask_causal = make_teacher_mask(CROP_CHUNKS, device) if mode == "causal" else None
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-2, betas=(0.9, 0.95))

    warmup = 400
    def _lr_scale(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = (step - warmup) / max(1, steps - warmup)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_scale)
    rng = np.random.default_rng(seed)

    best_val = float("inf")
    best_step = 0
    no_improve = 0
    patience_checks = 8  # stop if no val improvement for 8 * 250 = 2000 steps
    history = []
    tr_ema_loss = 0.0

    for step in range(1, steps + 1):
        model.train()
        c0, ac_pos, s_ids, s_pos, s_val = train_sampler.sample_batch(batch_size, rng, cfg_drop_prob=0.10, tok_drop_prob=0.15)
        c0_t = torch.from_numpy(c0).to(device, non_blocking=True)
        ac_pos_t = torch.from_numpy(ac_pos).to(device, non_blocking=True)
        s_ids_t = torch.from_numpy(s_ids).to(device, non_blocking=True)
        s_pos_t = torch.from_numpy(s_pos).to(device, non_blocking=True)
        s_val_t = torch.from_numpy(s_val).to(device, non_blocking=True)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss = compute_batch_loss(model, mode, c0_t, ac_pos_t, s_ids_t, s_pos_t, s_val_t, t_mask_causal)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        decay = min(0.998, (1.0 + step) / (10.0 + step))
        with torch.no_grad():
            for p_ema, p in zip(ema.parameters(), model.parameters()):
                p_ema.lerp_(p, 1.0 - decay)

        lv = float(loss.item())
        tr_ema_loss = lv if step == 1 else 0.98 * tr_ema_loss + 0.02 * lv

        if step % 250 == 0 or step == steps:
            val_loss = evaluate_val(ema, mode, val_sampler, t_mask_causal, device)
            elapsed = time.time() - t0
            rec = {"step": step, "train_loss": round(tr_ema_loss, 5), "val_loss": round(val_loss, 5), "elapsed_sec": round(elapsed, 1)}
            history.append(rec)
            flag = ""
            if val_loss < best_val - 5e-4:
                best_val = val_loss
                best_step = step
                no_improve = 0
                torch.save(
                    {"mode": mode, "step": step, "val_loss": val_loss, "ema_state_dict": ema.state_dict(), "config": cfg},
                    CKPT_DIR / f"dit_{mode}_best.pt",
                )
                flag = " *BEST*"
            else:
                no_improve += 1
            print(
                f"  [{mode:6s}] step {step:5d}/{steps} ({elapsed:6.1f}s) | "
                f"tr_loss={tr_ema_loss:.4f} | val_ema={val_loss:.4f} | lr={sched.get_last_lr()[0]:.2e}{flag}",
                flush=True,
            )
            if no_improve >= patience_checks and step >= 1500:
                print(f"  [{mode:6s}] Early stopping at step {step} (best val {best_val:.5f} at step {best_step}).", flush=True)
                break

    torch.save(
        {"mode": mode, "step": history[-1]["step"], "val_loss": history[-1]["val_loss"], "ema_state_dict": ema.state_dict(), "config": cfg},
        CKPT_DIR / f"dit_{mode}_final.pt",
    )
    summary = {
        "mode": mode,
        "params_m": round(n_params, 2),
        "steps": history[-1]["step"],
        "batch_size": batch_size,
        "best_val_loss": round(best_val, 5),
        "best_step": best_step,
        "final_val_loss": history[-1]["val_loss"],
        "elapsed_sec": round(time.time() - t0, 1),
        "history": history,
    }
    (CKPT_DIR / f"train_{mode}_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["bidir", "causal", "both"], default="both")
    parser.add_argument("--steps", type=int, default=12000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    args = parser.parse_args()

    modes = ["bidir", "causal"] if args.mode == "both" else [args.mode]
    for m in modes:
        train_one(m, steps=args.steps, batch_size=args.batch_size, lr=args.lr)


if __name__ == "__main__":
    main()
