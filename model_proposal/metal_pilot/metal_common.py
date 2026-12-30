"""Shared clean backbone, LMMSE skip, optimizer grouping, and VRAM-resident narrow-metal
25 Hz ACE-Step 1.5 VAE data pool for Experiment #1 (Bidirectional Outpainting vs Block-Causal AR).

Guarantees 100% architecture, data, standardization, and optimization parity between
Model A (Full-Window Bidirectional Prefix-Outpainting) and Model B (640 ms Two-Stream Block-Causal AR).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CACHE_DIR = Path("/home/daniel/Projects/codec_bench/runs/metal_pilot/cache")

SR = 48000
HOP = 1920             # 25.000 Hz = 40.000 ms per VAE frame
VAE_DIM = 64
PATCH_FRAMES = 2       # 80.000 ms per transformer token (12.5 Hz)
PATCH_DIM = PATCH_FRAMES * VAE_DIM  # 128
TOKENS_PER_BLK = 8     # 640.000 ms per block (exact parity with V3)
WIN_BLKS = 32          # 256 tokens = 512 frames = 20.480 s
REF_BLKS = 6           #  48 tokens =  96 frames =  3.840 s
WIN_FRAMES = WIN_BLKS * TOKENS_PER_BLK * PATCH_FRAMES  # 512
REF_FRAMES = REF_BLKS * TOKENS_PER_BLK * PATCH_FRAMES  #  96
PREFIX_EVAL_BLKS = 6   # 48 tokens = 3.840 s clean prefix for evaluation
A_DIM = 9


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        norm = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * norm * self.weight.float()).to(x.dtype)


class SinusoidalTimeEmbed(nn.Module):
    def __init__(self, dim: int, freq_dim: int = 256) -> None:
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.freq_dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(1, half - 1)
        )
        args = t.float().unsqueeze(-1) * freqs * 1000.0
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        return self.mlp(emb.to(self.mlp[0].weight.dtype))


def build_token_rope(positions: torch.Tensor, head_dim: int, base: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    half = head_dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, device=positions.device, dtype=torch.float32) / half))
    angles = positions.float().unsqueeze(-1) * inv_freq.unsqueeze(0)
    return torch.cos(angles)[None, None, :, :], torch.sin(angles)[None, None, :, :]


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1] // 2
    x1, x2 = x[..., :d], x[..., d:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).to(x.dtype)


def lmmse_velocity_skip(x_t: torch.Tensor, t_blk: torch.Tensor) -> torch.Tensor:
    """Exact optimal i.i.d. unit-Gaussian linear velocity baseline: (2t - 1)/(t^2 + (1-t)^2) * x_t."""
    tf = t_blk.float()
    coeff = (2.0 * tf - 1.0) / (tf * tf + (1.0 - tf) * (1.0 - tf)).clamp_min(1e-5)
    return coeff[..., None, None] * x_t.float()


class RefEncoder(nn.Module):
    """Bottlenecked 4-query global timbre/room context from non-overlapping 3.84s crop."""

    def __init__(self, patch_dim: int = PATCH_DIM, d_model: int = 640, n_heads: int = 8, n_out: int = 4, d_bot: int = 128) -> None:
        super().__init__()
        self.in_proj = nn.Linear(patch_dim, d_model)
        self.norm1 = RMSNorm(d_model)
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = RMSNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_model * 2), nn.SiLU(), nn.Linear(d_model * 2, d_model))
        self.pool_queries = nn.Parameter(torch.randn(1, n_out, d_model) * 0.02)
        self.pool_k = nn.Linear(d_model, d_model, bias=False)
        self.pool_v = nn.Linear(d_model, d_model, bias=False)
        self.bot_down = nn.Linear(d_model, d_bot)
        self.bot_norm = RMSNorm(d_bot)
        self.bot_up = nn.Linear(d_bot, d_model)
        self.out_norm = RMSNorm(d_model)
        self.null_ref_tokens = nn.Parameter(torch.randn(1, n_out, d_model) * 0.02)

    def forward(self, z_ref: torch.Tensor, ref_mask: torch.Tensor) -> torch.Tensor:
        B, C, S, D = z_ref.shape
        L = C * S
        h = self.in_proj(z_ref.reshape(B, L, D))
        u = self.norm1(h)
        q, k, v = self.qkv(u).chunk(3, dim=-1)
        q = q.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        cos, sin = build_token_rope(torch.arange(L, device=z_ref.device), self.head_dim)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, L, -1)
        h = h + self.proj(y)
        h = h + self.ffn(self.norm2(h))

        pq = self.pool_queries.expand(B, -1, -1).view(B, -1, self.n_heads, self.head_dim).transpose(1, 2)
        pk = self.pool_k(h).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        pv = self.pool_v(h).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        pooled = F.scaled_dot_product_attention(pq, pk, pv).transpose(1, 2).reshape(B, -1, self.n_heads * self.head_dim)
        pooled = self.out_norm(self.bot_up(self.bot_norm(self.bot_down(pooled))))
        m = ref_mask.view(B, 1, 1).to(pooled.dtype)
        return m * pooled + (1.0 - m) * self.null_ref_tokens.to(pooled.dtype)


class DiTBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ffn_dim: int, dropout: float = 0.06, has_xattn: bool = False) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.has_xattn = has_xattn

        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

        if has_xattn:
            self.xnorm = RMSNorm(d_model)
            self.xq = nn.Linear(d_model, d_model, bias=False)
            self.xkv = nn.Linear(d_model, 2 * d_model, bias=False)
            self.xproj = nn.Linear(d_model, d_model, bias=False)
            self.xgate = nn.Parameter(torch.full((d_model,), 0.1))

        self.norm2 = RMSNorm(d_model)
        self.w12 = nn.Linear(d_model, 2 * ffn_dim, bias=False)
        self.w3 = nn.Linear(ffn_dim, d_model, bias=False)

        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 6 * d_model))
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None,
        ref_ctx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, L, D = x.shape
        sh1, sc1, g1, sh2, sc2, g2 = self.ada(cond).chunk(6, dim=-1)

        h = self.norm1(x) * (1.0 + sc1) + sh1
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = self.q_norm(q.view(B, L, self.n_heads, self.head_dim).transpose(1, 2))
        k = self.k_norm(k.view(B, L, self.n_heads, self.head_dim).transpose(1, 2))
        v = v.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)

        y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=0.0)
        y = y.transpose(1, 2).reshape(B, L, D)
        x = x + g1 * self.drop(self.proj(y))

        if self.has_xattn and ref_ctx is not None:
            xh = self.xnorm(x)
            xq = self.xq(xh).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
            xk, xv = self.xkv(ref_ctx).chunk(2, dim=-1)
            R = ref_ctx.shape[1]
            xk = xk.view(B, R, self.n_heads, self.head_dim).transpose(1, 2)
            xv = xv.view(B, R, self.n_heads, self.head_dim).transpose(1, 2)
            xy = F.scaled_dot_product_attention(xq, xk, xv).transpose(1, 2).reshape(B, L, D)
            x = x + self.xgate * self.drop(self.xproj(xy))

        h2 = self.norm2(x) * (1.0 + sc2) + sh2
        u, g = self.w12(h2).chunk(2, dim=-1)
        x = x + g2 * self.drop(self.w3(F.silu(u) * g))
        return x


def build_optimizer_param_groups(model: nn.Module, weight_decay: float = 0.04) -> tuple[list[dict[str, Any]], dict[str, int]]:
    decay_ids = {id(mod.weight) for mod in model.modules() if isinstance(mod, nn.Linear)}
    decay_params, nodecay_params = [], []
    for _, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (decay_params if id(p) in decay_ids else nodecay_params).append(p)
    return (
        [{"params": decay_params, "weight_decay": weight_decay}, {"params": nodecay_params, "weight_decay": 0.0}],
        {
            "decay_tensors": len(decay_params),
            "decay_params": sum(p.numel() for p in decay_params),
            "nodecay_tensors": len(nodecay_params),
            "nodecay_params": sum(p.numel() for p in nodecay_params),
        },
    )


def sample_t_v3(shape: tuple[int, ...], device: torch.device) -> torch.Tensor:
    t_ln = torch.sigmoid(torch.randn(shape, device=device) * 1.1 + 0.35).clamp(1e-3, 1.0 - 1e-3)
    t_uni = torch.rand(shape, device=device).clamp(1e-3, 1.0 - 1e-3)
    return torch.where(torch.rand(shape, device=device) < 0.50, t_uni, t_ln)


@torch.no_grad()
def update_ema(ema_model: nn.Module, model: nn.Module, decay: float = 0.995) -> None:
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)


class MetalLatentPool:
    """GPU-resident narrow-metal 25 Hz ACE-Step 1.5 VAE pool with 40 ms sub-block crop augmentation."""

    def __init__(
        self,
        split_name: str,
        z_mean_ch: np.ndarray,
        z_std_ch: np.ndarray,
        a_mean: np.ndarray,
        a_std: np.ndarray,
        device: torch.device | None = None,
    ) -> None:
        lat_np = np.load(CACHE_DIR / f"{split_name}_latents.npy")
        rms_np = np.clip(np.load(CACHE_DIR / f"{split_name}_rms_db.npy").astype(np.float32), -100.0, 20.0)
        raw_tracks = json.loads((CACHE_DIR / f"{split_name}_tracks.json").read_text())

        self.tracks = [tr for tr in raw_tracks if tr["n_frames"] >= WIN_FRAMES]
        self.rms_db = rms_np
        self.device = device
        self.z_mean_np = z_mean_ch.astype(np.float32)[None, :]
        self.z_std_np = z_std_ch.astype(np.float32)[None, :]

        if device is not None:
            self.latents_gpu = torch.from_numpy(lat_np).to(device=device, dtype=torch.float16)
            self.z_mean_t = torch.from_numpy(z_mean_ch.astype(np.float32)).to(device).view(1, 1, VAE_DIM)
            self.z_std_t = torch.from_numpy(z_std_ch.astype(np.float32)).to(device).view(1, 1, VAE_DIM)
            self.win_offsets = torch.arange(WIN_FRAMES, device=device, dtype=torch.long)
            self.ref_offsets = torch.arange(REF_FRAMES, device=device, dtype=torch.long)
            self.latents = None
        else:
            self.latents = lat_np
            self.latents_gpu = None

        self.a_norm = np.array(
            [(np.array(t["acoustics_9d"], dtype=np.float32) - a_mean) / a_std for t in self.tracks],
            dtype=np.float32,
        )
        self.is_unseen_band = np.array([t.get("val_stratum") == "val_band" for t in self.tracks], dtype=np.bool_)
        if device is not None:
            self.a_norm_gpu = torch.from_numpy(self.a_norm).to(device)

        # Length-weighted track sampling (gentle sqrt smoothing so long tracks don't dominate)
        lens = np.array([max(1, t["n_frames"] - WIN_FRAMES + 1) for t in self.tracks], dtype=np.float64)
        w = np.sqrt(lens)
        self.track_probs = w / w.sum()
        self.start_idx = np.array([t["start_idx"] for t in self.tracks], dtype=np.int64)
        self.n_frames = np.array([t["n_frames"] for t in self.tracks], dtype=np.int64)

        self.active_ref_starts: list[np.ndarray] = []
        for tr in self.tracks:
            s0, nf = tr["start_idx"], tr["n_frames"]
            r = self.rms_db[s0 : s0 + nf]
            csum = np.concatenate([[0.0], np.cumsum(r, dtype=np.float64)])
            max_r = nf - REF_FRAMES
            if max_r >= 0:
                ref_means = (csum[REF_FRAMES : max_r + REF_FRAMES + 1] - csum[: max_r + 1]) / REF_FRAMES
                active = np.where(ref_means > -30.0)[0]
                if len(active) == 0:
                    active = np.array([int(np.argmax(ref_means))], dtype=np.int64)
            else:
                active = np.array([0], dtype=np.int64)
            self.active_ref_starts.append(active.astype(np.int64))

    def _pick_non_overlapping_ref(self, ti: int, w_rel: int, rng: np.random.Generator) -> tuple[int, bool]:
        cands = self.active_ref_starts[ti]
        far = cands[(cands + REF_FRAMES + 160 <= w_rel) | (cands >= w_rel + WIN_FRAMES + 160)]
        if len(far) > 0:
            return int(far[rng.integers(0, len(far))]), True
        disjoint = cands[(cands + REF_FRAMES <= w_rel) | (cands >= w_rel + WIN_FRAMES)]
        if len(disjoint) > 0:
            return int(disjoint[rng.integers(0, len(disjoint))]), True
        return int(cands[0]), False

    def sample_batch_gpu(
        self, batch_size: int, rng: np.random.Generator
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        assert self.latents_gpu is not None
        t_idxs = rng.choice(len(self.tracks), size=batch_size, p=self.track_probs)
        w_abs = np.empty(batch_size, dtype=np.int64)
        r_abs = np.empty(batch_size, dtype=np.int64)
        r_valid = np.empty(batch_size, dtype=np.bool_)

        for i, ti in enumerate(t_idxs):
            s0 = int(self.start_idx[ti])
            nf = int(self.n_frames[ti])
            max_w = nf - WIN_FRAMES
            w_rel = int(rng.integers(0, max_w + 1)) if max_w > 0 else 0
            r_rel, ok = self._pick_non_overlapping_ref(int(ti), w_rel, rng)
            w_abs[i] = s0 + w_rel
            r_abs[i] = s0 + r_rel
            r_valid[i] = ok

        w_idx = torch.from_numpy(w_abs).to(self.device)[:, None] + self.win_offsets[None, :]
        r_idx = torch.from_numpy(r_abs).to(self.device)[:, None] + self.ref_offsets[None, :]
        ti_t = torch.from_numpy(t_idxs).to(self.device)

        zw_f = (self.latents_gpu[w_idx].float() - self.z_mean_t) / self.z_std_t
        zr_f = (self.latents_gpu[r_idx].float() - self.z_mean_t) / self.z_std_t
        zw = zw_f.reshape(batch_size, WIN_BLKS, TOKENS_PER_BLK, PATCH_DIM)
        zr = zr_f.reshape(batch_size, REF_BLKS, TOKENS_PER_BLK, PATCH_DIM)
        return zw, zr, self.a_norm_gpu[ti_t], torch.from_numpy(r_valid).to(self.device)

    def build_fixed_val_set(
        self, seed: int = 2026
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (val_zw, val_zr, val_a, val_rv, val_is_band) — 2 fixed windows per val track."""
        rng = np.random.default_rng(seed)
        zw_list, zr_list, a_list, rv_list, band_list = [], [], [], [], []
        for ti, tr in enumerate(self.tracks):
            s0, nf = tr["start_idx"], tr["n_frames"]
            max_w = nf - WIN_FRAMES
            if max_w < 16:
                continue
            for frac in (0.25, 0.65):
                w_rel = max(0, min(max_w, int(max_w * frac)))
                r_rel, ok = self._pick_non_overlapping_ref(ti, w_rel, rng)
                wf = (self.latents[s0 + w_rel : s0 + w_rel + WIN_FRAMES].astype(np.float32) - self.z_mean_np) / self.z_std_np
                rf = (self.latents[s0 + r_rel : s0 + r_rel + REF_FRAMES].astype(np.float32) - self.z_mean_np) / self.z_std_np
                zw_list.append(wf.reshape(WIN_BLKS, TOKENS_PER_BLK, PATCH_DIM))
                zr_list.append(rf.reshape(REF_BLKS, TOKENS_PER_BLK, PATCH_DIM))
                a_list.append(self.a_norm[ti])
                rv_list.append(ok)
                band_list.append(bool(self.is_unseen_band[ti]))
        return (
            torch.from_numpy(np.stack(zw_list)),
            torch.from_numpy(np.stack(zr_list)),
            torch.from_numpy(np.stack(a_list)),
            torch.from_numpy(np.array(rv_list, dtype=np.bool_)),
            torch.from_numpy(np.array(band_list, dtype=np.bool_)),
        )
