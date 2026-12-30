"""Experiment 2 — Step 2: Head-to-Head Matched Base Flow-DiT V3 on ACE-Step 1.5 VAE (25 Hz Time-Localized).

Matched 1-to-1 against CoDiCodec Base V3 (02c_train_base_dit_v3.py):
  - Same ~100M param DiT backbone (d_model=640, 12L, 10H, ffn=1728, 6 cross-attn layers)
  - Same 256-token window: 32 causal blocks x 8 sequential 80ms tokens (patch=2 x 40ms frames = 128D)
    -> 20.48 s window, 640 ms causal block (vs CoDiCodec's 32 x 8 holistic slots = 21.85 s, 683 ms block)
  - Same Two-Stream Parallel Teacher Forcing, LMMSE velocity skip, high-t shifted schedule,
    bottlenecked 4x128 RefEncoder, all Carbon fixes, GPU-resident fp16 pool, stratified 4-quantile val!
  - Key structural difference being tested:
    Strictly time-localized sequential 80ms tokens with sequential token-level 1D RoPE (0..255)
    + translation-invariant Linear(128, D) + free 40ms (16x) sub-block crop phase augmentation!
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from copy import deepcopy
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CACHE_DIR = Path("/home/daniel/Projects/codec_bench/runs/acestep_pilot/cache")
OUT_DIR = Path("/home/daniel/Projects/codec_bench/runs/acestep_pilot/checkpoints_v3")

SR = 48000
HOP = 1920             # 40 ms per raw 25 Hz VAE frame
PATCH_FRAMES = 2       # 80 ms per token (12.5 Hz, 128D)
TOKENS_PER_BLK = 8     # 640 ms per causal block (matched to CoDiCodec's 683 ms!)
WIN_BLKS = 32          # 32 * 8 = 256 tokens = 512 raw frames = 20.48 s
REF_BLKS = 6           #  6 * 8 =  48 tokens =  96 raw frames =  3.84 s
WIN_FRAMES = WIN_BLKS * TOKENS_PER_BLK * PATCH_FRAMES  # 512 frames
REF_FRAMES = REF_BLKS * TOKENS_PER_BLK * PATCH_FRAMES  #  96 frames
VAE_DIM = 64
PATCH_DIM = VAE_DIM * PATCH_FRAMES  # 128
ACOUSTIC_DIM = 9
N_GENRES = 4
NULL_GENRE = N_GENRES


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        norm = xf.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (xf * norm * self.weight.float()).to(x.dtype)


class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_size: int, freq_dim: int = 256) -> None:
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(
            nn.Linear(freq_dim, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.freq_dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half
        )
        args = (t.float() * 1000.0).unsqueeze(-1) * freqs
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        return self.mlp(emb.to(self.mlp[0].weight.dtype))


def lmmse_velocity_skip(x_t: torch.Tensor, t_blk: torch.Tensor) -> torch.Tensor:
    """Exact optimal zero-knowledge i.i.d. N(0,1) LMMSE velocity skip."""
    tf = t_blk.float()
    coeff = (2.0 * tf - 1.0) / (tf * tf + (1.0 - tf) * (1.0 - tf))
    while coeff.ndim < x_t.ndim:
        coeff = coeff.unsqueeze(-1)
    return (coeff * x_t.float()).to(x_t.dtype)


def build_token_rope(token_positions: torch.Tensor, head_dim: int, base: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Sequential per-80ms-token 1D RoPE (every token has its exact physical timestamp!)."""
    half = head_dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, device=token_positions.device, dtype=torch.float32) / half))
    freqs = torch.outer(token_positions.float(), inv_freq)
    return freqs.cos()[None, None, :, :], freqs.sin()[None, None, :, :]


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.float().chunk(2, dim=-1)
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).to(x.dtype)


def make_teacher_blk_mask(
    n_blks: int,
    tok_per_blk: int,
    device: torch.device,
    drop_hist: torch.Tensor | None = None,
) -> torch.Tensor:
    idx = torch.arange(n_blks, device=device).repeat_interleave(tok_per_blk)
    L = idx.numel()
    q, k = idx[:, None], idx[None, :]
    tl = k <= q
    tr = torch.zeros((L, L), dtype=torch.bool, device=device)
    bl = k < q
    br = k == q
    top = torch.cat([tl, tr], dim=1)
    mask_with_h = torch.cat([top, torch.cat([bl, br], dim=1)], dim=0)
    if drop_hist is None:
        return mask_with_h[None, None, :, :]
    mask_no_h = torch.cat([top, torch.cat([tr, br], dim=1)], dim=0)
    return torch.where(drop_hist.view(-1, 1, 1, 1), mask_no_h[None, None], mask_with_h[None, None])


def make_infer_blk_mask(n_blks: int, tok_per_blk: int, device: torch.device, drop_hist: bool = False) -> torch.Tensor:
    idx = torch.arange(n_blks, device=device).repeat_interleave(tok_per_blk)
    q, k = idx[:, None], idx[None, :]
    m = (k == q) if drop_hist else (k <= q)
    return m[None, None, :, :]


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.w12 = nn.Linear(dim, hidden_dim * 2, bias=False)
        self.w3 = nn.Linear(hidden_dim, dim, bias=False)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.drop(self.w3(F.silu(a) * b))


class RefEncoderBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int, ffn_dim: int, dropout: float = 0.10) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.norm1 = RMSNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.norm2 = RMSNorm(dim)
        self.ffn = SwiGLU(dim, ffn_dim, dropout=dropout)

    def forward(self, x: torch.Tensor, rope_cos: torch.Tensor, rope_sin: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).reshape(B, L, 3, self.n_heads, self.head_dim).unbind(dim=2)
        q = apply_rope(self.q_norm(q).transpose(1, 2), rope_cos, rope_sin)
        k = apply_rope(self.k_norm(k).transpose(1, 2), rope_cos, rope_sin)
        v = v.transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
        x = x + self.drop(self.proj(attn.transpose(1, 2).reshape(B, L, D)))
        x = x + self.ffn(self.norm2(x))
        return x


class BottleneckedRefEncoderAce(nn.Module):
    def __init__(
        self,
        patch_dim: int,
        d_model: int,
        n_heads: int,
        ffn_dim: int,
        n_pool: int = 4,
        bottleneck_dim: int = 128,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.n_pool = n_pool
        self.in_proj = nn.Linear(patch_dim, d_model)
        self.blocks = nn.ModuleList([RefEncoderBlock(d_model, n_heads, ffn_dim, dropout=dropout) for _ in range(2)])
        self.norm_enc = RMSNorm(d_model)
        self.pool_queries = nn.Parameter(torch.randn(1, n_pool, d_model) * 0.02)
        self.pool_q = nn.Linear(d_model, d_model, bias=False)
        self.pool_kv = nn.Linear(d_model, d_model * 2, bias=False)
        self.pool_proj = nn.Linear(d_model, bottleneck_dim)
        self.pool_act = nn.SiLU()
        self.pool_drop = nn.Dropout(dropout)
        self.pool_up = nn.Linear(bottleneck_dim, d_model)
        self.out_norm = RMSNorm(d_model)
        self.null_ref_tokens = nn.Parameter(torch.randn(1, n_pool, d_model) * 0.02)

    def forward(self, z_ref: torch.Tensor, ref_mask: torch.Tensor) -> torch.Tensor:
        # z_ref: (B, R_blks, 8, 128)
        B, R, S, D = z_ref.shape
        L = R * S
        h = self.in_proj(z_ref.reshape(B, L, D))
        rcos, rsin = build_token_rope(torch.arange(L, device=z_ref.device), self.head_dim)
        for blk in self.blocks:
            h = blk(h, rcos, rsin)
        h = self.norm_enc(h)

        q = self.pool_q(self.pool_queries.to(h.dtype).expand(B, -1, -1))
        k, v = self.pool_kv(h).chunk(2, dim=-1)
        q = q.reshape(B, self.n_pool, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.reshape(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        pooled = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0).transpose(1, 2).reshape(B, self.n_pool, -1)
        pooled = self.out_norm(self.pool_up(self.pool_drop(self.pool_act(self.pool_proj(pooled)))))

        null_tok = self.null_ref_tokens.to(pooled.dtype).expand(B, -1, -1)
        m = ref_mask.view(B, 1, 1).to(pooled.dtype)
        return pooled * m + null_tok * (1.0 - m)


class BaseDiTBlockAce(nn.Module):
    def __init__(
        self,
        dim: int,
        n_heads: int,
        ffn_dim: int,
        use_cross_attn: bool = False,
        dropout: float = 0.06,
    ) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.use_cross_attn = use_cross_attn

        self.norm1 = RMSNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.drop_attn = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        if use_cross_attn:
            self.norm_x = RMSNorm(dim)
            self.norm_kv = RMSNorm(dim)
            self.q_x = nn.Linear(dim, dim, bias=False)
            self.kv_x = nn.Linear(dim, dim * 2, bias=False)
            self.qx_norm = RMSNorm(self.head_dim)
            self.kx_norm = RMSNorm(self.head_dim)
            self.proj_x = nn.Linear(dim, dim, bias=False)
            self.drop_x = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        self.norm2 = RMSNorm(dim)
        self.ffn = SwiGLU(dim, ffn_dim, dropout=dropout)

        n_mod = 9 if use_cross_attn else 6
        ada_mid = min(256, dim)
        self.ada = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dim, ada_mid),
            nn.SiLU(),
            nn.Linear(ada_mid, dim * n_mod),
        )
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        attn_mask: torch.Tensor,
        ref_ctx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, L, D = x.shape
        if self.use_cross_attn:
            s_msa, sc_msa, g_msa, s_xa, sc_xa, g_xa, s_mlp, sc_mlp, g_mlp = self.ada(cond).chunk(9, dim=-1)
        else:
            s_msa, sc_msa, g_msa, s_mlp, sc_mlp, g_mlp = self.ada(cond).chunk(6, dim=-1)

        h = self.norm1(x) * (1.0 + sc_msa) + s_msa
        q, k, v = self.qkv(h).reshape(B, L, 3, self.n_heads, self.head_dim).unbind(dim=2)
        q = apply_rope(self.q_norm(q).transpose(1, 2), rope_cos, rope_sin)
        k = apply_rope(self.k_norm(k).transpose(1, 2), rope_cos, rope_sin)
        v = v.transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=0.0)
        x = x + g_msa * self.drop_attn(self.proj(attn.transpose(1, 2).reshape(B, L, D)))

        if self.use_cross_attn and ref_ctx is not None:
            hx = self.norm_x(x) * (1.0 + sc_xa) + s_xa
            hkv = self.norm_kv(ref_ctx)
            L_ref = hkv.shape[1]
            qx = self.qx_norm(self.q_x(hx).reshape(B, L, self.n_heads, self.head_dim)).transpose(1, 2)
            kx, vx = self.kv_x(hkv).reshape(B, L_ref, 2, self.n_heads, self.head_dim).unbind(dim=2)
            kx = self.kx_norm(kx).transpose(1, 2)
            vx = vx.transpose(1, 2)
            xa = F.scaled_dot_product_attention(qx, kx, vx, dropout_p=0.0)
            x = x + g_xa * self.drop_x(self.proj_x(xa.transpose(1, 2).reshape(B, L, D)))

        h2 = self.norm2(x) * (1.0 + sc_mlp) + s_mlp
        x = x + g_mlp * self.ffn(h2)
        return x


class AceStepBaseFlowDiTV3(nn.Module):
    """Time-localized 25 Hz (patched to 12.5 Hz x 128D) Block-Causal Flow-DiT matched 1-to-1 to CoDiCodec V3."""

    def __init__(
        self,
        patch_dim: int = PATCH_DIM,
        tok_per_blk: int = TOKENS_PER_BLK,
        acoustic_dim: int = ACOUSTIC_DIM,
        n_genres: int = N_GENRES,
        d_model: int = 640,
        n_layers: int = 12,
        n_heads: int = 10,
        ffn_dim: int = 1728,
        n_ref_pool: int = 4,
        ref_bottleneck: int = 128,
        dropout: float = 0.06,
        use_lmmse_skip: bool = True,
    ) -> None:
        super().__init__()
        self.patch_dim = patch_dim
        self.tok_per_blk = tok_per_blk
        self.d_model = d_model
        self.head_dim = d_model // n_heads
        self.use_lmmse_skip = use_lmmse_skip

        self.in_proj = nn.Linear(patch_dim, d_model)
        self.ref_enc = BottleneckedRefEncoderAce(
            patch_dim, d_model, n_heads, ffn_dim,
            n_pool=n_ref_pool, bottleneck_dim=ref_bottleneck, dropout=min(0.15, dropout + 0.04),
        )
        self.t_embed = TimestepEmbedder(d_model)
        self.a_embed = nn.Sequential(
            nn.Linear(acoustic_dim + 1, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.genre_emb = nn.Embedding(n_genres + 1, d_model)
        nn.init.normal_(self.genre_emb.weight, std=0.02)

        self.blocks = nn.ModuleList(
            [BaseDiTBlockAce(d_model, n_heads, ffn_dim, use_cross_attn=(i % 2 == 1), dropout=dropout) for i in range(n_layers)]
        )
        self.final_norm = RMSNorm(d_model)
        self.final_ada = nn.Sequential(nn.SiLU(), nn.Linear(d_model, d_model * 2))
        nn.init.zeros_(self.final_ada[1].weight)
        nn.init.zeros_(self.final_ada[1].bias)
        self.out_proj = nn.Linear(d_model, patch_dim)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def encode_ref(self, z_ref: torch.Tensor, ref_mask: torch.Tensor) -> torch.Tensor:
        return self.ref_enc(z_ref, ref_mask)

    def _run_backbone(
        self,
        x_seq: torch.Tensor,
        t_blk: torch.Tensor,
        token_positions: torch.Tensor,
        attn_mask: torch.Tensor,
        ref_ctx: torch.Tensor,
        a_target: torch.Tensor,
        a_mask: torch.Tensor,
        genre_id: torch.Tensor,
    ) -> torch.Tensor:
        B, T_blk, S, D = x_seq.shape
        h = self.in_proj(x_seq.reshape(B, T_blk * S, D))
        t_emb = self.t_embed(t_blk).repeat_interleave(S, dim=1)
        am = a_mask.view(B, 1).to(h.dtype)
        a_emb = self.a_embed(torch.cat([a_target.to(h.dtype) * am, am], dim=-1))
        g_emb = self.genre_emb(genre_id).to(h.dtype)
        cond = t_emb + (a_emb + g_emb).unsqueeze(1)

        cos, sin = build_token_rope(token_positions, self.head_dim)
        for blk in self.blocks:
            h = blk(h, cond, cos, sin, attn_mask, ref_ctx=ref_ctx)

        shift, scale = self.final_ada(cond).chunk(2, dim=-1)
        h = self.final_norm(h) * (1.0 + scale) + shift
        delta = self.out_proj(h).reshape(B, T_blk, S, D)
        if self.use_lmmse_skip:
            return lmmse_velocity_skip(x_seq, t_blk).to(delta.dtype) + delta
        return delta

    def forward_teacher(
        self,
        x_hist: torch.Tensor,
        t_hist: torch.Tensor,
        x_noisy: torch.Tensor,
        t_noisy: torch.Tensor,
        z_ref: torch.Tensor,
        ref_mask: torch.Tensor,
        a_target: torch.Tensor,
        a_mask: torch.Tensor,
        genre_id: torch.Tensor,
        drop_hist: torch.Tensor | None = None,
        ref_ctx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        W = x_noisy.shape[1]
        L = W * self.tok_per_blk
        if ref_ctx is None:
            ref_ctx = self.encode_ref(z_ref, ref_mask)
        x_both = torch.cat([x_hist, x_noisy], dim=1)
        t_both = torch.cat([t_hist, t_noisy], dim=1)
        # Exact matching physical token positions [0..L-1, 0..L-1] for both streams!
        pos = torch.cat([torch.arange(L, device=x_noisy.device), torch.arange(L, device=x_noisy.device)], dim=0)
        mask = make_teacher_blk_mask(W, self.tok_per_blk, x_noisy.device, drop_hist=drop_hist)
        return self._run_backbone(x_both, t_both, pos, mask, ref_ctx, a_target, a_mask, genre_id)[:, W:]

    def forward_infer(
        self,
        x_seq: torch.Tensor,
        t_blk: torch.Tensor,
        z_ref: torch.Tensor,
        ref_mask: torch.Tensor,
        a_target: torch.Tensor,
        a_mask: torch.Tensor,
        genre_id: torch.Tensor,
        drop_hist: bool = False,
        ref_ctx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        T_blk = x_seq.shape[1]
        L = T_blk * self.tok_per_blk
        if ref_ctx is None:
            ref_ctx = self.encode_ref(z_ref, ref_mask)
        pos = torch.arange(L, device=x_seq.device)
        mask = make_infer_blk_mask(T_blk, self.tok_per_blk, x_seq.device, drop_hist=drop_hist)
        return self._run_backbone(x_seq, t_blk, pos, mask, ref_ctx, a_target, a_mask, genre_id)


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


class FullTrackAcePool:
    """GPU-resident 25 Hz ACE-Step 1.5 VAE latent pool with free 40ms sub-block random crop offsets!"""

    def __init__(
        self,
        split_name: str,
        z_mean_ch: np.ndarray,
        z_std_ch: np.ndarray,
        a_mean: np.ndarray,
        a_std: np.ndarray,
        device: torch.device | None = None,
    ) -> None:
        lat_np = np.load(CACHE_DIR / f"{split_name}_latents.npy")  # (N_frames, 64) fp16
        rms_np = np.clip(np.load(CACHE_DIR / f"{split_name}_rms_db.npy").astype(np.float32), -100.0, 20.0)
        raw_tracks = json.loads((CACHE_DIR / f"{split_name}_tracks.json").read_text())

        self.tracks = [tr for tr in raw_tracks if tr["n_frames"] >= WIN_FRAMES]
        self.rms_db = rms_np
        self.device = device
        self.z_mean_np = z_mean_ch.astype(np.float32)[None, :]
        self.z_std_np = z_std_ch.astype(np.float32)[None, :]
        self.a_mean = a_mean.astype(np.float32)
        self.a_std = a_std.astype(np.float32)

        if device is not None and device.type == "cuda":
            self.latents_gpu = torch.from_numpy(lat_np).to(device)  # ~690 MB fp16 in VRAM!
            self.z_mean_t = torch.from_numpy(self.z_mean_np).to(device)
            self.z_std_t = torch.from_numpy(self.z_std_np).to(device)
            self.latents = lat_np
        else:
            self.latents_gpu = None
            self.latents = lat_np

        artist_counts: dict[str, int] = defaultdict(int)
        for tr in self.tracks:
            artist_counts[tr["artist"]] += 1

        weights = []
        self.a_norm = np.zeros((len(self.tracks), ACOUSTIC_DIM), dtype=np.float32)
        self.genre_ids = np.zeros((len(self.tracks),), dtype=np.int64)
        self.active_ref_starts: list[np.ndarray] = []

        for idx, tr in enumerate(self.tracks):
            self.a_norm[idx] = (np.array(tr["acoustics_9d"], dtype=np.float32) - self.a_mean) / self.a_std
            self.genre_ids[idx] = int(tr["genre_id"])
            w_art = 1.0 / math.sqrt(artist_counts[tr["artist"]])
            w_dur = math.sqrt(min(tr["n_frames"], 10000) / 5000.0)
            weights.append(w_art * w_dur)

            s0, nf = tr["start_idx"], tr["n_frames"]
            tr_rms = rms_np[s0 : s0 + nf]
            cs = np.cumsum(np.insert(tr_rms, 0, 0.0))
            win_rms = (cs[REF_FRAMES:] - cs[:-REF_FRAMES]) / REF_FRAMES
            good = np.where(win_rms > -35.0)[0]
            if len(good) == 0:
                good = np.arange(max(1, nf - REF_FRAMES + 1), dtype=np.int64)
            self.active_ref_starts.append(good)

        w_arr = np.array(weights, dtype=np.float64)
        self.probs = w_arr / w_arr.sum()
        if device is not None and device.type == "cuda":
            self.a_norm_gpu = torch.from_numpy(self.a_norm).to(device)
            self.genre_ids_gpu = torch.from_numpy(self.genre_ids).to(device)
            self.win_offsets = torch.arange(WIN_FRAMES, device=device)
            self.ref_offsets = torch.arange(REF_FRAMES, device=device)

    def _pick_non_overlapping_ref(self, ti: int, w_rel: int, rng: np.random.Generator) -> tuple[int, bool]:
        nf = self.tracks[ti]["n_frames"]
        cands = self.active_ref_starts[ti]
        buf = 128  # ~5.1 s separation
        far = cands[(cands + REF_FRAMES + buf <= w_rel) | (cands >= w_rel + WIN_FRAMES + buf)]
        if len(far) > 0:
            return int(far[rng.integers(0, len(far))]), True
        far = cands[(cands + REF_FRAMES <= w_rel) | (cands >= w_rel + WIN_FRAMES)]
        if len(far) > 0:
            return int(far[rng.integers(0, len(far))]), True
        all_nonov = np.concatenate([
            np.arange(0, max(0, w_rel - REF_FRAMES + 1), dtype=np.int64),
            np.arange(w_rel + WIN_FRAMES, max(w_rel + WIN_FRAMES, nf - REF_FRAMES + 1), dtype=np.int64),
        ])
        if len(all_nonov) > 0:
            return int(all_nonov[rng.integers(0, len(all_nonov))]), True
        return 0, False

    def sample_batch_gpu(
        self, batch_size: int, rng: np.random.Generator
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Samples at ANY 40ms frame offset (free 16x sub-block phase augmentation!) -> (B, 32, 8, 128)."""
        assert self.latents_gpu is not None
        t_idxs = rng.choice(len(self.tracks), size=batch_size, replace=True, p=self.probs)
        w_abs = np.empty(batch_size, dtype=np.int64)
        r_abs = np.empty(batch_size, dtype=np.int64)
        r_valid = np.empty(batch_size, dtype=np.bool_)

        for b, ti in enumerate(t_idxs):
            tr = self.tracks[ti]
            s0, nf = tr["start_idx"], tr["n_frames"]
            max_w_excl = nf - WIN_FRAMES + 1
            w_rel = int(rng.integers(0, max_w_excl))
            if float(self.rms_db[s0 + w_rel : s0 + w_rel + WIN_FRAMES].mean()) < -38.0:
                hi = min(max_w_excl, max(1, int(nf * 0.85) - WIN_FRAMES + 1))
                lo = min(nf // 8, hi - 1)
                if hi > lo:
                    w_rel = int(rng.integers(lo, hi))
            r_rel, ok = self._pick_non_overlapping_ref(int(ti), w_rel, rng)
            w_abs[b] = s0 + w_rel
            r_abs[b] = s0 + r_rel
            r_valid[b] = ok

        w_idx = torch.from_numpy(w_abs).to(self.device)[:, None] + self.win_offsets[None, :]
        r_idx = torch.from_numpy(r_abs).to(self.device)[:, None] + self.ref_offsets[None, :]
        ti_t = torch.from_numpy(t_idxs).to(self.device)

        zw_f = (self.latents_gpu[w_idx].float() - self.z_mean_t) / self.z_std_t  # (B, 512, 64)
        zr_f = (self.latents_gpu[r_idx].float() - self.z_mean_t) / self.z_std_t  # (B,  96, 64)
        zw = zw_f.reshape(batch_size, WIN_BLKS, TOKENS_PER_BLK, PATCH_DIM)
        zr = zr_f.reshape(batch_size, REF_BLKS, TOKENS_PER_BLK, PATCH_DIM)
        return zw, zr, self.a_norm_gpu[ti_t], self.genre_ids_gpu[ti_t], torch.from_numpy(r_valid).to(self.device)

    def build_fixed_val_set(self, seed: int = 2026) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        rng = np.random.default_rng(seed)
        zw_list, zr_list, a_list, g_list, rv_list = [], [], [], [], []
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
                g_list.append(self.genre_ids[ti])
                rv_list.append(ok)
        return (
            torch.from_numpy(np.stack(zw_list)),
            torch.from_numpy(np.stack(zr_list)),
            torch.from_numpy(np.stack(a_list)),
            torch.from_numpy(np.array(g_list, dtype=np.int64)),
            torch.from_numpy(np.array(rv_list, dtype=np.bool_)),
        )


def sample_t_v3(shape: tuple[int, ...], device: torch.device) -> torch.Tensor:
    t_ln = torch.sigmoid(torch.randn(shape, device=device) * 1.1 + 0.35).clamp(1e-3, 1.0 - 1e-3)
    t_uni = torch.rand(shape, device=device).clamp(1e-3, 1.0 - 1e-3)
    return torch.where(torch.rand(shape, device=device) < 0.50, t_uni, t_ln)


@torch.no_grad()
def update_ema(ema_model: nn.Module, model: nn.Module, decay: float = 0.995) -> None:
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)


@torch.no_grad()
def evaluate_val_stratified(
    model: AceStepBaseFlowDiTV3,
    val_zw: torch.Tensor,
    val_zr: torch.Tensor,
    val_a: torch.Tensor,
    val_g: torch.Tensor,
    val_rv: torch.Tensor,
    device: torch.device,
) -> dict[str, float]:
    was_training = model.training
    model.eval()
    gen = torch.Generator(device=device).manual_seed(2026)
    N = val_zw.shape[0]
    bs = 27
    quantiles = (0.15, 0.40, 0.65, 0.90)
    sums = {
        "val_ar_clean": 0.0, "val_ar_ref": 0.0, "val_cold_ref": 0.0, "val_uncond": 0.0,
        **{f"ar_t{int(q*100):02d}": 0.0 for q in quantiles},
    }
    n_tot = 0
    metal_sum, metal_n, pop_sum, pop_n = 0.0, 0, 0.0, 0

    for i0 in range(0, N, bs):
        zw = val_zw[i0 : i0 + bs].to(device)
        zr = val_zr[i0 : i0 + bs].to(device)
        aa = val_a[i0 : i0 + bs].to(device)
        gg = val_g[i0 : i0 + bs].to(device)
        rv = val_rv[i0 : i0 + bs].to(device).float()
        B, W, S, D = zw.shape

        t_clean = torch.ones((B, W), device=device)
        ones = torch.ones(B, device=device)
        zeros = torch.zeros(B, device=device)
        null_g = torch.full((B,), NULL_GENRE, device=device, dtype=torch.long)
        drop_f = torch.zeros(B, device=device, dtype=torch.bool)
        drop_t = torch.ones(B, device=device, dtype=torch.bool)

        for q in quantiles:
            eps = torch.randn(zw.shape, generator=gen, device=device, dtype=torch.float32)
            tn = torch.full((B, W), q, device=device)
            xn = (1.0 - q) * eps + q * zw
            v_star = zw - eps

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                v1 = model.forward_teacher(zw, t_clean, xn, tn, zr, zeros, aa, zeros, null_g, drop_hist=drop_f).float()
                v2 = model.forward_teacher(zw, t_clean, xn, tn, zr, rv, aa, ones, gg, drop_hist=drop_f).float()
                v3 = model.forward_teacher(zw, t_clean, xn, tn, zr, rv, aa, ones, gg, drop_hist=drop_t).float()
                v4 = model.forward_teacher(zw, t_clean, xn, tn, zr, zeros, aa, zeros, null_g, drop_hist=drop_t).float()

            per_b_m1 = ((v1[:, 6:] - v_star[:, 6:]) ** 2).mean(dim=(1, 2, 3))
            m1 = float(per_b_m1.mean().item())
            m2 = float(F.mse_loss(v2[:, 6:], v_star[:, 6:]).item())
            m3 = float(F.mse_loss(v3, v_star).item())
            m4 = float(F.mse_loss(v4, v_star).item())

            is_m = gg == 0
            if is_m.any():
                metal_sum += float(per_b_m1[is_m].sum().item()) / len(quantiles)
                metal_n += int(is_m.sum().item())
            if (~is_m).any():
                pop_sum += float(per_b_m1[~is_m].sum().item()) / len(quantiles)
                pop_n += int((~is_m).sum().item())

            sums["val_ar_clean"] += m1 * B / len(quantiles)
            sums["val_ar_ref"] += m2 * B / len(quantiles)
            sums["val_cold_ref"] += m3 * B / len(quantiles)
            sums["val_uncond"] += m4 * B / len(quantiles)
            sums[f"ar_t{int(q*100):02d}"] += m1 * B
        n_tot += B

    model.train(was_training)
    out = {k: v / max(1, n_tot) for k, v in sums.items()}
    out["ar_metal"] = metal_sum / max(1, metal_n // len(quantiles))
    out["ar_pop"] = pop_sum / max(1, pop_n // len(quantiles))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--d-model", type=int, default=640)
    ap.add_argument("--n-layers", type=int, default=12)
    ap.add_argument("--n-heads", type=int, default=10)
    ap.add_argument("--ffn-dim", type=int, default=1728)
    ap.add_argument("--dropout", type=float, default=0.06)
    ap.add_argument("--compile", action="store_true", default=True)
    ap.add_argument("--no-compile", dest="compile", action="store_false")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(42)
    device = torch.device("cuda")

    stats = json.loads((CACHE_DIR / "cache_stats.json").read_text())
    z_mean_ch = np.array(stats["z_mean_ch"], dtype=np.float32)
    z_std_ch = np.array(stats["z_std_ch"], dtype=np.float32)
    a_mean = np.array(stats["a_mean"], dtype=np.float32)
    a_std = np.array(stats["a_std"], dtype=np.float32)

    train_pool = FullTrackAcePool("train", z_mean_ch, z_std_ch, a_mean, a_std, device=device)
    val_pool = FullTrackAcePool("val", z_mean_ch, z_std_ch, a_mean, a_std, device=None)
    val_zw, val_zr, val_a, val_g, val_rv = val_pool.build_fixed_val_set()
    print(
        f"Loaded ACE-Step pools: train={len(train_pool.tracks)} tracks in VRAM ({train_pool.latents_gpu.nbytes/1e6:.1f} MB), "
        f"val={len(val_zw)} windows (all_ref_valid={bool(val_rv.all())})",
        flush=True,
    )

    model_cfg = {
        "patch_dim": PATCH_DIM,
        "tok_per_blk": TOKENS_PER_BLK,
        "acoustic_dim": ACOUSTIC_DIM,
        "n_genres": N_GENRES,
        "d_model": args.d_model,
        "n_layers": args.n_layers,
        "n_heads": args.n_heads,
        "ffn_dim": args.ffn_dim,
        "n_ref_pool": 4,
        "ref_bottleneck": 128,
        "dropout": args.dropout,
        "use_lmmse_skip": True,
    }
    raw_model = AceStepBaseFlowDiTV3(**model_cfg).to(device)
    ema_model = deepcopy(raw_model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    param_groups, pinfo = build_optimizer_param_groups(raw_model, weight_decay=0.04)
    print(
        f"AceStepBaseFlowDiTV3: {(pinfo['decay_params']+pinfo['nodecay_params'])/1e6:.2f}M params | "
        f"decay={pinfo['decay_tensors']} ({pinfo['decay_params']/1e6:.2f}M), "
        f"nodecay={pinfo['nodecay_tensors']} ({pinfo['nodecay_params']/1e6:.2f}M)",
        flush=True,
    )

    train_fn = torch.compile(raw_model.forward_teacher) if args.compile else raw_model.forward_teacher
    opt = torch.optim.AdamW(param_groups, lr=args.lr, betas=(0.9, 0.95), fused=True)

    def lr_at(step: int) -> float:
        if step < args.warmup:
            return args.lr * (step + 1) / args.warmup
        prog = (step - args.warmup) / max(1, args.steps - args.warmup)
        return args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))

    init_m = evaluate_val_stratified(ema_model, val_zw, val_zr, val_a, val_g, val_rv, device)
    print(
        f"  [EVAL step     0] ar_clean={init_m['val_ar_clean']:.4f} | "
        f"t15={init_m['ar_t15']:.3f} t40={init_m['ar_t40']:.3f} t65={init_m['ar_t65']:.3f} t90={init_m['ar_t90']:.3f} (LMMSE floor)",
        flush=True,
    )

    rng = np.random.default_rng(4040)
    history: list[dict[str, Any]] = []
    best_val = 1e9
    t0 = time.perf_counter()
    running_loss, running_n = 0.0, 0

    raw_model.train()
    for step in range(1, args.steps + 1):
        lr = lr_at(step - 1)
        for pg in opt.param_groups:
            pg["lr"] = lr

        zw, zr, aa, gg, rv = train_pool.sample_batch_gpu(args.batch_size, rng)
        B, W, S, D = zw.shape

        t_hist = torch.ones((B, W), device=device)
        jitter_on = (torch.rand((B, 1, 1, 1), device=device) < 0.50).float()
        sigma_h = (0.08 * torch.rand((B, 1, 1, 1), device=device)) * jitter_on
        x_hist = zw + sigma_h * torch.randn_like(zw)

        t_noisy = sample_t_v3((B, W), device)
        eps = torch.randn_like(zw)
        tn_b = t_noisy.view(B, W, 1, 1)
        x_noisy = (1.0 - tn_b) * eps + tn_b * zw
        v_star = zw - eps

        drop_hist = torch.rand(B, device=device) < 0.12
        zr_in = zr + 0.10 * torch.randn_like(zr)
        u_all = torch.rand(B, device=device) < 0.25
        ref_mask = ((torch.rand(B, device=device) >= 0.50) & (~u_all) & rv).float()
        a_mask = ((torch.rand(B, device=device) >= 0.30) & (~u_all)).float()
        g_drop = (torch.rand(B, device=device) < 0.30) | u_all
        gg_in = torch.where(g_drop, torch.full_like(gg, NULL_GENRE), gg)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            v_pred = train_fn(x_hist, t_hist, x_noisy, t_noisy, zr_in, ref_mask, aa, a_mask, gg_in, drop_hist)
            loss = F.mse_loss(v_pred.float(), v_star)

        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0).item())
        opt.step()

        ema_decay = min(0.995, (1.0 + step) / (10.0 + step))
        update_ema(ema_model, raw_model, decay=ema_decay)

        running_loss += float(loss.item())
        running_n += 1

        if step % 200 == 0 or step == 1:
            dt = time.perf_counter() - t0
            print(
                f"  step {step:5d}/{args.steps} | loss={running_loss/max(1,running_n):.4f} | "
                f"gnorm={grad_norm:.2f} | lr={lr:.2e} | {dt:.1f}s ({step/dt:.1f} it/s)",
                flush=True,
            )
            running_loss, running_n = 0.0, 0

        if step % args.eval_every == 0 or step == args.steps:
            val_m = evaluate_val_stratified(ema_model, val_zw, val_zr, val_a, val_g, val_rv, device)
            score = 0.65 * val_m["val_ar_clean"] + 0.35 * val_m["val_ar_ref"]
            rec = {"step": step, "elapsed_s": round(time.perf_counter() - t0, 1), **val_m, "score": score}
            history.append(rec)
            is_best = score < best_val
            if is_best:
                best_val = score
            print(
                f"  [EVAL step {step:5d}] ar_clean={val_m['val_ar_clean']:.4f} (mtl={val_m['ar_metal']:.4f} pop={val_m['ar_pop']:.4f}) | "
                f"ar_ref={val_m['val_ar_ref']:.4f} | cold={val_m['val_cold_ref']:.4f} | unc={val_m['val_uncond']:.4f} | "
                f"t15={val_m['ar_t15']:.3f} t40={val_m['ar_t40']:.3f} t65={val_m['ar_t65']:.3f} t90={val_m['ar_t90']:.3f}"
                f"{' *BEST*' if is_best else ''}",
                flush=True,
            )
            ckpt = {
                "step": step,
                "model_cfg": model_cfg,
                "ema_state_dict": ema_model.state_dict(),
                "model_state_dict": raw_model.state_dict(),
                "stats": stats,
                "val_metrics": val_m,
            }
            torch.save(ckpt, OUT_DIR / "last.pt")
            if is_best:
                torch.save(ckpt, OUT_DIR / "best.pt")
            (OUT_DIR / "train_history.json").write_text(json.dumps(history, indent=2))

    print(f"\nACE-Step V3 training complete! Best score={best_val:.4f} in {(time.perf_counter()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
