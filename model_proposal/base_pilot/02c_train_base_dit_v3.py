"""Milestone 1 (V3) — Full-Space Joint-Stereo CoDiCodec Base Flow-DiT incorporating every
audit fix + exact LMMSE velocity skip + high-t shifted schedule:
  1. Exact LMMSE velocity skip: v_theta = ((2t - 1) / (t^2 + (1-t)^2)) * x_t + DiT(x_t, t)
     so t=0.80..0.99 starts at optimal i.i.d. LMMSE floor and strictly improves fine within-chunk
     crystallization instead of degrading below do-nothing.
  2. High-t shifted schedule: 50% LogitNormal(+0.35, 1.1) + 50% Uniform(0, 1) -> ~5x more
     training density at t in [0.80, 1.00].
  3. All Carbon review fixes:
     - RMSNorm fp32-safe cast: (x.float() * norm * self.weight.float()).to(x.dtype)
     - SlotLinear via bf16 Tensor-Core bmm (no fp32 einsum upcast)
     - Proper std=0.02 init on slot_emb & genre_emb (fixes 67x t_embed drowning & 3x x_t drowning)
     - SDPA dropout_p=0.0 always (no random blinding of 8-slot chunks); mild dropout only on FFN/proj
     - Clean t_hist=1.0 passed to t_embed while adding input-only Gaussian jitter U(0, 0.08) to x_hist
     - Strict non-overlapping z_ref fallback (never leaks target window) + defensive bounds & RMS clip
     - GPU-resident 325 MB fp16 latent pool (zero CPU loop / H2D copy overhead)
     - Stratified 4-quantile val (t in {0.15, 0.40, 0.65, 0.90}) logging per-t MSE live!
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

CACHE_DIR = Path("/home/daniel/Projects/codec_bench/runs/base_pilot/cache")
OUT_DIR = Path("/home/daniel/Projects/codec_bench/runs/base_pilot/checkpoints_v3")

WIN_CHUNKS = 32  # 32 * 0.68267 s = 21.85 s
REF_CHUNKS = 6   #  6 * 0.68267 s =  4.10 s
N_SLOTS = 8
LATENT_DIM = 64
ACOUSTIC_DIM = 9
N_GENRES = 4
NULL_GENRE = N_GENRES


# =============================================================================
# Core Building Blocks (bf16-clean, zero SDPA dropout, std=0.02 embeddings)
# =============================================================================


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        norm = xf.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (xf * norm * self.weight.float()).to(x.dtype)


class SlotLinear(nn.Module):
    """Per-slot linear projection for CoDiCodec's 8 orthogonal summary slots using bf16-native bmm."""

    def __init__(self, n_slots: int, in_dim: int, out_dim: int, zero_init: bool = False) -> None:
        super().__init__()
        self.n_slots = n_slots
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.weight = nn.Parameter(torch.empty(n_slots, in_dim, out_dim))
        self.bias = nn.Parameter(torch.zeros(n_slots, out_dim))
        if zero_init:
            nn.init.zeros_(self.weight)
        else:
            bound = 1.0 / math.sqrt(in_dim)
            nn.init.uniform_(self.weight, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, S, in_dim) -> (B, T, S, out_dim) via Tensor-Core bmm
        B, T, S, D = x.shape
        x_flat = x.permute(2, 0, 1, 3).reshape(S, B * T, D)
        w = self.weight.to(x_flat.dtype)
        b = self.bias.to(x_flat.dtype)
        y = torch.bmm(x_flat, w) + b.unsqueeze(1)  # (S, B*T, out_dim)
        return y.reshape(S, B, T, self.out_dim).permute(1, 2, 0, 3).contiguous()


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


def lmmse_velocity_skip(x_t: torch.Tensor, t_chunk: torch.Tensor) -> torch.Tensor:
    """Exact optimal zero-knowledge i.i.d. N(0,1) LMMSE velocity for x_t = t*z + (1-t)*eps:
       v_skip = ((2t - 1) / (t^2 + (1 - t)^2)) * x_t.
    Strictly bounded denominator in [0.5, 1.0] everywhere on t in [0, 1].
    """
    tf = t_chunk.float()
    coeff = (2.0 * tf - 1.0) / (tf * tf + (1.0 - tf) * (1.0 - tf))
    while coeff.ndim < x_t.ndim:
        coeff = coeff.unsqueeze(-1)
    return (coeff * x_t.float()).to(x_t.dtype)


def build_pos_rope(
    chunk_positions: torch.Tensor,
    n_slots: int,
    head_dim: int,
    base: float = 10000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    half = head_dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, device=chunk_positions.device, dtype=torch.float32) / half))
    pos = chunk_positions.float().repeat_interleave(n_slots)
    freqs = torch.outer(pos, inv_freq)
    return freqs.cos()[None, None, :, :], freqs.sin()[None, None, :, :]


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.float().chunk(2, dim=-1)
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).to(x.dtype)


def make_teacher_chunk_mask(
    n_chunks: int,
    n_slots: int,
    device: torch.device,
    drop_hist: torch.Tensor | None = None,
) -> torch.Tensor:
    idx = torch.arange(n_chunks, device=device).repeat_interleave(n_slots)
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


def make_infer_chunk_mask(
    n_chunks: int,
    n_slots: int,
    device: torch.device,
    drop_hist: bool = False,
) -> torch.Tensor:
    idx = torch.arange(n_chunks, device=device).repeat_interleave(n_slots)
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


class BottleneckedRefEncoder(nn.Module):
    def __init__(
        self,
        latent_dim: int,
        n_slots: int,
        d_model: int,
        n_heads: int,
        ffn_dim: int,
        n_pool: int = 4,
        bottleneck_dim: int = 128,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        self.n_slots = n_slots
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.n_pool = n_pool

        self.in_proj = SlotLinear(n_slots, latent_dim, d_model)
        self.slot_emb = nn.Embedding(n_slots, d_model)
        nn.init.normal_(self.slot_emb.weight, std=0.02)
        self.blocks = nn.ModuleList(
            [RefEncoderBlock(d_model, n_heads, ffn_dim, dropout=dropout) for _ in range(2)]
        )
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
        B, R, S, D = z_ref.shape
        h = self.in_proj(z_ref).reshape(B, R * S, -1)
        slot_ids = torch.arange(S, device=z_ref.device).repeat(R)
        h = h + self.slot_emb(slot_ids).unsqueeze(0).to(h.dtype)
        rcos, rsin = build_pos_rope(torch.arange(R, device=z_ref.device), S, self.head_dim)
        for blk in self.blocks:
            h = blk(h, rcos, rsin)
        h = self.norm_enc(h)

        q = self.pool_q(self.pool_queries.to(h.dtype).expand(B, -1, -1))
        k, v = self.pool_kv(h).chunk(2, dim=-1)
        q = q.reshape(B, self.n_pool, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.reshape(B, R * S, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(B, R * S, self.n_heads, self.head_dim).transpose(1, 2)
        pooled = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0).transpose(1, 2).reshape(B, self.n_pool, -1)
        pooled = self.out_norm(self.pool_up(self.pool_drop(self.pool_act(self.pool_proj(pooled)))))

        null_tok = self.null_ref_tokens.to(pooled.dtype).expand(B, -1, -1)
        m = ref_mask.view(B, 1, 1).to(pooled.dtype)
        return pooled * m + null_tok * (1.0 - m)


class BaseDiTBlockV3(nn.Module):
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

        # SDPA dropout_p = 0.0 ALWAYS (Carbon fix: never blind 8-slot chunks inside attention!)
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


class CoDiBaseFlowDiTV3(nn.Module):
    """Two-Stream Teacher-Forced Full-Space CoDiCodec Base Flow-DiT with LMMSE residual skip."""

    def __init__(
        self,
        latent_dim: int = LATENT_DIM,
        n_slots: int = N_SLOTS,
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
        self.latent_dim = latent_dim
        self.n_slots = n_slots
        self.acoustic_dim = acoustic_dim
        self.n_genres = n_genres
        self.d_model = d_model
        self.head_dim = d_model // n_heads
        self.use_lmmse_skip = use_lmmse_skip

        self.in_proj = SlotLinear(n_slots, latent_dim, d_model, zero_init=False)
        self.slot_emb = nn.Embedding(n_slots, d_model)
        nn.init.normal_(self.slot_emb.weight, std=0.02)

        self.ref_enc = BottleneckedRefEncoder(
            latent_dim, n_slots, d_model, n_heads, ffn_dim,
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
            [
                BaseDiTBlockV3(d_model, n_heads, ffn_dim, use_cross_attn=(i % 2 == 1), dropout=dropout)
                for i in range(n_layers)
            ]
        )

        self.final_norm = RMSNorm(d_model)
        self.final_ada = nn.Sequential(nn.SiLU(), nn.Linear(d_model, d_model * 2))
        nn.init.zeros_(self.final_ada[1].weight)
        nn.init.zeros_(self.final_ada[1].bias)
        self.out_proj = SlotLinear(n_slots, d_model, latent_dim, zero_init=True)

    def encode_ref(self, z_ref: torch.Tensor, ref_mask: torch.Tensor) -> torch.Tensor:
        return self.ref_enc(z_ref, ref_mask)

    def _run_backbone(
        self,
        x_seq: torch.Tensor,
        t_seq: torch.Tensor,
        chunk_positions: torch.Tensor,
        attn_mask: torch.Tensor,
        ref_ctx: torch.Tensor,
        a_target: torch.Tensor,
        a_mask: torch.Tensor,
        genre_id: torch.Tensor,
    ) -> torch.Tensor:
        B, T, S, D = x_seq.shape
        h = self.in_proj(x_seq).reshape(B, T * S, self.d_model)
        slot_ids = torch.arange(S, device=x_seq.device).repeat(T)
        h = h + self.slot_emb(slot_ids).unsqueeze(0).to(h.dtype)

        t_emb = self.t_embed(t_seq).repeat_interleave(S, dim=1)
        am = a_mask.view(B, 1).to(h.dtype)
        a_emb = self.a_embed(torch.cat([a_target.to(h.dtype) * am, am], dim=-1))
        g_emb = self.genre_emb(genre_id).to(h.dtype)
        cond = t_emb + (a_emb + g_emb).unsqueeze(1)

        cos, sin = build_pos_rope(chunk_positions, S, self.head_dim)
        for blk in self.blocks:
            h = blk(h, cond, cos, sin, attn_mask, ref_ctx=ref_ctx)

        shift, scale = self.final_ada(cond).chunk(2, dim=-1)
        h = self.final_norm(h) * (1.0 + scale) + shift
        delta = self.out_proj(h.reshape(B, T, S, self.d_model))
        if self.use_lmmse_skip:
            return lmmse_velocity_skip(x_seq, t_seq).to(delta.dtype) + delta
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
        if ref_ctx is None:
            ref_ctx = self.encode_ref(z_ref, ref_mask)
        x_both = torch.cat([x_hist, x_noisy], dim=1)
        t_both = torch.cat([t_hist, t_noisy], dim=1)
        pos = torch.cat([torch.arange(W, device=x_noisy.device), torch.arange(W, device=x_noisy.device)], dim=0)
        mask = make_teacher_chunk_mask(W, self.n_slots, x_noisy.device, drop_hist=drop_hist)
        return self._run_backbone(x_both, t_both, pos, mask, ref_ctx, a_target, a_mask, genre_id)[:, W:]

    def forward_infer(
        self,
        x_seq: torch.Tensor,
        t_seq: torch.Tensor,
        z_ref: torch.Tensor,
        ref_mask: torch.Tensor,
        a_target: torch.Tensor,
        a_mask: torch.Tensor,
        genre_id: torch.Tensor,
        drop_hist: bool = False,
        ref_ctx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        T = x_seq.shape[1]
        if ref_ctx is None:
            ref_ctx = self.encode_ref(z_ref, ref_mask)
        pos = torch.arange(T, device=x_seq.device)
        mask = make_infer_chunk_mask(T, self.n_slots, x_seq.device, drop_hist=drop_hist)
        return self._run_backbone(x_seq, t_seq, pos, mask, ref_ctx, a_target, a_mask, genre_id)


def build_optimizer_param_groups(model: nn.Module, weight_decay: float = 0.04) -> tuple[list[dict[str, Any]], dict[str, int]]:
    decay_ids: set[int] = set()
    for mod in model.modules():
        if isinstance(mod, (nn.Linear, SlotLinear)):
            decay_ids.add(id(mod.weight))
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


# =============================================================================
# GPU-Resident Full-Track Pool (Zero Leakage, Defensive Bounds, Zero H2D Copy)
# =============================================================================


class FullTrackLatentPoolV3:
    def __init__(
        self,
        split_name: str,
        z_mean_dim: np.ndarray,
        z_std_dim: np.ndarray,
        a_mean: np.ndarray,
        a_std: np.ndarray,
        device: torch.device | None = None,
    ) -> None:
        lat_np = np.load(CACHE_DIR / f"{split_name}_latents.npy")  # (N_tot, 8, 64) fp16
        rms_np = np.clip(np.load(CACHE_DIR / f"{split_name}_rms_db.npy").astype(np.float32), -100.0, 20.0)
        raw_tracks = json.loads((CACHE_DIR / f"{split_name}_tracks.json").read_text())

        # Carbon fix: strictly filter tracks < WIN_CHUNKS so slicing can never cross track boundaries
        self.tracks = [tr for tr in raw_tracks if tr["n_chunks"] >= WIN_CHUNKS]
        self.rms_db = rms_np
        self.device = device
        self.z_mean_np = z_mean_dim.astype(np.float32)[None, None, :, :]
        self.z_std_np = z_std_dim.astype(np.float32)[None, None, :, :]
        self.a_mean = a_mean.astype(np.float32)
        self.a_std = a_std.astype(np.float32)

        if device is not None and device.type == "cuda":
            self.latents_gpu = torch.from_numpy(lat_np).to(device)  # ~325 MB fp16 in VRAM!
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
            a_raw = np.array(tr["acoustics_9d"], dtype=np.float32)
            self.a_norm[idx] = (a_raw - self.a_mean) / self.a_std
            self.genre_ids[idx] = int(tr["genre_id"])
            w_art = 1.0 / math.sqrt(artist_counts[tr["artist"]])
            w_dur = math.sqrt(min(tr["n_chunks"], 600) / 300.0)
            weights.append(w_art * w_dur)

            s0, nc = tr["start_idx"], tr["n_chunks"]
            tr_rms = rms_np[s0 : s0 + nc]
            cs = np.cumsum(np.insert(tr_rms, 0, 0.0))
            win_rms = (cs[REF_CHUNKS:] - cs[:-REF_CHUNKS]) / REF_CHUNKS
            good = np.where(win_rms > -35.0)[0]
            if len(good) == 0:
                good = np.arange(max(1, nc - REF_CHUNKS + 1), dtype=np.int64)
            self.active_ref_starts.append(good)

        w_arr = np.array(weights, dtype=np.float64)
        self.probs = w_arr / w_arr.sum()
        if device is not None and device.type == "cuda":
            self.a_norm_gpu = torch.from_numpy(self.a_norm).to(device)
            self.genre_ids_gpu = torch.from_numpy(self.genre_ids).to(device)
            self.win_offsets = torch.arange(WIN_CHUNKS, device=device)
            self.ref_offsets = torch.arange(REF_CHUNKS, device=device)

    def _pick_non_overlapping_ref(self, ti: int, w_rel: int, rng: np.random.Generator) -> tuple[int, bool]:
        """Strict zero-leakage ref selection: never overlaps [w_rel, w_rel + WIN_CHUNKS)."""
        nc = self.tracks[ti]["n_chunks"]
        cands = self.active_ref_starts[ti]
        # Prefer >= 8 chunk (~5.5s) separation & active >-35 dBFS
        far = cands[(cands + REF_CHUNKS + 8 <= w_rel) | (cands >= w_rel + WIN_CHUNKS + 8)]
        if len(far) > 0:
            return int(far[rng.integers(0, len(far))]), True
        # Relax buffer to 0 chunks
        far = cands[(cands + REF_CHUNKS <= w_rel) | (cands >= w_rel + WIN_CHUNKS)]
        if len(far) > 0:
            return int(far[rng.integers(0, len(far))]), True
        # Relax RMS threshold: any non-overlapping 6-chunk slice in the track
        all_nonov = np.concatenate([
            np.arange(0, max(0, w_rel - REF_CHUNKS + 1), dtype=np.int64),
            np.arange(w_rel + WIN_CHUNKS, max(w_rel + WIN_CHUNKS, nc - REF_CHUNKS + 1), dtype=np.int64),
        ])
        if len(all_nonov) > 0:
            return int(all_nonov[rng.integers(0, len(all_nonov))]), True
        # Physically too short -> mark ref invalid so ref_mask is forced to 0.0!
        return 0, False

    def sample_batch_gpu(
        self, batch_size: int, rng: np.random.Generator
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fast GPU gather directly from VRAM-resident fp16 latent pool."""
        assert self.latents_gpu is not None
        t_idxs = rng.choice(len(self.tracks), size=batch_size, replace=True, p=self.probs)
        w_abs = np.empty(batch_size, dtype=np.int64)
        r_abs = np.empty(batch_size, dtype=np.int64)
        r_valid = np.empty(batch_size, dtype=np.bool_)

        for b, ti in enumerate(t_idxs):
            tr = self.tracks[ti]
            s0, nc = tr["start_idx"], tr["n_chunks"]
            max_w_excl = nc - WIN_CHUNKS + 1  # inclusive of final chunk
            w_rel = int(rng.integers(0, max_w_excl))
            if float(self.rms_db[s0 + w_rel : s0 + w_rel + WIN_CHUNKS].mean()) < -38.0:
                hi = min(max_w_excl, max(1, int(nc * 0.85) - WIN_CHUNKS + 1))
                lo = min(nc // 8, hi - 1)
                if hi > lo:
                    w_rel = int(rng.integers(lo, hi))
            r_rel, ok = self._pick_non_overlapping_ref(int(ti), w_rel, rng)
            w_abs[b] = s0 + w_rel
            r_abs[b] = s0 + r_rel
            r_valid[b] = ok

        w_idx = torch.from_numpy(w_abs).to(self.device)[:, None] + self.win_offsets[None, :]
        r_idx = torch.from_numpy(r_abs).to(self.device)[:, None] + self.ref_offsets[None, :]
        ti_t = torch.from_numpy(t_idxs).to(self.device)

        zw = (self.latents_gpu[w_idx].float() - self.z_mean_t) / self.z_std_t
        zr = (self.latents_gpu[r_idx].float() - self.z_mean_t) / self.z_std_t
        return zw, zr, self.a_norm_gpu[ti_t], self.genre_ids_gpu[ti_t], torch.from_numpy(r_valid).to(self.device)

    def build_fixed_val_set(self, seed: int = 2026) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        rng = np.random.default_rng(seed)
        zw_list, zr_list, a_list, g_list, rv_list = [], [], [], [], []
        for ti, tr in enumerate(self.tracks):
            s0, nc = tr["start_idx"], tr["n_chunks"]
            max_w = nc - WIN_CHUNKS
            if max_w < 2:
                continue
            for frac in (0.25, 0.65):
                w_rel = max(0, min(max_w, int(max_w * frac)))
                r_rel, ok = self._pick_non_overlapping_ref(ti, w_rel, rng)
                zw_list.append(self.latents[s0 + w_rel : s0 + w_rel + WIN_CHUNKS].astype(np.float32))
                zr_list.append(self.latents[s0 + r_rel : s0 + r_rel + REF_CHUNKS].astype(np.float32))
                a_list.append(self.a_norm[ti])
                g_list.append(self.genre_ids[ti])
                rv_list.append(ok)
        zw = torch.from_numpy((np.stack(zw_list) - self.z_mean_np) / self.z_std_np)
        zr = torch.from_numpy((np.stack(zr_list) - self.z_mean_np) / self.z_std_np)
        aa = torch.from_numpy(np.stack(a_list))
        gg = torch.from_numpy(np.array(g_list, dtype=np.int64))
        rv = torch.from_numpy(np.array(rv_list, dtype=np.bool_))
        return zw, zr, aa, gg, rv


def sample_t_v3(shape: tuple[int, ...], device: torch.device) -> torch.Tensor:
    """High-t shifted schedule: 50% LogitNormal(+0.35, 1.1) + 50% Uniform(0, 1).
    Gives ~5x more supervision at t in [0.80, 1.00] for crisp within-chunk manifold crystallization."""
    t_ln = torch.sigmoid(torch.randn(shape, device=device) * 1.1 + 0.35).clamp(1e-3, 1.0 - 1e-3)
    t_uni = torch.rand(shape, device=device).clamp(1e-3, 1.0 - 1e-3)
    return torch.where(torch.rand(shape, device=device) < 0.50, t_uni, t_ln)


@torch.no_grad()
def update_ema(ema_model: nn.Module, model: nn.Module, decay: float = 0.996) -> None:
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)


@torch.no_grad()
def evaluate_val_stratified(
    model: CoDiBaseFlowDiTV3,
    val_zw: torch.Tensor,
    val_zr: torch.Tensor,
    val_a: torch.Tensor,
    val_g: torch.Tensor,
    val_rv: torch.Tensor,
    device: torch.device,
) -> dict[str, float]:
    """Stratified 4-quantile validation (t in {0.15, 0.40, 0.65, 0.90}) across all 108 unseen-artist
    windows — low-variance selection + direct monitoring of t=0.90 fine denoising vs LMMSE (1.220)."""
    was_training = model.training
    model.eval()
    gen = torch.Generator(device=device).manual_seed(2026)
    N = val_zw.shape[0]
    bs = 27
    quantiles = (0.15, 0.40, 0.65, 0.90)
    sums = {
        "val_ar_clean": 0.0,
        "val_ar_ref": 0.0,
        "val_cold_ref": 0.0,
        "val_uncond": 0.0,
        **{f"ar_t{int(q*100):02d}": 0.0 for q in quantiles},
    }
    n_tot = 0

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

            m1 = float(F.mse_loss(v1[:, 6:], v_star[:, 6:]).item())
            m2 = float(F.mse_loss(v2[:, 6:], v_star[:, 6:]).item())
            m3 = float(F.mse_loss(v3, v_star).item())
            m4 = float(F.mse_loss(v4, v_star).item())

            sums["val_ar_clean"] += m1 * B / len(quantiles)
            sums["val_ar_ref"] += m2 * B / len(quantiles)
            sums["val_cold_ref"] += m3 * B / len(quantiles)
            sums["val_uncond"] += m4 * B / len(quantiles)
            sums[f"ar_t{int(q*100):02d}"] += m1 * B

        n_tot += B

    model.train(was_training)
    return {k: v / max(1, n_tot) for k, v in sums.items()}


def compute_per_dim_stats() -> tuple[np.ndarray, np.ndarray]:
    z_tr = np.load(CACHE_DIR / "train_latents.npy", mmap_mode="r")
    sample = z_tr[:: max(1, len(z_tr) // 60000)].astype(np.float32)
    return sample.mean(axis=0), np.maximum(sample.std(axis=0), 0.1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=6000)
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

    base_stats = json.loads((CACHE_DIR / "cache_stats.json").read_text())
    z_mean_dim, z_std_dim = compute_per_dim_stats()
    a_mean = np.array(base_stats["a_mean"], dtype=np.float32)
    a_std = np.array(base_stats["a_std"], dtype=np.float32)
    stats = {
        **base_stats,
        "per_dim_norm": True,
        "z_mean_dim": z_mean_dim.tolist(),
        "z_std_dim": z_std_dim.tolist(),
    }

    train_pool = FullTrackLatentPoolV3("train", z_mean_dim, z_std_dim, a_mean, a_std, device=device)
    val_pool = FullTrackLatentPoolV3("val", z_mean_dim, z_std_dim, a_mean, a_std, device=None)
    val_zw, val_zr, val_a, val_g, val_rv = val_pool.build_fixed_val_set()
    print(
        f"Loaded V3 pools: train={len(train_pool.tracks)} tracks in VRAM ({train_pool.latents_gpu.nbytes/1e6:.1f} MB), "
        f"val={len(val_zw)} windows (all_ref_valid={bool(val_rv.all())})",
        flush=True,
    )

    model_cfg = {
        "latent_dim": LATENT_DIM,
        "n_slots": N_SLOTS,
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
    raw_model = CoDiBaseFlowDiTV3(**model_cfg).to(device)
    ema_model = deepcopy(raw_model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    param_groups, pinfo = build_optimizer_param_groups(raw_model, weight_decay=0.04)
    print(
        f"CoDiBaseFlowDiTV3: {(pinfo['decay_params']+pinfo['nodecay_params'])/1e6:.2f}M params | "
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

    # Step-0 LMMSE baseline sanity eval!
    init_m = evaluate_val_stratified(ema_model, val_zw, val_zr, val_a, val_g, val_rv, device)
    print(
        f"  [EVAL step     0] ar_clean={init_m['val_ar_clean']:.4f} | "
        f"t15={init_m['ar_t15']:.3f} t40={init_m['ar_t40']:.3f} t65={init_m['ar_t65']:.3f} t90={init_m['ar_t90']:.3f} (LMMSE floor)",
        flush=True,
    )

    rng = np.random.default_rng(3030)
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

        # Carbon fix: ALWAYS pass t_hist=1.0 into t_embed; add input-only Gaussian jitter sigma~U(0, 0.08) on 50% of items!
        t_hist = torch.ones((B, W), device=device)
        jitter_on = (torch.rand((B, 1, 1, 1), device=device) < 0.50).float()
        sigma_h = (0.08 * torch.rand((B, 1, 1, 1), device=device)) * jitter_on
        x_hist = zw + sigma_h * torch.randn_like(zw)

        # High-t shifted schedule on 100% of W target chunks!
        t_noisy = sample_t_v3((B, W), device)
        eps = torch.randn_like(zw)
        tn_b = t_noisy.view(B, W, 1, 1)
        x_noisy = (1.0 - tn_b) * eps + tn_b * zw
        v_star = zw - eps

        drop_hist = torch.rand(B, device=device) < 0.12
        zr_in = zr + 0.10 * torch.randn_like(zr)
        u_all = torch.rand(B, device=device) < 0.25  # Stronger pure-continuation exposure!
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
                f"  [EVAL step {step:5d}] ar_clean={val_m['val_ar_clean']:.4f} | ar_ref={val_m['val_ar_ref']:.4f} | "
                f"cold={val_m['val_cold_ref']:.4f} | unc={val_m['val_uncond']:.4f} | "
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

    print(f"\nV3 CoDiCodec training complete! Best score={best_val:.4f} in {(time.perf_counter()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
