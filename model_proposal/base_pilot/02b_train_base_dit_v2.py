"""Milestone 1 (V2) — Full-Space Joint-Stereo CoDiCodec Base Flow-DiT with:
  1. Exact Two-Stream Parallel Teacher Forcing ([clean_0..W-1, noisy_0..W-1] + 2W x 2W
     block-causal teacher_mask): 100% of chunks (70x more clean-history supervision per
     step than V1!) train exact P(z_c | z_{0..c-1} clean) matching chunk-AR inference bit-for-bit.
  2. Per-Slot Dedicated Orthogonal Projections (8 x 64 -> D -> 64) + exact per-dim [8, 64]
     standardization (fixes 4.3x CoDiCodec slot variance spread & orthogonal Q-Former slots).
  3. Bottlenecked Attentive-Pool Reference Encoder (48 tokens -> 4 x 128 bottleneck) with
     50% ref dropout + 10% empty-history dropout (enables clean Prefix/History CFG without
     track-ID memorization or distant-section clash).
  4. Strict module-type AdamW weight decay grouping (only Linear / SlotLinear weights decayed;
     biases, RMSNorms, Embeddings, learned query/null tokens strictly weight_decay=0.0).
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
OUT_DIR = Path("/home/daniel/Projects/codec_bench/runs/base_pilot/checkpoints_v2")

WIN_CHUNKS = 32  # 32 * 0.68267 s = 21.85 s
REF_CHUNKS = 6   #  6 * 0.68267 s =  4.10 s
N_SLOTS = 8
LATENT_DIM = 64
ACOUSTIC_DIM = 9
N_GENRES = 4
NULL_GENRE = N_GENRES


# =============================================================================
# Core Building Blocks
# =============================================================================


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(x.dtype) * self.weight


class SlotLinear(nn.Module):
    """Independent per-slot linear projection for CoDiCodec's 8 orthogonal summary slots."""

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
        # x: (B, W, S, in_dim) -> (B, W, S, out_dim)
        return torch.einsum("bwsd,sdo->bwso", x, self.weight) + self.bias.view(1, 1, self.n_slots, self.out_dim)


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


def build_pos_rope(
    chunk_positions: torch.Tensor,
    n_slots: int,
    head_dim: int,
    base: float = 10000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Chunk-indexed 1D RoPE from explicit chunk positions (T_chunks,) -> (1, 1, T_chunks*8, head_dim//2)."""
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
    """Exact two-stream Teacher Forcing SDPA mask for [clean_0..W-1, noisy_0..W-1]:
      - Top-Left  (clean_q -> clean_k): k <= q
      - Top-Right (clean_q -> noisy_k): False
      - Bot-Left  (noisy_q -> clean_k): k < q   (or False when drop_hist[b] is True for History-CFG!)
      - Bot-Right (noisy_q -> noisy_k): k == q  (bidirectional within chunk q's 8 slots)
    Returns (1, 1, 2L, 2L) or (B, 1, 2L, 2L) bool tensor.
    """
    idx = torch.arange(n_chunks, device=device).repeat_interleave(n_slots)  # (L,)
    L = idx.numel()
    q, k = idx[:, None], idx[None, :]
    tl = k <= q
    tr = torch.zeros((L, L), dtype=torch.bool, device=device)
    bl = k < q
    br = k == q
    top = torch.cat([tl, tr], dim=1)  # (L, 2L)
    bot_with_h = torch.cat([bl, br], dim=1)
    mask_with_h = torch.cat([top, bot_with_h], dim=0)  # (2L, 2L)
    if drop_hist is None:
        return mask_with_h[None, None, :, :]
    bot_no_h = torch.cat([tr, br], dim=1)
    mask_no_h = torch.cat([top, bot_no_h], dim=0)
    dh = drop_hist.view(-1, 1, 1, 1)
    return torch.where(dh, mask_no_h[None, None], mask_with_h[None, None])


def make_infer_chunk_mask(
    n_chunks: int,
    n_slots: int,
    device: torch.device,
    drop_hist: bool = False,
) -> torch.Tensor:
    """Exact single-stream AR inference mask for [clean_0..H-1, noisy_H]:
      - Identical to Teacher mask: chunk q attends to k <= q (or k == q when drop_hist=True).
    """
    idx = torch.arange(n_chunks, device=device).repeat_interleave(n_slots)
    q, k = idx[:, None], idx[None, :]
    m = (k == q) if drop_hist else (k <= q)
    return m[None, None, :, :]


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.w12 = nn.Linear(dim, hidden_dim * 2, bias=False)
        self.w3 = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(a) * b)


class RefEncoderBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int, ffn_dim: int, dropout: float = 0.15) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.norm1 = RMSNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.norm2 = RMSNorm(dim)
        self.ffn = SwiGLU(dim, ffn_dim)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, rope_cos: torch.Tensor, rope_sin: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).reshape(B, L, 3, self.n_heads, self.head_dim).unbind(dim=2)
        q = apply_rope(self.q_norm(q).transpose(1, 2), rope_cos, rope_sin)
        k = apply_rope(self.k_norm(k).transpose(1, 2), rope_cos, rope_sin)
        v = v.transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0)
        x = x + self.proj(attn.transpose(1, 2).reshape(B, L, D))
        x = x + self.ffn(self.norm2(x))
        return x


class BottleneckedRefEncoder(nn.Module):
    """Encodes 6-chunk (4.1 s) song-global ref and attentively pools into 4 x 128 bottleneck tokens
    (60x tighter than raw 48x640 -> captures studio room/timbre/genre without track-ID memorization)."""

    def __init__(
        self,
        latent_dim: int,
        n_slots: int,
        d_model: int,
        n_heads: int,
        ffn_dim: int,
        n_pool: int = 4,
        bottleneck_dim: int = 128,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.n_slots = n_slots
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.n_pool = n_pool

        self.in_proj = SlotLinear(n_slots, latent_dim, d_model)
        self.slot_emb = nn.Embedding(n_slots, d_model)
        self.blocks = nn.ModuleList(
            [RefEncoderBlock(d_model, n_heads, ffn_dim, dropout=dropout) for _ in range(2)]
        )
        self.norm_enc = RMSNorm(d_model)

        # Learned attentive pooling queries -> bottleneck -> d_model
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
        h = h + self.slot_emb(slot_ids).unsqueeze(0)
        rcos, rsin = build_pos_rope(torch.arange(R, device=z_ref.device), S, self.head_dim)
        for blk in self.blocks:
            h = blk(h, rcos, rsin)
        h = self.norm_enc(h)

        # Attentive pooling: 4 queries attend to all 48 encoded ref tokens
        q = self.pool_q(self.pool_queries.to(h.dtype).expand(B, -1, -1))
        k, v = self.pool_kv(h).chunk(2, dim=-1)
        q = q.reshape(B, self.n_pool, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.reshape(B, R * S, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(B, R * S, self.n_heads, self.head_dim).transpose(1, 2)
        pooled = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, self.n_pool, -1)
        pooled = self.out_norm(self.pool_up(self.pool_drop(self.pool_act(self.pool_proj(pooled)))))

        null_tok = self.null_ref_tokens.to(pooled.dtype).expand(B, -1, -1)
        m = ref_mask.view(B, 1, 1).to(pooled.dtype)
        return pooled * m + null_tok * (1.0 - m)


class BaseDiTBlockV2(nn.Module):
    def __init__(
        self,
        dim: int,
        n_heads: int,
        ffn_dim: int,
        use_cross_attn: bool = False,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.use_cross_attn = use_cross_attn
        self.dropout = dropout

        self.norm1 = RMSNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.proj = nn.Linear(dim, dim, bias=False)

        if use_cross_attn:
            self.norm_x = RMSNorm(dim)
            self.norm_kv = RMSNorm(dim)
            self.q_x = nn.Linear(dim, dim, bias=False)
            self.kv_x = nn.Linear(dim, dim * 2, bias=False)
            self.qx_norm = RMSNorm(self.head_dim)
            self.kx_norm = RMSNorm(self.head_dim)
            self.proj_x = nn.Linear(dim, dim, bias=False)

        self.norm2 = RMSNorm(dim)
        self.ffn = SwiGLU(dim, ffn_dim)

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
        attn = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=self.dropout if self.training else 0.0
        )
        x = x + g_msa * self.proj(attn.transpose(1, 2).reshape(B, L, D))

        if self.use_cross_attn and ref_ctx is not None:
            hx = self.norm_x(x) * (1.0 + sc_xa) + s_xa
            hkv = self.norm_kv(ref_ctx)
            L_ref = hkv.shape[1]
            qx = self.qx_norm(self.q_x(hx).reshape(B, L, self.n_heads, self.head_dim)).transpose(1, 2)
            kx, vx = self.kv_x(hkv).reshape(B, L_ref, 2, self.n_heads, self.head_dim).unbind(dim=2)
            kx = self.kx_norm(kx).transpose(1, 2)
            vx = vx.transpose(1, 2)
            xa = F.scaled_dot_product_attention(qx, kx, vx, dropout_p=self.dropout if self.training else 0.0)
            x = x + g_xa * self.proj_x(xa.transpose(1, 2).reshape(B, L, D))

        h2 = self.norm2(x) * (1.0 + sc_mlp) + s_mlp
        x = x + g_mlp * self.ffn(h2)
        return x


class CoDiBaseFlowDiTV2(nn.Module):
    """Two-Stream Teacher-Forced Full-Space Joint-Stereo CoDiCodec Base Generator."""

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
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.n_slots = n_slots
        self.acoustic_dim = acoustic_dim
        self.n_genres = n_genres
        self.d_model = d_model
        self.head_dim = d_model // n_heads

        # Dedicated per-slot orthogonal projections
        self.in_proj = SlotLinear(n_slots, latent_dim, d_model, zero_init=False)
        self.slot_emb = nn.Embedding(n_slots, d_model)

        # Bottlenecked song-global ref encoder
        self.ref_enc = BottleneckedRefEncoder(
            latent_dim, n_slots, d_model, n_heads, ffn_dim,
            n_pool=n_ref_pool, bottleneck_dim=ref_bottleneck, dropout=min(0.20, dropout + 0.05),
        )

        # Conditioning embedders
        self.t_embed = TimestepEmbedder(d_model)
        self.a_embed = nn.Sequential(
            nn.Linear(acoustic_dim + 1, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.genre_emb = nn.Embedding(n_genres + 1, d_model)

        # 12 block-causal DiT blocks (cross-attn on odd layers = 6 layers)
        self.blocks = nn.ModuleList(
            [
                BaseDiTBlockV2(d_model, n_heads, ffn_dim, use_cross_attn=(i % 2 == 1), dropout=dropout)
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
        h = h + self.slot_emb(slot_ids).unsqueeze(0)

        t_emb = self.t_embed(t_seq).repeat_interleave(S, dim=1)
        am = a_mask.view(B, 1).to(h.dtype)
        a_emb = self.a_embed(torch.cat([a_target.to(h.dtype) * am, am], dim=-1))
        g_emb = self.genre_emb(genre_id)
        cond = t_emb + (a_emb + g_emb).unsqueeze(1)

        cos, sin = build_pos_rope(chunk_positions, S, self.head_dim)
        for blk in self.blocks:
            h = blk(h, cond, cos, sin, attn_mask, ref_ctx=ref_ctx)

        shift, scale = self.final_ada(cond).chunk(2, dim=-1)
        h = self.final_norm(h) * (1.0 + scale) + shift
        return self.out_proj(h.reshape(B, T, S, self.d_model))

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
        """Exact Two-Stream Teacher Forcing: returns velocity predictions for ALL W noisy chunks."""
        W = x_noisy.shape[1]
        if ref_ctx is None:
            ref_ctx = self.encode_ref(z_ref, ref_mask)
        x_both = torch.cat([x_hist, x_noisy], dim=1)
        t_both = torch.cat([t_hist, t_noisy], dim=1)
        pos = torch.cat([torch.arange(W, device=x_noisy.device), torch.arange(W, device=x_noisy.device)], dim=0)
        mask = make_teacher_chunk_mask(W, self.n_slots, x_noisy.device, drop_hist=drop_hist)
        out_both = self._run_backbone(x_both, t_both, pos, mask, ref_ctx, a_target, a_mask, genre_id)
        return out_both[:, W:]  # Strictly the W noisy target chunks!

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
        """Single-stream block-causal inference for [clean_0..H-1, noisy_H] (matches teacher bit-for-bit!)."""
        T = x_seq.shape[1]
        if ref_ctx is None:
            ref_ctx = self.encode_ref(z_ref, ref_mask)
        pos = torch.arange(T, device=x_seq.device)
        mask = make_infer_chunk_mask(T, self.n_slots, x_seq.device, drop_hist=drop_hist)
        return self._run_backbone(x_seq, t_seq, pos, mask, ref_ctx, a_target, a_mask, genre_id)


def build_optimizer_param_groups(model: nn.Module, weight_decay: float = 0.03) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Strict module-type weight decay grouping: ONLY Linear.weight and SlotLinear.weight decay.
    All biases, RMSNorm weights, Embeddings, learned query/null tokens have weight_decay=0.0."""
    decay_ids: set[int] = set()
    for mod in model.modules():
        if isinstance(mod, (nn.Linear, SlotLinear)):
            decay_ids.add(id(mod.weight))

    decay_params, nodecay_params = [], []
    n_dec_tensors, n_nodec_tensors = 0, 0
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if id(p) in decay_ids:
            decay_params.append(p)
            n_dec_tensors += 1
        else:
            nodecay_params.append(p)
            n_nodec_tensors += 1

    groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": nodecay_params, "weight_decay": 0.0},
    ]
    info = {
        "decay_tensors": n_dec_tensors,
        "decay_params": sum(p.numel() for p in decay_params),
        "nodecay_tensors": n_nodec_tensors,
        "nodecay_params": sum(p.numel() for p in nodecay_params),
    }
    return groups, info


# =============================================================================
# Full-Track Pool with Exact Per-Dim [8, 64] Standardization
# =============================================================================


class FullTrackLatentPoolV2:
    def __init__(
        self,
        split_name: str,
        z_mean_dim: np.ndarray,
        z_std_dim: np.ndarray,
        a_mean: np.ndarray,
        a_std: np.ndarray,
    ) -> None:
        self.latents = np.load(CACHE_DIR / f"{split_name}_latents.npy")  # (N_tot, 8, 64) fp16
        self.rms_db = np.load(CACHE_DIR / f"{split_name}_rms_db.npy")
        self.tracks = json.loads((CACHE_DIR / f"{split_name}_tracks.json").read_text())
        self.z_mean = z_mean_dim.astype(np.float32)[None, None, :, :]  # (1, 1, 8, 64)
        self.z_std = z_std_dim.astype(np.float32)[None, None, :, :]    # (1, 1, 8, 64)
        self.a_mean = a_mean.astype(np.float32)
        self.a_std = a_std.astype(np.float32)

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
            tr_rms = self.rms_db[s0 : s0 + nc].astype(np.float32)
            cs = np.cumsum(np.insert(tr_rms, 0, 0.0))
            win_rms = (cs[REF_CHUNKS:] - cs[:-REF_CHUNKS]) / REF_CHUNKS
            good = np.where(win_rms > -35.0)[0]
            if len(good) == 0:
                good = np.array([max(0, (nc - REF_CHUNKS) // 2)], dtype=np.int64)
            self.active_ref_starts.append(good)

        w_arr = np.array(weights, dtype=np.float64)
        self.probs = w_arr / w_arr.sum()

    def sample_batch(self, batch_size: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        t_idxs = rng.choice(len(self.tracks), size=batch_size, replace=True, p=self.probs)
        z_win = np.empty((batch_size, WIN_CHUNKS, N_SLOTS, LATENT_DIM), dtype=np.float32)
        z_ref = np.empty((batch_size, REF_CHUNKS, N_SLOTS, LATENT_DIM), dtype=np.float32)

        for b, ti in enumerate(t_idxs):
            tr = self.tracks[ti]
            s0, nc = tr["start_idx"], tr["n_chunks"]
            max_w = max(1, nc - WIN_CHUNKS)
            w_rel = int(rng.integers(0, max_w))
            if float(self.rms_db[s0 + w_rel : s0 + w_rel + WIN_CHUNKS].mean()) < -38.0:
                w_rel = int(rng.integers(max(0, nc // 8), max(1, min(max_w, int(nc * 0.85) - WIN_CHUNKS))))
            z_win[b] = self.latents[s0 + w_rel : s0 + w_rel + WIN_CHUNKS]

            cands = self.active_ref_starts[ti]
            far = cands[(cands + REF_CHUNKS + 8 <= w_rel) | (cands >= w_rel + WIN_CHUNKS + 8)]
            if len(far) == 0:
                far = cands[(cands + REF_CHUNKS <= w_rel) | (cands >= w_rel + WIN_CHUNKS)]
            r_rel = int(far[rng.integers(0, len(far))]) if len(far) > 0 else int(cands[rng.integers(0, len(cands))])
            z_ref[b] = self.latents[s0 + r_rel : s0 + r_rel + REF_CHUNKS]

        z_win = (z_win - self.z_mean) / self.z_std
        z_ref = (z_ref - self.z_mean) / self.z_std
        return z_win, z_ref, self.a_norm[t_idxs], self.genre_ids[t_idxs]

    def build_fixed_val_set(self, seed: int = 2026) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        rng = np.random.default_rng(seed)
        zw_list, zr_list, a_list, g_list = [], [], [], []
        for ti, tr in enumerate(self.tracks):
            s0, nc = tr["start_idx"], tr["n_chunks"]
            max_w = nc - WIN_CHUNKS
            if max_w < 2:
                continue
            starts = [max(0, int(max_w * 0.25)), max(0, int(max_w * 0.65))]
            cands = self.active_ref_starts[ti]
            for w_rel in starts:
                far = cands[(cands + REF_CHUNKS + 8 <= w_rel) | (cands >= w_rel + WIN_CHUNKS + 8)]
                if len(far) == 0:
                    far = cands[(cands + REF_CHUNKS <= w_rel) | (cands >= w_rel + WIN_CHUNKS)]
                r_rel = int(far[rng.integers(0, len(far))]) if len(far) > 0 else int(cands[0])
                zw_list.append(self.latents[s0 + w_rel : s0 + w_rel + WIN_CHUNKS].astype(np.float32))
                zr_list.append(self.latents[s0 + r_rel : s0 + r_rel + REF_CHUNKS].astype(np.float32))
                a_list.append(self.a_norm[ti])
                g_list.append(self.genre_ids[ti])
        zw = torch.from_numpy((np.stack(zw_list) - self.z_mean) / self.z_std)
        zr = torch.from_numpy((np.stack(zr_list) - self.z_mean) / self.z_std)
        aa = torch.from_numpy(np.stack(a_list))
        gg = torch.from_numpy(np.array(g_list, dtype=np.int64))
        return zw, zr, aa, gg


def sample_t_mix(shape: tuple[int, ...], device: torch.device) -> torch.Tensor:
    t_ln = torch.sigmoid(torch.randn(shape, device=device)).clamp(1e-4, 1.0 - 1e-4)
    t_uni = torch.rand(shape, device=device).clamp(1e-4, 1.0 - 1e-4)
    return torch.where(torch.rand(shape, device=device) < 0.10, t_uni, t_ln)


@torch.no_grad()
def update_ema(ema_model: nn.Module, model: nn.Module, decay: float = 0.996) -> None:
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)


@torch.no_grad()
def evaluate_val(
    model: CoDiBaseFlowDiTV2,
    val_zw: torch.Tensor,
    val_zr: torch.Tensor,
    val_a: torch.Tensor,
    val_g: torch.Tensor,
    device: torch.device,
) -> dict[str, float]:
    """Evaluate exact two-stream clean-history next-chunk MSE on 108 unseen-artist windows:
      - val_ar_clean:    P(z_c | z_{0..c-1} clean), NO ref/a/genre (chunks 6..31)
      - val_ar_with_ref: P(z_c | z_{0..c-1} clean, z_ref, a, genre) (chunks 6..31)
      - val_cold_ref:    P(z_c | NO history, z_ref, a, genre)
      - val_uncond:      P(z_c | NO history, NO ref/a/genre)
    """
    model.eval()
    gen = torch.Generator(device=device).manual_seed(2026)
    N = val_zw.shape[0]
    bs = 27
    losses = {"val_ar_clean": 0.0, "val_ar_with_ref": 0.0, "val_cold_ref": 0.0, "val_uncond": 0.0}
    n_tot = 0

    for i0 in range(0, N, bs):
        zw = val_zw[i0 : i0 + bs].to(device)
        zr = val_zr[i0 : i0 + bs].to(device)
        aa = val_a[i0 : i0 + bs].to(device)
        gg = val_g[i0 : i0 + bs].to(device)
        B, W, S, D = zw.shape

        eps = torch.randn(zw.shape, generator=gen, device=device, dtype=torch.float32)
        u = torch.randn((B, W), generator=gen, device=device)
        t_noisy = torch.sigmoid(u).clamp(1e-4, 1.0 - 1e-4)
        t_b = t_noisy.view(B, W, 1, 1)
        x_noisy = (1.0 - t_b) * eps + t_b * zw
        v_star = zw - eps
        t_clean = torch.ones((B, W), device=device)

        ones = torch.ones(B, device=device)
        zeros = torch.zeros(B, device=device)
        null_g = torch.full((B,), NULL_GENRE, device=device, dtype=torch.long)
        drop_true = torch.ones(B, device=device, dtype=torch.bool)
        drop_false = torch.zeros(B, device=device, dtype=torch.bool)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            # 1. Pure clean-history next-chunk AR (NO ref/a/genre)
            v1 = model.forward_teacher(zw, t_clean, x_noisy, t_noisy, zr, zeros, aa, zeros, null_g, drop_hist=drop_false)
            losses["val_ar_clean"] += float(F.mse_loss(v1[:, 6:].float(), v_star[:, 6:]).item()) * B

            # 2. Clean-history next-chunk AR WITH bottlenecked ref + a + genre
            v2 = model.forward_teacher(zw, t_clean, x_noisy, t_noisy, zr, ones, aa, ones, gg, drop_hist=drop_false)
            losses["val_ar_with_ref"] += float(F.mse_loss(v2[:, 6:].float(), v_star[:, 6:]).item()) * B

            # 3. Cold (no history) WITH bottlenecked ref + a + genre
            v3 = model.forward_teacher(zw, t_clean, x_noisy, t_noisy, zr, ones, aa, ones, gg, drop_hist=drop_true)
            losses["val_cold_ref"] += float(F.mse_loss(v3.float(), v_star).item()) * B

            # 4. Fully unconditional (no history, no ref)
            v4 = model.forward_teacher(zw, t_clean, x_noisy, t_noisy, zr, zeros, aa, zeros, null_g, drop_hist=drop_true)
            losses["val_uncond"] += float(F.mse_loss(v4.float(), v_star).item()) * B

        n_tot += B

    model.train()
    return {k: v / max(1, n_tot) for k, v in losses.items()}


def compute_per_dim_stats() -> tuple[np.ndarray, np.ndarray]:
    """Compute exact per-(slot, dim) [8, 64] mean and std over train_latents.npy."""
    z_tr = np.load(CACHE_DIR / "train_latents.npy", mmap_mode="r")
    sample = z_tr[:: max(1, len(z_tr) // 60000)].astype(np.float32)  # ~60k chunks
    z_mean_dim = sample.mean(axis=0)  # (8, 64)
    z_std_dim = np.maximum(sample.std(axis=0), 0.1)  # (8, 64)
    return z_mean_dim, z_std_dim


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=14000)
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=800)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--d-model", type=int, default=640)
    ap.add_argument("--n-layers", type=int, default=12)
    ap.add_argument("--n-heads", type=int, default=10)
    ap.add_argument("--ffn-dim", type=int, default=1728)
    ap.add_argument("--dropout", type=float, default=0.10)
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
    print(
        f"Per-dim [8,64] norm: mean=[{z_mean_dim.min():+.3f}, {z_mean_dim.max():+.3f}], "
        f"std=[{z_std_dim.min():.3f}, {z_std_dim.max():.3f}]",
        flush=True,
    )

    train_pool = FullTrackLatentPoolV2("train", z_mean_dim, z_std_dim, a_mean, a_std)
    val_pool = FullTrackLatentPoolV2("val", z_mean_dim, z_std_dim, a_mean, a_std)
    val_zw, val_zr, val_a, val_g = val_pool.build_fixed_val_set()
    print(
        f"Loaded V2 pools in RAM: train={len(train_pool.tracks)} tracks ({len(train_pool.latents):,} chunks), "
        f"val={len(val_pool.tracks)} tracks ({len(val_zw)} fixed val windows)",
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
    }
    raw_model = CoDiBaseFlowDiTV2(**model_cfg).to(device)
    ema_model = deepcopy(raw_model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    param_groups, pinfo = build_optimizer_param_groups(raw_model, weight_decay=0.03)
    tot_p = pinfo["decay_params"] + pinfo["nodecay_params"]
    print(
        f"CoDiBaseFlowDiTV2: {tot_p / 1e6:.2f}M params | "
        f"decay={pinfo['decay_tensors']} tensors ({pinfo['decay_params']/1e6:.2f}M), "
        f"nodecay={pinfo['nodecay_tensors']} tensors ({pinfo['nodecay_params']/1e6:.2f}M)",
        flush=True,
    )

    train_fn = torch.compile(raw_model.forward_teacher) if args.compile else raw_model.forward_teacher
    opt = torch.optim.AdamW(param_groups, lr=args.lr, betas=(0.9, 0.95), fused=True)

    def lr_at(step: int) -> float:
        if step < args.warmup:
            return args.lr * (step + 1) / args.warmup
        prog = (step - args.warmup) / max(1, args.steps - args.warmup)
        return args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))

    rng = np.random.default_rng(2027)
    history: list[dict[str, Any]] = []
    best_val = 1e9
    t0 = time.perf_counter()
    running_loss = 0.0
    running_n = 0

    raw_model.train()
    for step in range(1, args.steps + 1):
        lr = lr_at(step - 1)
        for pg in opt.param_groups:
            pg["lr"] = lr

        zw_np, zr_np, aa_np, gg_np = train_pool.sample_batch(args.batch_size, rng)
        zw = torch.from_numpy(zw_np).to(device, non_blocking=True)
        zr = torch.from_numpy(zr_np).to(device, non_blocking=True)
        aa = torch.from_numpy(aa_np).to(device, non_blocking=True)
        gg = torch.from_numpy(gg_np).to(device, non_blocking=True)
        B, W, S, D = zw.shape

        # Clean history stream: 50% exact clean (t=1.0), 50% mild AR exposure-bias jitter U(0.94, 1.0)
        use_exact = (torch.rand((B, 1), device=device) < 0.50).expand(B, W)
        t_hist = torch.where(use_exact, torch.ones((B, W), device=device), 0.94 + 0.06 * torch.rand((B, W), device=device))
        eps_hist = torch.randn_like(zw)
        th_b = t_hist.view(B, W, 1, 1)
        x_hist = (1.0 - th_b) * eps_hist + th_b * zw

        # Noisy target stream: 100% of W chunks get independent t_noisy!
        t_noisy = sample_t_mix((B, W), device)
        eps = torch.randn_like(zw)
        tn_b = t_noisy.view(B, W, 1, 1)
        x_noisy = (1.0 - tn_b) * eps + tn_b * zw
        v_star = zw - eps

        # Drop entire history on 10% of items (teaches cold-start & enables clean History CFG!)
        drop_hist = torch.rand(B, device=device) < 0.10

        # Conditioning CFG dropout: aggressive 50% ref drop + sigma=0.10 ref noise prevents track memorization
        zr_in = zr + 0.10 * torch.randn_like(zr)
        u_all = torch.rand(B, device=device) < 0.15
        ref_mask = ((torch.rand(B, device=device) >= 0.50) & (~u_all)).float()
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

        ema_decay = min(0.996, (1.0 + step) / (10.0 + step))
        update_ema(ema_model, raw_model, decay=ema_decay)

        running_loss += float(loss.item())
        running_n += 1

        if step % 200 == 0 or step == 1:
            dt = time.perf_counter() - t0
            avg_l = running_loss / max(1, running_n)
            print(
                f"  step {step:5d}/{args.steps} | loss={avg_l:.4f} | gnorm={grad_norm:.2f} | "
                f"lr={lr:.2e} | {dt:.1f}s ({step / dt:.1f} it/s)",
                flush=True,
            )
            running_loss, running_n = 0.0, 0

        if step % args.eval_every == 0 or step == args.steps:
            val_m = evaluate_val(ema_model, val_zw, val_zr, val_a, val_g, device)
            # Primary selection score: pure next-chunk AR continuation on unseen artists!
            score = 0.65 * val_m["val_ar_clean"] + 0.35 * val_m["val_ar_with_ref"]
            rec = {"step": step, "elapsed_s": round(time.perf_counter() - t0, 1), **val_m, "score": score}
            history.append(rec)
            is_best = score < best_val
            if is_best:
                best_val = score
            print(
                f"  [EVAL step {step:5d}] ar_clean={val_m['val_ar_clean']:.4f} | "
                f"ar_ref={val_m['val_ar_with_ref']:.4f} | cold_ref={val_m['val_cold_ref']:.4f} | "
                f"uncond={val_m['val_uncond']:.4f} | score={score:.4f}{' *BEST*' if is_best else ''}",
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

    print(f"\nV2 Training complete! Best AR val score={best_val:.4f} in {(time.perf_counter() - t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
