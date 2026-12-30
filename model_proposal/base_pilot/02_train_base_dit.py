"""Milestone 1 — Step 2: Train a Full-Space Joint-Stereo CoDiCodec Base Flow-DiT (~115M params).

Design principles (grounded directly in our codec + Suno + Refiner V1/V2 forensics):
  1. Operates directly on FULL untruncated CoDiCodec continuous latents [B, W=32, 8, 64]
     (~21.85 s per window). Zero PCA split, zero Demucs stem split, zero synthetic drying.
  2. Block-causal self-attention at 1 CoDiCodec chunk = 683 ms: all 8 summary slots inside
     chunk c attend bidirectionally to each other and causally to chunks 0..c-1, with
     chunk-indexed 1D RoPE + learned 8-slot embeddings.
  3. Time-invariant Song-Global Acoustic/Timbre Conditioning via cross-attention to a 2-layer
     bidirectional Reference Encoder over a distant non-overlapping 6-chunk (4.1 s) active
     crop z_ref from the same track, plus track-level 9D acoustic profile & coarse genre ID.
  4. Unified Diffusion Forcing + Prefix Continuation + Joint-Window Flow objective with
     clean-history noise augmentation, enabling streaming chunk-AR, prefix continuation,
     and cold style-conditioned generation (both ODE and marginal-preserving SDE) from
     a single checkpoint.
  5. Artist-balanced track sampling over all 749 clean studio tracks (~60.3 hrs) with
     held-out unseen-artist validation tracking cold, continuation, and unconditional loss.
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
OUT_DIR = Path("/home/daniel/Projects/codec_bench/runs/base_pilot/checkpoints")

WIN_CHUNKS = 32  # 32 * 0.68267s = 21.85 s
REF_CHUNKS = 6   # 6  * 0.68267s =  4.10 s
N_SLOTS = 8
LATENT_DIM = 64
ACOUSTIC_DIM = 9
N_GENRES = 4     # 0..3 + NULL_GENRE = 4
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
        """t: [...] in [0, 1] -> [..., hidden_size]."""
        half = self.freq_dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half
        )
        args = (t.float() * 1000.0).unsqueeze(-1) * freqs
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        return self.mlp(emb.to(self.mlp[0].weight.dtype))


def build_chunk_rope(
    n_chunks: int,
    n_slots: int,
    head_dim: int,
    device: torch.device,
    base: float = 10000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Chunk-indexed 1D RoPE: all 8 slots within chunk c share chunk position c."""
    half = head_dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, device=device, dtype=torch.float32) / half))
    pos = torch.arange(n_chunks, device=device, dtype=torch.float32).repeat_interleave(n_slots)
    freqs = torch.outer(pos, inv_freq)  # (L, half)
    cos = freqs.cos()[None, None, :, :]  # (1, 1, L, half)
    sin = freqs.sin()[None, None, :, :]
    return cos, sin


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, L, D)
    x1, x2 = x.float().chunk(2, dim=-1)
    out = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return out.to(x.dtype)


def build_block_causal_mask(n_chunks: int, n_slots: int, device: torch.device) -> torch.Tensor:
    """Boolean SDPA mask (True = attend): chunk_q >= chunk_k."""
    c_ids = torch.arange(n_chunks, device=device).repeat_interleave(n_slots)  # (L,)
    return c_ids[:, None] >= c_ids[None, :]  # (L, L)


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.w12 = nn.Linear(dim, hidden_dim * 2, bias=False)
        self.w3 = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(a) * b)


class RefEncoderBlock(nn.Module):
    """Bidirectional encoder block for the 4.1 s song-global room/timbre reference crop."""

    def __init__(self, dim: int, n_heads: int, ffn_dim: int, dropout: float = 0.05) -> None:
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


class BaseDiTBlock(nn.Module):
    """Block-causal DiT block with per-token adaLN and optional time-invariant ref cross-attention."""

    def __init__(
        self,
        dim: int,
        n_heads: int,
        ffn_dim: int,
        use_cross_attn: bool = False,
        dropout: float = 0.05,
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
        causal_mask: torch.Tensor,
        ref_ctx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        x:           (B, L, D)
        cond:        (B, L, D) per-token timestep + global profile/genre conditioning
        causal_mask: (L, L) bool
        ref_ctx:     (B, L_ref, D)
        """
        B, L, D = x.shape
        if self.use_cross_attn:
            s_msa, sc_msa, g_msa, s_xa, sc_xa, g_xa, s_mlp, sc_mlp, g_mlp = self.ada(cond).chunk(9, dim=-1)
        else:
            s_msa, sc_msa, g_msa, s_mlp, sc_mlp, g_mlp = self.ada(cond).chunk(6, dim=-1)

        # 1. Block-causal self-attention
        h = self.norm1(x) * (1.0 + sc_msa) + s_msa
        q, k, v = self.qkv(h).reshape(B, L, 3, self.n_heads, self.head_dim).unbind(dim=2)
        q = apply_rope(self.q_norm(q).transpose(1, 2), rope_cos, rope_sin)
        k = apply_rope(self.k_norm(k).transpose(1, 2), rope_cos, rope_sin)
        v = v.transpose(1, 2)
        attn = F.scaled_dot_product_attention(
            q, k, v, attn_mask=causal_mask, dropout_p=self.dropout if self.training else 0.0
        )
        x = x + g_msa * self.proj(attn.transpose(1, 2).reshape(B, L, D))

        # 2. Time-invariant reference cross-attention (ZERO RoPE!)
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

        # 3. FFN
        h2 = self.norm2(x) * (1.0 + sc_mlp) + s_mlp
        x = x + g_mlp * self.ffn(h2)
        return x


class CoDiBaseFlowDiT(nn.Module):
    """Full-Space Joint-Stereo Block-Causal CoDiCodec Base Generator."""

    def __init__(
        self,
        latent_dim: int = LATENT_DIM,
        n_slots: int = N_SLOTS,
        acoustic_dim: int = ACOUSTIC_DIM,
        n_genres: int = N_GENRES,
        ref_chunks: int = REF_CHUNKS,
        d_model: int = 640,
        n_layers: int = 12,
        n_heads: int = 10,
        ffn_dim: int = 1728,
        ref_layers: int = 2,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.n_slots = n_slots
        self.acoustic_dim = acoustic_dim
        self.n_genres = n_genres
        self.ref_chunks = ref_chunks
        self.d_model = d_model
        self.head_dim = d_model // n_heads

        # Music latent projection
        self.in_proj = nn.Linear(latent_dim, d_model)
        self.slot_emb = nn.Embedding(n_slots, d_model)

        # Song-global reference crop encoder (6 chunks * 8 slots = 48 tokens)
        self.ref_in_proj = nn.Linear(latent_dim, d_model)
        self.ref_blocks = nn.ModuleList(
            [RefEncoderBlock(d_model, n_heads, ffn_dim, dropout=dropout) for _ in range(ref_layers)]
        )
        self.ref_final_norm = RMSNorm(d_model)
        self.null_ref_tokens = nn.Parameter(torch.randn(1, ref_chunks * n_slots, d_model) * 0.02)

        # Per-chunk timestep + global acoustic profile + coarse genre conditioning
        self.t_embed = TimestepEmbedder(d_model)
        self.a_embed = nn.Sequential(
            nn.Linear(acoustic_dim + 1, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.genre_emb = nn.Embedding(n_genres + 1, d_model)

        # 16 DiT blocks with cross-attention on every 2nd block (8 cross-attn layers)
        self.blocks = nn.ModuleList(
            [
                BaseDiTBlock(
                    d_model,
                    n_heads,
                    ffn_dim,
                    use_cross_attn=(i % 2 == 1),
                    dropout=dropout,
                )
                for i in range(n_layers)
            ]
        )

        self.final_norm = RMSNorm(d_model)
        self.final_ada = nn.Sequential(nn.SiLU(), nn.Linear(d_model, d_model * 2))
        nn.init.zeros_(self.final_ada[1].weight)
        nn.init.zeros_(self.final_ada[1].bias)
        self.out_proj = nn.Linear(d_model, latent_dim)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def encode_ref(self, z_ref: torch.Tensor, ref_mask: torch.Tensor) -> torch.Tensor:
        """Encode 6-chunk song-global reference crop; replace dropped items with learned null tokens."""
        B, R, S, D = z_ref.shape
        L_ref = R * S
        h = self.ref_in_proj(z_ref.reshape(B, L_ref, D))
        slot_ids = torch.arange(S, device=z_ref.device).repeat(R)
        h = h + self.slot_emb(slot_ids).unsqueeze(0)
        rcos, rsin = build_chunk_rope(R, S, self.head_dim, z_ref.device)
        for blk in self.ref_blocks:
            h = blk(h, rcos, rsin)
        h = self.ref_final_norm(h)
        null_tok = self.null_ref_tokens[:, :L_ref, :].to(h.dtype).expand(B, -1, -1)
        m = ref_mask.view(B, 1, 1).to(h.dtype)
        return h * m + null_tok * (1.0 - m)

    def forward(
        self,
        x_t: torch.Tensor,
        t_chunk: torch.Tensor,
        z_ref: torch.Tensor,
        ref_mask: torch.Tensor,
        a_target: torch.Tensor,
        a_mask: torch.Tensor,
        genre_id: torch.Tensor,
        ref_ctx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        x_t:      (B, W, 8, 64) noisy (or prefix-clean) standardized CoDiCodec latents
        t_chunk:  (B, W) per-chunk flow time in [0, 1]
        z_ref:    (B, R, 8, 64) clean song-global reference crop
        ref_mask: (B,) float in {0, 1}
        a_target: (B, 9) standardized acoustic profile
        a_mask:   (B,) float in {0, 1}
        genre_id: (B,) long in {0..4} (4 = NULL_GENRE)
        ref_ctx:  optional precomputed encode_ref(z_ref, ref_mask) for fast multi-step inference
        """
        B, W, S, D = x_t.shape
        L = W * S
        if ref_ctx is None:
            ref_ctx = self.encode_ref(z_ref, ref_mask)

        h = self.in_proj(x_t.reshape(B, L, D))
        slot_ids = torch.arange(S, device=x_t.device).repeat(W)
        h = h + self.slot_emb(slot_ids).unsqueeze(0)

        # Per-chunk timestep broadcast to its 8 slots + global acoustic/genre cond
        t_emb = self.t_embed(t_chunk).repeat_interleave(S, dim=1)  # (B, L, d_model)
        am = a_mask.view(B, 1).to(h.dtype)
        a_emb = self.a_embed(torch.cat([a_target.to(h.dtype) * am, am], dim=-1))  # (B, d_model)
        g_emb = self.genre_emb(genre_id)  # (B, d_model)
        cond = t_emb + (a_emb + g_emb).unsqueeze(1)

        cos, sin = build_chunk_rope(W, S, self.head_dim, x_t.device)
        causal_mask = build_block_causal_mask(W, S, x_t.device)

        for blk in self.blocks:
            h = blk(h, cond, cos, sin, causal_mask, ref_ctx=ref_ctx)

        shift, scale = self.final_ada(cond).chunk(2, dim=-1)
        h = self.final_norm(h) * (1.0 + scale) + shift
        return self.out_proj(h).reshape(B, W, S, D)


# =============================================================================
# Full-Track Artist-Balanced Random Crop Sampler (100% In-RAM, Zero Disk I/O)
# =============================================================================


class FullTrackLatentPool:
    def __init__(self, split_name: str, z_mean: float, z_std: float, a_mean: np.ndarray, a_std: np.ndarray) -> None:
        self.latents = np.load(CACHE_DIR / f"{split_name}_latents.npy")  # (N_tot, 8, 64) fp16 in RAM!
        self.rms_db = np.load(CACHE_DIR / f"{split_name}_rms_db.npy")    # (N_tot,) fp16
        self.tracks = json.loads((CACHE_DIR / f"{split_name}_tracks.json").read_text())
        self.z_mean = float(z_mean)
        self.z_std = float(z_std)
        self.a_mean = a_mean.astype(np.float32)
        self.a_std = a_std.astype(np.float32)

        # Precompute normalized acoustics & artist-balanced sampling probabilities (1 / sqrt(artist_tracks))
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
            # Artist balancing + mild sqrt duration weighting
            w_art = 1.0 / math.sqrt(artist_counts[tr["artist"]])
            w_dur = math.sqrt(min(tr["n_chunks"], 600) / 300.0)
            weights.append(w_art * w_dur)

            # Candidate active REF_CHUNKS start positions inside this track (mean RMS > -35 dBFS)
            s0, nc = tr["start_idx"], tr["n_chunks"]
            tr_rms = self.rms_db[s0 : s0 + nc].astype(np.float32)
            # Rolling mean over REF_CHUNKS
            cs = np.cumsum(np.insert(tr_rms, 0, 0.0))
            win_rms = (cs[REF_CHUNKS:] - cs[:-REF_CHUNKS]) / REF_CHUNKS
            good = np.where(win_rms > -35.0)[0]
            if len(good) == 0:
                good = np.array([max(0, (nc - REF_CHUNKS) // 2)], dtype=np.int64)
            self.active_ref_starts.append(good)

        w_arr = np.array(weights, dtype=np.float64)
        self.probs = w_arr / w_arr.sum()

    def sample_batch(
        self,
        batch_size: int,
        rng: np.random.Generator,
        win_chunks: int = WIN_CHUNKS,
        ref_chunks: int = REF_CHUNKS,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return normalized (z_win [B,W,8,64], z_ref [B,R,8,64], a_norm [B,9], genre_id [B])."""
        t_idxs = rng.choice(len(self.tracks), size=batch_size, replace=True, p=self.probs)
        z_win = np.empty((batch_size, win_chunks, N_SLOTS, LATENT_DIM), dtype=np.float32)
        z_ref = np.empty((batch_size, ref_chunks, N_SLOTS, LATENT_DIM), dtype=np.float32)

        for b, ti in enumerate(t_idxs):
            tr = self.tracks[ti]
            s0, nc = tr["start_idx"], tr["n_chunks"]
            max_w = max(1, nc - win_chunks)
            # Sample window start, retrying once if very quiet intro/outro
            w_rel = int(rng.integers(0, max_w))
            if float(self.rms_db[s0 + w_rel : s0 + w_rel + win_chunks].mean()) < -38.0:
                w_rel = int(rng.integers(max(0, nc // 8), max(1, min(max_w, int(nc * 0.85) - win_chunks))))

            z_win[b] = self.latents[s0 + w_rel : s0 + w_rel + win_chunks]

            # Sample non-overlapping distant active reference crop from SAME track
            cands = self.active_ref_starts[ti]
            # Strict non-overlap with >= 8 chunk buffer (~5.5 s separation)
            far = cands[(cands + ref_chunks + 8 <= w_rel) | (cands >= w_rel + win_chunks + 8)]
            if len(far) == 0:
                # Fallback: strict non-overlap with 0 buffer
                far = cands[(cands + ref_chunks <= w_rel) | (cands >= w_rel + win_chunks)]
            r_rel = int(far[rng.integers(0, len(far))]) if len(far) > 0 else int(cands[rng.integers(0, len(cands))])
            z_ref[b] = self.latents[s0 + r_rel : s0 + r_rel + ref_chunks]

        z_win = (z_win - self.z_mean) / self.z_std
        z_ref = (z_ref - self.z_mean) / self.z_std
        return z_win, z_ref, self.a_norm[t_idxs], self.genre_ids[t_idxs]

    def build_fixed_val_set(self, seed: int = 2026) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Deterministic 2 windows per val track (108 held-out examples from 47 unseen artists)."""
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


# =============================================================================
# Training & Validation Utilities
# =============================================================================


def sample_logit_normal(shape: tuple[int, ...], device: torch.device, mean: float = 0.0, std: float = 1.0) -> torch.Tensor:
    u = torch.randn(shape, device=device) * std + mean
    return torch.sigmoid(u).clamp(1e-4, 1.0 - 1e-4)


def build_training_schedule(B: int, W: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized (zero-sync) unified per-chunk timestep t_chunk (B, W), loss target_mask (B, W),
    and is_prefix_item (B,):
      - 40% Diffusion Forcing (independent per-chunk t_c + 25% near-clean history chunks)
      - 35% Prefix Continuation (clean prefix 0..K-1 with jitter, noisy future K..W-1)
      - 25% Cold Joint-Window Flow (single shared t across all W chunks)
    """
    # 90% LogitNormal(0, 1) + 10% Uniform(0, 1) so t~0 cold-start & t~1 fine-detail endpoints are well-trained
    t_ln = sample_logit_normal((B, W), device)
    t_uni = torch.rand((B, W), device=device).clamp(1e-4, 1.0 - 1e-4)
    t_base = torch.where(torch.rand((B, W), device=device) < 0.10, t_uni, t_ln)

    mode = torch.rand(B, device=device)
    is_df = mode < 0.40
    is_prefix = (mode >= 0.40) & (mode < 0.75)
    is_cold = mode >= 0.75

    # 1. Diffusion Forcing clean mask (25% random chunks near-clean, last chunk always noisy)
    clean_df = torch.rand((B, W), device=device) < 0.25
    clean_df[:, -1] = False
    jitter_df = torch.where(
        torch.rand((B, W), device=device) < 0.5,
        torch.ones((B, W), device=device),
        0.94 + 0.06 * torch.rand((B, W), device=device),
    )
    t_df = torch.where(clean_df, jitter_df, t_base)

    # 2. Prefix Continuation (K in [2, 12], 50% exact clean / 50% jittered 0.93..1.0; 50% shared future t)
    k = torch.randint(2, 13, (B, 1), device=device)
    c_idx = torch.arange(W, device=device).unsqueeze(0)
    clean_pref = c_idx < k
    pref_exact = (torch.rand((B, 1), device=device) < 0.5).expand(B, W)
    jitter_pref = torch.where(pref_exact, torch.ones((B, W), device=device), 0.93 + 0.07 * torch.rand((B, W), device=device))
    shared_fut = (torch.rand((B, 1), device=device) < 0.5).expand(B, W)
    t_fut = torch.where(shared_fut, t_base[:, -1:].expand(B, W), t_base)
    t_pref = torch.where(clean_pref, jitter_pref, t_fut)

    # 3. Cold Joint-Window Flow (single shared t across all W chunks)
    t_cold = t_base[:, :1].expand(B, W)
    clean_cold = torch.zeros((B, W), device=device, dtype=torch.bool)

    t_chunk = torch.where(is_df[:, None], t_df, torch.where(is_prefix[:, None], t_pref, t_cold))
    clean_mask = torch.where(is_df[:, None], clean_df, torch.where(is_prefix[:, None], clean_pref, clean_cold))
    target_mask = ~clean_mask
    return t_chunk, target_mask, is_prefix


@torch.no_grad()
def update_ema(ema_model: nn.Module, model: nn.Module, decay: float = 0.996) -> None:
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)


@torch.no_grad()
def evaluate_val(
    model: CoDiBaseFlowDiT,
    val_zw: torch.Tensor,
    val_zr: torch.Tensor,
    val_a: torch.Tensor,
    val_g: torch.Tensor,
    device: torch.device,
) -> dict[str, float]:
    """Evaluate 3 held-out unseen-artist regimes cleanly:
      1. val_cold_ref:  Full 32-chunk cold generation conditioned on distant z_ref + a + genre
      2. val_cont_6c:   Continuation of chunks 6..31 given clean 6-chunk (4.1 s) prefix (NO z_ref)
      3. val_uncond:    Pure unconditional prior (no prefix, no z_ref, no profile, null genre)
    """
    model.eval()
    gen = torch.Generator(device=device).manual_seed(2026)
    N = val_zw.shape[0]
    bs = 27
    losses = {"val_cold_ref": 0.0, "val_cont_6c": 0.0, "val_uncond": 0.0}
    n_tot = 0

    for i0 in range(0, N, bs):
        zw = val_zw[i0 : i0 + bs].to(device)
        zr = val_zr[i0 : i0 + bs].to(device)
        aa = val_a[i0 : i0 + bs].to(device)
        gg = val_g[i0 : i0 + bs].to(device)
        B, W, S, D = zw.shape

        eps = torch.randn(zw.shape, generator=gen, device=device, dtype=torch.float32)
        u = torch.randn((B,), generator=gen, device=device)
        t_shared = torch.sigmoid(u).clamp(1e-4, 1.0 - 1e-4).unsqueeze(1).expand(B, W)
        t_b = t_shared.view(B, W, 1, 1)
        x_t = (1.0 - t_b) * eps + t_b * zw
        v_star = zw - eps

        ones = torch.ones(B, device=device)
        zeros = torch.zeros(B, device=device)
        null_g = torch.full((B,), NULL_GENRE, device=device, dtype=torch.long)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            # 1. Cold with distant ref + acoustics + genre
            v1 = model(x_t, t_shared, zr, ones, aa, ones, gg)
            losses["val_cold_ref"] += float(F.mse_loss(v1.float(), v_star).item()) * B

            # 2. Pure 6-chunk prefix continuation (no distant z_ref, keep acoustics/genre off for strict prefix test)
            t_cont = t_shared.clone()
            t_cont[:, :6] = 1.0
            x_cont = x_t.clone()
            x_cont[:, :6] = zw[:, :6]
            v2 = model(x_cont, t_cont, zr, zeros, aa, zeros, null_g)
            losses["val_cont_6c"] += float(F.mse_loss(v2[:, 6:].float(), v_star[:, 6:]).item()) * B

            # 3. Fully unconditional
            v3 = model(x_t, t_shared, zr, zeros, aa, zeros, null_g)
            losses["val_uncond"] += float(F.mse_loss(v3.float(), v_star).item()) * B

        n_tot += B

    model.train()
    return {k: v / max(1, n_tot) for k, v in losses.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=16000)
    ap.add_argument("--batch-size", type=int, default=64)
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

    stats = json.loads((CACHE_DIR / "cache_stats.json").read_text())
    z_mean, z_std = stats["z_mean"], stats["z_std"]
    a_mean = np.array(stats["a_mean"], dtype=np.float32)
    a_std = np.array(stats["a_std"], dtype=np.float32)

    train_pool = FullTrackLatentPool("train", z_mean, z_std, a_mean, a_std)
    val_pool = FullTrackLatentPool("val", z_mean, z_std, a_mean, a_std)
    val_zw, val_zr, val_a, val_g = val_pool.build_fixed_val_set()
    print(
        f"Loaded pools in RAM: train={len(train_pool.tracks)} tracks ({len(train_pool.latents):,} chunks), "
        f"val={len(val_pool.tracks)} tracks ({len(val_zw)} fixed val windows)",
        flush=True,
    )

    model_cfg = {
        "latent_dim": LATENT_DIM,
        "n_slots": N_SLOTS,
        "acoustic_dim": ACOUSTIC_DIM,
        "n_genres": N_GENRES,
        "ref_chunks": REF_CHUNKS,
        "d_model": args.d_model,
        "n_layers": args.n_layers,
        "n_heads": args.n_heads,
        "ffn_dim": args.ffn_dim,
        "ref_layers": 2,
        "dropout": args.dropout,
    }
    raw_model = CoDiBaseFlowDiT(**model_cfg).to(device)
    ema_model = deepcopy(raw_model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    n_params = sum(p.numel() for p in raw_model.parameters())
    print(f"CoDiBaseFlowDiT: {n_params / 1e6:.2f}M params | cfg={model_cfg}", flush=True)

    train_model = torch.compile(raw_model) if args.compile else raw_model

    # Weight decay only on >=2D weights (not norms/biases/embeddings)
    decay_params = [p for n, p in raw_model.named_parameters() if p.ndim >= 2 and "emb" not in n]
    nodecay_params = [p for n, p in raw_model.named_parameters() if p.ndim < 2 or "emb" in n]
    opt = torch.optim.AdamW(
        [{"params": decay_params, "weight_decay": 0.05}, {"params": nodecay_params, "weight_decay": 0.0}],
        lr=args.lr,
        betas=(0.9, 0.95),
        fused=True,
    )

    def lr_at(step: int) -> float:
        if step < args.warmup:
            return args.lr * (step + 1) / args.warmup
        prog = (step - args.warmup) / max(1, args.steps - args.warmup)
        return args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))

    rng = np.random.default_rng(1337)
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

        t_chunk, target_mask, is_prefix = build_training_schedule(B, W, device)
        eps = torch.randn_like(zw)
        t_b = t_chunk.view(B, W, 1, 1)
        x_t = (1.0 - t_b) * eps + t_b * zw
        v_star = zw - eps

        # Conditioning CFG dropout + mild ref noise regularization (prevents track-ID memorization)
        zr_in = zr + torch.where(
            (torch.rand((B, 1, 1, 1), device=device) < 0.5),
            0.05 * torch.randn_like(zr),
            torch.zeros_like(zr),
        )
        u_all = torch.rand(B, device=device) < 0.10
        ref_drop_p = torch.where(is_prefix, torch.full((B,), 0.35, device=device), torch.full((B,), 0.20, device=device))
        ref_mask = ((torch.rand(B, device=device) >= ref_drop_p) & (~u_all)).float()
        a_mask = ((torch.rand(B, device=device) >= 0.25) & (~u_all)).float()
        g_drop = (torch.rand(B, device=device) < 0.25) | u_all
        gg_in = torch.where(g_drop, torch.full_like(gg, NULL_GENRE), gg)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            v_pred = train_model(x_t, t_chunk, zr_in, ref_mask, aa, a_mask, gg_in)
            # Masked MSE strictly over target (non-clean-history) chunks
            sq = (v_pred.float() - v_star).pow(2).mean(dim=(2, 3))  # (B, W)
            tm = target_mask.float()
            loss = (sq * tm).sum() / tm.sum().clamp_min(1.0)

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
            score = 0.5 * val_m["val_cold_ref"] + 0.5 * val_m["val_cont_6c"]
            rec = {"step": step, "elapsed_s": round(time.perf_counter() - t0, 1), **val_m, "score": score}
            history.append(rec)
            is_best = score < best_val
            if is_best:
                best_val = score
            print(
                f"  [EVAL step {step:5d}] cold_ref={val_m['val_cold_ref']:.4f} | "
                f"cont_6c={val_m['val_cont_6c']:.4f} | uncond={val_m['val_uncond']:.4f} | "
                f"score={score:.4f}{' *BEST*' if is_best else ''}",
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

    print(f"\nTraining complete! Best combined val score={best_val:.4f} in {(time.perf_counter() - t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
