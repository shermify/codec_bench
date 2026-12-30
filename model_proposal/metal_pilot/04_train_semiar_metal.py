"""Unified 30.72 s Semi-AR Macro-Block Flow-DiT Trainer for the Controlled 3-Way Block-Size Ablation
on the Expanded Narrow-Domain Metal Dataset (runs/metal_pilot/cache_v2/).

Exact same 101.92M backbone, exact same 30.72 s (384 x 80 ms tokens) context window, exact same
5.12 s (64 tokens) evaluation prefix -> 25.60 s continuation, exact same Two-Stream Teacher Forcing,
LMMSE skip, high-t schedule, and 2-float song-position / seconds-to-end cue — varying ONLY block size:
  - --tok-per-blk  8 -> 0.64 s Causal (48 blocks, 40 AR steps per 25.6 s)
  - --tok-per-blk 32 -> 2.56 s Semi-AR ~1-2 bars (12 blocks, 10 steps per 25.6 s)
  - --tok-per-blk 64 -> 5.12 s Semi-AR ~4-bar hypermeasure (6 blocks, 5 steps per 25.6 s)
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metal_common import (
    A_DIM,
    HOP,
    PATCH_DIM,
    PATCH_FRAMES,
    SR,
    VAE_DIM,
    DiTBlock,
    RMSNorm,
    RefEncoder,
    SinusoidalTimeEmbed,
    build_optimizer_param_groups,
    build_token_rope,
    lmmse_velocity_skip,
    sample_t_v3,
    update_ema,
)

CACHE_V2_DIR = Path("/home/daniel/Projects/codec_bench/runs/metal_pilot/cache_v2")
RUNS_ROOT = Path("/home/daniel/Projects/codec_bench/runs/metal_pilot")

WIN_TOKENS = 384                             # 30.720 s (divisible by 8, 32, and 64!)
WIN_FRAMES = WIN_TOKENS * PATCH_FRAMES       # 768 frames @ 25 Hz
PREFIX_EVAL_TOKENS = 64                      #  5.120 s clean prefix (= 8x0.64s = 2x2.56s = 1x5.12s)
REF_TOKENS = 48                              #  3.840 s non-overlapping timbre/room reference
REF_FRAMES = REF_TOKENS * PATCH_FRAMES       #  96 frames


def make_teacher_blk_mask(
    W_blk: int, S: int, device: torch.device, drop_hist: torch.Tensor | None = None
) -> torch.Tensor:
    c_idx = torch.arange(W_blk, device=device)
    q_c = c_idx.unsqueeze(1)
    k_c = c_idx.unsqueeze(0)
    cc_mask = k_c <= q_c
    nc_mask = k_c < q_c
    nn_mask = k_c == q_c
    zeros = torch.zeros((W_blk, W_blk), device=device, dtype=torch.bool)
    top = torch.cat([cc_mask, zeros], dim=1)
    bot = torch.cat([nc_mask, nn_mask], dim=1)
    blk_base = torch.cat([top, bot], dim=0)
    tok_base = blk_base.repeat_interleave(S, dim=0).repeat_interleave(S, dim=1)
    if drop_hist is None or not bool(drop_hist.any()):
        return tok_base.unsqueeze(0).unsqueeze(0)
    bot_drop = torch.cat([zeros, nn_mask], dim=1)
    blk_drop = torch.cat([top, bot_drop], dim=0)
    tok_drop = blk_drop.repeat_interleave(S, dim=0).repeat_interleave(S, dim=1)
    return torch.where(drop_hist[:, None, None], tok_drop.unsqueeze(0), tok_base.unsqueeze(0)).unsqueeze(1)


def make_infer_blk_mask(T_blk: int, S: int, device: torch.device, drop_hist: bool = False) -> torch.Tensor:
    c = torch.arange(T_blk, device=device)
    blk_m = (c.unsqueeze(0) == c.unsqueeze(1)) if drop_hist else (c.unsqueeze(0) <= c.unsqueeze(1))
    return blk_m.repeat_interleave(S, dim=0).repeat_interleave(S, dim=1).unsqueeze(0).unsqueeze(0)


class SemiARMetalFlowDiT(nn.Module):
    """~101.9M Two-Stream Teacher-Forced Semi-AR Macro-Block Flow-DiT with Song-Position Conditioning."""

    def __init__(
        self,
        patch_dim: int = PATCH_DIM,
        tok_per_blk: int = 32,
        d_model: int = 640,
        n_layers: int = 12,
        n_heads: int = 10,
        ffn_dim: int = 1728,
        dropout: float = 0.06,
        xattn_layers: tuple[int, ...] = (2, 5, 8, 11),
        use_lmmse_skip: bool = True,
    ) -> None:
        super().__init__()
        self.patch_dim = patch_dim
        self.tok_per_blk = tok_per_blk
        self.d_model = d_model
        self.head_dim = d_model // n_heads
        self.use_lmmse_skip = use_lmmse_skip

        self.in_proj = nn.Linear(patch_dim, d_model)
        self.t_embed = SinusoidalTimeEmbed(d_model)
        self.a_embed = nn.Sequential(nn.Linear(A_DIM, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.null_a = nn.Parameter(torch.zeros(1, d_model))

        # 2-float song-position cue: [center_frac, min(sec_remaining, 30.0) / 30.0]
        self.pos_embed = nn.Sequential(nn.Linear(2, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        nn.init.normal_(self.pos_embed[-1].weight, std=0.02)
        nn.init.zeros_(self.pos_embed[-1].bias)
        self.null_pos = nn.Parameter(torch.zeros(1, d_model))

        self.ref_enc = RefEncoder(patch_dim, d_model, n_heads=8, n_out=4, d_bot=128)
        self.blocks = nn.ModuleList(
            [DiTBlock(d_model, n_heads, ffn_dim, dropout, has_xattn=(i in xattn_layers)) for i in range(n_layers)]
        )
        self.final_norm = RMSNorm(d_model)
        self.final_ada = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 2 * d_model))
        nn.init.zeros_(self.final_ada[-1].weight)
        nn.init.zeros_(self.final_ada[-1].bias)
        self.out_proj = nn.Linear(d_model, patch_dim)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def encode_ref(self, z_ref: torch.Tensor, ref_mask: torch.Tensor) -> torch.Tensor:
        # z_ref: (B, 6, 8, 128) or (B, 48, 128)
        if z_ref.ndim == 3:
            z_ref = z_ref.reshape(z_ref.shape[0], 6, 8, self.patch_dim)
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
        pos_cue: torch.Tensor,
        pos_mask: torch.Tensor,
    ) -> torch.Tensor:
        B, T_blk, S, D = x_seq.shape
        L = T_blk * S
        h = self.in_proj(x_seq.reshape(B, L, D))

        t_e = self.t_embed(t_blk)  # (B, T_blk, d_model)
        a_e = self.a_embed(a_target)
        am = a_mask.view(B, 1).to(a_e.dtype)
        a_c = am * a_e + (1.0 - am) * self.null_a.to(a_e.dtype)

        p_e = self.pos_embed(pos_cue)
        pm = pos_mask.view(B, 1).to(p_e.dtype)
        p_c = pm * p_e + (1.0 - pm) * self.null_pos.to(p_e.dtype)

        g_cond = a_c + p_c
        cond = (t_e + g_cond.unsqueeze(1)).unsqueeze(2).expand(B, T_blk, S, -1).reshape(B, L, -1)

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
        pos_cue: torch.Tensor,
        pos_mask: torch.Tensor,
        drop_hist: torch.Tensor | None = None,
        ref_ctx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        W_blk = x_noisy.shape[1]
        L = W_blk * self.tok_per_blk
        if ref_ctx is None:
            ref_ctx = self.encode_ref(z_ref, ref_mask)
        x_both = torch.cat([x_hist, x_noisy], dim=1)
        t_both = torch.cat([t_hist, t_noisy], dim=1)
        pos = torch.cat([torch.arange(L, device=x_noisy.device), torch.arange(L, device=x_noisy.device)], dim=0)
        mask = make_teacher_blk_mask(W_blk, self.tok_per_blk, x_noisy.device, drop_hist=drop_hist)
        return self._run_backbone(x_both, t_both, pos, mask, ref_ctx, a_target, a_mask, pos_cue, pos_mask)[:, W_blk:]

    def forward_infer(
        self,
        x_seq: torch.Tensor,
        t_blk: torch.Tensor,
        z_ref: torch.Tensor,
        ref_mask: torch.Tensor,
        a_target: torch.Tensor,
        a_mask: torch.Tensor,
        pos_cue: torch.Tensor,
        pos_mask: torch.Tensor,
        drop_hist: bool = False,
        ref_ctx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        T_blk = x_seq.shape[1]
        L = T_blk * self.tok_per_blk
        if ref_ctx is None:
            ref_ctx = self.encode_ref(z_ref, ref_mask)
        pos = torch.arange(L, device=x_seq.device)
        mask = make_infer_blk_mask(T_blk, self.tok_per_blk, x_seq.device, drop_hist=drop_hist)
        return self._run_backbone(x_seq, t_blk, pos, mask, ref_ctx, a_target, a_mask, pos_cue, pos_mask)


class MetalPool30s:
    """VRAM-resident 30.72 s (768 frames) narrow-metal pool with 2-float song-position cue."""

    def __init__(
        self,
        cache_dir: Path,
        split_name: str,
        z_mean_ch: np.ndarray,
        z_std_ch: np.ndarray,
        a_mean: np.ndarray,
        a_std: np.ndarray,
        tok_per_blk: int,
        device: torch.device | None = None,
    ) -> None:
        assert WIN_TOKENS % tok_per_blk == 0
        self.tok_per_blk = tok_per_blk
        self.win_blks = WIN_TOKENS // tok_per_blk

        lat_np = np.load(cache_dir / f"{split_name}_latents.npy")
        rms_np = np.clip(np.load(cache_dir / f"{split_name}_rms_db.npy").astype(np.float32), -100.0, 20.0)
        raw_tracks = json.loads((cache_dir / f"{split_name}_tracks.json").read_text())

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

    @staticmethod
    def compute_pos_cue(w_rel: int, nf: int) -> tuple[float, float]:
        center_frac = float(np.clip((w_rel + 0.5 * WIN_FRAMES) / max(1, nf), 0.0, 1.0))
        sec_rem = max(0.0, (nf - (w_rel + WIN_FRAMES)) * (HOP / SR))
        rem_norm = float(min(sec_rem, 30.0) / 30.0)
        return center_frac, rem_norm

    def sample_batch_gpu(
        self, batch_size: int, rng: np.random.Generator
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        assert self.latents_gpu is not None
        t_idxs = rng.choice(len(self.tracks), size=batch_size, p=self.track_probs)
        w_abs = np.empty(batch_size, dtype=np.int64)
        r_abs = np.empty(batch_size, dtype=np.int64)
        r_valid = np.empty(batch_size, dtype=np.bool_)
        pos_cues = np.empty((batch_size, 2), dtype=np.float32)

        for i, ti in enumerate(t_idxs):
            s0 = int(self.start_idx[ti])
            nf = int(self.n_frames[ti])
            max_w = nf - WIN_FRAMES
            w_rel = int(rng.integers(0, max_w + 1)) if max_w > 0 else 0
            r_rel, ok = self._pick_non_overlapping_ref(int(ti), w_rel, rng)
            w_abs[i] = s0 + w_rel
            r_abs[i] = s0 + r_rel
            r_valid[i] = ok
            pos_cues[i] = self.compute_pos_cue(w_rel, nf)

        w_idx = torch.from_numpy(w_abs).to(self.device)[:, None] + self.win_offsets[None, :]
        r_idx = torch.from_numpy(r_abs).to(self.device)[:, None] + self.ref_offsets[None, :]
        ti_t = torch.from_numpy(t_idxs).to(self.device)

        zw_f = (self.latents_gpu[w_idx].float() - self.z_mean_t) / self.z_std_t
        zr_f = (self.latents_gpu[r_idx].float() - self.z_mean_t) / self.z_std_t
        zw = zw_f.reshape(batch_size, self.win_blks, self.tok_per_blk, PATCH_DIM)
        zr = zr_f.reshape(batch_size, 6, 8, PATCH_DIM)
        return (
            zw,
            zr,
            self.a_norm_gpu[ti_t],
            torch.from_numpy(pos_cues).to(self.device),
            torch.from_numpy(r_valid).to(self.device),
        )

    def build_fixed_val_set(
        self, seed: int = 2026
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        rng = np.random.default_rng(seed)
        zw_l, zr_l, a_l, p_l, rv_l, bnd_l = [], [], [], [], [], []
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
                zw_l.append(wf.reshape(self.win_blks, self.tok_per_blk, PATCH_DIM))
                zr_l.append(rf.reshape(6, 8, PATCH_DIM))
                a_l.append(self.a_norm[ti])
                p_l.append(self.compute_pos_cue(w_rel, nf))
                rv_l.append(ok)
                bnd_l.append(bool(self.is_unseen_band[ti]))
        return (
            torch.from_numpy(np.stack(zw_l)),
            torch.from_numpy(np.stack(zr_l)),
            torch.from_numpy(np.stack(a_l)),
            torch.from_numpy(np.array(p_l, dtype=np.float32)),
            torch.from_numpy(np.array(rv_l, dtype=np.bool_)),
            torch.from_numpy(np.array(bnd_l, dtype=np.bool_)),
        )


@torch.no_grad()
def evaluate_val_semiar(
    model: SemiARMetalFlowDiT,
    val_zw: torch.Tensor,
    val_zr: torch.Tensor,
    val_a: torch.Tensor,
    val_p: torch.Tensor,
    val_rv: torch.Tensor,
    val_is_band: torch.Tensor,
    device: torch.device,
) -> dict[str, float]:
    was_training = model.training
    model.eval()
    gen = torch.Generator(device=device).manual_seed(2026)
    N = val_zw.shape[0]
    bs = 22
    quantiles = (0.15, 0.40, 0.65, 0.90)
    pref_blks = PREFIX_EVAL_TOKENS // model.tok_per_blk  # exact 5.12 s prefix!
    sums = {
        "val_ar_clean": 0.0,
        "val_ar_ref": 0.0,
        "val_cold_ref": 0.0,
        "val_uncond": 0.0,
        **{f"t{int(q*100):02d}": 0.0 for q in quantiles},
    }
    n_tot = 0
    alb_sum, alb_n, bnd_sum, bnd_n = 0.0, 0, 0.0, 0

    for i0 in range(0, N, bs):
        zw = val_zw[i0 : i0 + bs].to(device)
        zr = val_zr[i0 : i0 + bs].to(device)
        aa = val_a[i0 : i0 + bs].to(device)
        pp = val_p[i0 : i0 + bs].to(device)
        rv = val_rv[i0 : i0 + bs].to(device).float()
        is_bnd = val_is_band[i0 : i0 + bs].to(device)
        B, W_blk = zw.shape[:2]

        t_clean = torch.ones((B, W_blk), device=device)
        ones = torch.ones(B, device=device)
        zeros = torch.zeros(B, device=device)
        drop_f = torch.zeros(B, device=device, dtype=torch.bool)
        drop_t = torch.ones(B, device=device, dtype=torch.bool)

        for q in quantiles:
            eps = torch.randn(zw.shape, generator=gen, device=device, dtype=torch.float32)
            tn = torch.full((B, W_blk), q, device=device)
            xn = (1.0 - q) * eps + q * zw
            v_star = zw - eps

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                v1 = model.forward_teacher(zw, t_clean, xn, tn, zr, zeros, aa, zeros, pp, ones, drop_hist=drop_f).float()
                v2 = model.forward_teacher(zw, t_clean, xn, tn, zr, rv, aa, ones, pp, ones, drop_hist=drop_f).float()
                v3 = model.forward_teacher(zw, t_clean, xn, tn, zr, rv, aa, ones, pp, ones, drop_hist=drop_t).float()
                v4 = model.forward_teacher(zw, t_clean, xn, tn, zr, zeros, aa, zeros, pp, zeros, drop_hist=drop_t).float()

            per_b = ((v1[:, pref_blks:] - v_star[:, pref_blks:]) ** 2).mean(dim=(1, 2, 3))
            m1 = float(per_b.mean().item())
            m2 = float(F.mse_loss(v2[:, pref_blks:], v_star[:, pref_blks:]).item())
            m3 = float(F.mse_loss(v3, v_star).item())
            m4 = float(F.mse_loss(v4, v_star).item())

            if is_bnd.any():
                bnd_sum += float(per_b[is_bnd].sum().item()) / len(quantiles)
                bnd_n += int(is_bnd.sum().item())
            if (~is_bnd).any():
                alb_sum += float(per_b[~is_bnd].sum().item()) / len(quantiles)
                alb_n += int((~is_bnd).sum().item())

            sums["val_ar_clean"] += m1 * B / len(quantiles)
            sums["val_ar_ref"] += m2 * B / len(quantiles)
            sums["val_cold_ref"] += m3 * B / len(quantiles)
            sums["val_uncond"] += m4 * B / len(quantiles)
            sums[f"t{int(q*100):02d}"] += m1 * B
        n_tot += B

    model.train(was_training)
    out = {k: v / max(1, n_tot) for k, v in sums.items()}
    out["val_album"] = alb_sum / max(1, alb_n // len(quantiles))
    out["val_band"] = bnd_sum / max(1, bnd_n // len(quantiles))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tok-per-blk", type=int, required=True, choices=[8, 32, 64])
    ap.add_argument("--run-name", type=str, required=True)
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--d-model", type=int, default=640)
    ap.add_argument("--n-layers", type=int, default=12)
    ap.add_argument("--n-heads", type=int, default=10)
    ap.add_argument("--ffn-dim", type=int, default=1728)
    ap.add_argument("--dropout", type=float, default=0.06)
    ap.add_argument("--compile", action="store_true", default=True)
    ap.add_argument("--no-compile", dest="compile", action="store_false")
    args = ap.parse_args()

    out_dir = RUNS_ROOT / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(42)
    device = torch.device("cuda")

    stats = json.loads((CACHE_V2_DIR / "cache_stats.json").read_text())
    z_mean_ch = np.array(stats["z_mean_ch"], dtype=np.float32)
    z_std_ch = np.array(stats["z_std_ch"], dtype=np.float32)
    a_mean = np.array(stats["a_mean"], dtype=np.float32)
    a_std = np.array(stats["a_std"], dtype=np.float32)

    train_pool = MetalPool30s(CACHE_V2_DIR, "train", z_mean_ch, z_std_ch, a_mean, a_std, args.tok_per_blk, device=device)
    val_pool = MetalPool30s(CACHE_V2_DIR, "val", z_mean_ch, z_std_ch, a_mean, a_std, args.tok_per_blk, device=None)
    val_zw, val_zr, val_a, val_p, val_rv, val_is_band = val_pool.build_fixed_val_set()
    blk_sec = args.tok_per_blk * PATCH_FRAMES * HOP / SR
    print(
        f"[{args.run_name}] block={blk_sec:.2f}s ({args.tok_per_blk} tok x {train_pool.win_blks} blks = 30.72s) | "
        f"train={len(train_pool.tracks)} tracks ({stats['train_hours']}h, {train_pool.latents_gpu.nbytes/1e6:.1f} MB VRAM) | "
        f"val={len(val_zw)} windows (alb={int((~val_is_band).sum())}, bnd={int(val_is_band.sum())})",
        flush=True,
    )

    model_cfg = {
        "patch_dim": PATCH_DIM,
        "tok_per_blk": args.tok_per_blk,
        "d_model": args.d_model,
        "n_layers": args.n_layers,
        "n_heads": args.n_heads,
        "ffn_dim": args.ffn_dim,
        "dropout": args.dropout,
        "xattn_layers": (2, 5, 8, 11),
        "use_lmmse_skip": True,
    }
    raw_model = SemiARMetalFlowDiT(**model_cfg).to(device)
    ema_model = copy.deepcopy(raw_model).eval()
    n_params = sum(p.numel() for p in raw_model.parameters())
    param_groups, wd_info = build_optimizer_param_groups(raw_model, weight_decay=0.04)
    print(
        f"SemiARMetalFlowDiT: {n_params/1e6:.2f}M params | "
        f"decay={wd_info['decay_tensors']} ({wd_info['decay_params']/1e6:.2f}M), "
        f"nodecay={wd_info['nodecay_tensors']} ({wd_info['nodecay_params']/1e6:.2f}M)",
        flush=True,
    )

    m0 = evaluate_val_semiar(ema_model, val_zw, val_zr, val_a, val_p, val_rv, val_is_band, device)
    print(
        f"  [EVAL step     0] ar={m0['val_ar_clean']:.4f} (alb={m0['val_album']:.4f} bnd={m0['val_band']:.4f}) | "
        f"t15={m0['t15']:.3f} t40={m0['t40']:.3f} t65={m0['t65']:.3f} t90={m0['t90']:.3f} (LMMSE floor)",
        flush=True,
    )

    train_fn = torch.compile(raw_model.forward_teacher) if args.compile else raw_model.forward_teacher
    opt = torch.optim.AdamW(param_groups, lr=args.lr, betas=(0.9, 0.98), eps=1e-8)

    rng = np.random.default_rng(42)
    best_val = float("inf")
    history = []
    t0 = time.perf_counter()
    running_loss, running_n = 0.0, 0

    for step in range(1, args.steps + 1):
        if step <= args.warmup:
            lr = args.lr * step / max(1, args.warmup)
        else:
            prog = (step - args.warmup) / max(1, args.steps - args.warmup)
            lr = args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = lr

        zw, zr, aa, pp, rv = train_pool.sample_batch_gpu(args.batch_size, rng)
        B, W_blk = zw.shape[:2]

        t_noisy = sample_t_v3((B, W_blk), device)
        eps = torch.randn_like(zw)
        x_noisy = (1.0 - t_noisy[:, :, None, None]) * eps + t_noisy[:, :, None, None] * zw
        v_star = zw - eps

        t_hist = torch.ones((B, W_blk), device=device)
        jit_sigma = torch.where(
            torch.rand(B, device=device) < 0.50,
            torch.rand(B, device=device) * 0.07,
            torch.zeros(B, device=device),
        )
        x_hist = zw + jit_sigma[:, None, None, None] * torch.randn_like(zw)

        drop_hist = torch.rand(B, device=device) < 0.14
        zr_in = zr + 0.10 * torch.randn_like(zr)
        u_all = torch.rand(B, device=device) < 0.25
        ref_mask = ((torch.rand(B, device=device) >= 0.50) & (~u_all) & rv).float()
        a_mask = ((torch.rand(B, device=device) >= 0.30) & (~u_all)).float()
        pos_mask = (~u_all).float()

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            v_pred = train_fn(x_hist, t_hist, x_noisy, t_noisy, zr_in, ref_mask, aa, a_mask, pp, pos_mask, drop_hist)
            loss = F.mse_loss(v_pred.float(), v_star)

        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0).item())
        opt.step()

        ema_decay = min(0.995, (1.0 + step) / (10.0 + step))
        update_ema(ema_model, raw_model, decay=ema_decay)

        running_loss += float(loss.item())
        running_n += 1

        if step % 400 == 0 or step == 1:
            dt = time.perf_counter() - t0
            print(
                f"  step {step:5d}/{args.steps} | loss={running_loss/max(1,running_n):.4f} | "
                f"gnorm={grad_norm:.2f} | lr={lr:.2e} | {dt:.1f}s ({step/dt:.1f} it/s)",
                flush=True,
            )
            running_loss, running_n = 0.0, 0

        if step % args.eval_every == 0 or step == args.steps:
            val_m = evaluate_val_semiar(ema_model, val_zw, val_zr, val_a, val_p, val_rv, val_is_band, device)
            score = 0.65 * val_m["val_ar_clean"] + 0.35 * val_m["val_ar_ref"]
            rec = {"step": step, "elapsed_s": round(time.perf_counter() - t0, 1), **val_m, "score": score}
            history.append(rec)
            is_best = score < best_val
            if is_best:
                best_val = score
            print(
                f"  [EVAL step {step:5d}] ar={val_m['val_ar_clean']:.4f} (alb={val_m['val_album']:.4f} bnd={val_m['val_band']:.4f}) | "
                f"ar_ref={val_m['val_ar_ref']:.4f} | cold={val_m['val_cold_ref']:.4f} | unc={val_m['val_uncond']:.4f} | "
                f"t15={val_m['t15']:.3f} t40={val_m['t40']:.3f} t65={val_m['t65']:.3f} t90={val_m['t90']:.3f}"
                f"{' *BEST*' if is_best else ''}",
                flush=True,
            )
            ckpt = {
                "step": step,
                "run_name": args.run_name,
                "tok_per_blk": args.tok_per_blk,
                "blk_sec": blk_sec,
                "model_cfg": model_cfg,
                "ema_state_dict": ema_model.state_dict(),
                "model_state_dict": raw_model.state_dict(),
                "stats": stats,
                "val_metrics": val_m,
            }
            torch.save(ckpt, out_dir / "last.pt")
            if is_best:
                torch.save(ckpt, out_dir / "best.pt")
            (out_dir / "train_history.json").write_text(json.dumps(history, indent=2))

    print(f"\n[{args.run_name}] complete! Best score={best_val:.4f} in {(time.perf_counter()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
