"""Step 7b: Generalized Semi-AR 4-Bar Flow-DiT Trainer for the 3-Way VAE Head-to-Head
(ACE-Step 1.5 VAE vs LeVo2-VAE vs SAME-L) on the exact 495-train / 66-val metal split.

Exact same 12L x 640d x 10H SemiARMetalFlowDiT backbone, Two-Stream Teacher Forcing,
LMMSE skip, high-t schedule, pos_cue, lr=3e-4, batch=32, 10,000 steps:
  - --vae levo2 : 48.0 kHz, 25.00 Hz x 64D, patch=2 (80.0 ms x 128D), S=64 (5.12 s), 6 blks (30.72 s)
  - --vae samel : 44.1 kHz, 10.77 Hz x 256D, patch=1 (92.9 ms x 256D), S=56 (5.20 s), 6 blks (31.21 s)
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metal_common import build_optimizer_param_groups, sample_t_v3, update_ema

_sp_t = importlib.util.spec_from_file_location("train_semiar", Path(__file__).resolve().parent / "04_train_semiar_metal.py")
_ts = importlib.util.module_from_spec(_sp_t)
_sp_t.loader.exec_module(_ts)
SemiARMetalFlowDiT = _ts.SemiARMetalFlowDiT
RUNS_ROOT = _ts.RUNS_ROOT

VAE_SPECS: dict[str, dict[str, Any]] = {
    "levo2": dict(
        cache_dir=RUNS_ROOT / "cache_v2_levo2",
        run_name="semiar_512s_levo2",
        sr=48000,
        hop=1920,
        vae_dim=64,
        patch_frames=2,
        patch_dim=128,
        tok_per_blk=64,   # 5.120 s (4-bar hypermeasure)
        win_blks=6,       # 384 tok = 768 frames = 30.720 s
        ref_blks=6,
        ref_tok_per_blk=8,  # 48 tok = 96 frames = 3.840 s
        far_gap_frames=160,  # 6.4 s
    ),
    "samel": dict(
        cache_dir=RUNS_ROOT / "cache_v2_samel",
        run_name="semiar_520s_samel",
        sr=44100,
        hop=4096,
        vae_dim=256,
        patch_frames=1,
        patch_dim=256,
        tok_per_blk=56,   # 5.201 s (4-bar hypermeasure)
        win_blks=6,       # 336 tok = 336 frames = 31.208 s
        ref_blks=6,
        ref_tok_per_blk=7,  # 42 tok = 42 frames = 3.901 s
        far_gap_frames=69,  # 6.4 s
    ),
}


class GenericMetalPool:
    """VRAM-resident ~31 s narrow-metal pool supporting both 25 Hz Oobleck VAEs and 10.77 Hz SAME-L."""

    def __init__(
        self,
        spec: dict[str, Any],
        split_name: str,
        z_mean_ch: np.ndarray,
        z_std_ch: np.ndarray,
        a_mean: np.ndarray,
        a_std: np.ndarray,
        device: torch.device | None = None,
    ) -> None:
        self.spec = spec
        self.sr = int(spec["sr"])
        self.hop = int(spec["hop"])
        self.vae_dim = int(spec["vae_dim"])
        self.patch_frames = int(spec["patch_frames"])
        self.patch_dim = int(spec["patch_dim"])
        self.tok_per_blk = int(spec["tok_per_blk"])
        self.win_blks = int(spec["win_blks"])
        self.win_tokens = self.win_blks * self.tok_per_blk
        self.win_frames = self.win_tokens * self.patch_frames
        self.ref_blks = int(spec["ref_blks"])
        self.ref_tok_per_blk = int(spec["ref_tok_per_blk"])
        self.ref_frames = self.ref_blks * self.ref_tok_per_blk * self.patch_frames
        self.far_gap = int(spec["far_gap_frames"])

        cache_dir = Path(spec["cache_dir"])
        lat_np = np.load(cache_dir / f"{split_name}_latents.npy")
        rms_np = np.clip(np.load(cache_dir / f"{split_name}_rms_db.npy").astype(np.float32), -100.0, 20.0)
        raw_tracks = json.loads((cache_dir / f"{split_name}_tracks.json").read_text())

        self.tracks = [tr for tr in raw_tracks if tr["n_frames"] >= self.win_frames]
        self.rms_db = rms_np
        self.device = device
        self.z_mean_np = z_mean_ch.astype(np.float32)[None, :]
        self.z_std_np = z_std_ch.astype(np.float32)[None, :]

        if device is not None:
            self.latents_gpu = torch.from_numpy(lat_np).to(device=device, dtype=torch.float16)
            self.z_mean_t = torch.from_numpy(z_mean_ch.astype(np.float32)).to(device).view(1, 1, self.vae_dim)
            self.z_std_t = torch.from_numpy(z_std_ch.astype(np.float32)).to(device).view(1, 1, self.vae_dim)
            self.win_offsets = torch.arange(self.win_frames, device=device, dtype=torch.long)
            self.ref_offsets = torch.arange(self.ref_frames, device=device, dtype=torch.long)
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

        lens = np.array([max(1, t["n_frames"] - self.win_frames + 1) for t in self.tracks], dtype=np.float64)
        w = np.sqrt(lens)
        self.track_probs = w / w.sum()
        self.start_idx = np.array([t["start_idx"] for t in self.tracks], dtype=np.int64)
        self.n_frames = np.array([t["n_frames"] for t in self.tracks], dtype=np.int64)

        self.active_ref_starts: list[np.ndarray] = []
        for tr in self.tracks:
            s0, nf = tr["start_idx"], tr["n_frames"]
            r = self.rms_db[s0 : s0 + nf]
            csum = np.concatenate([[0.0], np.cumsum(r, dtype=np.float64)])
            max_r = nf - self.ref_frames
            if max_r >= 0:
                ref_means = (csum[self.ref_frames : max_r + self.ref_frames + 1] - csum[: max_r + 1]) / self.ref_frames
                active = np.where(ref_means > -30.0)[0]
                if len(active) == 0:
                    active = np.array([int(np.argmax(ref_means))], dtype=np.int64)
            else:
                active = np.array([0], dtype=np.int64)
            self.active_ref_starts.append(active.astype(np.int64))

    def _pick_non_overlapping_ref(self, ti: int, w_rel: int, rng: np.random.Generator) -> tuple[int, bool]:
        cands = self.active_ref_starts[ti]
        far = cands[(cands + self.ref_frames + self.far_gap <= w_rel) | (cands >= w_rel + self.win_frames + self.far_gap)]
        if len(far) > 0:
            return int(far[rng.integers(0, len(far))]), True
        disjoint = cands[(cands + self.ref_frames <= w_rel) | (cands >= w_rel + self.win_frames)]
        if len(disjoint) > 0:
            return int(disjoint[rng.integers(0, len(disjoint))]), True
        return int(cands[0]), False

    def compute_pos_cue(self, w_rel: int, nf: int) -> tuple[float, float]:
        center_frac = float(np.clip((w_rel + 0.5 * self.win_frames) / max(1, nf), 0.0, 1.0))
        sec_rem = max(0.0, (nf - (w_rel + self.win_frames)) * (self.hop / self.sr))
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
            max_w = nf - self.win_frames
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
        zw = zw_f.reshape(batch_size, self.win_blks, self.tok_per_blk, self.patch_dim)
        zr = zr_f.reshape(batch_size, self.ref_blks, self.ref_tok_per_blk, self.patch_dim)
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
            max_w = nf - self.win_frames
            if max_w < 8:
                continue
            for frac in (0.25, 0.65):
                w_rel = max(0, min(max_w, int(max_w * frac)))
                r_rel, ok = self._pick_non_overlapping_ref(ti, w_rel, rng)
                wf = (self.latents[s0 + w_rel : s0 + w_rel + self.win_frames].astype(np.float32) - self.z_mean_np) / self.z_std_np
                rf = (self.latents[s0 + r_rel : s0 + r_rel + self.ref_frames].astype(np.float32) - self.z_mean_np) / self.z_std_np
                zw_l.append(wf.reshape(self.win_blks, self.tok_per_blk, self.patch_dim))
                zr_l.append(rf.reshape(self.ref_blks, self.ref_tok_per_blk, self.patch_dim))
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
def evaluate_val_generic(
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
    pref_blks = 1  # exact 1-block (5.12s / 5.20s) prefix!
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
    ap.add_argument("--vae", choices=["levo2", "samel"], required=True)
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--compile", action="store_true", default=True)
    ap.add_argument("--no-compile", dest="compile", action="store_false")
    args = ap.parse_args()

    spec = VAE_SPECS[args.vae]
    run_name = spec["run_name"]
    out_dir = RUNS_ROOT / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(42)
    device = torch.device("cuda")

    stats = json.loads((Path(spec["cache_dir"]) / "cache_stats.json").read_text())
    z_mean_ch = np.array(stats["z_mean_ch"], dtype=np.float32)
    z_std_ch = np.array(stats["z_std_ch"], dtype=np.float32)
    a_mean = np.array(stats["a_mean"], dtype=np.float32)
    a_std = np.array(stats["a_std"], dtype=np.float32)

    train_pool = GenericMetalPool(spec, "train", z_mean_ch, z_std_ch, a_mean, a_std, device=device)
    val_pool = GenericMetalPool(spec, "val", z_mean_ch, z_std_ch, a_mean, a_std, device=None)
    val_zw, val_zr, val_a, val_p, val_rv, val_is_band = val_pool.build_fixed_val_set()
    blk_sec = spec["tok_per_blk"] * spec["patch_frames"] * spec["hop"] / spec["sr"]
    win_sec = blk_sec * spec["win_blks"]
    print(
        f"[{run_name}] vae={args.vae} | block={blk_sec:.2f}s ({spec['tok_per_blk']} tok x {spec['win_blks']} blks = {win_sec:.2f}s, D={spec['patch_dim']}) | "
        f"train={len(train_pool.tracks)} ({stats['train_hours']}h, {train_pool.latents_gpu.nbytes/1e6:.1f} MB VRAM) | "
        f"val={len(val_zw)} windows (alb={int((~val_is_band).sum())}, bnd={int(val_is_band.sum())})",
        flush=True,
    )

    model_cfg = {
        "patch_dim": spec["patch_dim"],
        "tok_per_blk": spec["tok_per_blk"],
        "d_model": 640,
        "n_layers": 12,
        "n_heads": 10,
        "ffn_dim": 1728,
        "dropout": 0.06,
        "xattn_layers": (2, 5, 8, 11),
        "use_lmmse_skip": True,
    }
    raw_model = SemiARMetalFlowDiT(**model_cfg).to(device)
    ema_model = copy.deepcopy(raw_model).eval()
    n_params = sum(p.numel() for p in raw_model.parameters())
    param_groups, wd_info = build_optimizer_param_groups(raw_model, weight_decay=0.04)
    print(
        f"SemiARMetalFlowDiT ({args.vae}): {n_params/1e6:.2f}M params | "
        f"decay={wd_info['decay_tensors']} ({wd_info['decay_params']/1e6:.2f}M), "
        f"nodecay={wd_info['nodecay_tensors']} ({wd_info['nodecay_params']/1e6:.2f}M)",
        flush=True,
    )

    # Unit-test TF vs AR exactness & future-leakage = 0.00e+00 before training!
    with torch.no_grad():
        B_u, W_u, S_u, D_u = 2, spec["win_blks"], spec["tok_per_blk"], spec["patch_dim"]
        xh_u = torch.randn((B_u, W_u, S_u, D_u), device=device)
        xn_u = torch.randn((B_u, W_u, S_u, D_u), device=device)
        zr_u = torch.randn((B_u, spec["ref_blks"], spec["ref_tok_per_blk"], D_u), device=device)
        a_u = torch.randn((B_u, 9), device=device)
        p_u = torch.tensor([[0.5, 1.0], [0.3, 0.8]], device=device)
        ones_u = torch.ones(B_u, device=device)
        tc_u = torch.ones((B_u, W_u), device=device)
        tn_u = torch.full((B_u, W_u), 0.55, device=device)
        raw_model.eval()
        v_tf = raw_model.forward_teacher(xh_u, tc_u, xn_u, tn_u, zr_u, ones_u, a_u, ones_u, p_u, ones_u)
        v_ar_b2 = raw_model.forward_infer(
            torch.cat([xh_u[:, :2], xn_u[:, 2:3]], dim=1),
            torch.cat([tc_u[:, :2], tn_u[:, 2:3]], dim=1),
            zr_u, ones_u, a_u, ones_u, p_u, ones_u,
        )[:, -1]
        diff_tf_ar = (v_tf[:, 2] - v_ar_b2).abs().max().item()
        xh_u2 = xh_u.clone(); xh_u2[:, 3:] = torch.randn_like(xh_u2[:, 3:])
        v_tf2 = raw_model.forward_teacher(xh_u2, tc_u, xn_u, tn_u, zr_u, ones_u, a_u, ones_u, p_u, ones_u)
        leak = (v_tf[:, :3] - v_tf2[:, :3]).abs().max().item()
        assert diff_tf_ar < 1e-4 and leak == 0.0, f"Unit test failed: tf_ar={diff_tf_ar}, leak={leak}"
        print(f"  [unit-test] TF-vs-AR={diff_tf_ar:.2e}, future-leak={leak:.2e} OK", flush=True)
        raw_model.train()

    m0 = evaluate_val_generic(ema_model, val_zw, val_zr, val_a, val_p, val_rv, val_is_band, device)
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
            val_m = evaluate_val_generic(ema_model, val_zw, val_zr, val_a, val_p, val_rv, val_is_band, device)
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
                "vae": args.vae,
                "run_name": run_name,
                "spec": {k: (str(v) if isinstance(v, Path) else v) for k, v in spec.items()},
                "tok_per_blk": spec["tok_per_blk"],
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

    print(f"\n[{run_name}] complete! Best score={best_val:.4f} in {(time.perf_counter()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
