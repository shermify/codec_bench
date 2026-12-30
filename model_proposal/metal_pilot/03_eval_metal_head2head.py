"""Experiment #1 — Step 3: Unified Evaluation, WAV Export & 4-Panel Head-to-Head Comparison
of Model A (Full-Window Bidirectional Prefix-Outpainting) vs Model B (640 ms Two-Stream Block-Causal AR)
on the exact same 8 held-out metal tracks (5 Unseen Full Albums + 3 Strictly Unseen Bands).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

from diffusers import AutoencoderOobleck
import librosa
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metal_common import (
    CACHE_DIR,
    HOP,
    PATCH_DIM,
    PATCH_FRAMES,
    PREFIX_EVAL_BLKS,
    REF_BLKS,
    REF_FRAMES,
    SR,
    TOKENS_PER_BLK,
    VAE_DIM,
    WIN_BLKS,
    WIN_FRAMES,
    MetalLatentPool,
)

_sp_a = importlib.util.spec_from_file_location("train_bidir", Path(__file__).resolve().parent / "01_train_bidir_metal.py")
_ma = importlib.util.module_from_spec(_sp_a)
_sp_a.loader.exec_module(_ma)
AceStepBidirMetalDiT = _ma.AceStepBidirMetalDiT

_sp_b = importlib.util.spec_from_file_location("train_causal", Path(__file__).resolve().parent / "02_train_causal_metal.py")
_mb = importlib.util.module_from_spec(_sp_b)
_sp_b.loader.exec_module(_mb)
AceStepCausalMetalDiT = _mb.AceStepCausalMetalDiT

_sp_ev1 = importlib.util.spec_from_file_location(
    "eval_base_v1", Path("/home/daniel/Projects/codec_bench/model_proposal/base_pilot/03_eval_base_dit.py")
)
_ev1 = importlib.util.module_from_spec(_sp_ev1)
_sp_ev1.loader.exec_module(_ev1)
measure_audio_metrics = _ev1.measure_audio_metrics

BLK_SAMPLES = TOKENS_PER_BLK * PATCH_FRAMES * HOP  # 30,720 samples = 0.640 s
BIDIR_DIR = Path("/home/daniel/Projects/codec_bench/runs/metal_pilot/bidir_12k")
CAUSAL_DIR = Path("/home/daniel/Projects/codec_bench/runs/metal_pilot/causal_12k")
EVAL_DIR = Path("/home/daniel/Projects/codec_bench/runs/metal_pilot/eval")


@torch.no_grad()
def sample_bidir_metal(
    model: AceStepBidirMetalDiT,
    z_prefix: torch.Tensor | None,
    n_total_blks: int,
    z_ref: torch.Tensor,
    ref_mask: torch.Tensor,
    a_target: torch.Tensor,
    a_mask: torch.Tensor,
    steps: int = 32,
    cfg_scale: float = 1.0,
    cfg_drop_hist: bool = False,
    sde_eta: float = 0.0,
    seed: int = 42,
) -> torch.Tensor:
    """Single-pass full-window bidirectional prefix outpainting (zero AR drift!)."""
    device = z_ref.device
    dev_type = device.type
    B = z_ref.shape[0]
    gen = torch.Generator(device=device).manual_seed(seed)

    with torch.amp.autocast(dev_type, enabled=(dev_type == "cuda"), dtype=torch.bfloat16):
        ref_ctx_c = model.encode_ref(z_ref, ref_mask)
        ref_ctx_u = model.encode_ref(z_ref, torch.zeros_like(ref_mask))

    P = z_prefix.shape[1] if z_prefix is not None else 0
    T_tgt = n_total_blks - P
    x_tgt = torch.randn((B, T_tgt, TOKENS_PER_BLK, PATCH_DIM), generator=gen, device=device, dtype=torch.float32)

    cm_c = torch.zeros((B, n_total_blks), device=device, dtype=torch.long)
    if P > 0:
        cm_c[:, :P] = 1
    cm_u_tgt = torch.zeros((B, T_tgt), device=device, dtype=torch.long)
    zeros = torch.zeros_like(ref_mask)
    ts = torch.linspace(0.0, 1.0, steps + 1, device=device)

    for si in range(steps):
        t0, t1 = float(ts[si]), float(ts[si + 1])
        dt = t1 - t0
        t_c = torch.full((B, n_total_blks), t0, device=device, dtype=torch.float32)
        if P > 0:
            t_c[:, :P] = 1.0
            x_c = torch.cat([z_prefix, x_tgt], dim=1)
        else:
            x_c = x_tgt

        with torch.amp.autocast(dev_type, enabled=(dev_type == "cuda"), dtype=torch.bfloat16):
            v_c = model(x_c, t_c, cm_c, z_ref, ref_mask, a_target, a_mask, ref_ctx=ref_ctx_c)[:, P:].float()
            if cfg_scale > 1.0 + 1e-5:
                if cfg_drop_hist and P > 0:
                    # Drop prefix cleanly: run noisy target slice only (RoPE is shift-invariant!)
                    t_u = torch.full((B, T_tgt), t0, device=device, dtype=torch.float32)
                    v_u = model(x_tgt, t_u, cm_u_tgt, z_ref, zeros, a_target, zeros, ref_ctx=ref_ctx_u).float()
                else:
                    v_u = model(x_c, t_c, cm_c, z_ref, zeros, a_target, zeros, ref_ctx=ref_ctx_u)[:, P:].float()
                v = v_u + cfg_scale * (v_c - v_u)
            else:
                v = v_c

        if sde_eta > 0.0 and 0.05 <= t0 <= 0.88:
            eps_hat = x_tgt - t0 * v
            drift = v - (sde_eta**2) * eps_hat
            noise = torch.randn(x_tgt.shape, generator=gen, device=device, dtype=torch.float32)
            x_tgt = x_tgt + drift * dt + sde_eta * math.sqrt(2.0 * max(1.0 - t0, 1e-4) * dt) * noise
        else:
            x_tgt = x_tgt + v * dt

    return torch.cat([z_prefix, x_tgt], dim=1) if P > 0 else x_tgt


@torch.no_grad()
def sample_causal_metal(
    model: AceStepCausalMetalDiT,
    z_prefix: torch.Tensor | None,
    n_total_blks: int,
    z_ref: torch.Tensor,
    ref_mask: torch.Tensor,
    a_target: torch.Tensor,
    a_mask: torch.Tensor,
    steps: int = 32,
    cfg_scale: float = 1.0,
    cfg_drop_hist: bool = False,
    sde_eta: float = 0.0,
    seed: int = 42,
) -> torch.Tensor:
    device = z_ref.device
    dev_type = device.type
    B = z_ref.shape[0]
    gen = torch.Generator(device=device).manual_seed(seed)

    with torch.amp.autocast(dev_type, enabled=(dev_type == "cuda"), dtype=torch.bfloat16):
        ref_ctx_c = model.encode_ref(z_ref, ref_mask)
        ref_ctx_u = model.encode_ref(z_ref, torch.zeros_like(ref_mask))

    if z_prefix is not None:
        z_gen = z_prefix.clone()
        start_b = z_prefix.shape[1]
    else:
        z_gen = torch.empty((B, 0, TOKENS_PER_BLK, PATCH_DIM), device=device, dtype=torch.float32)
        start_b = 0

    ts = torch.linspace(0.0, 1.0, steps + 1, device=device)
    zeros = torch.zeros_like(ref_mask)

    for _ in range(start_b, n_total_blks):
        hist = z_gen[:, -(WIN_BLKS - 1) :] if z_gen.shape[1] > 0 else z_gen
        H = hist.shape[1]
        x = torch.randn((B, 1, TOKENS_PER_BLK, PATCH_DIM), generator=gen, device=device, dtype=torch.float32)
        t_hist = torch.ones((B, H), device=device, dtype=torch.float32)

        for si in range(steps):
            t0, t1 = float(ts[si]), float(ts[si + 1])
            dt = t1 - t0
            t_cur = torch.full((B, 1), t0, device=device, dtype=torch.float32)
            t_all = torch.cat([t_hist, t_cur], dim=1) if H > 0 else t_cur
            x_all = torch.cat([hist, x], dim=1) if H > 0 else x

            with torch.amp.autocast(dev_type, enabled=(dev_type == "cuda"), dtype=torch.bfloat16):
                v_c = model.forward_infer(
                    x_all, t_all, z_ref, ref_mask, a_target, a_mask, drop_hist=False, ref_ctx=ref_ctx_c
                )[:, -1:].float()
                if cfg_scale > 1.0 + 1e-5:
                    if cfg_drop_hist:
                        v_u = model.forward_infer(
                            x, t_cur, z_ref, zeros, a_target, zeros, drop_hist=True, ref_ctx=ref_ctx_u
                        )[:, -1:].float()
                    else:
                        v_u = model.forward_infer(
                            x_all, t_all, z_ref, zeros, a_target, zeros, drop_hist=False, ref_ctx=ref_ctx_u
                        )[:, -1:].float()
                    v = v_u + cfg_scale * (v_c - v_u)
                else:
                    v = v_c

            if sde_eta > 0.0 and 0.05 <= t0 <= 0.88:
                eps_hat = x - t0 * v
                drift = v - (sde_eta**2) * eps_hat
                noise = torch.randn(x.shape, generator=gen, device=device, dtype=torch.float32)
                x = x + drift * dt + sde_eta * math.sqrt(2.0 * max(1.0 - t0, 1e-4) * dt) * noise
            else:
                x = x + v * dt

        z_gen = torch.cat([z_gen, x], dim=1)
    return z_gen


@torch.inference_mode()
def decode_ace(vae: AutoencoderOobleck, z_norm_blks: torch.Tensor, z_mean_ch: np.ndarray, z_std_ch: np.ndarray) -> np.ndarray:
    z_f = z_norm_blks.float().cpu().reshape(-1, VAE_DIM).numpy()
    z_raw = z_f * z_std_ch[None, :] + z_mean_ch[None, :]
    z_t = torch.from_numpy(z_raw.T).unsqueeze(0).to("cuda", dtype=torch.float32)
    wav = vae.decode(z_t, return_dict=True).sample[0].detach().cpu().float().numpy()
    return np.clip(wav, -1.0, 1.0)


def measure_blk_seam(wav_2xT: np.ndarray, blk_samples: int = BLK_SAMPLES, sr: int = SR) -> float:
    m = 0.5 * (wav_2xT[0].astype(np.float64) + wav_2xT[1].astype(np.float64))
    win_s = int(0.025 * sr)
    n_c = len(m) // blk_samples
    bnd_j, int_j = [], []
    for c in range(1, n_c):
        p = c * blk_samples
        if p + win_s < len(m) and p - win_s >= 0:
            e_l = np.sqrt(np.mean(m[p - win_s : p] ** 2) + 1e-12)
            e_r = np.sqrt(np.mean(m[p : p + win_s] ** 2) + 1e-12)
            bnd_j.append(abs(20.0 * np.log10((e_r + 1e-9) / (e_l + 1e-9))))
        pm = p - blk_samples // 2
        if pm + win_s < len(m) and pm - win_s >= 0:
            e_l = np.sqrt(np.mean(m[pm - win_s : pm] ** 2) + 1e-12)
            e_r = np.sqrt(np.mean(m[pm : pm + win_s] ** 2) + 1e-12)
            int_j.append(abs(20.0 * np.log10((e_r + 1e-9) / (e_l + 1e-9))))
    return float((np.median(bnd_j) + 1e-6) / (np.median(int_j) + 1e-6)) if bnd_j else 1.0


def measure_musicality(wav_2xT: np.ndarray, sr: int = SR) -> dict[str, float]:
    m = 0.5 * (wav_2xT[0] + wav_2xT[1])
    S_mag = np.abs(librosa.stft(m, n_fft=2048, hop_length=512))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
    bm = (freqs >= 200) & (freqs <= 4000)
    p_bm = S_mag[bm] ** 2 + 1e-16
    sfm = float(np.median(np.exp(np.mean(np.log(p_bm), axis=0)) / np.mean(p_bm, axis=0)))
    tonality = 1.0 - sfm
    ons = librosa.onset.onset_strength(y=m, sr=sr, hop_length=512)
    ons = ons - np.mean(ons)
    ac = np.correlate(ons, ons, mode="full")[len(ons) - 1 :]
    ac = ac / (ac[0] + 1e-12)
    fps = sr / 512.0
    pulse = float(np.max(ac[int(0.30 * fps) : int(1.20 * fps)]))
    return {"tonality": tonality, "pulse_ac": pulse}


def select_8_metal_anchors(val_tracks: list[dict[str, Any]]) -> list[tuple[str, dict[str, Any]]]:
    """Select 5 Unseen-Album core metal tracks + 3 Strictly Unseen-Band tracks."""
    wanted = [
        ("01_alb_metallica_72seasons", lambda t: "72 seasons" in t["rel"].lower()),
        ("02_alb_metallica_lux_aeterna", lambda t: "lux" in t["rel"].lower() and "metallica" in t["artist"].lower()),
        ("03_alb_megadeth_well_be_back", lambda t: "be back" in t["rel"].lower() and "megadeth" in t["artist"].lower()),
        ("04_alb_trivium_in_waves", lambda t: "210 - trivium - in waves" in t["rel"].lower()),
        ("05_alb_gloryhammer_legends", lambda t: "hootsforce" in t["rel"].lower() or ("legends from beyond" in t["rel"].lower() and "02" in Path(t["rel"]).name)),
        ("06_bnd_ghost", lambda t: t["rel"].lower() == "ghost.flac"),
        ("07_bnd_killswitch", lambda t: t["rel"].lower() == "killswitch.flac"),
        ("08_bnd_ozzy_or_sword", lambda t: "ozzy" in t["artist"].lower() or "the sword" in t["artist"].lower()),
    ]
    picked, used = [], set()
    for slug, pred in wanted:
        for tr in val_tracks:
            if tr["track_idx"] not in used and pred(tr):
                picked.append((slug, tr))
                used.add(tr["track_idx"])
                break
    return picked


def per_t_audit_model(arch: str, model: torch.nn.Module, val_zw: torch.Tensor, val_zr: torch.Tensor, val_a: torch.Tensor, val_is_band: torch.Tensor, device: torch.device) -> dict[str, Any]:
    """Per-timestep MSE vs trivial LMMSE across all val tracks (plus album vs band)."""
    P = PREFIX_EVAL_BLKS
    N = min(64, len(val_zw))
    # Mix album + band evenly: take all band windows + first (N - n_band) album windows
    bnd_idx = torch.where(val_is_band)[0]
    alb_idx = torch.where(~val_is_band)[0][: max(0, N - len(bnd_idx))]
    sel = torch.cat([alb_idx, bnd_idx], dim=0)
    zw = val_zw[sel].to(device); zr = val_zr[sel].to(device); aa = val_a[sel].to(device)
    is_b = val_is_band[sel].to(device)
    B, W = zw.shape[:2]
    zeros = torch.zeros(B, device=device)
    gen = torch.Generator(device=device).manual_seed(99)
    eps = torch.randn(zw.shape, generator=gen, device=device)
    vs = zw - eps

    out = {}
    for tv in [0.05, 0.20, 0.40, 0.60, 0.80, 0.90, 0.95]:
        xn = (1.0 - tv) * eps + tv * zw
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if arch == "bidir":
                x_in = xn.clone(); x_in[:, :P] = zw[:, :P]
                t_in = torch.full((B, W), tv, device=device); t_in[:, :P] = 1.0
                cm = torch.zeros((B, W), device=device, dtype=torch.long); cm[:, :P] = 1
                vp = model(x_in, t_in, cm, zr, zeros, aa, zeros).float()
            else:
                tc = torch.ones((B, W), device=device)
                tn = torch.full((B, W), tv, device=device)
                df = torch.zeros(B, device=device, dtype=torch.bool)
                vp = model.forward_teacher(zw, tc, xn, tn, zr, zeros, aa, zeros, drop_hist=df).float()
        per_b = ((vp[:, P:] - vs[:, P:]) ** 2).mean(dim=(1, 2, 3))
        mse_all = float(per_b.mean().item())
        mse_alb = float(per_b[~is_b].mean().item())
        mse_bnd = float(per_b[is_b].mean().item())
        lmmse = 1.0 / (tv * tv + (1.0 - tv) ** 2)
        out[f"{tv:.2f}"] = {
            "val_all": mse_all,
            "val_album": mse_alb,
            "val_band": mse_bnd,
            "lmmse": lmmse,
            "gain_all_pct": 100.0 * (lmmse - mse_all) / lmmse,
            "gain_alb_pct": 100.0 * (lmmse - mse_alb) / lmmse,
            "gain_bnd_pct": 100.0 * (lmmse - mse_bnd) / lmmse,
        }
    return out


def plot_head2head(results: dict[str, Any], out_png: Path) -> None:
    bh = json.loads((BIDIR_DIR / "train_history.json").read_text())
    ch = json.loads((CAUSAL_DIR / "train_history.json").read_text())

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11.2,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "grid.alpha": 0.28,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    fig, axes = plt.subplots(2, 2, figsize=(16, 10.5), dpi=160)
    c_bi = "#1f77b4"
    c_ca = "#d95f02"
    c_gt = "#2ca02c"

    # Panel 1: Val trajectories (Album vs Band)
    ax = axes[0, 0]
    ax.plot([r["step"] for r in bh], [r["val_album"] for r in bh], "-o", color=c_bi, lw=2.3, ms=5, label=f"Bidir Unseen-Album (best {min(r['val_album'] for r in bh):.3f})")
    ax.plot([r["step"] for r in bh], [r["val_band"] for r in bh], "--o", color=c_bi, lw=1.6, ms=4, alpha=0.75, label=f"Bidir Unseen-Band (best {min(r['val_band'] for r in bh):.3f})")
    ax.plot([r["step"] for r in ch], [r["val_album"] for r in ch], "-s", color=c_ca, lw=2.3, ms=5, label=f"Causal-AR Unseen-Album (best {min(r['val_album'] for r in ch):.3f})")
    ax.plot([r["step"] for r in ch], [r["val_band"] for r in ch], "--s", color=c_ca, lw=1.6, ms=4, alpha=0.75, label=f"Causal-AR Unseen-Band (best {min(r['val_band'] for r in ch):.3f})")
    ax.set_title("1. Narrow-Metal Val MSE (Note: Bidir=16.6s horizon, Causal=1-blk TF)")
    ax.set_xlabel("Training Step (batch=48, 34.2 hrs pure metal)")
    ax.set_ylabel("Stratified Velocity MSE (lower = better)")
    ax.legend(fontsize=8.2, loc="upper right", frameon=True)

    # Panel 2: Per-timestep LMMSE gain
    ax = axes[0, 1]
    t_keys = ["0.05", "0.20", "0.40", "0.60", "0.80", "0.90", "0.95"]
    ts = [float(k) for k in t_keys]
    bg = [results["bidir"]["per_t_audit"][k]["gain_alb_pct"] for k in t_keys]
    cg = [results["causal"]["per_t_audit"][k]["gain_alb_pct"] for k in t_keys]
    ax.axhline(0.0, color="#444444", lw=1.0, ls=":")
    ax.axvspan(0.75, 0.98, color="#fff3cd", alpha=0.55)
    ax.plot(ts, bg, "-o", color=c_bi, lw=2.4, ms=6, label="Bidir Outpaint (16.6s joint, Unseen Album)")
    ax.plot(ts, cg, "-s", color=c_ca, lw=2.4, ms=6, label="Causal-AR 640ms (1-blk TF, Unseen Album)")
    for x, yb, yc in zip(ts, bg, cg):
        ax.annotate(f"{yb:+.1f}%", (x, yb), textcoords="offset points", xytext=(0, 8 if yb >= yc else -14), ha="center", fontsize=8.2, color=c_bi, fontweight="bold")
        ax.annotate(f"{yc:+.1f}%", (x, yc), textcoords="offset points", xytext=(0, -14 if yc < yb else 8), ha="center", fontsize=8.2, color=c_ca, fontweight="bold")
    ax.set_title("2. Per-Timestep Gain Below Trivial LMMSE (%)")
    ax.set_xlabel("Flow Timestep t")
    ax.set_ylabel("MSE Gain Below LMMSE (%)")
    ax.legend(fontsize=8.5, loc="lower left", frameon=True)

    # Panel 3: Acoustic & Stereo Medians across 8 Metal Anchors
    ax = axes[1, 0]
    gt_m = results["oracle_gt"]["summary_median"]
    bm = results["bidir"]["summary_median"]
    cm = results["causal"]["summary_median"]
    specs = [
        ("SM_tail\n(dB)", "sm_tail", 1.0),
        ("Bloom\n(dB)", "bloom", 1.0),
        ("ValWid\n(dB)", "val_wid", 1.0),
        ("S/M_N\n(×10)", "sm_noise", 10.0),
        ("Anti%\n(%)", "anti_pct", 1.0),
        ("Seam\n(×10)", "chnk_j", 10.0),
    ]
    x = np.arange(len(specs))
    w = 0.15
    ser = [
        ("Studio GT", gt_m, "#555555"),
        ("Bidir Pure SDE", bm["cont_pure_sde25_cfg10"], "#6baed6"),
        ("Bidir HCFG1.25", bm["cont_hcfg125_sde25"], c_bi),
        ("Causal Pure SDE", cm["cont_pure_sde25_cfg10"], "#fdae6b"),
        ("Causal HCFG1.25", cm["cont_hcfg125_sde25"], c_ca),
    ]
    for i, (lbl, d, col) in enumerate(ser):
        vals = [d[k] * sc for _, k, sc in specs]
        ax.bar(x + (i - 2) * w, vals, width=w * 0.93, color=col, label=lbl, edgecolor="#222222", lw=0.5)
    ax.axhline(0.0, color="#222222", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels([s[0] for s in specs], fontsize=9)
    ax.set_title("3. Acoustic Continuity & Stereo Fidelity (8 Metal Anchors)")
    ax.legend(ncol=3, fontsize=8.0, loc="upper left", frameon=True)

    # Panel 4: Per-Track PulseAC across 8 Metal Anchors
    ax = axes[1, 1]
    gt_r = results["oracle_gt"]["per_track"]
    b_p = results["bidir"]["per_track"]["cont_pure_sde25_cfg10"]
    b_h = results["bidir"]["per_track"]["cont_hcfg125_sde25"]
    c_p = results["causal"]["per_track"]["cont_pure_sde25_cfg10"]
    c_h = results["causal"]["per_track"]["cont_hcfg125_sde25"]
    lbls = [r["slug"][3:].replace("alb_", "").replace("bnd_", "*")[:14] for r in gt_r]
    xt = np.arange(len(lbls)); bw = 0.16
    ax.bar(xt - 2*bw, [r["pulse_ac"] for r in gt_r], width=bw*0.92, color=c_gt, alpha=0.85, label=f"GT ({gt_m['pulse_ac']:.3f})")
    ax.bar(xt - 1*bw, [r["pulse_ac"] for r in b_p], width=bw*0.92, color="#6baed6", label=f"Bidir Pure ({bm['cont_pure_sde25_cfg10']['pulse_ac']:.3f})")
    ax.bar(xt + 0*bw, [r["pulse_ac"] for r in b_h], width=bw*0.92, color=c_bi, label=f"Bidir HCFG ({bm['cont_hcfg125_sde25']['pulse_ac']:.3f})")
    ax.bar(xt + 1*bw, [r["pulse_ac"] for r in c_p], width=bw*0.92, color="#fdae6b", label=f"Causal Pure ({cm['cont_pure_sde25_cfg10']['pulse_ac']:.3f})")
    ax.bar(xt + 2*bw, [r["pulse_ac"] for r in c_h], width=bw*0.92, color=c_ca, label=f"Causal HCFG ({cm['cont_hcfg125_sde25']['pulse_ac']:.3f})")
    ax.set_xticks(xt); ax.set_xticklabels(lbls, rotation=20, ha="right", fontsize=8.5)
    ax.set_title("4. Rhythmic Pulse Continuity (* = Unseen Band)")
    ax.set_ylabel("PulseAC (0.3–1.2 s onset autocorr)")
    ax.legend(ncol=2, fontsize=8.0, loc="upper right", frameon=True)

    fig.suptitle(
        "Narrow-Domain Metal Pilot (34.2 hrs, 12k Steps, Matched 99.5M ACE-Step 25 Hz DiTs)\n"
        "Full-Window Bidirectional Prefix-Outpainting vs 640 ms Two-Stream Block-Causal AR",
        fontsize=13, fontweight="bold", y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.945])
    fig.savefig(out_png, dpi=160)
    print(f"Saved head-to-head plot -> {out_png}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=32)
    args = ap.parse_args()

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    for sub in ("gt", "bidir", "causal"):
        (EVAL_DIR / "wavs" / sub).mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda")
    ck_b = torch.load(BIDIR_DIR / "best.pt", map_location=device, weights_only=False)
    ck_c = torch.load(CAUSAL_DIR / "best.pt", map_location=device, weights_only=False)
    stats = ck_b["stats"]
    z_mean_ch = np.array(stats["z_mean_ch"], dtype=np.float32)
    z_std_ch = np.array(stats["z_std_ch"], dtype=np.float32)
    a_mean = np.array(stats["a_mean"], dtype=np.float32)
    a_std = np.array(stats["a_std"], dtype=np.float32)

    val_pool = MetalLatentPool("val", z_mean_ch, z_std_ch, a_mean, a_std, device=None)
    val_zw, val_zr, val_a, val_rv, val_is_band = val_pool.build_fixed_val_set()
    anchors = select_8_metal_anchors(val_pool.tracks)
    print("8 Metal Anchors:", [(s, Path(t["rel"]).name[:34]) for s, t in anchors], flush=True)

    # Prepare the exact 8 windows (35% interior position)
    zw_list, zr_list, a_list, slugs, strata = [], [], [], [], []
    for slug, tr in anchors:
        ti = tr["track_idx"]
        s0, nf = tr["start_idx"], tr["n_frames"]
        w_rel = max(0, int((nf - WIN_FRAMES) * 0.35))
        cands = val_pool.active_ref_starts[ti]
        far = cands[(cands + REF_FRAMES + 160 <= w_rel) | (cands >= w_rel + WIN_FRAMES + 160)]
        r_rel = int(far[len(far) // 2]) if len(far) > 0 else int(cands[-1])
        wf = (val_pool.latents[s0 + w_rel : s0 + w_rel + WIN_FRAMES].astype(np.float32) - z_mean_ch[None, :]) / z_std_ch[None, :]
        rf = (val_pool.latents[s0 + r_rel : s0 + r_rel + REF_FRAMES].astype(np.float32) - z_mean_ch[None, :]) / z_std_ch[None, :]
        zw_list.append(wf.reshape(WIN_BLKS, TOKENS_PER_BLK, PATCH_DIM))
        zr_list.append(rf.reshape(REF_BLKS, TOKENS_PER_BLK, PATCH_DIM))
        a_list.append(val_pool.a_norm[ti])
        slugs.append(slug)
        strata.append(tr["val_stratum"])

    zw = torch.from_numpy(np.stack(zw_list)).to(device)
    zr = torch.from_numpy(np.stack(zr_list)).to(device)
    aa = torch.from_numpy(np.stack(a_list)).to(device)
    N = zw.shape[0]
    ones = torch.ones(N, device=device)
    zeros = torch.zeros(N, device=device)

    configs = [
        ("cont_pure_ode_cfg10", PREFIX_EVAL_BLKS, False, False, 1.0, False, 0.0),
        ("cont_pure_sde25_cfg10", PREFIX_EVAL_BLKS, False, False, 1.0, False, 0.25),
        ("cont_hcfg125_ode", PREFIX_EVAL_BLKS, False, True, 1.25, True, 0.0),
        ("cont_hcfg125_sde25", PREFIX_EVAL_BLKS, False, True, 1.25, True, 0.25),
        ("cont_hcfg150_sde25", PREFIX_EVAL_BLKS, False, True, 1.50, True, 0.25),
        ("cold_sde25_cfg20", 0, True, True, 2.0, False, 0.25),
    ]

    lat_out: dict[str, dict[str, torch.Tensor]] = {"bidir": {}, "causal": {}}
    audits: dict[str, Any] = {}

    for arch, ck, cls, sampler in [
        ("bidir", ck_b, AceStepBidirMetalDiT, sample_bidir_metal),
        ("causal", ck_c, AceStepCausalMetalDiT, sample_causal_metal),
    ]:
        model = cls(**ck["model_cfg"]).to(device).eval()
        model.load_state_dict(ck["ema_state_dict"], strict=True)
        print(f"\n=== Loaded {arch.upper()} best.pt (step {ck['step']}) ===", flush=True)
        audits[arch] = per_t_audit_model(arch, model, val_zw, val_zr, val_a, val_is_band, device)
        for tv, d in audits[arch].items():
            print(f"  t={tv} | alb={d['val_album']:.4f} ({d['gain_alb_pct']:+5.1f}%) | bnd={d['val_band']:.4f} ({d['gain_bnd_pct']:+5.1f}%)", flush=True)

        for name, pref_k, use_ref, use_a, cfg, drop_h, eta in configs:
            t0 = time.perf_counter()
            zp = zw[:, :pref_k] if pref_k > 0 else None
            zg = sampler(
                model, zp, WIN_BLKS, zr,
                ones if use_ref else zeros, aa, ones if use_a else zeros,
                steps=args.steps, cfg_scale=cfg, cfg_drop_hist=drop_h, sde_eta=eta, seed=42,
            )
            lat_out[arch][name] = zg.cpu()
            print(f"  [{arch:6s}] {name:22s} in {time.perf_counter()-t0:5.2f}s | std={zg[:, pref_k:].std():.3f} (gt={zw[:, pref_k:].std():.3f})", flush=True)
        del model
        torch.cuda.empty_cache()

    vae = AutoencoderOobleck.from_pretrained("ACE-Music/Ace-Step1.5", subfolder="vae").to(device, dtype=torch.float32).eval()
    keys = [
        "sm_tail", "bloom", "mod_voc", "mod_air", "fill_pct", "crest_db",
        "c_pres", "c_air", "val_wid", "iacc_jump", "sfm_s", "sm_noise", "anti_pct", "chnk_j",
        "tonality", "pulse_ac",
    ]

    gt_rows = []
    for i in range(N):
        wav_gt = decode_ace(vae, zw[i].cpu(), z_mean_ch, z_std_ch)
        sf.write(EVAL_DIR / "wavs" / "gt" / f"{slugs[i]}__gt.wav", wav_gt.T, SR)
        sl = wav_gt[:, PREFIX_EVAL_BLKS * BLK_SAMPLES :]
        m = measure_audio_metrics(sl); m["chnk_j"] = measure_blk_seam(sl)
        gt_rows.append({"slug": slugs[i], "stratum": strata[i], **m, **measure_musicality(sl)})

    gt_med = {k: float(np.median([r[k] for r in gt_rows])) for k in keys}
    results: dict[str, Any] = {
        "oracle_gt": {"summary_median": gt_med, "per_track": gt_rows},
        "bidir": {"ckpt_step": ck_b["step"], "per_t_audit": audits["bidir"], "summary_median": {}, "per_track": {}},
        "causal": {"ckpt_step": ck_c["step"], "per_t_audit": audits["causal"], "summary_median": {}, "per_track": {}},
    }

    for arch in ("bidir", "causal"):
        for name, pref_k, *_ in configs:
            rows = []
            for i in range(N):
                wav_g = decode_ace(vae, lat_out[arch][name][i], z_mean_ch, z_std_ch)
                if name in ("cont_pure_ode_cfg10", "cont_pure_sde25_cfg10", "cont_hcfg125_sde25", "cont_hcfg150_sde25", "cold_sde25_cfg20"):
                    sf.write(EVAL_DIR / "wavs" / arch / f"{slugs[i]}__{name}.wav", wav_g.T, SR)
                sl = wav_g[:, pref_k * BLK_SAMPLES :] if pref_k > 0 else wav_g
                m = measure_audio_metrics(sl); m["chnk_j"] = measure_blk_seam(sl)
                rows.append({"slug": slugs[i], "stratum": strata[i], **m, **measure_musicality(sl)})
            results[arch]["per_track"][name] = rows
            results[arch]["summary_median"][name] = {k: float(np.median([r[k] for r in rows])) for k in keys}

    print("\n=== NARROW-METAL HEAD-TO-HEAD SUMMARY (MEDIAN ACROSS 8 METAL ANCHORS) ===")
    print(f"{'Arch / Mode':29s} | {'SMtl':>5s} {'Blm':>5s} | {'ModV':>4s} {'ModA':>4s} {'Fill%':>5s} {'Crst':>4s} | {'cPrs':>4s} {'cAir':>4s} | {'ValW':>5s} {'IACCj':>5s} | {'S/MN':>4s} {'Anti%':>5s} {'Seam':>5s} | {'Tonal':>5s} {'Pulse':>5s}")
    print("-" * 141)
    def _pr(lbl: str, d: dict[str, float]) -> None:
        print(
            f"{lbl:29s} | {d['sm_tail']:+5.1f} {d['bloom']:+5.2f} | "
            f"{d['mod_voc']:4.2f} {d['mod_air']:4.2f} {d['fill_pct']:5.1f} {d['crest_db']:4.1f} | "
            f"{d['c_pres']:4.2f} {d['c_air']:4.2f} | {d['val_wid']:+5.2f} {d['iacc_jump']:5.3f} | "
            f"{d['sm_noise']:4.2f} {d['anti_pct']:5.1f} {d['chnk_j']:5.2f} | "
            f"{d['tonality']:5.3f} {d['pulse_ac']:5.3f}"
        )
    _pr("oracle_gt", gt_med)
    for arch in ("bidir", "causal"):
        print("-" * 141)
        for name, *_ in configs:
            _pr(f"{arch}:{name}", results[arch]["summary_median"][name])

    out_json = EVAL_DIR / "metal_head2head_metrics.json"
    out_json.write_text(json.dumps(results, indent=2))
    plot_head2head(results, EVAL_DIR / "bidir_vs_causal_metal.png")
    print(f"\nSaved metrics -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
