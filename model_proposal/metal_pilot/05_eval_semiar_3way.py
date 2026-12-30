"""Unified 3-Way Evaluation, WAV Export & 4-Panel Comparison Plot for the Controlled
Block-Size Ablation on Expanded Narrow-Domain Metal (30.72 s window, 5.12 s prefix -> 25.60 s cont):
  - b064: 0.64 s Causal baseline (8 tok/blk, 40 AR steps)
  - b256: 2.56 s Semi-AR ~1-2 bars (32 tok/blk, 10 steps)
  - b512: 5.12 s Semi-AR ~4-bar hypermeasure (64 tok/blk, 5 steps)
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
from metal_common import HOP, PATCH_DIM, PATCH_FRAMES, SR, VAE_DIM

_sp_t = importlib.util.spec_from_file_location("train_semiar", Path(__file__).resolve().parent / "04_train_semiar_metal.py")
_ts = importlib.util.module_from_spec(_sp_t)
_sp_t.loader.exec_module(_ts)
SemiARMetalFlowDiT = _ts.SemiARMetalFlowDiT
MetalPool30s = _ts.MetalPool30s
CACHE_V2_DIR = _ts.CACHE_V2_DIR
RUNS_ROOT = _ts.RUNS_ROOT
WIN_TOKENS = _ts.WIN_TOKENS
WIN_FRAMES = _ts.WIN_FRAMES
PREFIX_EVAL_TOKENS = _ts.PREFIX_EVAL_TOKENS
REF_FRAMES = _ts.REF_FRAMES

_sp_ev1 = importlib.util.spec_from_file_location(
    "eval_base_v1", Path("/home/daniel/Projects/codec_bench/model_proposal/base_pilot/03_eval_base_dit.py")
)
_ev1 = importlib.util.module_from_spec(_sp_ev1)
_sp_ev1.loader.exec_module(_ev1)
measure_audio_metrics = _ev1.measure_audio_metrics

EVAL_DIR = RUNS_ROOT / "eval_semiar"
PREFIX_SAMPLES = PREFIX_EVAL_TOKENS * PATCH_FRAMES * HOP  # 5.120 s = 245,760 samples


@torch.no_grad()
def sample_semiar(
    model: SemiARMetalFlowDiT,
    z_prefix: torch.Tensor | None,
    n_total_blks: int,
    z_ref: torch.Tensor,
    ref_mask: torch.Tensor,
    a_target: torch.Tensor,
    a_mask: torch.Tensor,
    pos_cue: torch.Tensor,
    pos_mask: torch.Tensor,
    steps: int = 32,
    cfg_scale: float = 1.0,
    cfg_drop_hist: bool = False,
    sde_eta: float = 0.0,
    seed: int = 42,
) -> torch.Tensor:
    device = z_ref.device
    dev_type = device.type
    B = z_ref.shape[0]
    S = model.tok_per_blk
    gen = torch.Generator(device=device).manual_seed(seed)

    with torch.amp.autocast(dev_type, enabled=(dev_type == "cuda"), dtype=torch.bfloat16):
        ref_ctx_c = model.encode_ref(z_ref, ref_mask)
        ref_ctx_u = model.encode_ref(z_ref, torch.zeros_like(ref_mask))

    if z_prefix is not None:
        z_gen = z_prefix.clone()
        start_b = z_prefix.shape[1]
    else:
        z_gen = torch.empty((B, 0, S, PATCH_DIM), device=device, dtype=torch.float32)
        start_b = 0

    ts = torch.linspace(0.0, 1.0, steps + 1, device=device)
    zeros = torch.zeros_like(ref_mask)
    max_hist_blks = (WIN_TOKENS // S) - 1

    for _ in range(start_b, n_total_blks):
        hist = z_gen[:, -max_hist_blks:] if z_gen.shape[1] > 0 else z_gen
        H = hist.shape[1]
        x = torch.randn((B, 1, S, PATCH_DIM), generator=gen, device=device, dtype=torch.float32)
        t_hist = torch.ones((B, H), device=device, dtype=torch.float32)

        for si in range(steps):
            t0, t1 = float(ts[si]), float(ts[si + 1])
            dt = t1 - t0
            t_cur = torch.full((B, 1), t0, device=device, dtype=torch.float32)
            t_all = torch.cat([t_hist, t_cur], dim=1) if H > 0 else t_cur
            x_all = torch.cat([hist, x], dim=1) if H > 0 else x

            with torch.amp.autocast(dev_type, enabled=(dev_type == "cuda"), dtype=torch.bfloat16):
                v_c = model.forward_infer(
                    x_all, t_all, z_ref, ref_mask, a_target, a_mask, pos_cue, pos_mask, drop_hist=False, ref_ctx=ref_ctx_c
                )[:, -1:].float()
                if cfg_scale > 1.0 + 1e-5:
                    if cfg_drop_hist:
                        v_u = model.forward_infer(
                            x, t_cur, z_ref, zeros, a_target, zeros, pos_cue, zeros, drop_hist=True, ref_ctx=ref_ctx_u
                        )[:, -1:].float()
                    else:
                        v_u = model.forward_infer(
                            x_all, t_all, z_ref, zeros, a_target, zeros, pos_cue, zeros, drop_hist=False, ref_ctx=ref_ctx_u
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


def measure_blk_seam(wav_2xT: np.ndarray, blk_samples: int, sr: int = SR) -> float:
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


def measure_musicality_and_sustain(wav_2xT: np.ndarray, sr: int = SR) -> dict[str, float]:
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
    # Tail energy retention: RMS(last 5s) - RMS(first 5s of continuation) in dB (detects accidental premature endings!)
    seg = min(5 * sr, len(m) // 3)
    e_start = 20.0 * np.log10(float(np.sqrt(np.mean(m[:seg] ** 2) + 1e-12)))
    e_end = 20.0 * np.log10(float(np.sqrt(np.mean(m[-seg:] ** 2) + 1e-12)))
    return {"tonality": tonality, "pulse_ac": pulse, "end_drop_db": float(e_end - e_start)}


def select_8_metal_anchors(val_tracks: list[dict[str, Any]]) -> list[tuple[str, dict[str, Any]]]:
    wanted = [
        ("01_alb_metallica_72seasons", lambda t: "72 seasons" in t["rel"].lower()),
        ("02_alb_metallica_lux_aeterna", lambda t: "lux" in t["rel"].lower() and "metallica" in t["artist"].lower()),
        ("03_alb_megadeth_well_be_back", lambda t: "be back" in t["rel"].lower() and "megadeth" in t["artist"].lower()),
        ("04_alb_trivium_in_waves", lambda t: "210 - trivium - in waves" in t["rel"].lower()),
        ("05_alb_gloryhammer_legends", lambda t: "hootsforce" in t["rel"].lower() or ("legends from beyond" in t["rel"].lower() and "02" in Path(t["rel"]).name)),
        ("06_bnd_ghost", lambda t: t["rel"].lower() == "ghost.flac"),
        ("07_bnd_killswitch", lambda t: t["rel"].lower() == "killswitch.flac"),
        ("08_bnd_the_sword", lambda t: "the sword" in t["artist"].lower()),
    ]
    picked, used = [], set()
    for slug, pred in wanted:
        for tr in val_tracks:
            if tr["track_idx"] not in used and pred(tr):
                picked.append((slug, tr))
                used.add(tr["track_idx"])
                break
    return picked


def per_t_audit_semiar(
    model: SemiARMetalFlowDiT,
    val_zw: torch.Tensor,
    val_zr: torch.Tensor,
    val_a: torch.Tensor,
    val_p: torch.Tensor,
    val_is_band: torch.Tensor,
    device: torch.device,
) -> dict[str, Any]:
    pref_blks = PREFIX_EVAL_TOKENS // model.tok_per_blk
    bnd_idx = torch.where(val_is_band)[0]
    alb_idx = torch.where(~val_is_band)[0][: max(0, 64 - len(bnd_idx))]
    sel = torch.cat([alb_idx, bnd_idx], dim=0)
    zw = val_zw[sel].to(device); zr = val_zr[sel].to(device); aa = val_a[sel].to(device); pp = val_p[sel].to(device)
    is_b = val_is_band[sel].to(device)
    B, W_blk = zw.shape[:2]
    ones = torch.ones(B, device=device); zeros = torch.zeros(B, device=device)
    tc = torch.ones((B, W_blk), device=device); df = torch.zeros(B, device=device, dtype=torch.bool)
    gen = torch.Generator(device=device).manual_seed(99)
    eps = torch.randn(zw.shape, generator=gen, device=device)
    vs = zw - eps

    out = {}
    for tv in [0.05, 0.20, 0.40, 0.60, 0.80, 0.90, 0.95]:
        tn = torch.full((B, W_blk), tv, device=device)
        xn = (1.0 - tv) * eps + tv * zw
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            vp = model.forward_teacher(zw, tc, xn, tn, zr, zeros, aa, zeros, pp, ones, drop_hist=df).float()
        per_b = ((vp[:, pref_blks:] - vs[:, pref_blks:]) ** 2).mean(dim=(1, 2, 3))
        lmmse = 1.0 / (tv * tv + (1.0 - tv) ** 2)
        m_alb = float(per_b[~is_b].mean().item())
        m_bnd = float(per_b[is_b].mean().item())
        out[f"{tv:.2f}"] = {
            "val_album": m_alb,
            "val_band": m_bnd,
            "lmmse": lmmse,
            "gain_alb_pct": 100.0 * (lmmse - m_alb) / lmmse,
            "gain_bnd_pct": 100.0 * (lmmse - m_bnd) / lmmse,
        }
    return out


def plot_3way(results: dict[str, Any], runs: list[tuple[str, str, str]], out_png: Path) -> None:
    plt.rcParams.update({
        "font.size": 10, "axes.titlesize": 11.2, "axes.titleweight": "bold",
        "axes.grid": True, "grid.alpha": 0.28, "axes.spines.top": False, "axes.spines.right": False,
    })
    fig, axes = plt.subplots(2, 2, figsize=(16.5, 10.5), dpi=160)
    cols = {"b064": "#d95f02", "b256": "#1b9e77", "b512": "#1f77b4"}
    mk = {"b064": "s", "b256": "o", "b512": "^"}

    # Panel 1: Val trajectories (Unseen Album vs Unseen Band)
    ax = axes[0, 0]
    for key, rdir, lbl in runs:
        h = json.loads((RUNS_ROOT / rdir / "train_history.json").read_text())
        ax.plot([r["step"] for r in h], [r["val_album"] for r in h], f"-{mk[key]}", color=cols[key], lw=2.3, ms=5,
                label=f"{lbl} Alb (best {min(r['val_album'] for r in h):.3f})")
        ax.plot([r["step"] for r in h], [r["val_band"] for r in h], f"--{mk[key]}", color=cols[key], lw=1.4, ms=3.5, alpha=0.72,
                label=f"{lbl} Band (best {min(r['val_band'] for r in h):.3f})")
    ax.set_title("1. Expanded Metal (43h) Val MSE: 0.64s vs 2.56s vs 5.12s")
    ax.set_xlabel("Training Step (batch=32 x 30.72s = 16.4 min audio/step)")
    ax.set_ylabel("Stratified Velocity MSE (lower = better)")
    ax.legend(fontsize=7.8, ncol=2, loc="upper right", frameon=True)

    # Panel 2: Per-timestep LMMSE gain
    ax = axes[0, 1]
    t_keys = ["0.05", "0.20", "0.40", "0.60", "0.80", "0.90", "0.95"]
    ts = [float(k) for k in t_keys]
    ax.axhline(0.0, color="#444", lw=1.0, ls=":")
    ax.axvspan(0.75, 0.98, color="#fff3cd", alpha=0.55)
    for key, _, lbl in runs:
        gs = [results[key]["per_t_audit"][k]["gain_alb_pct"] for k in t_keys]
        ax.plot(ts, gs, f"-{mk[key]}", color=cols[key], lw=2.3, ms=5.8, label=f"{lbl} (t40={gs[2]:+.1f}%, t80={gs[4]:+.1f}%, t90={gs[5]:+.1f}%)")
    ax.set_title("2. Per-Timestep Gain Below Trivial LMMSE (Unseen Albums)")
    ax.set_xlabel("Flow Timestep t")
    ax.set_ylabel("MSE Gain Below LMMSE (%)")
    ax.legend(fontsize=8.3, loc="lower left", frameon=True)

    # Panel 3: Acoustics & Stereo Fidelity (HCFG 1.50 SDE vs Pure SDE vs GT)
    ax = axes[1, 0]
    gt_m = results["oracle_gt"]["summary_median"]
    specs = [
        ("SM_tail\n(dB)", "sm_tail", 1.0),
        ("Bloom\n(dB)", "bloom", 1.0),
        ("ValWid\n(dB)", "val_wid", 1.0),
        ("ModA\n(×10)", "mod_air", 10.0),
        ("S/M_N\n(×10)", "sm_noise", 10.0),
        ("Seam\n(×10)", "chnk_j", 10.0),
    ]
    x = np.arange(len(specs)); w = 0.19
    ser = [("Studio GT", gt_m, "#555555")] + [
        (f"{lbl} HCFG1.5", results[k]["summary_median"]["cont_hcfg150_sde25"], cols[k]) for k, _, lbl in runs
    ]
    for i, (lbl, d, col) in enumerate(ser):
        ax.bar(x + (i - 1.5) * w, [d[k] * sc for _, k, sc in specs], width=w * 0.92, color=col, label=lbl, edgecolor="#222", lw=0.5)
    ax.axhline(0.0, color="#222", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels([s[0] for s in specs], fontsize=9)
    ax.set_title("3. Studio Acoustics, Dynamics & Block-Boundary Seams (8 Anchors)")
    ax.legend(ncol=2, fontsize=8.3, loc="upper left", frameon=True)

    # Panel 4: Per-Track PulseAC + Tail Energy Retention
    ax = axes[1, 1]
    gt_r = results["oracle_gt"]["per_track"]
    lbls = [r["slug"][3:].replace("alb_", "").replace("bnd_", "*")[:13] for r in gt_r]
    xt = np.arange(len(lbls)); bw = 0.19
    ax.bar(xt - 1.5 * bw, [r["pulse_ac"] for r in gt_r], width=bw * 0.92, color="#555555", alpha=0.85, label=f"GT ({gt_m['pulse_ac']:.3f})")
    for idx, (k, _, lbl) in enumerate(runs):
        rows = results[k]["per_track"]["cont_hcfg150_sde25"]
        med_p = results[k]["summary_median"]["cont_hcfg150_sde25"]["pulse_ac"]
        med_d = results[k]["summary_median"]["cont_hcfg150_sde25"]["end_drop_db"]
        ax.bar(xt + (idx - 0.5) * bw, [r["pulse_ac"] for r in rows], width=bw * 0.92, color=cols[k],
               label=f"{lbl} (Pulse {med_p:.3f}, EndΔ {med_d:+.1f} dB)")
    ax.set_xticks(xt); ax.set_xticklabels(lbls, rotation=20, ha="right", fontsize=8.5)
    ax.set_title("4. Per-Track PulseAC & 25.6 s Energy Sustain (* = Unseen Band)")
    ax.set_ylabel("PulseAC (0.3–1.2 s onset autocorr)")
    ax.legend(fontsize=8.0, loc="upper right", frameon=True)

    fig.suptitle(
        "Controlled 3-Way Block-Size Ablation on Expanded Studio Metal (30.72 s Window, 5.12 s Prefix -> 25.60 s Continuation)\n"
        "Matched 101.9M Semi-AR Flow-DiT + Song-Position Cue: 0.64 s Causal vs 2.56 s (1–2 Bar) vs 5.12 s (4-Bar Hypermeasure)",
        fontsize=12.8, fontweight="bold", y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.945])
    fig.savefig(out_png, dpi=160)
    print(f"Saved 3-way comparison figure -> {out_png}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=32)
    args = ap.parse_args()

    runs = [
        ("b064", "semiar_064s", "0.64s Causal"),
        ("b256", "semiar_256s", "2.56s (1-2 bar)"),
        ("b512", "semiar_512s", "5.12s (4-bar)"),
    ]
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    for sub in ("gt", "b064", "b256", "b512"):
        (EVAL_DIR / "wavs" / sub).mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda")
    stats = json.loads((CACHE_V2_DIR / "cache_stats.json").read_text())
    z_mean_ch = np.array(stats["z_mean_ch"], dtype=np.float32)
    z_std_ch = np.array(stats["z_std_ch"], dtype=np.float32)
    a_mean = np.array(stats["a_mean"], dtype=np.float32)
    a_std = np.array(stats["a_std"], dtype=np.float32)

    # Load anchors (use tok_per_blk=8 just to inspect tracks & build frame arrays once)
    base_pool = MetalPool30s(CACHE_V2_DIR, "val", z_mean_ch, z_std_ch, a_mean, a_std, tok_per_blk=8, device=None)
    anchors = select_8_metal_anchors(base_pool.tracks)
    print("8 Metal Anchors (30.72 s windows, 5.12 s prefix -> 25.60 s cont):", [(s, Path(t["rel"]).name[:30]) for s, t in anchors], flush=True)

    wf_list, rf_list, a_list, p_list, slugs, strata = [], [], [], [], [], []
    for slug, tr in anchors:
        ti = tr["track_idx"]
        s0, nf = tr["start_idx"], tr["n_frames"]
        w_rel = max(0, int((nf - WIN_FRAMES) * 0.35))
        cands = base_pool.active_ref_starts[ti]
        far = cands[(cands + REF_FRAMES + 160 <= w_rel) | (cands >= w_rel + WIN_FRAMES + 160)]
        r_rel = int(far[len(far) // 2]) if len(far) > 0 else int(cands[-1])
        wf = (base_pool.latents[s0 + w_rel : s0 + w_rel + WIN_FRAMES].astype(np.float32) - z_mean_ch[None, :]) / z_std_ch[None, :]
        rf = (base_pool.latents[s0 + r_rel : s0 + r_rel + REF_FRAMES].astype(np.float32) - z_mean_ch[None, :]) / z_std_ch[None, :]
        wf_list.append(wf)
        rf_list.append(rf.reshape(6, 8, PATCH_DIM))
        a_list.append(base_pool.a_norm[ti])
        p_list.append(MetalPool30s.compute_pos_cue(w_rel, nf))
        slugs.append(slug)
        strata.append(tr["val_stratum"])

    wf_arr = np.stack(wf_list)  # (8, 768, 64)
    zr = torch.from_numpy(np.stack(rf_list)).to(device)
    aa = torch.from_numpy(np.stack(a_list)).to(device)
    pp = torch.from_numpy(np.array(p_list, dtype=np.float32)).to(device)
    N = len(anchors)
    ones = torch.ones(N, device=device)
    zeros = torch.zeros(N, device=device)

    configs = [
        ("cont_pure_sde25_cfg10", True, False, False, 1.0, False, 0.25),
        ("cont_hcfg125_sde25", True, False, True, 1.25, True, 0.25),
        ("cont_hcfg150_sde25", True, False, True, 1.50, True, 0.25),
        ("cont_hcfg150_ode", True, False, True, 1.50, True, 0.0),
        ("cold_sde25_cfg20", False, True, True, 2.0, False, 0.25),
    ]

    lat_out: dict[str, dict[str, torch.Tensor]] = {}
    audits: dict[str, Any] = {}
    ck_steps: dict[str, int] = {}
    gen_times: dict[str, dict[str, float]] = {}

    for key, rdir, lbl in runs:
        ck = torch.load(RUNS_ROOT / rdir / "best.pt", map_location=device, weights_only=False)
        S = int(ck["tok_per_blk"])
        W_blk = WIN_TOKENS // S
        P_blk = PREFIX_EVAL_TOKENS // S
        ck_steps[key] = int(ck["step"])

        model = SemiARMetalFlowDiT(**ck["model_cfg"]).to(device).eval()
        model.load_state_dict(ck["ema_state_dict"], strict=True)
        print(f"\n=== Loaded {lbl} ({rdir}/best.pt @ step {ck['step']}, blk={ck['blk_sec']:.2f}s) ===", flush=True)

        vpool = MetalPool30s(CACHE_V2_DIR, "val", z_mean_ch, z_std_ch, a_mean, a_std, tok_per_blk=S, device=None)
        v_zw, v_zr, v_a, v_p, _, v_bnd = vpool.build_fixed_val_set()
        audits[key] = per_t_audit_semiar(model, v_zw, v_zr, v_a, v_p, v_bnd, device)
        for tv, d in audits[key].items():
            print(f"  t={tv} | alb={d['val_album']:.4f} ({d['gain_alb_pct']:+5.1f}%) | bnd={d['val_band']:.4f} ({d['gain_bnd_pct']:+5.1f}%)", flush=True)

        zw = torch.from_numpy(wf_arr.reshape(N, W_blk, S, PATCH_DIM)).to(device)
        lat_out[key] = {}
        gen_times[key] = {}
        for name, use_pref, use_ref, use_a, cfg, drop_h, eta in configs:
            t0 = time.perf_counter()
            zp = zw[:, :P_blk] if use_pref else None
            zg = sample_semiar(
                model, zp, W_blk, zr,
                ones if use_ref else zeros, aa, ones if use_a else zeros, pp, ones,
                steps=args.steps, cfg_scale=cfg, cfg_drop_hist=drop_h, sde_eta=eta, seed=42,
            )
            dt = time.perf_counter() - t0
            gen_times[key][name] = round(dt, 2)
            lat_out[key][name] = zg.cpu()
            tail = zg[:, P_blk:] if use_pref else zg
            gt_tail = zw[:, P_blk:] if use_pref else zw
            print(f"  [{key}] {name:22s} in {dt:5.2f}s | std={tail.std():.3f} (gt={gt_tail.std():.3f})", flush=True)

        del model
        torch.cuda.empty_cache()

    vae = AutoencoderOobleck.from_pretrained("ACE-Music/Ace-Step1.5", subfolder="vae").to(device, dtype=torch.float32).eval()
    keys = [
        "sm_tail", "bloom", "mod_voc", "mod_air", "fill_pct", "crest_db",
        "c_pres", "c_air", "val_wid", "iacc_jump", "sfm_s", "sm_noise", "anti_pct", "chnk_j",
        "tonality", "pulse_ac", "end_drop_db",
    ]

    gt_rows = []
    zw_gt_flat = torch.from_numpy(wf_arr)
    for i in range(N):
        wav_gt = decode_ace(vae, zw_gt_flat[i], z_mean_ch, z_std_ch)
        sf.write(EVAL_DIR / "wavs" / "gt" / f"{slugs[i]}__gt.wav", wav_gt.T, SR)
        sl = wav_gt[:, PREFIX_SAMPLES:]
        m = measure_audio_metrics(sl)
        m["chnk_j"] = measure_blk_seam(sl, 8 * PATCH_FRAMES * HOP)
        gt_rows.append({"slug": slugs[i], "stratum": strata[i], **m, **measure_musicality_and_sustain(sl)})

    gt_med = {k: float(np.median([r[k] for r in gt_rows])) for k in keys}
    results: dict[str, Any] = {"oracle_gt": {"summary_median": gt_med, "per_track": gt_rows}}

    blk_s_map = {"b064": 8 * PATCH_FRAMES * HOP, "b256": 32 * PATCH_FRAMES * HOP, "b512": 64 * PATCH_FRAMES * HOP}
    for key, rdir, lbl in runs:
        results[key] = {
            "run_dir": rdir, "label": lbl, "ckpt_step": ck_steps[key],
            "gen_times_s": gen_times[key], "per_t_audit": audits[key],
            "summary_median": {}, "per_track": {},
        }
        for name, use_pref, *_ in configs:
            rows = []
            for i in range(N):
                wav_g = decode_ace(vae, lat_out[key][name][i], z_mean_ch, z_std_ch)
                sf.write(EVAL_DIR / "wavs" / key / f"{slugs[i]}__{name}.wav", wav_g.T, SR)
                sl = wav_g[:, PREFIX_SAMPLES:] if use_pref else wav_g
                m = measure_audio_metrics(sl)
                m["chnk_j"] = measure_blk_seam(sl, blk_s_map[key])
                rows.append({"slug": slugs[i], "stratum": strata[i], **m, **measure_musicality_and_sustain(sl)})
            results[key]["per_track"][name] = rows
            results[key]["summary_median"][name] = {k: float(np.median([r[k] for r in rows])) for k in keys}

    print("\n=== 3-WAY SEMI-AR BLOCK-SIZE SUMMARY (MEDIAN ACROSS 8 METAL ANCHORS, 25.6 s CONT) ===")
    print(f"{'Model / Mode':29s} | {'Time':>5s} | {'SMtl':>5s} {'Blm':>5s} | {'ModV':>4s} {'ModA':>4s} {'Fill%':>5s} {'Crst':>4s} | {'cPrs':>4s} {'cAir':>4s} | {'ValW':>5s} {'S/MN':>4s} {'Anti%':>5s} {'Seam':>4s} | {'Tonal':>5s} {'Pulse':>5s} {'EndΔ':>5s}")
    print("-" * 150)
    def _pr(lbl: str, dt_s: str, d: dict[str, float]) -> None:
        print(
            f"{lbl:29s} | {dt_s:>5s} | {d['sm_tail']:+5.1f} {d['bloom']:+5.2f} | "
            f"{d['mod_voc']:4.2f} {d['mod_air']:4.2f} {d['fill_pct']:5.1f} {d['crest_db']:4.1f} | "
            f"{d['c_pres']:4.2f} {d['c_air']:4.2f} | {d['val_wid']:+5.2f} {d['sm_noise']:4.2f} {d['anti_pct']:5.1f} {d['chnk_j']:4.2f} | "
            f"{d['tonality']:5.3f} {d['pulse_ac']:5.3f} {d['end_drop_db']:+5.1f}"
        )
    _pr("oracle_gt", "—", gt_med)
    for key, _, lbl in runs:
        print("-" * 150)
        for name, *_ in configs:
            _pr(f"{key}:{name}", f"{gen_times[key][name]:.1f}s", results[key]["summary_median"][name])

    out_json = EVAL_DIR / "semiar_3way_metrics.json"
    out_json.write_text(json.dumps(results, indent=2))
    plot_3way(results, runs, EVAL_DIR / "semiar_3way_comparison.png")
    print(f"\nSaved metrics -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
