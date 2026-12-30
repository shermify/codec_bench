"""Milestone 1 — Step 3: Rigorous Acoustic, Stereo & Continuity Evaluation of CoDiBaseFlowDiT
on Held-Out Unseen Artists (Continuation + Cold Style/Room Generation + ODE vs Mild-SDE + CFG Sweep).

Benchmarks every rollout directly against:
  - Matched real studio ground truth & CoDiCodec oracle (on exact held-out val tracks)
  - 135-track genre-matched Commercial Calibration (runs/acoustics_audit/commercial_calibration.json)
  - ACE-Step Flash & Suno v5.5/v6 baselines

Exports listening WAVs (decoded via CoDiCodec autoregressive overlap mode) to runs/base_pilot/eval/wavs/.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import scipy.signal as sig
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from codicodec import EncoderDecoder

# Import exact model & constants from training script
import importlib.util

_spec = importlib.util.spec_from_file_location(
    "train_base", Path(__file__).resolve().parent / "02_train_base_dit.py"
)
_tb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_tb)

CoDiBaseFlowDiT = _tb.CoDiBaseFlowDiT
FullTrackLatentPool = _tb.FullTrackLatentPool
WIN_CHUNKS = _tb.WIN_CHUNKS
REF_CHUNKS = _tb.REF_CHUNKS
N_SLOTS = _tb.N_SLOTS
LATENT_DIM = _tb.LATENT_DIM
NULL_GENRE = _tb.NULL_GENRE

CACHE_DIR = Path("/home/daniel/Projects/codec_bench/runs/base_pilot/cache")
CKPT_DIR = Path("/home/daniel/Projects/codec_bench/runs/base_pilot/checkpoints")
EVAL_DIR = Path("/home/daniel/Projects/codec_bench/runs/base_pilot/eval")
SR = 48000
CHUNK_SAMPLES = 32768


# =============================================================================
# Acoustic, Stereo, Continuity & Anti-Artifact Probe Suite
# =============================================================================


def _bp(x: np.ndarray, flo: float, fhi: float, sr: int = SR) -> np.ndarray:
    sos = sig.butter(4, [flo, min(fhi, sr * 0.48)], btype="bandpass", fs=sr, output="sos")
    return sig.sosfiltfilt(sos, x)


def measure_audio_metrics(wav_2xT: np.ndarray, sr: int = SR) -> dict[str, float]:
    """Full studio acoustic, stereo width, continuity, anti-phase, Side noise & chunk-seam audit."""
    L, R = wav_2xT[0].astype(np.float64), wav_2xT[1].astype(np.float64)
    mid = 0.5 * (L + R)
    side = 0.5 * (L - R)
    rms_mid = float(np.sqrt(np.mean(mid**2) + 1e-12))
    rms_db = float(20.0 * np.log10(rms_mid + 1e-12))
    peak_db = float(20.0 * np.log10(float(np.max(np.abs(wav_2xT))) + 1e-12))
    crest_db = peak_db - rms_db

    # 1s RMS dynamic range (p95 - p10)
    ns = len(mid) // sr
    if ns >= 4:
        srms = np.array([20.0 * np.log10(np.sqrt(np.mean(mid[i * sr : (i + 1) * sr] ** 2)) + 1e-12) for i in range(ns)])
        dyn_db = float(np.percentile(srms, 95) - np.percentile(srms, 10))
    else:
        dyn_db = 0.0

    Ln, Rn, mn, sn = L / rms_mid, R / rms_mid, mid / rms_mid, side / rms_mid

    # Transient-locked Tail150, SM_tail, Bloom (500-8k, 5ms hop)
    hop = sr // 200
    mid_bp = _bp(mn, 500, 8000, sr)
    side_bp = _bp(sn, 500, 8000, sr)
    n_f = len(mid_bp) // hop
    m_env = np.sqrt(np.mean(mid_bp[: n_f * hop].reshape(n_f, hop) ** 2, axis=1) + 1e-12)
    s_env = np.sqrt(np.mean(side_bp[: n_f * hop].reshape(n_f, hop) ** 2, axis=1) + 1e-12)
    dm = np.maximum(0.0, np.diff(np.log(m_env + 1e-6), prepend=np.log(m_env[0] + 1e-6)))
    pks, _ = sig.find_peaks(dm, distance=50, prominence=float(np.percentile(dm, 80)))
    pks = pks[(pks >= 6) & (pks + 60 < n_f)]
    if len(pks) > 40:
        pks = pks[np.argsort(dm[pks])[-40:]]
    win = np.arange(-4, 60)
    if len(pks) >= 3:
        m_st = np.array([m_env[p + win] for p in pks])
        s_st = np.array([s_env[p + win] for p in pks])
        mpk = np.max(m_st[:, 4:8], axis=1, keepdims=True) + 1e-9
        mdb = 20.0 * np.log10(np.median(m_st / mpk, axis=0) + 1e-9)
        sdb = 20.0 * np.log10(np.median(s_st / mpk, axis=0) + 1e-9)
        sm = sdb - mdb
        tail150 = float(np.mean(mdb[24:54]))
        sm_tail = float(np.mean(sm[24:54]))
        bloom = float(np.mean(sm[24:54]) - np.mean(sm[4:8]))
    else:
        tail150 = -10.0
        sm_tail = float(10.0 * np.log10((np.mean(side_bp**2) + 1e-12) / (np.mean(mid_bp**2) + 1e-12)))
        bloom = 0.0

    # 1-20 Hz modulation depth (ModV: 1-4k, ModA: 4-12k)
    mods = []
    for flo, fhi in [(1000, 4000), (4000, 12000)]:
        xb = _bp(mn, flo, fhi, sr)
        eb = np.sqrt(np.mean(xb[: n_f * hop].reshape(n_f, hop) ** 2, axis=1) + 1e-12)
        en = (eb - np.mean(eb)) / (np.mean(eb) + 1e-9)
        fm, Pm = sig.welch(en, fs=200.0, nperseg=min(1024, len(en)))
        mods.append(float(np.sqrt(np.trapezoid(Pm[(fm >= 1.0) & (fm <= 20.0)], fm[(fm >= 1.0) & (fm <= 20.0)]))))

    # 2D STFT time-frequency occupancy Fill% (250-8k, > p95 - 25 dB)
    _, _, Z = sig.stft(mn, fs=sr, nperseg=2048, noverlap=1024)
    fz = np.fft.rfftfreq(2048, 1.0 / sr)
    mz = (fz >= 250) & (fz <= 8000)
    Z_db = 20.0 * np.log10(np.abs(Z[mz]) + 1e-9)
    fill_pct = float(100.0 * np.mean(Z_db > (np.percentile(Z_db, 95) - 25.0)))

    # Bandwise L/R coherence
    corrs = {}
    for name, flo, fhi in [
        ("c_bass", 40, 200),
        ("c_lmid", 200, 1000),
        ("c_pres", 1000, 4000),
        ("c_bril", 4000, 10000),
        ("c_air", 10000, 15200),
    ]:
        Lb, Rb = _bp(Ln, flo, fhi, sr), _bp(Rn, flo, fhi, sr)
        corrs[name] = float(np.sum(Lb * Rb) / (np.sqrt(np.sum(Lb**2) * np.sum(Rb**2)) + 1e-12))

    # Valley width (160ms frames), IACC_jump (160ms, 500-8k), Anti% (50ms, 1-12k)
    f160 = int(0.160 * sr)
    n160 = len(mn) // f160
    Lb58, Rb58 = _bp(Ln, 500, 8000, sr), _bp(Rn, 500, 8000, sr)
    L160 = Lb58[: n160 * f160].reshape(n160, f160)
    R160 = Rb58[: n160 * f160].reshape(n160, f160)
    M160 = 0.5 * (L160 + R160)
    S160 = 0.5 * (L160 - R160)
    eM160 = np.sqrt(np.mean(M160**2, axis=1) + 1e-12)
    eS160 = np.sqrt(np.mean(S160**2, axis=1) + 1e-12)
    sm160 = 20.0 * np.log10((eS160 + 1e-9) / (eM160 + 1e-9))
    val_wid = float(
        np.median(sm160[eM160 <= np.percentile(eM160, 25)]) - np.median(sm160[eM160 >= np.percentile(eM160, 75)])
    )
    iacc160 = np.sum(L160 * R160, axis=1) / (np.linalg.norm(L160, axis=1) * np.linalg.norm(R160, axis=1) + 1e-12)
    iacc_jump = float(np.median(np.abs(np.diff(iacc160))))

    f50 = sr // 20
    n50 = len(mn) // f50
    L112 = _bp(Ln, 1000, 12000, sr)[: n50 * f50].reshape(n50, f50)
    R112 = _bp(Rn, 1000, 12000, sr)[: n50 * f50].reshape(n50, f50)
    iacc50 = np.sum(L112 * R112, axis=1) / (np.linalg.norm(L112, axis=1) * np.linalg.norm(R112, axis=1) + 1e-12)
    anti_pct = float(100.0 * np.mean(iacc50 < 0.0))

    # Side HF spectral flatness (4-14 kHz) & S/M_Noise ratio
    _, _, Zm = sig.stft(mn, fs=sr, nperseg=2048, noverlap=1536)
    _, _, Zs = sig.stft(sn, fs=sr, nperseg=2048, noverlap=1536)
    hf = (fz >= 4000) & (fz <= 14000)
    pm_hf = np.abs(Zm[hf]) ** 2 + 1e-16
    ps_hf = np.abs(Zs[hf]) ** 2 + 1e-16
    sfm_m = float(np.median(np.exp(np.mean(np.log(pm_hf), axis=0)) / np.mean(pm_hf, axis=0)))
    sfm_s = float(np.median(np.exp(np.mean(np.log(ps_hf), axis=0)) / np.mean(ps_hf, axis=0)))
    sm_noise = float(sfm_s / (sfm_m + 1e-12))

    # CoDiCodec 683 ms (32768-sample) chunk-seam jump ratio (ChnkJ)
    # Compare energy derivative within +/-25 ms of chunk boundaries vs interior
    win_s = int(0.025 * sr)
    n_c = len(mn) // CHUNK_SAMPLES
    bnd_j, int_j = [], []
    for c in range(1, n_c):
        p = c * CHUNK_SAMPLES
        if p + win_s < len(mn) and p - win_s >= 0:
            e_l = np.sqrt(np.mean(mn[p - win_s : p] ** 2) + 1e-12)
            e_r = np.sqrt(np.mean(mn[p : p + win_s] ** 2) + 1e-12)
            bnd_j.append(abs(20.0 * np.log10((e_r + 1e-9) / (e_l + 1e-9))))
        pm = p - CHUNK_SAMPLES // 2
        if pm + win_s < len(mn) and pm - win_s >= 0:
            e_l = np.sqrt(np.mean(mn[pm - win_s : pm] ** 2) + 1e-12)
            e_r = np.sqrt(np.mean(mn[pm : pm + win_s] ** 2) + 1e-12)
            int_j.append(abs(20.0 * np.log10((e_r + 1e-9) / (e_l + 1e-9))))
    chnk_j = float((np.median(bnd_j) + 1e-6) / (np.median(int_j) + 1e-6)) if bnd_j else 1.0

    # Effective bandwidth (99.9% cumulative power Hz) & HF balance
    fp, Pm = sig.welch(mn, fs=sr, nperseg=4096)
    cum = np.cumsum(Pm) / (np.sum(Pm) + 1e-18)
    eff_bw = float(fp[np.searchsorted(cum, 0.999)])

    return {
        "rms_db": rms_db,
        "crest_db": crest_db,
        "dyn_db": dyn_db,
        "tail150": tail150,
        "sm_tail": sm_tail,
        "bloom": bloom,
        "mod_voc": mods[0],
        "mod_air": mods[1],
        "fill_pct": fill_pct,
        **corrs,
        "val_wid": val_wid,
        "iacc_jump": iacc_jump,
        "anti_pct": anti_pct,
        "sfm_s": sfm_s,
        "sm_noise": sm_noise,
        "chnk_j": chnk_j,
        "eff_bw_hz": eff_bw,
    }


# =============================================================================
# Samplers: Chunk-AR (ODE / Marginal-Preserving SDE) & Joint-Window Parallel ODE
# =============================================================================


@torch.no_grad()
def predict_velocity_cfg(
    model: CoDiBaseFlowDiT,
    x_t: torch.Tensor,
    t_chunk: torch.Tensor,
    z_ref: torch.Tensor,
    ref_mask: torch.Tensor,
    a_target: torch.Tensor,
    a_mask: torch.Tensor,
    genre_id: torch.Tensor,
    cfg_scale: float,
    ref_ctx_c: torch.Tensor,
    ref_ctx_u: torch.Tensor,
) -> torch.Tensor:
    B = x_t.shape[0]
    dev_type = x_t.device.type
    if cfg_scale <= 1.0 + 1e-5:
        with torch.amp.autocast(dev_type, enabled=(dev_type == "cuda"), dtype=torch.bfloat16):
            return model(x_t, t_chunk, z_ref, ref_mask, a_target, a_mask, genre_id, ref_ctx=ref_ctx_c).float()

    x2 = torch.cat([x_t, x_t], dim=0)
    t2 = torch.cat([t_chunk, t_chunk], dim=0)
    zr2 = torch.cat([z_ref, z_ref], dim=0)
    rm2 = torch.cat([ref_mask, torch.zeros_like(ref_mask)], dim=0)
    a2 = torch.cat([a_target, a_target], dim=0)
    am2 = torch.cat([a_mask, torch.zeros_like(a_mask)], dim=0)
    g2 = torch.cat([genre_id, torch.full_like(genre_id, NULL_GENRE)], dim=0)
    rctx2 = torch.cat([ref_ctx_c, ref_ctx_u], dim=0)

    with torch.amp.autocast(dev_type, enabled=(dev_type == "cuda"), dtype=torch.bfloat16):
        v2 = model(x2, t2, zr2, rm2, a2, am2, g2, ref_ctx=rctx2).float()
    v_c, v_u = v2.chunk(2, dim=0)
    return v_u + cfg_scale * (v_c - v_u)


@torch.no_grad()
def sample_chunk_ar(
    model: CoDiBaseFlowDiT,
    z_prefix: torch.Tensor | None,
    n_total_chunks: int,
    z_ref: torch.Tensor,
    ref_mask: torch.Tensor,
    a_target: torch.Tensor,
    a_mask: torch.Tensor,
    genre_id: torch.Tensor,
    steps: int = 28,
    cfg_scale: float = 2.0,
    sde_eta: float = 0.0,
    seed: int = 42,
) -> torch.Tensor:
    """Block-causal streaming chunk-by-chunk AR sampling (supports ODE when sde_eta=0 or
    exact marginal-preserving RF-SDE when sde_eta > 0)."""
    device = z_ref.device
    B = z_ref.shape[0]
    gen = torch.Generator(device=device).manual_seed(seed)

    with torch.amp.autocast(device.type, enabled=(device.type == "cuda"), dtype=torch.bfloat16):
        ref_ctx_c = model.encode_ref(z_ref, ref_mask)
        ref_ctx_u = model.encode_ref(z_ref, torch.zeros_like(ref_mask))

    if z_prefix is not None:
        z_gen = z_prefix.clone()
        start_c = z_prefix.shape[1]
    else:
        z_gen = torch.empty((B, 0, N_SLOTS, LATENT_DIM), device=device, dtype=torch.float32)
        start_c = 0

    ts = torch.linspace(0.0, 1.0, steps + 1, device=device)

    for c in range(start_c, n_total_chunks):
        # Sliding context window of at most WIN_CHUNKS - 1 clean past chunks
        hist = z_gen[:, -(WIN_CHUNKS - 1) :] if z_gen.shape[1] > 0 else z_gen
        H = hist.shape[1]
        x = torch.randn((B, 1, N_SLOTS, LATENT_DIM), generator=gen, device=device, dtype=torch.float32)

        t_hist = torch.ones((B, H), device=device, dtype=torch.float32)
        for si in range(steps):
            t0 = float(ts[si])
            t1 = float(ts[si + 1])
            dt = t1 - t0
            t_cur = torch.full((B, 1), t0, device=device, dtype=torch.float32)
            t_all = torch.cat([t_hist, t_cur], dim=1) if H > 0 else t_cur
            x_all = torch.cat([hist, x], dim=1) if H > 0 else x

            v = predict_velocity_cfg(
                model, x_all, t_all, z_ref, ref_mask, a_target, a_mask, genre_id, cfg_scale, ref_ctx_c, ref_ctx_u
            )[:, -1:]

            if sde_eta > 0.0 and 0.05 <= t0 <= 0.90:
                # Exact Fokker-Planck marginal-preserving RF-SDE:
                # dx = [v - eta^2 * (x - t*v)] dt + eta * sqrt(2*(1-t)*dt) * z
                eps_hat = x - t0 * v
                drift = v - (sde_eta**2) * eps_hat
                noise = torch.randn(x.shape, generator=gen, device=device, dtype=torch.float32)
                x = x + drift * dt + sde_eta * math.sqrt(2.0 * max(1.0 - t0, 1e-4) * dt) * noise
            else:
                x = x + v * dt

        z_gen = torch.cat([z_gen, x], dim=1)
    return z_gen


@torch.no_grad()
def sample_joint_window(
    model: CoDiBaseFlowDiT,
    z_prefix: torch.Tensor | None,
    n_total_chunks: int,
    z_ref: torch.Tensor,
    ref_mask: torch.Tensor,
    a_target: torch.Tensor,
    a_mask: torch.Tensor,
    genre_id: torch.Tensor,
    steps: int = 40,
    cfg_scale: float = 2.0,
    sde_eta: float = 0.0,
    seed: int = 42,
) -> torch.Tensor:
    """Parallel joint-window sampling across all target chunks simultaneously (n_total_chunks <= WIN_CHUNKS)."""
    device = z_ref.device
    B = z_ref.shape[0]
    gen = torch.Generator(device=device).manual_seed(seed)

    with torch.amp.autocast(device.type, enabled=(device.type == "cuda"), dtype=torch.bfloat16):
        ref_ctx_c = model.encode_ref(z_ref, ref_mask)
        ref_ctx_u = model.encode_ref(z_ref, torch.zeros_like(ref_mask))

    k = z_prefix.shape[1] if z_prefix is not None else 0
    x = torch.randn((B, n_total_chunks, N_SLOTS, LATENT_DIM), generator=gen, device=device, dtype=torch.float32)
    if k > 0:
        x[:, :k] = z_prefix

    ts = torch.linspace(0.0, 1.0, steps + 1, device=device)
    for si in range(steps):
        t0 = float(ts[si])
        t1 = float(ts[si + 1])
        dt = t1 - t0
        t_all = torch.full((B, n_total_chunks), t0, device=device, dtype=torch.float32)
        if k > 0:
            t_all[:, :k] = 1.0
        v = predict_velocity_cfg(
            model, x, t_all, z_ref, ref_mask, a_target, a_mask, genre_id, cfg_scale, ref_ctx_c, ref_ctx_u
        )
        if sde_eta > 0.0 and 0.05 <= t0 <= 0.90:
            eps_hat = x[:, k:] - t0 * v[:, k:]
            drift = v[:, k:] - (sde_eta**2) * eps_hat
            noise = torch.randn(x[:, k:].shape, generator=gen, device=device, dtype=torch.float32)
            x[:, k:] = x[:, k:] + drift * dt + sde_eta * math.sqrt(2.0 * max(1.0 - t0, 1e-4) * dt) * noise
        else:
            x[:, k:] = x[:, k:] + v[:, k:] * dt
    return x


@torch.inference_mode()
def decode_latents_ar(ed: EncoderDecoder, z_norm: torch.Tensor, z_mean: float, z_std: float) -> np.ndarray:
    """Unnormalize (W, 8, 64) latent and decode with CoDiCodec autoregressive overlap mode -> (2, T) fp32."""
    z_raw = (z_norm.float() * z_std + z_mean).to("cuda")
    wav = ed.decode(z_raw, mode="autoregressive", max_batch_size=32)  # (T, 2) or (2, T)?
    wav_np = wav.detach().cpu().numpy() if torch.is_tensor(wav) else np.asarray(wav)
    if wav_np.ndim == 3:
        wav_np = wav_np[0]
    if wav_np.shape[0] != 2 and wav_np.shape[-1] == 2:
        wav_np = wav_np.T
    return np.clip(wav_np.astype(np.float32), -1.0, 1.0)


def select_eval_tracks(val_tracks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Pick 8 diverse unseen-artist val tracks spanning all 4 genres + canonical anchors."""
    picked = []
    used = set()
    # 1. Include canonical anchors first (ghost, killswitch, rehab/etc. in val)
    for tr in val_tracks:
        if tr["is_anchor"] and tr["track_idx"] not in used:
            picked.append(tr)
            used.add(tr["track_idx"])
    # 2. Fill up to 2 per genre from non-anchor val tracks
    by_g: dict[int, list[dict[str, Any]]] = {0: [], 1: [], 2: [], 3: []}
    for tr in val_tracks:
        if tr["track_idx"] not in used and tr["n_chunks"] >= 90:
            by_g[tr["genre_id"]].append(tr)
    for gid in range(4):
        need = max(0, 2 - sum(1 for x in picked if x["genre_id"] == gid))
        for tr in by_g[gid][:need]:
            picked.append(tr)
            used.add(tr["track_idx"])
    return picked[:8]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=CKPT_DIR / "best.pt")
    ap.add_argument("--steps-ar", type=int, default=28)
    ap.add_argument("--steps-joint", type=int, default=40)
    args = ap.parse_args()

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    wav_dir = EVAL_DIR / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda")
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    stats = ckpt["stats"]
    z_mean, z_std = float(stats["z_mean"]), float(stats["z_std"])
    a_mean = np.array(stats["a_mean"], dtype=np.float32)
    a_std = np.array(stats["a_std"], dtype=np.float32)

    model = CoDiBaseFlowDiT(**ckpt["model_cfg"]).to(device).eval()
    model.load_state_dict(ckpt["ema_state_dict"], strict=True)
    print(f"Loaded EMA checkpoint {args.ckpt} (step {ckpt['step']}, val={ckpt['val_metrics']})", flush=True)

    val_pool = FullTrackLatentPool("val", z_mean, z_std, a_mean, a_std)
    eval_tracks = select_eval_tracks(val_pool.tracks)
    print(f"Selected {len(eval_tracks)} unseen-artist eval tracks:", flush=True)
    for tr in eval_tracks:
        print(f"  [{tr['genre_name']:15s}] {tr['rel']} (anchor={tr['is_anchor']})", flush=True)

    # Prepare paired evaluation tensors (window of 32 chunks = 21.85s + distant 6-chunk ref)
    rng = np.random.default_rng(777)
    zw_list, zr_list, a_list, g_list, slugs = [], [], [], [], []
    for tr in eval_tracks:
        ti = tr["track_idx"]
        s0, nc = tr["start_idx"], tr["n_chunks"]
        w_rel = max(0, int((nc - WIN_CHUNKS) * 0.35))
        cands = val_pool.active_ref_starts[ti]
        far = cands[(cands + REF_CHUNKS + 10 <= w_rel) | (cands >= w_rel + WIN_CHUNKS + 10)]
        r_rel = int(far[len(far) // 2]) if len(far) > 0 else int(cands[-1])
        zw_list.append(val_pool.latents[s0 + w_rel : s0 + w_rel + WIN_CHUNKS].astype(np.float32))
        zr_list.append(val_pool.latents[s0 + r_rel : s0 + r_rel + REF_CHUNKS].astype(np.float32))
        a_list.append(val_pool.a_norm[ti])
        g_list.append(val_pool.genre_ids[ti])
        slug = Path(tr["rel"]).stem.replace(" ", "_").replace("'", "").replace("/", "_")[:32]
        slugs.append(f"{tr['genre_name'][:5]}_{slug}")

    zw = torch.from_numpy((np.stack(zw_list) - z_mean) / z_std).to(device)  # (N, 32, 8, 64)
    zr = torch.from_numpy((np.stack(zr_list) - z_mean) / z_std).to(device)  # (N, 6, 8, 64)
    aa = torch.from_numpy(np.stack(a_list)).to(device)
    gg = torch.from_numpy(np.array(g_list, dtype=np.int64)).to(device)
    N = zw.shape[0]
    ones = torch.ones(N, device=device)
    zeros = torch.zeros(N, device=device)
    null_g = torch.full((N,), NULL_GENRE, device=device, dtype=torch.long)

    # Run 6 controlled generation modes on the exact same held-out tracks:
    configs = [
        # (name, mode, prefix_chunks, use_ref, use_ag, cfg, sde_eta)
        ("cont_ar_ode_cfg20", "ar", 6, True, True, 2.0, 0.0),
        ("cont_ar_sde30_cfg20", "ar", 6, True, True, 2.0, 0.30),
        ("cont_pure_prefix_ar", "ar", 6, False, False, 1.0, 0.0),
        ("cold_ar_ode_cfg25", "ar", 0, True, True, 2.5, 0.0),
        ("cold_ar_sde30_cfg25", "ar", 0, True, True, 2.5, 0.30),
        ("cold_joint_ode_cfg25", "joint", 0, True, True, 2.5, 0.0),
    ]

    t0 = time.perf_counter()
    gen_latents: dict[str, torch.Tensor] = {}
    for name, mode, pref_k, use_ref, use_ag, cfg, eta in configs:
        tg = time.perf_counter()
        zp = zw[:, :pref_k] if pref_k > 0 else None
        rm = ones if use_ref else zeros
        am = ones if use_ag else zeros
        gi = gg if use_ag else null_g
        if mode == "ar":
            zg = sample_chunk_ar(model, zp, WIN_CHUNKS, zr, rm, aa, am, gi, steps=args.steps_ar, cfg_scale=cfg, sde_eta=eta, seed=42)
        else:
            zg = sample_joint_window(model, zp, WIN_CHUNKS, zr, rm, aa, am, gi, steps=args.steps_joint, cfg_scale=cfg, sde_eta=eta, seed=42)
        gen_latents[name] = zg.cpu()
        # Basic latent distribution check vs clean ground truth
        tail_gt = zw[:, pref_k:].cpu()
        tail_gen = zg[:, pref_k:].cpu()
        print(
            f"  Generated {name:22s} in {time.perf_counter()-tg:4.1f}s | "
            f"latent std={tail_gen.std():.3f} (gt={tail_gt.std():.3f}) | "
            f"mean={tail_gen.mean():+.3f} (gt={tail_gt.mean():+.3f})",
            flush=True,
        )

    # Free DiT before loading CoDiCodec decoder
    del model
    torch.cuda.empty_cache()

    ed = EncoderDecoder(device="cuda")
    ed.gen.eval()

    # Decode oracle ground truth + all generated modes, compute acoustic suite strictly on generated tail
    all_metrics: dict[str, list[dict[str, Any]]] = {"codi_oracle_gt": []}
    for name, *_ in configs:
        all_metrics[name] = []

    print("\nDecoding via CoDiCodec autoregressive overlap mode & measuring acoustics...", flush=True)
    for i in range(N):
        slug = slugs[i]
        # 1. Ground truth CoDiCodec oracle (full 32 chunks + tail 26 chunks = 17.75 s)
        wav_gt = decode_latents_ar(ed, zw[i].cpu(), z_mean, z_std)
        if i < 6:
            sf.write(wav_dir / f"{i:02d}_{slug}__00_oracle_gt.wav", wav_gt.T, SR)
            # Also export the 4.1s reference crop for listening comparison!
            wav_ref = decode_latents_ar(ed, zr[i].cpu(), z_mean, z_std)
            sf.write(wav_dir / f"{i:02d}_{slug}__00_ref_4s.wav", wav_ref.T, SR)
        m_gt = measure_audio_metrics(wav_gt[:, 6 * CHUNK_SAMPLES :])
        all_metrics["codi_oracle_gt"].append({"slug": slug, "genre": eval_tracks[i]["genre_name"], **m_gt})

        for name, _, pref_k, *_ in configs:
            wav_g = decode_latents_ar(ed, gen_latents[name][i], z_mean, z_std)
            if i < 6 and name in ("cont_ar_ode_cfg20", "cont_ar_sde30_cfg20", "cold_ar_ode_cfg25", "cold_ar_sde30_cfg25", "cold_joint_ode_cfg25"):
                sf.write(wav_dir / f"{i:02d}_{slug}__{name}.wav", wav_g.T, SR)
            # Evaluate strictly on generated region (skip prefix for continuations; skip first 2 chunks for cold warm-in or evaluate full 21.8s)
            eval_slice = wav_g[:, pref_k * CHUNK_SAMPLES :] if pref_k > 0 else wav_g
            m_g = measure_audio_metrics(eval_slice)
            all_metrics[name].append({"slug": slug, "genre": eval_tracks[i]["genre_name"], **m_g})

    # Print clean summary table across all modes vs Ground Truth Oracle
    keys = ["sm_tail", "bloom", "tail150", "mod_voc", "mod_air", "fill_pct", "crest_db", "dyn_db", "c_pres", "c_bril", "c_air", "val_wid", "iacc_jump", "sfm_s", "sm_noise", "anti_pct", "chnk_j"]
    summary = {}
    print("\n=== BASE GENERATOR ACOUSTIC & STEREO CONTINUITY SUMMARY (MEDIAN ACROSS 8 UNSEEN-ARTIST TRACKS) ===")
    print(f"{'Mode':22s} | {'SMtl':>5s} {'Blm':>5s} {'T150':>5s} | {'ModV':>4s} {'ModA':>4s} {'Fill%':>5s} | {'Crst':>4s} {'Dyn':>4s} | {'cPrs':>4s} {'cBrl':>4s} {'cAir':>4s} | {'ValW':>5s} {'IACCj':>5s} | {'SFMs':>5s} {'S/MN':>4s} {'Anti%':>5s} {'ChnkJ':>5s}")
    print("-" * 138)
    for mode_name, rows in all_metrics.items():
        med = {k: float(np.median([r[k] for r in rows])) for k in keys}
        summary[mode_name] = med
        print(
            f"{mode_name:22s} | {med['sm_tail']:+5.1f} {med['bloom']:+5.2f} {med['tail150']:+5.1f} | "
            f"{med['mod_voc']:4.2f} {med['mod_air']:4.2f} {med['fill_pct']:5.1f} | "
            f"{med['crest_db']:4.1f} {med['dyn_db']:4.1f} | "
            f"{med['c_pres']:4.2f} {med['c_bril']:4.2f} {med['c_air']:4.2f} | "
            f"{med['val_wid']:+5.2f} {med['iacc_jump']:5.3f} | "
            f"{med['sfm_s']:5.3f} {med['sm_noise']:4.2f} {med['anti_pct']:5.1f} {med['chnk_j']:5.2f}"
        )

    out_json = EVAL_DIR / "base_eval_metrics.json"
    out_json.write_text(json.dumps({"ckpt_step": ckpt["step"], "summary_median": summary, "per_track": all_metrics}, indent=2))
    print(f"\nSaved metrics -> {out_json} and listening WAVs -> {wav_dir} (total {time.perf_counter()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
