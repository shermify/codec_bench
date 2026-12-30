"""Step 4 of CoDiCodec Refiner Pilot: Rigorous hands-on evaluation across:
  Suite A: Held-out clean studio anchors (Identity / Anti-Neutral-Basin / Edge-Preservation test)
  Suite B: Held-out unseen studio tracks degraded with `flash_like` and `muddy_narrow` (Recovery test + ODE vs SDE)
  Suite C: Real OOD generative tracks (ACE-Step Flash Metal/Country & Suno v5.5/v6 WAVs) across
           style profiles (`natural`, `wide_boost`, `clarity`) and variation levels (`subtle`, `normal`, `high`).
Exports A/B listening WAVs, full JSON metrics, and a summary report.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any

import librosa
import numpy as np
import scipy.signal as sig
import soundfile as sf
import torch

sys.path.insert(0, str(Path("/home/daniel/Projects/codec_bench/model_proposal/refiner_pilot")))
from codicodec import EncoderDecoder

import importlib

_m2 = importlib.import_module("02_build_refiner_cache")
_m3 = importlib.import_module("03_train_refiner")

SR = _m2.SR
CROP_SAMPLES = _m2.CROP_SAMPLES
N_CHUNKS = _m2.N_CHUNKS
ACOUSTIC_KEYS = _m2.ACOUSTIC_KEYS
compute_9d_acoustics = _m2.compute_9d_acoustics
load_crop_48k = _m2.load_crop_48k
degrade_waveform = _m2.degrade_waveform
CoDiCodecRefinerDiT = _m3.CoDiCodecRefinerDiT

CACHE_DIR = Path("/home/daniel/Projects/codec_bench/runs/refiner_pilot/cache")
CKPT_PATH = Path("/home/daniel/Projects/codec_bench/runs/refiner_pilot/checkpoints/refiner_best.pt")
EVAL_DIR = Path("/home/daniel/Projects/codec_bench/runs/refiner_pilot/eval")


# =============================================================================
# Refiner ODE & SDE Sampling
# =============================================================================


@torch.inference_mode()
def sample_refiner(
    model: CoDiCodecRefinerDiT,
    z_in_raw: torch.Tensor,  # (B, T, 8, 64) unnormalized
    z_mean: float,
    z_std: float,
    a_target_norm: torch.Tensor | None,  # (B, 9) or None for natural mode
    t_start: float = 0.35,
    n_steps: int = 24,
    w_prof: float = 1.5,
    sampler: str = "ode",  # "ode" (midpoint/Euler) or "sde" (mild stochasticity)
    sde_eta: float = 0.25,
    seed: int = 42,
) -> torch.Tensor:
    device = z_in_raw.device
    B = z_in_raw.shape[0]
    z_in = (z_in_raw.float() - z_mean) / z_std
    gen = torch.Generator(device=device).manual_seed(seed)
    eps = torch.randn(z_in.shape, generator=gen, device=device, dtype=torch.float32)

    x = (1.0 - t_start) * eps + t_start * z_in
    ts = torch.linspace(t_start, 1.0, n_steps + 1, device=device, dtype=torch.float32)
    ones = torch.ones(B, device=device, dtype=torch.float32)
    zeros = torch.zeros(B, device=device, dtype=torch.float32)
    use_prof = a_target_norm is not None and w_prof > 0.0
    a_in = a_target_norm.to(device, dtype=torch.float32) if a_target_norm is not None else torch.zeros((B, 9), device=device)

    def _vel(x_cur: torch.Tensor, t_scalar: torch.Tensor) -> torch.Tensor:
        t_vec = t_scalar.expand(B)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if use_prof and abs(w_prof - 1.0) > 1e-4:
                v_nat = model(x_cur, z_in, t_vec, a_in, zeros, ones).float()
                v_prf = model(x_cur, z_in, t_vec, a_in, ones, ones).float()
                return v_nat + w_prof * (v_prf - v_nat)
            elif use_prof:
                return model(x_cur, z_in, t_vec, a_in, ones, ones).float()
            else:
                return model(x_cur, z_in, t_vec, a_in, zeros, ones).float()

    for i in range(n_steps):
        t0 = ts[i]
        t1 = ts[i + 1]
        dt = t1 - t0
        if sampler == "ode":
            # 2nd-order midpoint ODE
            v0 = _vel(x, t0)
            x_mid = x + 0.5 * dt * v0
            v_mid = _vel(x_mid, t0 + 0.5 * dt)
            x = x + dt * v_mid
        elif sampler == "sde":
            # Marginal-preserving Rectified Flow SDE (adds calibrated diffusion noise in mid-steps, clean final steps)
            v0 = _vel(x, t0)
            if i < n_steps - 3 and float(t0) > 0.05 and float(t0) < 0.94:
                # For x_t = (1-t)e + t*x1, score s(x_t,t) = (t*v - x_t) / (1-t) -> drift = v + 0.5*g^2*s
                g_t = sde_eta * math.sqrt(max(1e-4, float((1.0 - t0) / max(float(t0), 0.1))))
                score = (t0 * v0 - x) / max(1e-3, float(1.0 - t0))
                drift = v0 + 0.5 * (g_t**2) * score
                noise = torch.randn(x.shape, generator=gen, device=device, dtype=torch.float32)
                x = x + dt * drift + g_t * math.sqrt(float(dt)) * noise
            else:
                x = x + dt * v0
        else:
            raise ValueError(f"Unknown sampler: {sampler}")

    return x * z_std + z_mean


import math


def make_profile_target(a_in: np.ndarray, profile: str) -> np.ndarray:
    """Build target 9D acoustic profile relative to input a_in (prevents neutral-basin flattening)."""
    # Order: [sm_tail, bloom, mod_voc, mod_air, fill_pct, crest_db, c_pres, c_bril, c_air]
    a = a_in.astype(np.float32).copy()
    if profile == "wide_boost":
        # Widen room/mids & boost bloom + tighten dry MTF gaps if choppy
        a[0] = min(-3.2, a[0] + 3.5)       # sm_tail wider by +3.5 dB
        a[1] = min(4.8, a[1] + 1.2)        # stronger stereo bloom
        a[2] = max(0.19, a[2] - 0.06)      # smoother/glued ModV
        a[3] = max(0.28, a[3] - 0.10)      # smoother/glued ModA
        a[4] = min(97.0, a[4] + 8.0)       # fuller bed
        a[5] = max(11.5, min(a[5], 14.5))  # studio glued crest
        a[6] = max(0.38, a[6] - 0.18)      # wider c_pres
        a[7] = max(0.42, a[7] - 0.16)      # wider c_bril
        a[8] = max(0.52, a[8] - 0.16)      # wider c_air
    elif profile == "clarity":
        # Moderate mid stereo opening, cleaner haze/punch, disciplined HF air (flounder-like)
        a[0] = min(-4.0, a[0] + 2.0)
        a[1] = min(4.5, a[1] + 0.6)
        a[5] = max(12.0, min(15.5, a[5] - 1.5 if a[5] > 16.5 else a[5] + 0.5))
        a[6] = max(0.44, a[6] - 0.10)
        a[7] = max(0.48, a[7] - 0.08)
        a[8] = min(0.75, max(0.55, a[8] - 0.05))
    return a


# =============================================================================
# Waveform Fidelity + Acoustic Metrics
# =============================================================================


def _bp(x: np.ndarray, flo: float, fhi: float, sr: int = SR) -> np.ndarray:
    sos = sig.butter(4, [flo, min(fhi, sr * 0.48)], btype="bandpass", fs=sr, output="sos")
    return sig.sosfiltfilt(sos, x)


def compute_full_acoustics(wav: np.ndarray) -> dict[str, float]:
    """Compute 9D acoustics + ValWid + IACC_jump on [2, T] 48 kHz audio."""
    a9 = compute_9d_acoustics(wav)
    d = {k: float(v) for k, v in zip(ACOUSTIC_KEYS, a9)}
    L, R = wav[0], wav[1]
    f160 = int(SR * 0.16)
    n160 = len(L) // f160
    L3 = _bp(L, 300, 4000)[: n160 * f160].reshape(n160, f160)
    R3 = _bp(R, 300, 4000)[: n160 * f160].reshape(n160, f160)
    M3 = 0.5 * (L3 + R3)
    S3 = 0.5 * (L3 - R3)
    em = np.mean(M3**2, axis=1) + 1e-12
    es = np.mean(S3**2, axis=1) + 1e-12
    sm160 = 10.0 * np.log10(es / em)
    etot = em + es
    p80, p40, p15 = np.percentile(etot, [80, 40, 15])
    vm = (etot >= p15) & (etot <= p40)
    pm = etot >= p80
    d["val_wid"] = float(np.median(sm160[vm]) - np.median(sm160[pm])) if (vm.any() and pm.any()) else 0.0

    max_lag = 48
    iaccs = []
    nfft = 1 << int(np.ceil(np.log2(2 * f160)))
    for i in range(n160):
        if etot[i] < p15:
            continue
        li, ri = L3[i], R3[i]
        denom = float(np.sqrt(np.sum(li**2) * np.sum(ri**2)) + 1e-12)
        cc = np.fft.irfft(np.fft.rfft(li, nfft) * np.conj(np.fft.rfft(ri, nfft)), nfft)
        lags = np.concatenate([cc[-max_lag:], cc[: max_lag + 1]])
        iaccs.append(float(np.max(np.abs(lags)) / denom))
    d["iacc_jump"] = float(np.median(np.abs(np.diff(iaccs)))) if len(iaccs) >= 4 else 0.0
    return d


def compute_fidelity(ref: np.ndarray, est: np.ndarray) -> dict[str, float]:
    """MR-STFT, Mel-L1, Chroma cosine, Onset corr, Transient sharpness ratio on [2, T] 48 kHz."""
    n = min(ref.shape[-1], est.shape[-1])
    ref, est = ref[:, :n], est[:, :n]
    # Multi-resolution STFT loss (spectral convergence + log mag L1, matching codec_bench)
    mr_vals = []
    for n_fft in (512, 1024, 2048):
        hop = n_fft // 4
        win = np.hanning(n_fft).astype(np.float32)
        for ch in range(2):
            _, _, Zr = sig.stft(ref[ch], fs=SR, window=win, nperseg=n_fft, noverlap=n_fft - hop)
            _, _, Ze = sig.stft(est[ch], fs=SR, window=win, nperseg=n_fft, noverlap=n_fft - hop)
            mr, me = np.abs(Zr), np.abs(Ze)
            sc = np.linalg.norm(mr - me) / (np.linalg.norm(mr) + 1e-8)
            lm = np.mean(np.abs(np.log(mr + 1e-5) - np.log(me + 1e-5)))
            mr_vals.append(float(sc + lm))
    mr_stft = float(np.mean(mr_vals))

    # Mono 22.05 kHz Mel-L1, Chroma, Onset
    rm = librosa.resample(0.5 * (ref[0] + ref[1]), orig_sr=SR, target_sr=22050)
    em = librosa.resample(0.5 * (est[0] + est[1]), orig_sr=SR, target_sr=22050)
    Sr = librosa.feature.melspectrogram(y=rm, sr=22050, n_fft=2048, hop_length=512, n_mels=128)
    Se = librosa.feature.melspectrogram(y=em, sr=22050, n_fft=2048, hop_length=512, n_mels=128)
    mel_l1 = float(np.mean(np.abs(10 * np.log10(Sr + 1e-8) - 10 * np.log10(Se + 1e-8))))
    cr = librosa.feature.chroma_stft(y=rm, sr=22050, n_fft=2048, hop_length=512)
    ce = librosa.feature.chroma_stft(y=em, sr=22050, n_fft=2048, hop_length=512)
    num = np.sum(cr * ce, axis=0)
    den = np.linalg.norm(cr, axis=0) * np.linalg.norm(ce, axis=0) + 1e-8
    chroma_cos = float(np.mean(num / den))
    or_ = librosa.onset.onset_strength(y=rm, sr=22050, hop_length=512)
    oe_ = librosa.onset.onset_strength(y=em, sr=22050, hop_length=512)
    onset_r = float(np.corrcoef(or_, oe_)[0, 1]) if (np.std(or_) > 1e-6 and np.std(oe_) > 1e-6) else 0.0
    trans_ratio = float((np.percentile(oe_, 95) + 1e-6) / (np.percentile(or_, 95) + 1e-6))
    return {
        "mr_stft": mr_stft,
        "mel_l1_db": mel_l1,
        "chroma_cos": chroma_cos,
        "onset_r": onset_r,
        "trans_ratio": trans_ratio,
    }


@torch.inference_mode()
def decode_codi(ed: EncoderDecoder, z: torch.Tensor) -> np.ndarray:
    """Decode [T, 8, 64] CoDiCodec latent -> [2, CROP_SAMPLES] float32 stereo."""
    w = ed.decode(z.float(), mode="parallel", max_batch_size=32)
    if isinstance(w, torch.Tensor):
        w = w.detach().cpu().numpy()
    if w.shape[0] != 2 and w.shape[1] == 2:
        w = w.T
    return w[:, :CROP_SAMPLES].astype(np.float32)


def main() -> None:
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    audio_out = EVAL_DIR / "audio"
    audio_out.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(CKPT_PATH, map_location="cuda", weights_only=False)
    stats = ckpt["stats"]
    z_mean = float(stats["z_mean"])
    z_std = float(stats["z_std"])
    a_mean = np.array(stats["a_mean"], dtype=np.float32)
    a_std = np.array(stats["a_std"], dtype=np.float32)

    model = CoDiCodecRefinerDiT(**ckpt["cfg"]).to("cuda").eval()
    model.load_state_dict(ckpt["ema_state"])
    print(f"Loaded Refiner best checkpoint from step {ckpt['step']} (val_deg_prof={ckpt['val_metrics']['val_deg_prof_mse']:.4f})")

    ed = EncoderDecoder(device="cuda")
    ed.gen.eval()

    # Load val metadata & select 6 anchors + 6 diverse unseen non-anchor tracks (= 12 unseen val tracks)
    val_meta = json.loads((CACHE_DIR / "val_meta.json").read_text())
    # Group by (rel, start_sec)
    unique_val = []
    seen = set()
    for m in val_meta:
        key = (m["rel"], m["start_sec"])
        if key not in seen:
            seen.add(key)
            unique_val.append(m)
    anchors = [m for m in unique_val if m["is_anchor"]]
    non_anchors = [m for m in unique_val if not m["is_anchor"]]
    # Pick 6 diverse non-anchors across collections
    picked_non = []
    used_col = set()
    for m in non_anchors:
        if m["collection"] not in used_col:
            picked_non.append(m)
            used_col.add(m["collection"])
    for m in non_anchors:
        if len(picked_non) >= 6:
            break
        if m not in picked_non:
            picked_non.append(m)
    eval_tracks = anchors + picked_non[:6]
    print(f"Evaluating Suites A & B on {len(eval_tracks)} unseen val tracks ({len(anchors)} canonical anchors + {len(picked_non[:6])} extra unseen artists)...")

    suite_a_rows: dict[str, list[dict[str, float]]] = {"codi_oracle": [], "ref_clean_subtle": [], "ref_clean_normal": []}
    suite_b_rows: dict[str, list[dict[str, float]]] = {}

    for ti, item in enumerate(eval_tracks):
        wav_clean = load_crop_48k(Path(item["path"]), item["start_sec"], CROP_SAMPLES)
        if wav_clean is None:
            continue
        slug = Path(item["rel"]).stem.replace(" ", "_").replace("'", "")[:30]
        a_clean = compute_9d_acoustics(wav_clean)
        a_clean_norm = torch.from_numpy((a_clean - a_mean) / a_std).unsqueeze(0).cuda()
        zc = ed.encode(wav_clean, max_batch_size=32, discrete=False).unsqueeze(0).cuda()  # (1, 30, 8, 64)

        # --- SUITE A: Clean Identity / Edge-Preservation ---
        w_codi = decode_codi(ed, zc[0])
        z_cs = sample_refiner(model, zc, z_mean, z_std, None, t_start=0.65, n_steps=20, w_prof=0.0, sampler="ode", seed=42)
        z_cn = sample_refiner(model, zc, z_mean, z_std, None, t_start=0.35, n_steps=24, w_prof=0.0, sampler="ode", seed=42)
        w_cs = decode_codi(ed, z_cs[0])
        w_cn = decode_codi(ed, z_cn[0])

        for tag, w_est in [("codi_oracle", w_codi), ("ref_clean_subtle", w_cs), ("ref_clean_normal", w_cn)]:
            row = {**compute_fidelity(wav_clean, w_est), **compute_full_acoustics(w_est)}
            row["d_sm_tail"] = row["sm_tail"] - float(a_clean[0])
            row["d_bloom"] = row["bloom"] - float(a_clean[1])
            row["d_mod_air"] = row["mod_air"] - float(a_clean[3])
            suite_a_rows[tag].append(row)

        if item["is_anchor"]:
            sf.write(audio_out / f"A_{slug}_0_clean.wav", wav_clean.T, SR)
            sf.write(audio_out / f"A_{slug}_1_codi_oracle.wav", w_codi.T, SR)
            sf.write(audio_out / f"A_{slug}_2_ref_clean_subtle.wav", w_cs.T, SR)

        # --- SUITE B: Degraded Recovery (flash_like & muddy_narrow) ---
        for preset in ("flash_like", "muddy_narrow"):
            rng = np.random.default_rng(7000 + ti)
            wav_deg = degrade_waveform(wav_clean, rng, preset=preset)
            a_deg = compute_9d_acoustics(wav_deg)
            zd = ed.encode(wav_deg, max_batch_size=32, discrete=False).unsqueeze(0).cuda()

            a_wide = make_profile_target(a_deg, "wide_boost")
            a_wide_norm = torch.from_numpy((a_wide - a_mean) / a_std).unsqueeze(0).cuda()

            variants = {
                f"{preset}|0_input_deg": wav_deg,
                f"{preset}|1_nat_subtle_ode": decode_codi(ed, sample_refiner(model, zd, z_mean, z_std, None, t_start=0.65, n_steps=20, w_prof=0.0, sampler="ode", seed=42)[0]),
                f"{preset}|2_nat_normal_ode": decode_codi(ed, sample_refiner(model, zd, z_mean, z_std, None, t_start=0.35, n_steps=24, w_prof=0.0, sampler="ode", seed=42)[0]),
                f"{preset}|3_nat_normal_sde": decode_codi(ed, sample_refiner(model, zd, z_mean, z_std, None, t_start=0.35, n_steps=24, w_prof=0.0, sampler="sde", sde_eta=0.22, seed=42)[0]),
                f"{preset}|4_nat_high_ode": decode_codi(ed, sample_refiner(model, zd, z_mean, z_std, None, t_start=0.0, n_steps=28, w_prof=0.0, sampler="ode", seed=42)[0]),
                f"{preset}|5_wide_normal_ode": decode_codi(ed, sample_refiner(model, zd, z_mean, z_std, a_wide_norm, t_start=0.35, n_steps=24, w_prof=1.6, sampler="ode", seed=42)[0]),
                f"{preset}|6_oracle_normal_ode": decode_codi(ed, sample_refiner(model, zd, z_mean, z_std, a_clean_norm, t_start=0.35, n_steps=24, w_prof=1.6, sampler="ode", seed=42)[0]),
            }
            for k, w_est in variants.items():
                row = {**compute_fidelity(wav_clean, w_est), **compute_full_acoustics(w_est)}
                row["err_sm_tail"] = abs(row["sm_tail"] - float(a_clean[0]))
                row["err_bloom"] = abs(row["bloom"] - float(a_clean[1]))
                row["err_mod_air"] = abs(row["mod_air"] - float(a_clean[3]))
                row["err_c_air"] = abs(row["c_air"] - float(a_clean[8]))
                suite_b_rows.setdefault(k, []).append(row)

            if item["is_anchor"] and preset == "flash_like":
                sf.write(audio_out / f"B_{slug}_flashdeg_0_in.wav", wav_deg.T, SR)
                sf.write(audio_out / f"B_{slug}_flashdeg_1_nat_norm_ode.wav", variants[f"{preset}|2_nat_normal_ode"].T, SR)
                sf.write(audio_out / f"B_{slug}_flashdeg_2_nat_norm_sde.wav", variants[f"{preset}|3_nat_normal_sde"].T, SR)
                sf.write(audio_out / f"B_{slug}_flashdeg_3_wide_norm_ode.wav", variants[f"{preset}|5_wide_normal_ode"].T, SR)

    # --- SUITE C: Real OOD Generative Tracks (ACE-Step Flash & Suno) ---
    ood_sources = [
        ("Flash_Metal_L1", Path("/home/daniel/Projects/ACE-Music-V1-Flash/runs/spin_test/01_metal_loop1_noabc.wav"), 35.0),
        ("Flash_Metal_L2", Path("/home/daniel/Projects/ACE-Music-V1-Flash/runs/spin_test/02_metal_loop2_noabc.wav"), 35.0),
        ("Flash_Metal_L3", Path("/home/daniel/Projects/ACE-Music-V1-Flash/runs/spin_test/03_metal_loop3_noabc.wav"), 35.0),
        ("Flash_Country", Path("/home/daniel/Projects/ACE-Music-V1-Flash/runs/spin_test/05_country_loop2_noabc.wav"), 35.0),
        ("Suno_v6", Path("/home/daniel/Projects/ACE-Music-V1-Flash/runs/spin_test/The Final Hour-v6.wav"), 45.0),
        ("Suno_v55_Studio", Path("/home/daniel/Projects/codec_bench/music/various/suno/unedited.wav"), 45.0),
    ]
    suite_c_rows: list[dict[str, Any]] = []
    for name, path, st in ood_sources:
        if not path.exists():
            continue
        wav_in = load_crop_48k(path, st, CROP_SAMPLES)
        if wav_in is None:
            continue
        a_in = compute_9d_acoustics(wav_in)
        zin = ed.encode(wav_in, max_batch_size=32, discrete=False).unsqueeze(0).cuda()
        a_wide_norm = torch.from_numpy((make_profile_target(a_in, "wide_boost") - a_mean) / a_std).unsqueeze(0).cuda()
        a_clar_norm = torch.from_numpy((make_profile_target(a_in, "clarity") - a_mean) / a_std).unsqueeze(0).cuda()

        sf.write(audio_out / f"C_{name}_0_orig.wav", wav_in.T, SR)
        ood_variants = {
            "0_orig": wav_in,
            "1_nat_subtle": decode_codi(ed, sample_refiner(model, zin, z_mean, z_std, None, t_start=0.65, n_steps=20, w_prof=0.0, sampler="ode", seed=42)[0]),
            "2_nat_normal_ode": decode_codi(ed, sample_refiner(model, zin, z_mean, z_std, None, t_start=0.35, n_steps=24, w_prof=0.0, sampler="ode", seed=42)[0]),
            "3_wide_normal_ode": decode_codi(ed, sample_refiner(model, zin, z_mean, z_std, a_wide_norm, t_start=0.35, n_steps=24, w_prof=1.8, sampler="ode", seed=42)[0]),
            "4_wide_normal_sde": decode_codi(ed, sample_refiner(model, zin, z_mean, z_std, a_wide_norm, t_start=0.35, n_steps=24, w_prof=1.8, sampler="sde", sde_eta=0.22, seed=42)[0]),
            "5_clarity_normal": decode_codi(ed, sample_refiner(model, zin, z_mean, z_std, a_clar_norm, t_start=0.35, n_steps=24, w_prof=1.6, sampler="ode", seed=42)[0]),
        }
        for vtag, w_out in ood_variants.items():
            if vtag != "0_orig":
                sf.write(audio_out / f"C_{name}_{vtag}.wav", w_out.T, SR)
            fid_vs_in = compute_fidelity(wav_in, w_out)
            ac = compute_full_acoustics(w_out)
            suite_c_rows.append({"track": name, "variant": vtag, **fid_vs_in, **ac})

    # Print crisp summaries
    def _agg(rows: list[dict[str, float]], keys: list[str]) -> dict[str, float]:
        return {k: float(np.mean([r[k] for r in rows])) for k in keys}

    print("\n=== SUITE A: CLEAN STUDIO IDENTITY / EDGE-PRESERVATION TEST (n=12 unseen tracks) ===")
    hdr_a = f"{'Mode':20s} | {'MR-STFT':>7s} {'MelL1':>6s} {'Chroma':>6s} {'Onset':>6s} {'TrRat':>5s} | {'dSMtl':>6s} {'dBlm':>6s} {'dModA':>6s} {'Crest':>5s}"
    print(hdr_a)
    print("-" * len(hdr_a))
    summary_a = {}
    for k, rs in suite_a_rows.items():
        m = _agg(rs, ["mr_stft", "mel_l1_db", "chroma_cos", "onset_r", "trans_ratio", "d_sm_tail", "d_bloom", "d_mod_air", "crest_db"])
        summary_a[k] = m
        print(
            f"{k:20s} | {m['mr_stft']:7.3f} {m['mel_l1_db']:6.2f} {m['chroma_cos']:6.3f} {m['onset_r']:6.3f} {m['trans_ratio']:5.2f} | "
            f"{m['d_sm_tail']:+6.2f} {m['d_bloom']:+6.2f} {m['d_mod_air']:+6.3f} {m['crest_db']:5.1f}"
        )

    print("\n=== SUITE B: DEGRADED UNSEEN STUDIO RECOVERY (n=12 unseen tracks) ===")
    hdr_b = f"{'Preset | Mode':32s} | {'MR↓':>5s} {'Mel↓':>5s} {'Chr↑':>5s} {'Ons↑':>5s} | {'SMtl':>5s} {'Blm':>5s} {'ModV':>5s} {'ModA':>5s} {'Fill%':>5s} {'Crst':>4s} | {'cPrs':>4s} {'cAir':>4s} {'ValW':>5s}"
    print(hdr_b)
    print("-" * len(hdr_b))
    summary_b = {}
    for k in sorted(suite_b_rows.keys()):
        rs = suite_b_rows[k]
        m = _agg(rs, ["mr_stft", "mel_l1_db", "chroma_cos", "onset_r", "sm_tail", "bloom", "mod_voc", "mod_air", "fill_pct", "crest_db", "c_pres", "c_bril", "c_air", "val_wid", "iacc_jump", "err_sm_tail", "err_mod_air"])
        summary_b[k] = m
        print(
            f"{k:32s} | {m['mr_stft']:5.3f} {m['mel_l1_db']:5.2f} {m['chroma_cos']:5.3f} {m['onset_r']:5.3f} | "
            f"{m['sm_tail']:5.1f} {m['bloom']:+5.2f} {m['mod_voc']:5.2f} {m['mod_air']:5.2f} {m['fill_pct']:5.1f} {m['crest_db']:4.1f} | "
            f"{m['c_pres']:4.2f} {m['c_air']:4.2f} {m['val_wid']:+5.2f}"
        )

    print("\n=== SUITE C: REAL OOD GENERATIVE TRACKS (ACE-Step Flash & Suno) ===")
    hdr_c = f"{'Track | Variant':34s} | {'ChrLock':>7s} {'OnsLock':>7s} | {'SMtl':>5s} {'Blm':>5s} {'ModV':>5s} {'ModA':>5s} {'Fill%':>5s} {'Crst':>4s} | {'cPrs':>4s} {'cBrl':>4s} {'cAir':>4s} | {'ValW':>5s} {'IACCj':>5s}"
    print(hdr_c)
    print("-" * len(hdr_c))
    for r in suite_c_rows:
        lbl = f"{r['track']}|{r['variant']}"
        print(
            f"{lbl:34s} | {r['chroma_cos']:7.3f} {r['onset_r']:7.3f} | "
            f"{r['sm_tail']:5.1f} {r['bloom']:+5.2f} {r['mod_voc']:5.2f} {r['mod_air']:5.2f} {r['fill_pct']:5.1f} {r['crest_db']:4.1f} | "
            f"{r['c_pres']:4.2f} {r['c_bril']:4.2f} {r['c_air']:4.2f} | {r['val_wid']:+5.2f} {r['iacc_jump']:5.3f}"
        )

    out_json = EVAL_DIR / "refiner_eval_results.json"
    out_json.write_text(json.dumps({"suite_a": summary_a, "suite_b": summary_b, "suite_c": suite_c_rows}, indent=2))
    print(f"\nSaved full evaluation report to {out_json} and A/B WAVs to {audio_out}")


if __name__ == "__main__":
    main()
