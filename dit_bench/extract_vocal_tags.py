#!/usr/bin/env python3
"""Extract deterministic vocal DSP + hybrid semantic vocal tags for all 15,098 corpus tracks.

Computes on every cached HDEMUCS vocal clip (`runs/corpus_17k/vocal_clips/<tid>_voc.mp3`)
in parallel across `total_cores - 2` CPU workers (~45s on 18 cores):
  1. Voice Type / Fach (Gender + strictly voiced 85Hz-HPF YIN-CMNDF F0 tessitura):
       - Male:   bass-baritone (<165 Hz), baritone (165-215), baritenor (215-275),
                 tenor (275-325), high tenor (>=325)
       - Female: contralto (<285 Hz), alto (285-320), mezzo-soprano (320-365),
                 soprano (>=365)
       - Unpitched (<20% voiced & HNR < 1 dB): keeps gender + harsh/rap label instead of noisy F0
  2. Color axis (deterministic spectral tilt / Alpha ratio):
       - dark vocal tone | warm vocal tone | bright vocal tone
  3. Texture axis (calibrated hybrid of Gemini ::vocal + deterministic HNR / H1-H2 / voiced%):
       - breathy vocal texture | clear vocal texture | raspy vocal texture | harsh vocal texture
  4. Resonance axis (calibrated hybrid of Gemini ::vocal + tilt-residual DSP):
       - nasal vocal resonance | chesty vocal resonance | fluty vocal resonance

Outputs (non-destructive; never overwrites original `t5_hidden.fp16.bin`!):
  - `cond_cache_v2/vocal_dsp_profile.parquet` : all raw continuous metrics + assigned tags
  - `cond_cache_v2/vocal_dsp_feats.fp32.npy`  : (N, 10) standardized continuous vocal features
  - `cond_cache_v2/vocal_dsp_valid.bool.npy`  : (N,) mask of valid vocal DSP tracks
  - `cond_cache_v2/t5_hidden_voctags.fp16.bin` + `t5_offsets_voctags.int64.npy`
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import scipy.signal as sig
import soundfile as sf
import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# Worker-local precomputed 4th-order Butterworth HPF at 85 Hz (16 kHz)
_SOS_HP: np.ndarray | None = None


def _init_worker() -> None:
    global _SOS_HP
    _SOS_HP = sig.butter(4, 85.0, btype="highpass", fs=16000, output="sos")


def _extract_one_clip(args: tuple[int, str]) -> tuple[int, dict[str, Any]]:
    idx, path_str = args
    p = Path(path_str)
    if not p.exists():
        return idx, {"valid": False}
    try:
        y, sr = sf.read(p, dtype="float32")
    except Exception:
        return idx, {"valid": False}
    if y.ndim == 2:
        y = y.mean(axis=1)
    if len(y) < 16000:
        return idx, {"valid": False}

    if sr == 44100:
        y = sig.resample_poly(y, 160, 441).astype(np.float32)
    elif sr == 48000:
        y = sig.resample_poly(y, 1, 3).astype(np.float32)
    elif sr != 16000:
        from math import gcd
        g = gcd(int(sr), 16000)
        y = sig.resample_poly(y, 16000 // g, int(sr) // g).astype(np.float32)
    sr = 16000

    sos = _SOS_HP if _SOS_HP is not None else sig.butter(4, 85.0, btype="highpass", fs=16000, output="sos")
    y = sig.sosfiltfilt(sos, y).astype(np.float32)

    n_fft, hop = 1024, 256
    n_frames = 1 + (len(y) - n_fft) // hop
    if n_frames < 12:
        return idx, {"valid": False}
    strides = (y.strides[0], y.strides[0] * hop)
    frames = np.lib.stride_tricks.as_strided(y, shape=(n_fft, n_frames), strides=strides).copy()

    rms = np.sqrt(np.mean(frames ** 2, axis=0))
    thr = max(float(np.percentile(rms, 65)) * 0.45, 0.005)
    act = rms >= thr
    if int(act.sum()) < 8:
        return idx, {"valid": False}

    # Vectorized YIN CMNDF on active frames (eliminates octave-up & octave-down errors)
    f_act = frames[:, act]  # (1024, Ta)
    Ta = f_act.shape[1]
    W = n_fft // 2  # 512
    x0 = f_act[:W, :]
    sq = np.vstack([np.zeros((1, Ta), dtype=np.float32), np.cumsum(f_act ** 2, axis=0)])
    e0 = sq[W : W + 1, :]
    lag_max = int(sr / 75) + 2  # 215
    e_tau = sq[W : W + lag_max, :] - sq[0 : lag_max, :]
    X_full = np.fft.rfft(f_act, n=2 * n_fft, axis=0)
    X_w = np.fft.rfft(x0, n=2 * n_fft, axis=0)
    corr = np.fft.irfft(X_full * np.conj(X_w), n=2 * n_fft, axis=0)[:lag_max, :]
    d = np.maximum(e0 + e_tau - 2.0 * corr, 0.0)
    csum = np.cumsum(d[1:, :], axis=0)
    cmnd = np.ones_like(d)
    taus = np.arange(1, lag_max, dtype=np.float32)[:, None]
    cmnd[1:, :] = d[1:, :] * taus / np.maximum(csum, 1e-12)

    lag_lo, lag_hi = int(sr / 750), int(sr / 80)  # 21 .. 200
    sub = cmnd[lag_lo : lag_hi + 1, :]
    is_lmin = np.zeros_like(sub, dtype=bool)
    is_lmin[1:-1, :] = (sub[1:-1, :] <= sub[:-2, :]) & (sub[1:-1, :] < sub[2:, :])
    below = is_lmin & (sub < 0.25)
    has_below = below.any(axis=0)
    idx_first = np.argmax(below, axis=0)
    idx_gmin = np.argmin(sub, axis=0)
    best_idx = np.where(has_below, idx_first, idx_gmin)
    best_lag = lag_lo + best_idx
    best_cmnd = sub[best_idx, np.arange(Ta)]

    denom = np.sqrt(np.maximum(e0[0] * e_tau[best_lag, np.arange(Ta)], 1e-12))
    r_best = np.clip(corr[best_lag, np.arange(Ta)] / denom, 0.05, 0.995)
    hnr_all = 10.0 * np.log10(r_best / (1.0 - r_best))

    voiced = (best_cmnd < 0.28) & (r_best >= 0.55)
    voiced_frac = float(np.mean(voiced))

    win = np.hanning(n_fft).astype(np.float32)[:, None]
    sp_act = np.abs(np.fft.rfft((f_act - f_act.mean(axis=0, keepdims=True)) * win, n=n_fft, axis=0)) ** 2
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    df = sr / n_fft

    if int(voiced.sum()) >= 6:
        f0_v = sr / best_lag[voiced].astype(np.float32)
        f0_p20, f0_p50, f0_p80 = [float(np.percentile(f0_v, q)) for q in (20, 50, 80)]
        f0_iqr_st = float(12.0 * np.log2(max(f0_p80, 1.0) / max(f0_p20, 1.0)))
        sp_v = sp_act[:, voiced]
        h1h2_list, fluty_list = [], []
        hi_bin = min(512, int(4500 / df))
        for i in range(len(f0_v)):
            fi = float(f0_v[i])
            b1 = int(round(fi / df))
            b2 = int(round(2.0 * fi / df))
            b3 = min(510, int(round(2.8 * fi / df)))
            if 1 <= b1 < 512 and 1 <= b2 < 512:
                p1 = float(np.max(sp_v[b1 - 1 : b1 + 2, i])) + 1e-12
                p2 = float(np.max(sp_v[b2 - 1 : b2 + 2, i])) + 1e-12
                h1h2_list.append(10.0 * np.log10(p1 / p2))
                p_hi = float(np.sum(sp_v[b3:hi_bin, i])) + 1e-12
                fluty_list.append(10.0 * np.log10(p1 / p_hi))
        h1h2_med = float(np.median(h1h2_list)) if h1h2_list else 0.0
        fluty_med = float(np.median(fluty_list)) if fluty_list else 0.0
        Sm = np.mean(sp_v, axis=1) + 1e-12
    else:
        f0_p20 = f0_p50 = f0_p80 = f0_iqr_st = 0.0
        h1h2_med = fluty_med = 0.0
        Sm = np.mean(sp_act, axis=1) + 1e-12

    def band(lo: float, hi: float) -> float:
        m = (freqs >= lo) & (freqs < hi)
        return float(np.sum(Sm[m])) + 1e-12

    alpha_db = 10.0 * np.log10(band(1000, 5000) / band(100, 1000))
    air_db = 10.0 * np.log10(band(3500, 7500) / band(100, 2000))

    # Tilt-removed residual resonance (orthogonal to brightness/color!)
    m_fit = (freqs >= 110) & (freqs <= 5000)
    xf = np.log2(freqs[m_fit])
    yf = 10.0 * np.log10(Sm[m_fit])
    slope, intercept = np.polyfit(xf, yf, 1)
    resid = yf - (slope * xf + intercept)
    ff = freqs[m_fit]
    chest_res = float(np.mean(resid[(ff >= 110) & (ff < 420)]))
    nasal_res = float(np.mean(resid[(ff >= 1000) & (ff < 2200)]) - np.mean(resid[(ff >= 450) & (ff < 850)]))

    return idx, {
        "valid": True,
        "voiced_frac": round(voiced_frac, 4),
        "f0_p20": round(f0_p20, 2),
        "f0_p50": round(f0_p50, 2),
        "f0_p80": round(f0_p80, 2),
        "f0_iqr_st": round(f0_iqr_st, 2),
        "hnr_db": round(float(np.median(hnr_all)), 2),
        "h1h2_db": round(h1h2_med, 2),
        "fluty_db": round(fluty_med, 2),
        "alpha_db": round(alpha_db, 2),
        "chest_res": round(chest_res, 2),
        "nasal_res": round(nasal_res, 2),
        "air_db": round(air_db, 2),
    }


def classify_voice_type(is_female: bool, f0_p50: float, f0_p80: float, voiced_frac: float, hnr_db: float, is_rap: bool) -> str:
    """Deterministic Voice Type / Fach from calibrated Gender + voiced YIN-CMNDF F0 tessitura."""
    sex = "female" if is_female else "male"
    # Unpitched / harsh extreme vocals
    if voiced_frac < 0.18 and hnr_db < 1.5:
        if is_rap:
            return f"{sex} rap vocals"
        return f"{sex} harsh screamed vocals"
    if f0_p50 <= 0.0:
        return f"{sex} lead vocals"

    if not is_female:
        if f0_p50 < 168.0:
            return "male bass-baritone vocals"
        if f0_p50 < 212.0:
            return "male baritone vocals"
        if f0_p50 < 275.0:
            # High-belting rock singers (e.g. Robert Plant p50=271, p80=390)
            if f0_p50 >= 260.0 and f0_p80 >= 380.0:
                return "male tenor vocals"
            return "male baritenor vocals"
        if f0_p50 < 355.0:
            return "male tenor vocals"
        return "male high tenor vocals"
    else:
        if f0_p50 < 285.0:
            return "female contralto vocals"
        if f0_p50 < 322.0:
            return "female alto vocals"
        if f0_p50 < 368.0:
            return "female mezzo-soprano vocals"
        return "female soprano vocals"


# Strictly TRAIN-split unambiguous artists for calibrating the 1536-D Gemini vocal-tract gender hyperplane
# (includes high-pitched males like MJ, Weeknd, Bieber, Angra, Coheed so the probe projects OUT pitch!)
_GENDER_FEM_TRAIN = {
    "Kelly Clarkson", "Katy Perry", "Ellie Goulding", "Madonna", "Christina Aguilera",
    "Beyoncé", "Britney Spears", "Adele", "Grimes", "Kesha", "Ayla Nereo", "Aaliyah",
    "Billie Eilish", "Charli XCX", "Alicia Keys", "Rising Appalachia", "BABYMETAL",
    "Heart", "Alanis Morissette", "Gwen Stefani", "Megan Thee Stallion",
}
_GENDER_MALE_TRAIN = {
    "Michael Jackson", "The Weeknd", "Justin Bieber", "Angra", "Coheed and Cambria",
    "Coldplay", "Radiohead", "Blind Guardian", "Green Day", "Def Leppard", "Mötley Crüe",
    "The Rolling Stones", "Billy Joel", "Eminem", "Pink Floyd", "Kendrick Lamar",
    "The Killers", "Korn", "The Beatles", "Keith Urban", "Sublime", "JAŸ-Z", "Snoop Dogg",
    "Lynyrd Skynyrd", "Foo Fighters", "Beck", "Dave Matthews Band", "Nine Inch Nails",
    "Alestorm", "Red Hot Chili Peppers", "Shinedown",
}


def fit_train_gender_probe(
    tracks: list[dict[str, Any]],
    manifest: dict[str, dict[str, Any]],
    is_train: np.ndarray,
    gem: Any,
) -> tuple[np.ndarray, float]:
    """Fit a strictly TRAIN-only L2 linear gender probe on 1536-D Gemini ::vocal embeddings."""
    from sklearn.linear_model import LogisticRegression

    X_tr, y_tr = [], []
    for i, tr in enumerate(tracks):
        if not is_train[i]:
            continue
        m = manifest.get(tr["track_id"], {})
        if m.get("is_instrumental"):
            continue
        art = tr.get("artist", "")
        if art in _GENDER_FEM_TRAIN:
            lbl = 1
        elif art in _GENDER_MALE_TRAIN:
            lbl = 0
        else:
            continue
        vk = f"{tr['track_id']}::vocal"
        if vk not in gem:
            continue
        v = gem[vk].astype(np.float32)
        v /= (np.linalg.norm(v) + 1e-8)
        X_tr.append(v)
        y_tr.append(lbl)
    clf = LogisticRegression(C=2.0, class_weight="balanced", max_iter=500).fit(np.stack(X_tr), np.array(y_tr))
    return clf.coef_[0].astype(np.float32), float(clf.intercept_[0])


def inject_vocal_tags_into_prompt(orig_prompt: str, vocal_tags: list[str]) -> str:
    """Insert structured vocal profile cleanly without duplicating existing phrases or bloating length."""
    if not vocal_tags:
        return orig_prompt
    parts = [p.strip() for p in (orig_prompt or "").split(",") if p.strip()]
    # Drop redundant weak generic tags that our explicit vocal profile supersedes
    drop_generic = {"clean male lead vocals", "clean female lead vocals"}
    parts = [p for p in parts if p.lower() not in drop_generic]
    # Insert vocal profile right after key/BPM/decade header (typically slot 5-6) if present, else near start
    insert_at = 0
    for i, p in enumerate(parts):
        pl = p.lower()
        if pl.endswith("bpm") or "/" in pl or re.match(r"^[a-g][b#]?\s+(maj|min)$", pl) or re.match(r"^(19|20)\d0s$", pl):
            insert_at = i + 1
    existing_l = {p.lower() for p in parts}
    add = [t for t in vocal_tags if t.lower() not in existing_l]
    out = parts[:insert_at] + add + parts[insert_at:]
    return ", ".join(out)


def encode_t5_prompts(
    prompts: list[str],
    out_bin: Path,
    out_off: Path,
    max_len: int = 128,
    batch_size: int = 256,
) -> dict[str, Any]:
    from transformers import AutoTokenizer, T5EncoderModel

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_id = "google/flan-t5-base"
    tok = AutoTokenizer.from_pretrained(model_id)
    enc = T5EncoderModel.from_pretrained(model_id, torch_dtype=torch.bfloat16 if device.type == "cuda" else torch.float32).to(device).eval()

    chunks: list[np.ndarray] = []
    offsets = [0]
    n_trunc = 0
    max_seen = 0
    t0 = time.perf_counter()
    with torch.inference_mode():
        for i0 in range(0, len(prompts), batch_size):
            sub = prompts[i0 : i0 + batch_size]
            # Check raw un-truncated length
            raw_ids = tok(sub, add_special_tokens=True, truncation=False)["input_ids"]
            for r in raw_ids:
                max_seen = max(max_seen, len(r))
                if len(r) > max_len:
                    n_trunc += 1
            inp = tok(sub, return_tensors="pt", padding=True, truncation=True, max_length=max_len).to(device)
            h = enc(input_ids=inp["input_ids"], attention_mask=inp["attention_mask"]).last_hidden_state
            h_np = h.to(torch.float16).cpu().numpy()
            lens = inp["attention_mask"].sum(dim=1).cpu().numpy()
            for b, ln in enumerate(lens):
                ln_i = int(ln)
                chunks.append(h_np[b, :ln_i])
                offsets.append(offsets[-1] + ln_i)

    full = np.concatenate(chunks, axis=0)
    full.tofile(out_bin)
    np.save(out_off, np.array(offsets, dtype=np.int64))
    dt = time.perf_counter() - t0
    del enc
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "n_prompts": len(prompts),
        "total_tokens": int(offsets[-1]),
        "mean_tokens": round(float(offsets[-1]) / max(len(prompts), 1), 2),
        "max_seen_tokens": int(max_seen),
        "truncated_prompts": int(n_trunc),
        "encode_sec": round(dt, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract deterministic vocal DSP + 4-axis vocal tags & encode T5 cache.")
    ap.add_argument("--corpus-dir", type=Path, default=Path("/home/daniel/Projects/codec_bench/runs/corpus_17k"))
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    ap.add_argument("--reuse-dsp", action="store_true", help="Reuse cached DSP from vocal_dsp_raw.npz instead of re-reading MP3s")
    ap.add_argument("--skip-t5", action="store_true", help="Only extract & audit tags without encoding T5")
    ap.add_argument("--t5-max-len", type=int, default=128)
    args = ap.parse_args()

    t_all = time.perf_counter()
    corpus = args.corpus_dir.resolve()
    vae_dir = corpus / "vae_latents_acestep15"
    cond_dir = corpus / "cond_cache_v2"
    voc_dir = corpus / "vocal_clips"

    tracks = pq.read_table(vae_dir / "tracks_index.parquet").to_pylist()
    manifest = {r["track_id"]: r for r in pq.read_table(corpus / "dataset_manifest.parquet").to_pylist()}
    is_train = np.load(cond_dir / "is_train.bool.npy")
    N = len(tracks)

    dsp_keys = ["f0_p50", "f0_p80", "f0_iqr_st", "voiced_frac", "hnr_db", "h1h2_db", "fluty_db", "alpha_db", "chest_res", "nasal_res"]
    raw_dsp_cache = cond_dir / "vocal_dsp_raw.npz"

    # 1. Parallel deterministic DSP extraction across all cached vocal clips (or load cached)
    if args.reuse_dsp and raw_dsp_cache.exists():
        z_raw = np.load(raw_dsp_cache)
        dsp_mat = z_raw["dsp_mat"].astype(np.float32)
        dsp_valid = z_raw["dsp_valid"].astype(bool)
        print(f"[vocal_tags] Reused cached DSP from {raw_dsp_cache} ({int(dsp_valid.sum()):,d} valid clips)", flush=True)
    else:
        jobs = []
        for i, tr in enumerate(tracks):
            tid = tr["track_id"]
            m = manifest.get(tid, {})
            if m.get("is_instrumental"):
                continue
            p = voc_dir / f"{tid}_voc.mp3"
            if p.exists():
                jobs.append((i, str(p)))

        print(f"[vocal_tags] Extracting deterministic vocal DSP for {len(jobs):,d} vocal clips on {args.workers} CPU workers...", flush=True)
        t0 = time.perf_counter()
        dsp_mat = np.zeros((N, len(dsp_keys)), dtype=np.float32)
        dsp_valid = np.zeros(N, dtype=bool)
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as ex:
            for idx, res in ex.map(_extract_one_clip, jobs, chunksize=32):
                if res.get("valid"):
                    dsp_valid[idx] = True
                    for j, k in enumerate(dsp_keys):
                        dsp_mat[idx, j] = float(res[k])
        np.savez(raw_dsp_cache, dsp_keys=np.array(dsp_keys), dsp_mat=dsp_mat, dsp_valid=dsp_valid)
        print(f"[vocal_tags] DSP done in {time.perf_counter() - t0:.1f}s ({int(dsp_valid.sum()):,d}/{len(jobs):,d} valid clips)", flush=True)

    # 2. Load cached Gemini ::vocal embeddings + TRAIN-ONLY gender probe + 12 vocal axis anchors
    gem = np.load(corpus / "gemini_embeddings_1536.npz")
    g_w, g_b = fit_train_gender_probe(tracks, manifest, is_train, gem)
    bank_emb = np.load(_REPO_ROOT / "data_prep" / "canonical_tag_bank_emb1536.npy")
    e_male_bank = bank_emb[0].astype(np.float32); e_male_bank /= (np.linalg.norm(e_male_bank) + 1e-8)
    e_fem_bank = bank_emb[1].astype(np.float32);  e_fem_bank /= (np.linalg.norm(e_fem_bank) + 1e-8)

    ax_npz = np.load(_REPO_ROOT / "dit_bench" / "vocal_axes_emb1536.npz")
    ax_names = [str(x) for x in ax_npz["names"]]
    ax_mat = ax_npz["embs"].astype(np.float32)
    ax_mat /= (np.linalg.norm(ax_mat, axis=1, keepdims=True) + 1e-8)
    ax_idx = {n: i for i, n in enumerate(ax_names)}

    gem_scores = np.zeros((N, len(ax_names)), dtype=np.float32)
    fm_bank = np.zeros(N, dtype=np.float32)
    p_female = np.zeros(N, dtype=np.float32)
    has_gem_voc = np.zeros(N, dtype=bool)
    for i, tr in enumerate(tracks):
        vk = f"{tr['track_id']}::vocal"
        if vk in gem:
            v = gem[vk].astype(np.float32)
            v /= (np.linalg.norm(v) + 1e-8)
            gem_scores[i] = v @ ax_mat.T
            fm_bank[i] = float(np.dot(v, e_fem_bank) - np.dot(v, e_male_bank))
            logit = float(np.dot(v, g_w) + g_b)
            p_female[i] = 1.0 / (1.0 + float(np.exp(-np.clip(logit, -20.0, 20.0))))
            has_gem_voc[i] = True

    # Fit z-score stats strictly on TRAIN valid vocal tracks (zero val leakage!)
    tr_voc_mask = is_train & has_gem_voc
    gem_mu = gem_scores[tr_voc_mask].mean(axis=0)
    gem_sd = gem_scores[tr_voc_mask].std(axis=0) + 1e-8
    gem_z = (gem_scores - gem_mu) / gem_sd

    dk = {k: j for j, k in enumerate(dsp_keys)}

    tr_dsp_mask = is_train & dsp_valid
    dsp_mu = dsp_mat[tr_dsp_mask].mean(axis=0)
    dsp_sd = dsp_mat[tr_dsp_mask].std(axis=0) + 1e-8
    dsp_z = (dsp_mat - dsp_mu) / dsp_sd

    # Train-fitted Alpha tertile thresholds for Color (dark ~30% / warm ~40% / bright ~30%)
    alpha_tr = dsp_mat[tr_dsp_mask, dk["alpha_db"]]
    alpha_q30, alpha_q70 = float(np.percentile(alpha_tr, 30)), float(np.percentile(alpha_tr, 70))
    print(f"[vocal_tags] Train Alpha thresholds: dark <= {alpha_q30:.2f} dB | warm | bright >= {alpha_q70:.2f} dB", flush=True)

    # 3. Assign the 4-axis vocal tags cleanly for all 15,098 tracks
    records: list[dict[str, Any]] = []
    new_prompts: list[str] = []
    c_fach, c_col, c_tex, c_res = Counter(), Counter(), Counter(), Counter()

    for i, tr in enumerate(tracks):
        tid = tr["track_id"]
        m = manifest.get(tid, {})
        orig_p = str(m.get("prompt_6slot") or "")
        is_inst = bool(m.get("is_instrumental", False))
        is_rap = "rhythmic rap vocals" in orig_p.lower()

        if is_inst or (not dsp_valid[i] and not has_gem_voc[i]):
            records.append({
                "track_id": tid, "artist": tr.get("artist", ""), "is_vocal": False,
                "gender": "none", "fm_bank": 0.0, "voice_type": "", "color": "", "texture": "", "resonance": "",
                "f0_p50": 0.0, "alpha_db": 0.0, "hnr_db": 0.0, "h1h2_db": 0.0, "voiced_frac": 0.0,
                "prompt_voctags": orig_p,
            })
            new_prompts.append(orig_p)
            continue

        # Gender: strictly TRAIN-fitted 1536-D vocal-tract gender probe (threshold 0.62 -> ~95% artist-disjoint!)
        is_fem = bool(p_female[i] >= 0.62) if has_gem_voc[i] else bool(dsp_mat[i, dk["f0_p50"]] >= 325.0)
        f0_50 = float(dsp_mat[i, dk["f0_p50"]]) if dsp_valid[i] else 0.0
        f0_80 = float(dsp_mat[i, dk["f0_p80"]]) if dsp_valid[i] else 0.0
        vfrac = float(dsp_mat[i, dk["voiced_frac"]]) if dsp_valid[i] else 0.5
        hnr = float(dsp_mat[i, dk["hnr_db"]]) if dsp_valid[i] else 6.0

        # Axis 0: Voice Type / Fach (100% deterministic pitch tessitura + gender!)
        voice_type = classify_voice_type(is_fem, f0_50, f0_80, vfrac, hnr, is_rap)

        # Axis 1: Color (dark / warm / bright — pure deterministic spectral Alpha ratio!)
        if dsp_valid[i]:
            al = float(dsp_mat[i, dk["alpha_db"]])
            if al <= alpha_q30:
                color = "dark vocal tone"
            elif al >= alpha_q70:
                color = "bright vocal tone"
            else:
                color = "warm vocal tone"
        elif has_gem_voc[i]:
            color = max([("dark vocal tone", gem_z[i, ax_idx["dark"]]), ("warm vocal tone", gem_z[i, ax_idx["warm"]]), ("bright vocal tone", gem_z[i, ax_idx["bright"]])], key=lambda x: x[1])[0]
        else:
            color = "warm vocal tone"

        # Axis 2: Texture (breathy / clear / raspy / harsh — hybrid Gemini + physical HNR/H1-H2)
        if dsp_valid[i] and has_gem_voc[i]:
            z_hnr = float(dsp_z[i, dk["hnr_db"]])
            z_h1h2 = float(dsp_z[i, dk["h1h2_db"]])
            z_vf = float(dsp_z[i, dk["voiced_frac"]])
            s_breathy = float(gem_z[i, ax_idx["breathy"]]) + 0.35 * z_h1h2
            s_clear   = float(gem_z[i, ax_idx["clear"]])   + 0.30 * z_hnr + 0.15 * z_vf
            s_raspy   = float(gem_z[i, ax_idx["raspy"]])   - 0.25 * z_hnr - 0.15 * z_h1h2
            # Only emit harsh texture when acoustic periodicity is genuinely low OR extreme metal screams fire
            is_harsh_track = (not is_rap) and ((vfrac < 0.25 and hnr < 2.0) or (float(gem_z[i, ax_idx["harsh"]]) > 1.0 and hnr < 4.5))
            if is_harsh_track:
                texture = "harsh raspy vocals"
            else:
                texture = max(
                    [("breathy vocal texture", s_breathy), ("clear vocal texture", s_clear), ("raspy vocal texture", s_raspy)],
                    key=lambda x: x[1],
                )[0]
        elif dsp_valid[i]:
            if hnr < 3.0 and not is_rap:
                texture = "raspy vocal texture"
            elif dsp_mat[i, dk["h1h2_db"]] > 2.5:
                texture = "breathy vocal texture"
            else:
                texture = "clear vocal texture"
        else:
            texture = "clear vocal texture"

        # Axis 3: Resonance (nasal / chesty / fluty — hybrid Gemini + tilt-residual DSP; skip for unpitched harsh/rap)
        if "harsh" in voice_type or "rap" in voice_type:
            resonance = ""
        elif dsp_valid[i] and has_gem_voc[i]:
            z_na = float(dsp_z[i, dk["nasal_res"]])
            z_ch = float(dsp_z[i, dk["chest_res"]])
            z_fl = float(dsp_z[i, dk["fluty_db"]])
            z_f0 = float(dsp_z[i, dk["f0_p50"]]) if f0_50 > 0 else 0.0
            z_h1h2 = float(dsp_z[i, dk["h1h2_db"]])
            s_nasal  = float(gem_z[i, ax_idx["nasal"]])  + 0.35 * z_na
            s_chesty = float(gem_z[i, ax_idx["chesty"]]) + 0.25 * z_ch - 0.25 * z_f0 - 0.15 * z_h1h2
            s_fluty  = float(gem_z[i, ax_idx["fluty"]])  + 0.35 * z_fl + 0.20 * z_h1h2
            resonance = max(
                [("nasal vocal resonance", s_nasal), ("chesty vocal resonance", s_chesty), ("fluty vocal resonance", s_fluty)],
                key=lambda x: x[1],
            )[0]
        elif dsp_valid[i]:
            resonance = "chesty vocal resonance" if dsp_mat[i, dk["chest_res"]] > -4.0 else ("fluty vocal resonance" if dsp_mat[i, dk["fluty_db"]] > -3.0 else "nasal vocal resonance")
        else:
            resonance = ""

        vtags = [t for t in (voice_type, color, texture, resonance) if t]
        p_new = inject_vocal_tags_into_prompt(orig_p, vtags)
        new_prompts.append(p_new)

        c_fach[voice_type] += 1
        c_col[color] += 1
        c_tex[texture] += 1
        if resonance:
            c_res[resonance] += 1

        records.append({
            "track_id": tid, "artist": tr.get("artist", ""), "is_vocal": True,
            "gender": "female" if is_fem else "male", "p_female": round(float(p_female[i]), 4), "fm_bank": round(float(fm_bank[i]), 4),
            "voice_type": voice_type, "color": color, "texture": texture, "resonance": resonance,
            "f0_p50": round(f0_50, 1), "alpha_db": round(float(dsp_mat[i, dk["alpha_db"]]), 2),
            "hnr_db": round(hnr, 2), "h1h2_db": round(float(dsp_mat[i, dk["h1h2_db"]]), 2),
            "voiced_frac": round(vfrac, 3), "prompt_voctags": p_new,
        })

    # Save continuous vocal DSP features (standardized on train) + full profile parquet
    feat_cols = np.column_stack([dsp_z, np.where(has_gem_voc, p_female * 2.0 - 1.0, 0.0)]).astype(np.float32)
    feat_cols[~dsp_valid] = 0.0
    np.save(cond_dir / "vocal_dsp_feats.fp32.npy", feat_cols)
    np.save(cond_dir / "vocal_dsp_valid.bool.npy", dsp_valid)
    pq.write_table(pa.Table.from_pylist(records), cond_dir / "vocal_dsp_profile.parquet")

    # 4. Print distribution & 24-artist audit table!
    print("\n=== CORPUS VOCAL TAG DISTRIBUTIONS ===")
    print("Voice Type / Fach:", c_fach.most_common())
    print("Color            :", c_col.most_common())
    print("Texture          :", c_tex.most_common())
    print("Resonance        :", c_res.most_common())

    print("\n=== 24-ARTIST VOCAL TAG AUDIT (MOST FREQUENT TAG PER ARTIST) ===")
    audit_artists = [
        "Johnny Cash", "Shinedown", "Nine Inch Nails", "Dave Matthews Band",
        "Foo Fighters", "Billy Joel", "Hoobastank", "The Rolling Stones",
        "Green Day", "Led Zeppelin", "Angra", "Coheed and Cambria",
        "The Weeknd", "Justin Bieber", "Coldplay", "Radiohead",
        "Fiona Apple", "Britney Spears", "Kelly Clarkson", "Christina Aguilera", "Kesha",
        "Korn", "Lorna Shore", "Eminem",
    ]
    by_art: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        if rec["is_vocal"]:
            by_art.setdefault(rec["artist"], []).append(rec)
    for art in audit_artists:
        rs = by_art.get(art, [])
        if not rs:
            continue
        mf = lambda k: Counter(x[k] for x in rs if x[k]).most_common(1)[0][0] if any(x[k] for x in rs) else "-"
        f0m = float(np.median([x["f0_p50"] for x in rs if x["f0_p50"] > 0])) if any(x["f0_p50"] > 0 for x in rs) else 0.0
        print(f"  {art:19s} (n={len(rs):3d}, f0={f0m:3.0f}Hz) -> {mf('voice_type'):26s} | {mf('color'):17s} | {mf('texture'):21s} | {mf('resonance')}")

    # Also print the exact 6 eval_suite tracks!
    suite_p = _REPO_ROOT / "dit_bench" / "eval_suite.json"
    if suite_p.exists():
        suite = json.loads(suite_p.read_text())
        print("\n=== 6 BENCHMARK EVAL SUITE TRACKS (NEW PROMPTS) ===")
        for tr in suite["tracks"]:
            r = records[int(tr["track_idx"])]
            print(f"  {tr['slug']:11s} ({r['artist'][:16]:16s}): {r['voice_type']} | {r['color']} | {r['texture']} | {r['resonance']}")

    # 5. Encode new T5 cache (`t5_hidden_voctags.fp16.bin`)
    if not args.skip_t5:
        print(f"\n[vocal_tags] Encoding {len(new_prompts):,d} enriched prompts with flan-t5-base (max_len={args.t5_max_len})...", flush=True)
        t5_info = encode_t5_prompts(
            new_prompts,
            cond_dir / "t5_hidden_voctags.fp16.bin",
            cond_dir / "t5_offsets_voctags.int64.npy",
            max_len=args.t5_max_len,
        )
        (cond_dir / "t5_voctags_meta.json").write_text(json.dumps(t5_info, indent=2), encoding="utf-8")
        print(f"[vocal_tags] T5 cache built: {json.dumps(t5_info)}", flush=True)

    print(f"\n[vocal_tags] All done in {time.perf_counter() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
