#!/usr/bin/env python3
"""Deep forensic probe of Suno v6 (chirp-hawk) vs 9 chirp-halibut (/resample) remasters + 1 MCP clip."""
from pathlib import Path
import json
import time
import numpy as np
import scipy.signal as sig
import librosa
import soundfile as sf

ROOT = Path("/home/daniel/Projects/codec_bench/runs/halibut_probe")
WAVS = sorted((ROOT / "wavs").glob("*.wav"))
SR = 48000


def bp(x: np.ndarray, lo: float, hi: float, sr: int = SR) -> np.ndarray:
    hi_c = min(hi, sr * 0.48)
    sos = sig.butter(4, [lo, hi_c], btype="bandpass", fs=sr, output="sos")
    return sig.sosfiltfilt(sos, x).astype(np.float32)


def band_phase_cancel_prefiltered(af: np.ndarray, bf: np.ndarray, sr: int = SR):
    """Compare pre-bandpassed ref af and target bf on a 45s slice."""
    sa = float(np.std(af)) + 1e-12
    sb = float(np.std(bf)) + 1e-12
    r0 = float(np.mean((af / sa) * (bf / sb)))
    alpha = float(np.dot(af, bf) / (np.dot(bf, bf) + 1e-12))
    err_fix = af - alpha * bf
    fix_db = float(10.0 * np.log10((np.mean(af**2) + 1e-12) / (np.mean(err_fix**2) + 1e-12)))

    # Global lag within +/-25ms on 10s subslice
    sl = min(len(af), 10 * sr)
    max_g = int(0.025 * sr)
    a_g = (af[:sl] / (np.std(af[:sl]) + 1e-12)).astype(np.float32)
    b_g = (bf[:sl] / (np.std(bf[:sl]) + 1e-12)).astype(np.float32)
    nfft_g = 1 << int(np.ceil(np.log2(sl + 2 * max_g)))
    cc_g = np.fft.irfft(np.fft.rfft(a_g, nfft_g) * np.conj(np.fft.rfft(b_g, nfft_g)), nfft_g) / sl
    lags_g = np.concatenate([cc_g[-max_g:], cc_g[: max_g + 1]])
    best_lag_g = int(np.argmax(lags_g)) - max_g

    # Per-second +/-10ms floating lag cancellation (batched over n_sec)
    max_lag = int(0.010 * sr)
    n_sec = len(af) // sr
    X = af[: n_sec * sr].reshape(n_sec, sr)
    Y = bf[: n_sec * sr].reshape(n_sec, sr)
    sx = np.std(X, axis=1)
    sy = np.std(Y, axis=1)
    valid = (sx >= 1e-4) & (sy >= 1e-4)
    snrs = []
    lags_sec = []
    if np.any(valid):
        Xv = X[valid] / (sx[valid, None] + 1e-12)
        Yv = Y[valid] / (sy[valid, None] + 1e-12)
        nfft = 1 << int(np.ceil(np.log2(2 * sr)))
        cc = np.fft.irfft(np.fft.rfft(Xv, nfft, axis=1) * np.conj(np.fft.rfft(Yv, nfft, axis=1)), nfft, axis=1) / sr
        W = np.concatenate([cc[:, -max_lag:], cc[:, : max_lag + 1]], axis=1)
        bi = np.argmax(W, axis=1)
        br = W[np.arange(len(bi)), bi]
        lags_sec = (bi - max_lag).tolist()
        snrs = [float(10.0 * np.log10(1.0 / max(1e-6, 1.0 - float(r) * float(r)))) if r > 0 else 0.0 for r in br]
    return {
        "fix_db": fix_db,
        "flt_db": float(np.median(snrs)) if snrs else 0.0,
        "r0": r0,
        "best_lag_smp": int(best_lag_g),
        "sec_lag_iqr": float(np.percentile(lags_sec, 75) - np.percentile(lags_sec, 25)) if lags_sec else 0.0,
    }


def check_fulltrack_drift(af_full: np.ndarray, bf_full: np.ndarray, sr: int = SR):
    """Measure 20-120 Hz lag and r0 across 10s windows spanning full 297.6s track (exact 10x decimated -> 4.8 kHz, +/-25ms)."""
    n = min(len(af_full), len(bf_full))
    # Since already bandpassed 20-120 Hz, exact subsampling by 10 -> 4800 Hz has zero aliasing (<2400 Hz Nyquist)
    # Use lag=0 on full 48 kHz for r0, and 4800 Hz (0.21ms resolution) for coarse lag + fine +/-15 smp at 48 kHz
    win = 10 * sr
    nw = n // win
    lags, r0s = [], []
    max_fine = 48  # +/-1.0ms at 48 kHz
    for i in range(nw):
        x = af_full[i * win : (i + 1) * win]
        y = bf_full[i * win : (i + 1) * win]
        sx, sy = float(np.std(x)), float(np.std(y))
        if sx < 1e-3 or sy < 1e-3:
            continue
        xn, yn = x / sx, y / sy
        r0s.append(float(np.mean(xn * yn)))
        # Coarse check at 4800 Hz (+/-50ms = +/-240 samples)
        xd, yd = xn[::10], yn[::10]
        nfft = 1 << int(np.ceil(np.log2(2 * len(xd))))
        cc = np.fft.irfft(np.fft.rfft(xd, nfft) * np.conj(np.fft.rfft(yd, nfft)), nfft) / len(xd)
        w = np.concatenate([cc[-240:], cc[:241]])
        coarse_lag = (int(np.argmax(w)) - 240) * 10
        # Fine sample-accurate refinement around coarse_lag (+/-15 samples)
        best_l, best_v = coarse_lag, -2.0
        for d in range(-15, 16):
            L = coarse_lag + d
            if L >= 0:
                v = float(np.dot(xn[L:], yn[: len(yn) - L])) / (len(xn) - L)
            else:
                v = float(np.dot(xn[: len(xn) + L], yn[-L:])) / (len(xn) + L)
            if v > best_v:
                best_v, best_l = v, L
        lags.append(int(best_l))
    return {
        "n_windows": len(lags),
        "lag_min_smp": int(min(lags)) if lags else 0,
        "lag_max_smp": int(max(lags)) if lags else 0,
        "lag_med_smp": float(np.median(lags)) if lags else 0.0,
        "r0_min": float(min(r0s)) if r0s else 0.0,
        "r0_med": float(np.median(r0s)) if r0s else 0.0,
        "r0_first3": [round(v, 4) for v in r0s[:3]],
        "r0_last3": [round(v, 4) for v in r0s[-3:]],
    }


def check_watermark_floor(y: np.ndarray, sr: int = SR):
    hop = sr // 2
    win = 4 * sr
    m = 0.5 * (y[:, 0] + y[:, 1])
    best_rms = 1e9
    best_s = 0
    for s in range(0, len(m) - win, hop):
        r = float(np.sqrt(np.mean(m[s : s + win] ** 2)))
        if r < best_rms:
            best_rms = r
            best_s = s
    q = m[best_s : best_s + win]
    q0, q1 = q[: 3 * sr], q[sr : 4 * sr]
    ac_1s = float(np.dot(q0, q1) / (np.linalg.norm(q0) * np.linalg.norm(q1) + 1e-18))
    t4 = y[-4 * sr :, 0]
    t_rms = float(20 * np.log10(np.sqrt(np.mean(t4**2)) + 1e-12))
    t_ac1s = float(
        np.dot(t4[: 3 * sr], t4[sr : 4 * sr])
        / (np.linalg.norm(t4[: 3 * sr]) * np.linalg.norm(t4[sr : 4 * sr]) + 1e-18)
    )
    q_hf = bp(q, 4000, 16000, sr)
    ac_1s_hf = float(
        np.dot(q_hf[: 3 * sr], q_hf[sr : 4 * sr])
        / (np.linalg.norm(q_hf[: 3 * sr]) * np.linalg.norm(q_hf[sr : 4 * sr]) + 1e-18)
    )
    return {
        "quiet4s_start_s": round(best_s / sr, 2),
        "quiet4s_rms_db": round(float(20 * np.log10(best_rms + 1e-12)), 1),
        "quiet4s_ac1s": round(ac_1s, 4),
        "quiet4s_ac1s_hf": round(ac_1s_hf, 4),
        "tail4s_rms_db": round(t_rms, 1),
        "tail4s_ac1s": round(t_ac1s, 4),
    }


def analyze_acoustics(y_slice: np.ndarray, sr: int = SR):
    L, R = y_slice[:, 0], y_slice[:, 1]
    M, S = 0.5 * (L + R), 0.5 * (L - R)
    rms_db = float(20 * np.log10(np.sqrt(np.mean(M**2)) + 1e-12))
    peak_db = float(20 * np.log10(np.max(np.abs(y_slice)) + 1e-12))
    crest = peak_db - rms_db

    ns = len(M) // sr
    srms = np.array([20 * np.log10(np.sqrt(np.mean(M[i * sr : (i + 1) * sr] ** 2)) + 1e-12) for i in range(ns)])
    dyn = float(np.percentile(srms, 95) - np.percentile(srms, 10))

    rm = float(np.sqrt(np.mean(M**2))) + 1e-12
    Ln, Rn, Mn, Sn = L / rm, R / rm, M / rm, S / rm

    f_psd, Pm = sig.welch(Mn, fs=sr, nperseg=4096)
    _, Ps = sig.welch(Sn, fs=sr, nperseg=4096)

    def bdb(P, lo, hi):
        return float(10 * np.log10(np.mean(P[(f_psd >= lo) & (f_psd <= hi)]) + 1e-16))

    m_mid = bdb(Pm, 200, 2000)
    bass_rel = bdb(Pm, 40, 200) - m_mid
    pres_rel = bdb(Pm, 2000, 6000) - m_mid
    air_rel = bdb(Pm, 6000, 15000) - m_mid
    b19_mid = bdb(Pm, 16000, 19500) - m_mid
    b20_sm = bdb(Ps, 16000, 19500) - bdb(Pm, 16000, 19500)
    cliff_156 = bdb(Pm, 15900, 17500) - bdb(Pm, 13800, 15300)
    ultra_drop = bdb(Pm, 20500, 23500) - bdb(Pm, 16000, 19500)

    hop = sr // 200
    mbp, sbp = bp(Mn, 500, 8000, sr), bp(Sn, 500, 8000, sr)
    nf = len(mbp) // hop
    me = np.sqrt(np.mean(mbp[: nf * hop].reshape(nf, hop) ** 2, axis=1) + 1e-12)
    se = np.sqrt(np.mean(sbp[: nf * hop].reshape(nf, hop) ** 2, axis=1) + 1e-12)
    dm = np.maximum(0.0, np.diff(np.log(me + 1e-6), prepend=np.log(me[0] + 1e-6)))
    pks, _ = sig.find_peaks(dm, distance=25, prominence=float(np.percentile(dm, 85)))
    pks = pks[(pks >= 10) & (pks < nf - 40)]
    tail_vals, sm_tail_vals, bloom_vals = [], [], []
    for p in pks:
        m_pk = float(np.mean(me[p : p + 4]))
        s_pk = float(np.mean(se[p : p + 4]))
        m_tl = float(np.mean(me[p + 20 : p + 40]))
        s_tl = float(np.mean(se[p + 20 : p + 40]))
        tail_vals.append(20 * np.log10((m_tl + 1e-9) / (m_pk + 1e-9)))
        sm_tail_vals.append(20 * np.log10((s_tl + 1e-9) / (m_tl + 1e-9)))
        bloom_vals.append(20 * np.log10((s_tl + 1e-9) / (m_tl + 1e-9)) - 20 * np.log10((s_pk + 1e-9) / (m_pk + 1e-9)))

    def mod_depth(x, lo, hi):
        xb = bp(x, lo, hi, sr)
        env = np.sqrt(np.mean(xb[: nf * hop].reshape(nf, hop) ** 2, axis=1) + 1e-12)
        sm = sig.medfilt(env, kernel_size=21)
        return float(np.std(sm) / (np.mean(sm) + 1e-12))

    mod_v = mod_depth(Mn, 300, 3000)
    mod_a = mod_depth(Mn, 4000, 12000)
    env_full = np.sqrt(np.mean(Mn[: nf * hop].reshape(nf, hop) ** 2, axis=1) + 1e-12)
    med_env = float(np.median(env_full))
    fill_pct = float(100.0 * np.mean(env_full > 0.35 * med_env))

    def band_coh(lo, hi):
        lb, rb = bp(Ln, lo, hi, sr), bp(Rn, lo, hi, sr)
        return float(np.dot(lb, rb) / (np.linalg.norm(lb) * np.linalg.norm(rb) + 1e-12))

    c_bass = band_coh(40, 200)
    c_lmid = band_coh(200, 1000)
    c_pres = band_coh(1000, 4000)
    c_bril = band_coh(4000, 10000)
    c_air = band_coh(10000, 15200)
    c_b20 = band_coh(16000, 19500)

    f50 = sr // 20
    n50 = len(Mn) // f50
    M50 = Mn[: n50 * f50].reshape(n50, f50)
    S50 = Sn[: n50 * f50].reshape(n50, f50)
    L50 = Ln[: n50 * f50].reshape(n50, f50)
    R50 = Rn[: n50 * f50].reshape(n50, f50)
    eM = np.sqrt(np.mean(M50**2, axis=1) + 1e-12)
    eS = np.sqrt(np.mean(S50**2, axis=1) + 1e-12)
    sm50 = 20 * np.log10((eS + 1e-9) / (eM + 1e-9))
    lo_mask = eM <= np.percentile(eM, 25)
    hi_mask = eM >= np.percentile(eM, 75)
    val_wid = float(np.median(sm50[lo_mask]) - np.median(sm50[hi_mask]))
    iacc = np.sum(L50 * R50, axis=1) / (np.linalg.norm(L50, axis=1) * np.linalg.norm(R50, axis=1) + 1e-12)
    iacc_j = float(np.median(np.abs(np.diff(iacc))))
    anti_pct = float(100.0 * np.mean(iacc < 0.0))

    _, _, Zm = sig.stft(Mn, fs=sr, nperseg=2048, noverlap=1536)
    _, _, Zs = sig.stft(Sn, fs=sr, nperseg=2048, noverlap=1536)
    freqs = np.fft.rfftfreq(2048, 1.0 / sr)
    hf = (freqs >= 4000) & (freqs <= 14000)
    pm_hf = np.abs(Zm[hf]) ** 2 + 1e-16
    ps_hf = np.abs(Zs[hf]) ** 2 + 1e-16
    sfm_m = float(np.median(np.exp(np.mean(np.log(pm_hf), axis=0)) / np.mean(pm_hf, axis=0)))
    sfm_s = float(np.median(np.exp(np.mean(np.log(ps_hf), axis=0)) / np.mean(ps_hf, axis=0)))
    sm_noise = float(sfm_s / (sfm_m + 1e-12))

    return {
        "rms_db": rms_db,
        "crest_db": crest,
        "dyn_db": dyn,
        "bass_rel": bass_rel,
        "pres_rel": pres_rel,
        "air_rel": air_rel,
        "b19_mid": b19_mid,
        "b20_sm": b20_sm,
        "cliff_156": cliff_156,
        "ultra_drop": ultra_drop,
        "tail150": float(np.median(tail_vals)) if tail_vals else 0.0,
        "sm_tail": float(np.median(sm_tail_vals)) if sm_tail_vals else 0.0,
        "bloom": float(np.median(bloom_vals)) if bloom_vals else 0.0,
        "mod_v": mod_v,
        "mod_a": mod_a,
        "fill_pct": fill_pct,
        "c_bass": c_bass,
        "c_lmid": c_lmid,
        "c_pres": c_pres,
        "c_bril": c_bril,
        "c_air": c_air,
        "c_b20": c_b20,
        "val_wid": val_wid,
        "iacc_jump": iacc_j,
        "anti_pct": anti_pct,
        "sfm_m": sfm_m,
        "sfm_s": sfm_s,
        "sm_noise": sm_noise,
    }


def main():
    t0 = time.time()
    print(f"Found {len(WAVS)} wavs in {ROOT / 'wavs'}", flush=True)
    orig_path = WAVS[0]
    y0, sr0 = sf.read(str(orig_path), dtype="float32", always_2d=True)
    assert sr0 == SR
    s0, s1 = 30 * SR, 120 * SR  # 90s for acoustics/identity
    p0, p1 = 45 * SR, 90 * SR   # 45s active interior for 7-band phase cancel
    M0_full = 0.5 * (y0[:, 0] + y0[:, 1])
    M0_full_sub = bp(M0_full, 20, 120, SR)
    M0_ac = M0_full[s0:s1]
    M0_p = M0_full[p0:p1]
    S0_p = 0.5 * (y0[p0:p1, 0] - y0[p0:p1, 1])

    mel0 = librosa.power_to_db(librosa.feature.melspectrogram(y=M0_ac, sr=SR, n_fft=2048, hop_length=512, n_mels=128))
    chr0 = librosa.feature.chroma_stft(y=M0_ac, sr=SR, n_fft=2048, hop_length=512)
    ons0 = librosa.onset.onset_strength(y=M0_ac, sr=SR, hop_length=512)

    bands = [
        ("sub_20_120", 20, 120),
        ("low_120_500", 120, 500),
        ("mid_500_2k", 500, 2000),
        ("prs_2k_6k", 2000, 6000),
        ("brl_6k_12k", 6000, 12000),
        ("air_12k_16k", 12000, 16000),
        ("b20_16k_20k", 16000, 20000),
    ]
    M0_bands = {k: bp(M0_p, lo, hi, SR) for k, lo, hi in bands}
    S0_bands = {k: bp(S0_p, lo, hi, SR) for k, lo, hi in bands[:5]}

    # Also test 20ms (50 Hz) Band-20 Opus clock Rayleigh test on 00_orig, 01_rem1, 05_rem5, 09_rem9, 10_mcp1!
    results = []
    cached_p = {}
    for idx, p in enumerate(WAVS):
        tc = time.time()
        y, sr = sf.read(str(p), dtype="float32", always_2d=True)
        M_full = 0.5 * (y[:, 0] + y[:, 1])
        ys = y[s0:s1]
        M_ac = M_full[s0:s1]
        M_p = M_full[p0:p1]
        S_p = 0.5 * (y[p0:p1, 0] - y[p0:p1, 1])

        ac = analyze_acoustics(ys, SR)
        wm = check_watermark_floor(y, SR)

        if idx in (1, 10):
            cached_p[idx] = M_p

        if p == orig_path:
            mel_l1, chr_cos, ons_corr = 0.0, 1.0, 1.0
            phase_mid = {k: {"fix_db": 99.0, "flt_db": 99.0, "r0": 1.0, "best_lag_smp": 0, "sec_lag_iqr": 0.0} for k, _, _ in bands}
            phase_side = {k: {"fix_db": 99.0, "flt_db": 99.0, "r0": 1.0, "best_lag_smp": 0, "sec_lag_iqr": 0.0} for k, _, _ in bands[:5]}
            drift = {"n_windows": 29, "lag_min_smp": 0, "lag_max_smp": 0, "lag_med_smp": 0.0, "r0_min": 1.0, "r0_med": 1.0}
        else:
            mel = librosa.power_to_db(librosa.feature.melspectrogram(y=M_ac, sr=SR, n_fft=2048, hop_length=512, n_mels=128))
            ch = librosa.feature.chroma_stft(y=M_ac, sr=SR, n_fft=2048, hop_length=512)
            on = librosa.onset.onset_strength(y=M_ac, sr=SR, hop_length=512)
            mel_l1 = float(np.mean(np.abs(mel - mel0)))
            chr_cos = float(np.mean(np.sum(ch * chr0, axis=0) / (np.linalg.norm(ch, axis=0) * np.linalg.norm(chr0, axis=0) + 1e-9)))
            ons_corr = float(np.corrcoef(on, ons0)[0, 1])
            phase_mid = {k: band_phase_cancel_prefiltered(M0_bands[k], bp(M_p, lo, hi, SR), SR) for k, lo, hi in bands}
            phase_side = {k: band_phase_cancel_prefiltered(S0_bands[k], bp(S_p, lo, hi, SR), SR) for k, lo, hi in bands[:5]}
            drift = check_fulltrack_drift(M0_full_sub, bp(M_full, 20, 120, SR), SR)

        results.append(
            {
                "clip": p.stem,
                "n_samples": int(len(y)),
                "duration_s": round(len(y) / SR, 4),
                "identity": {"mel_l1": mel_l1, "chroma_cos": chr_cos, "onset_corr": ons_corr},
                "phase_mid": phase_mid,
                "phase_side": phase_side,
                "fulltrack_drift": drift,
                "acoustics": ac,
                "watermark_floor": wm,
            }
        )
        print(f"  [{idx+1:2d}/{len(WAVS)}] {p.stem:20s} done in {time.time()-tc:.1f}s", flush=True)

    rem1_vs_mcp1 = {
        k: band_phase_cancel_prefiltered(bp(cached_p[1], lo, hi, SR), bp(cached_p[10], lo, hi, SR), SR)
        for k, lo, hi in bands
    }

    out = {"clips": results, "rem1_vs_mcp1_mid_phase": rem1_vs_mcp1}
    out_path = ROOT / "halibut_matrix_metrics.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {out_path} in {time.time()-t0:.1f}s\n")

    print("=== TABLE A: MULTI-BAND MID PHASE CANCELLATION (Fixed lag=0 dB / lag smp) vs 00_orig ===")
    print(f"{'Clip':20s} | {'20-120':>7s} {'lag':>4s} | {'120-500':>7s} | {'500-2k':>7s} | {'2k-6k':>7s} | {'6k-12k':>7s} | {'12-16k':>7s} | {'16-20k':>7s} | {'DriftLag':>9s} {'r0med':>6s}")
    print("-" * 116)
    for r in results:
        pm = r["phase_mid"]
        dr = r["fulltrack_drift"]
        print(
            f"{r['clip']:20s} | {pm['sub_20_120']['fix_db']:+7.2f} {pm['sub_20_120']['best_lag_smp']:+4d} | "
            f"{pm['low_120_500']['fix_db']:+7.2f} | {pm['mid_500_2k']['fix_db']:+7.2f} | {pm['prs_2k_6k']['fix_db']:+7.2f} | "
            f"{pm['brl_6k_12k']['fix_db']:+7.2f} | {pm['air_12k_16k']['fix_db']:+7.2f} | {pm['b20_16k_20k']['fix_db']:+7.2f} | "
            f"[{dr['lag_min_smp']:+3d},{dr['lag_max_smp']:+3d}] {dr['r0_med']:6.3f}"
        )

    print("\n=== TABLE B: MULTI-BAND SIDE PHASE CANCELLATION (Fixed lag=0 / Float 10ms dB) vs 00_orig ===")
    print(f"{'Clip':20s} | {'S 20-120':>11s} | {'S 120-500':>11s} | {'S 500-2k':>11s} | {'S 2k-6k':>11s} | {'S 6k-12k':>11s}")
    print("-" * 88)
    for r in results:
        ps = r["phase_side"]
        def fmt(k):
            return f"{ps[k]['fix_db']:+5.1f}/{ps[k]['flt_db']:+4.1f}"
        print(f"{r['clip']:20s} | {fmt('sub_20_120'):>11s} | {fmt('low_120_500'):>11s} | {fmt('mid_500_2k'):>11s} | {fmt('prs_2k_6k'):>11s} | {fmt('brl_6k_12k'):>11s}")

    print("\n=== TABLE C: OPUS/HF BAND-20, STEREO COHERENCE & WATERMARK FLOOR ===")
    print(f"{'Clip':20s} | {'cBas':>5s} {'cLMd':>5s} {'cPrs':>5s} {'cBrl':>5s} {'cAir':>5s} {'cB20':>5s} | {'15.6clf':>7s} {'B20SM':>6s} {'Ultr':>6s} | {'Q4s_dB':>6s} {'Q_ac1':>6s} {'Q_hf1':>6s} {'T_dB':>6s} {'T_ac1':>6s}")
    print("-" * 124)
    for r in results:
        a = r["acoustics"]
        w = r["watermark_floor"]
        print(
            f"{r['clip']:20s} | {a['c_bass']:5.2f} {a['c_lmid']:5.2f} {a['c_pres']:5.2f} {a['c_bril']:5.2f} {a['c_air']:5.2f} {a['c_b20']:5.2f} | "
            f"{a['cliff_156']:+7.1f} {a['b20_sm']:+6.1f} {a['ultra_drop']:+6.1f} | "
            f"{w['quiet4s_rms_db']:+6.1f} {w['quiet4s_ac1s']:+6.3f} {w['quiet4s_ac1s_hf']:+6.3f} {w['tail4s_rms_db']:+6.1f} {w['tail4s_ac1s']:+6.3f}"
        )

    print("\n=== DIRECT PAIRWISE: 01_rem1 vs 10_mcp1 (MID PHASE CANCELLATION dB) ===")
    for k, v in rem1_vs_mcp1.items():
        print(f"  {k:12s}: fix={v['fix_db']:+6.2f} dB, flt={v['flt_db']:+6.2f} dB, r0={v['r0']:+.4f}, lag={v['best_lag_smp']:+d} smp")


if __name__ == "__main__":
    main()
