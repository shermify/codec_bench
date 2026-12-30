"""Deterministic DSP Audio Forensics Engine (Zero-LLM, 100% Reproducible).

Computes ~50 physical, mastering, lossy-codec, stereo/reverb, and musicality/structure
measurements per audio file using exact DSP (ffprobe + numpy/scipy/librosa):
  1. Container & stream metadata (codec, sample rate, channels, bitrate, duration)
  2. True bandwidth & lossy-codec "deep-fry" forensics (eff_bw, brickwall cliff, HF air, spectral holes)
  3. ITU-R BS.1770-4 K-weighted loudness (LUFS-I, LRA, true peak, crest, flat-top clipping, dead air)
  4. Stereo, phase & acoustic-space integrity (mono/fake-stereo, bandwise IACC, anti-phase,
     SM_tail, Bloom, ValWid, ModA, IACC_jump, S/M_Noise — matching FINDINGS.md & SUNO_FORENSICS.md)
  5. Deterministic musicality & structure (BPM, PulseAC, tempo stability CV, key/mode/confidence,
     A440 tuning cents, tonality, HPSS ratio, pick/drum attack sharpness, speech/drone heuristics)
"""

from __future__ import annotations

import io
import json
import math
from pathlib import Path
import subprocess
from typing import Any

import av
import librosa
import numpy as np
from scipy import signal

ANALYSIS_SR = 48000

# Krumhansl-Schmuckler key profiles (C major / C minor)
_KS_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88], dtype=np.float64)
_KS_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17], dtype=np.float64)
_KS_MAJOR = (_KS_MAJOR - _KS_MAJOR.mean()) / _KS_MAJOR.std()
_KS_MINOR = (_KS_MINOR - _KS_MINOR.mean()) / _KS_MINOR.std()
_PITCH_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]

# Exact ITU-R BS.1770-4 K-weighting biquad coefficients at 48,000 Hz
_K_STAGE1_B = np.array([1.53512485958697, -2.69169618940638, 1.19839281085285], dtype=np.float64)
_K_STAGE1_A = np.array([1.0, -1.69065929318241, 0.73248077421585], dtype=np.float64)
_K_STAGE2_B = np.array([1.0, -2.0, 1.0], dtype=np.float64)
_K_STAGE2_A = np.array([1.0, -1.99004745483398, 0.99007225036621], dtype=np.float64)


def probe_container(path: str | Path) -> dict[str, Any]:
    """Read ground-truth container & audio stream metadata via ffprobe."""
    p = Path(path)
    out: dict[str, Any] = {
        "file_ext": p.suffix.lower(),
        "file_size_mb": round(p.stat().st_size / 1e6, 3) if p.exists() else 0.0,
        "codec_name": "unknown",
        "native_sr": 0,
        "native_channels": 0,
        "bit_rate_kbps": 0.0,
        "duration_sec": 0.0,
    }
    try:
        cmd = [
            "ffprobe", "-v", "error", "-select_streams", "a:0",
            "-show_entries", "stream=codec_name,sample_rate,channels,bit_rate,duration:format=duration,bit_rate",
            "-of", "json", str(p),
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True, timeout=20)
        info = json.loads(res.stdout.decode("utf-8", errors="ignore"))
        st = (info.get("streams") or [{}])[0]
        fmt = info.get("format") or {}
        out["codec_name"] = str(st.get("codec_name", "unknown"))
        out["native_sr"] = int(st.get("sample_rate") or 0)
        out["native_channels"] = int(st.get("channels") or 0)
        br = st.get("bit_rate") or fmt.get("bit_rate") or 0
        out["bit_rate_kbps"] = round(float(br) / 1000.0, 1) if br else 0.0
        dur = st.get("duration") or fmt.get("duration") or 0.0
        out["duration_sec"] = round(float(dur), 2)
    except Exception as e:
        out["probe_error"] = str(e)[:120]
    return out


def decode_stereo_48k(path: str | Path, max_sec: float = 600.0) -> np.ndarray | None:
    """Decode audio via ffmpeg to float32 stereo (2, T) @ 48 kHz without artificial hard clipping."""
    cmd = [
        "ffmpeg", "-v", "error", "-t", f"{max_sec:.1f}", "-i", str(path),
        "-f", "f32le", "-acodec", "pcm_f32le", "-ac", "2", "-ar", str(ANALYSIS_SR), "pipe:1",
    ]
    try:
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True, timeout=60)
        raw = np.frombuffer(res.stdout, dtype=np.float32)
        if raw.size < 2 * ANALYSIS_SR:  # < 1 s
            return None
        return raw.reshape(-1, 2).T.copy()  # (2, T)
    except Exception:
        return None


def probe_and_decode_bytes_48k(
    raw_bytes: bytes,
    path: str | Path,
    max_sec: float = 600.0,
) -> tuple[dict[str, Any], np.ndarray | None]:
    """Zero-subprocess, zero-disk-seek probe + 48 kHz stereo float32 decode directly from RAM bytes."""
    p = Path(path)
    meta: dict[str, Any] = {
        "file_ext": p.suffix.lower(),
        "file_size_mb": round(len(raw_bytes) / 1e6, 3),
        "codec_name": "unknown",
        "native_sr": 0,
        "native_channels": 0,
        "bit_rate_kbps": 0.0,
        "duration_sec": 0.0,
    }
    try:
        with av.open(io.BytesIO(raw_bytes), mode="r") as container:
            if not container.streams.audio:
                return meta, None
            st = container.streams.audio[0]
            cc = st.codec_context
            meta["codec_name"] = str(cc.name or "unknown")
            meta["native_sr"] = int(cc.sample_rate or 0)
            meta["native_channels"] = int(cc.channels or 0)
            br = cc.bit_rate or container.bit_rate or 0
            dur = 0.0
            if st.duration is not None and st.time_base is not None:
                dur = float(st.duration * st.time_base)
            elif container.duration is not None:
                dur = float(container.duration) / float(av.time_base)
            if not br and dur > 0:
                br = (len(raw_bytes) * 8.0) / dur
            meta["bit_rate_kbps"] = round(float(br) / 1000.0, 1) if br else 0.0
            meta["duration_sec"] = round(dur, 2)

            resampler = av.audio.resampler.AudioResampler(format="fltp", layout="stereo", rate=ANALYSIS_SR)
            max_samples = int(max_sec * ANALYSIS_SR)
            chunks: list[np.ndarray] = []
            total = 0
            for frame in container.decode(st):
                for rf in resampler.resample(frame):
                    arr = rf.to_ndarray()
                    chunks.append(arr)
                    total += arr.shape[1]
                if total >= max_samples:
                    break
            for rf in resampler.resample(None):
                chunks.append(rf.to_ndarray())
            if not chunks:
                return meta, None
            wav = np.concatenate(chunks, axis=1).astype(np.float32, copy=False)
            if wav.shape[1] > max_samples:
                wav = wav[:, :max_samples]
            if wav.shape[1] < ANALYSIS_SR:
                return meta, None
            if meta["duration_sec"] <= 0.0:
                meta["duration_sec"] = round(wav.shape[1] / float(ANALYSIS_SR), 2)
            return meta, wav
    except Exception as e:
        meta["probe_error"] = str(e)[:120]
        return meta, None


def measure_loudness_clipping_and_activity(wav: np.ndarray, sr: int = ANALYSIS_SR) -> dict[str, float]:
    """Exact ITU-R BS.1770-4 K-weighted LUFS, LRA, true peak, flat-top clipping, and dead-air ratios."""
    T = wav.shape[1]
    dur = T / float(sr)
    L = wav[0].astype(np.float64)
    R = wav[1].astype(np.float64)
    M = 0.5 * (L + R)

    dc_offset = float(max(abs(np.mean(L)), abs(np.mean(R))))
    peak_lin = float(max(np.max(np.abs(L)), np.max(np.abs(R))))
    peak_dbfs = float(20.0 * np.log10(peak_lin + 1e-12))

    # 4x oversampled true peak on a fast stride-safe check around peaks (or full if <= 3 min)
    if T <= 180 * sr:
        tp_l = float(np.max(np.abs(signal.resample_poly(L, 4, 1))))
        tp_r = float(np.max(np.abs(signal.resample_poly(R, 4, 1))))
        true_peak_db = float(20.0 * np.log10(max(tp_l, tp_r) + 1e-12))
    else:
        # Check +/- 0.5s windows around top 10 sample peaks
        idx_p = np.argpartition(np.maximum(np.abs(L), np.abs(R)), -10)[-10:]
        tp = peak_lin
        half = int(0.25 * sr)
        for ix in idx_p:
            s0, s1 = max(0, int(ix) - half), min(T, int(ix) + half)
            tp = max(tp, float(np.max(np.abs(signal.resample_poly(L[s0:s1], 4, 1)))),
                     float(np.max(np.abs(signal.resample_poly(R[s0:s1], 4, 1)))))
        true_peak_db = float(20.0 * np.log10(tp + 1e-12))

    rms_lin = float(np.sqrt(0.5 * (np.mean(L * L) + np.mean(R * R)) + 1e-12))
    rms_dbfs = float(20.0 * np.log10(rms_lin + 1e-12))
    crest_db = float(peak_dbfs - rms_dbfs)

    # K-weighting filter (48 kHz ITU-R BS.1770-4)
    kL = signal.lfilter(_K_STAGE2_B, _K_STAGE2_A, signal.lfilter(_K_STAGE1_B, _K_STAGE1_A, L))
    kR = signal.lfilter(_K_STAGE2_B, _K_STAGE2_A, signal.lfilter(_K_STAGE1_B, _K_STAGE1_A, R))
    e_sum = kL * kL + kR * kR  # stereo weights G_L = G_R = 1.0

    # 400 ms blocks, 100 ms hop for BS.1770-4 integrated LUFS
    blk = int(0.4 * sr)
    hop = int(0.1 * sr)
    if T >= blk:
        cs = np.concatenate([[0.0], np.cumsum(e_sum)])
        starts = np.arange(0, T - blk + 1, hop)
        z = (cs[starts + blk] - cs[starts]) / float(blk)
        l_blk = -0.691 + 10.0 * np.log10(z + 1e-16)
        g1 = z[l_blk > -70.0]
        if len(g1) > 0:
            gamma_r = -0.691 + 10.0 * np.log10(float(np.mean(g1)) + 1e-16) - 10.0
            g2 = z[l_blk > max(-70.0, gamma_r)]
            lufs_i = float(-0.691 + 10.0 * np.log10(float(np.mean(g2)) + 1e-16)) if len(g2) > 0 else -70.0
        else:
            lufs_i = -70.0
    else:
        lufs_i = float(-0.691 + 10.0 * np.log10(float(np.mean(e_sum)) + 1e-16))

    # 3.0 s short-term loudness range (LRA = P95 - P10 of gated 3s blocks)
    blk3 = int(3.0 * sr)
    hop3 = int(0.5 * sr)
    if T >= blk3 + hop3:
        cs = np.concatenate([[0.0], np.cumsum(e_sum)])
        st3 = np.arange(0, T - blk3 + 1, hop3)
        z3 = (cs[st3 + blk3] - cs[st3]) / float(blk3)
        l3 = -0.691 + 10.0 * np.log10(z3 + 1e-16)
        valid3 = l3[l3 > max(-70.0, lufs_i - 20.0)]
        lra_db = float(np.percentile(valid3, 95) - np.percentile(valid3, 10)) if len(valid3) >= 4 else 0.0
    else:
        lra_db = 0.0

    # Clipping detection: both hard pinned (|x| >= 0.995) AND normalized flat-top runs
    # (3+ consecutive samples near peak with |dx| < 1e-5, catches pre-clipped tracks later lowered by -1 dB!)
    clip_pct = float(0.5 * (np.mean(np.abs(L) >= 0.995) + np.mean(np.abs(R) >= 0.995)) * 100.0)
    flat_runs = 0
    for ch in (L, R):
        pk_ch = float(np.max(np.abs(ch)))
        if pk_ch > 0.70:
            near_top = np.abs(ch) >= (0.985 * pk_ch)
            flat_step = np.abs(np.diff(ch)) < 1e-5
            # Run of >= 3 identical flat-topped samples -> 2 consecutive True in (near_top[:-1] & near_top[1:] & flat_step)
            is_flat = near_top[:-1] & near_top[1:] & flat_step
            run3 = is_flat[:-1] & is_flat[1:]
            # Count rising edges of run3
            edges = run3 & np.concatenate([[True], ~run3[:-1]])
            flat_runs += int(np.sum(edges))
    clip_runs_per_min = float(flat_runs / max(dur / 60.0, 1e-3))

    # Activity & dead-air detection (100 ms frames)
    n_f = T // hop
    if n_f > 0:
        m_f = M[: n_f * hop].reshape(n_f, hop)
        f_db = 20.0 * np.log10(np.sqrt(np.mean(m_f * m_f, axis=1) + 1e-12))
        act = f_db > -45.0
        active_ratio = float(np.mean(act))
        act_idx = np.where(act)[0]
        if len(act_idx) > 0:
            lead_silence_s = float(act_idx[0] * 0.1)
            tail_silence_s = float((n_f - 1 - act_idx[-1]) * 0.1)
            # Longest internal dead gap between first and last active frame
            inner = ~act[act_idx[0] : act_idx[-1] + 1]
            if inner.any():
                # Run-length encode inner True stretches
                padded = np.concatenate([[False], inner, [False]])
                starts_g = np.where(padded[1:] & ~padded[:-1])[0]
                ends_g = np.where(~padded[1:] & padded[:-1])[0]
                max_mid_silence_s = float(np.max(ends_g - starts_g) * 0.1)
            else:
                max_mid_silence_s = 0.0
        else:
            lead_silence_s = dur
            tail_silence_s = 0.0
            max_mid_silence_s = dur
    else:
        active_ratio, lead_silence_s, tail_silence_s, max_mid_silence_s = 0.0, dur, 0.0, dur

    return {
        "decoded_dur_s": round(dur, 2),
        "lufs_i": round(lufs_i, 2),
        "lra_db": round(lra_db, 2),
        "rms_dbfs": round(rms_dbfs, 2),
        "peak_dbfs": round(peak_dbfs, 2),
        "true_peak_db": round(true_peak_db, 2),
        "crest_db": round(crest_db, 2),
        "dc_offset": round(dc_offset, 5),
        "clip_pct": round(clip_pct, 4),
        "clip_runs_per_min": round(clip_runs_per_min, 1),
        "active_ratio": round(active_ratio, 3),
        "lead_silence_s": round(lead_silence_s, 1),
        "tail_silence_s": round(tail_silence_s, 1),
        "max_mid_silence_s": round(max_mid_silence_s, 1),
    }


def extract_active_window(wav: np.ndarray, sr: int = ANALYSIS_SR, max_win_s: float = 60.0) -> np.ndarray:
    """Pick the most representative active interior window (up to 60 s) avoiding silent intros/outros."""
    T = wav.shape[1]
    win = int(max_win_s * sr)
    if T <= win:
        return wav
    hop = int(0.5 * sr)
    m = 0.5 * (wav[0] + wav[1])
    n_f = T // hop
    e = np.mean(m[: n_f * hop].reshape(n_f, hop) ** 2, axis=1)
    # Prefer interior [15%, 85%] where sliding mean energy is above median
    win_f = win // hop
    cs = np.concatenate([[0.0], np.cumsum(e)])
    w_e = (cs[win_f:] - cs[:-win_f]) / float(win_f)
    lo = int(0.10 * len(w_e))
    hi = max(lo + 1, int(0.85 * len(w_e)))
    sub = w_e[lo:hi]
    # Pick window closest to P75 energy (typical dense chorus/verse, not quietest intro or clipping outlier)
    target = float(np.percentile(sub, 75))
    best = lo + int(np.argmin(np.abs(sub - target)))
    s0 = best * hop
    return wav[:, s0 : s0 + win]


def measure_bandwidth_and_lossy(wav_win: np.ndarray, sr: int = ANALYSIS_SR, native_sr: int = 48000) -> dict[str, float]:
    """Detect true acoustic bandwidth, MP3/AAC brickwall low-pass cliffs, dull recordings, and swirling spectral holes."""
    m = 0.5 * (wav_win[0].astype(np.float64) + wav_win[1].astype(np.float64))
    n_fft, hop = 4096, 1024
    S = np.abs(librosa.stft(m, n_fft=n_fft, hop_length=hop)) ** 2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)

    # Filter to active STFT frames (top 70% frames above -40 dB relative to track P90)
    f_pow = np.mean(S, axis=0)
    thr = max(1e-12, float(np.percentile(f_pow, 90)) * 1e-4)
    act = f_pow > thr
    S_act = S[:, act] if act.sum() >= 10 else S

    p90_db = 10.0 * np.log10(np.percentile(S_act, 90, axis=1) + 1e-16)
    nyq_cap = min(22500.0, (native_sr * 0.5 if native_sr > 0 else 22050.0) - 400.0)

    b_body = (freqs >= 1000.0) & (freqs <= 4000.0)
    b_sub = (freqs >= 30.0) & (freqs <= 120.0)
    b_air = (freqs >= 12000.0) & (freqs <= min(18000.0, nyq_cap))
    body_db = float(np.median(p90_db[b_body]))
    sub_bass_ratio_db = float(np.median(p90_db[b_sub]) - body_db)
    hf_air_ratio_db = float(np.median(p90_db[b_air]) - body_db) if b_air.any() else -60.0

    # Smooth p90_db over 250 Hz bands to prevent single harmonic dips from faking cutoff
    band_edges = np.arange(500.0, nyq_cap, 250.0)
    band_vals = np.array([
        float(np.median(p90_db[(freqs >= fe) & (freqs < fe + 250.0)])) for fe in band_edges
    ])
    above_40 = band_edges[band_vals >= (body_db - 40.0)]
    above_50 = band_edges[band_vals >= (body_db - 50.0)]
    eff_bw_40 = float(above_40[-1] + 250.0) if len(above_40) > 0 else 0.0
    eff_bw_50 = float(above_50[-1] + 250.0) if len(above_50) > 0 else 0.0

    # Sharp brickwall low-pass cliff detector (stops 2.2 kHz below native Nyquist so 44.1k CD anti-aliasing at 20.2kHz is never flagged!)
    scan_max = min(19800.0, (native_sr * 0.5 if native_sr > 0 else 22050.0) - 2200.0)
    best_drop = 0.0
    cliff_hz = 0.0
    for f_cut in np.arange(10000.0, max(10250.0, scan_max), 250.0):
        lo_m = (freqs >= f_cut - 1000.0) & (freqs < f_cut)
        hi_m = (freqs >= f_cut + 250.0) & (freqs < f_cut + 1500.0)
        far_m = (freqs >= f_cut + 500.0) & (freqs <= min(f_cut + 2500.0, nyq_cap))
        if not (lo_m.any() and hi_m.any() and far_m.any()):
            continue
        e_lo = float(np.median(p90_db[lo_m]))
        e_hi = float(np.median(p90_db[hi_m]))
        e_far = float(np.median(p90_db[far_m]))
        drop = e_lo - e_hi
        # True lossy brickwall: sharp >=14 dB step drop AND floor stays dead (< body - 42 dB) above cutoff
        if drop > best_drop and e_lo > (body_db - 36.0) and e_far < (body_db - 42.0):
            best_drop = drop
            cliff_hz = float(f_cut)

    if best_drop < 14.0:
        cliff_hz = 0.0  # no sharp artificial brickwall detected

    # Spectral holes ("swirling water / birdies" from low-bitrate MP3/AAC zeroing MDCT bands in 4-15 kHz)
    b_mid_hf = (freqs >= 4000.0) & (freqs <= min(15000.0, nyq_cap))
    if b_mid_hf.any() and S_act.shape[1] >= 10:
        body_frame_db = 10.0 * np.log10(np.percentile(S_act[b_body], 90, axis=0) + 1e-16)
        hf_db = 10.0 * np.log10(S_act[b_mid_hf] + 1e-16)
        # Bins dropping > 58 dB below that frame's 1-4 kHz P90 body
        spectral_hole_pct = float(np.mean(hf_db < (body_frame_db[None, :] - 58.0)) * 100.0)
    else:
        spectral_hole_pct = 0.0

    return {
        "eff_bw_40db_hz": round(eff_bw_40, 0),
        "eff_bw_50db_hz": round(eff_bw_50, 0),
        "brickwall_cliff_hz": round(cliff_hz, 0),
        "brickwall_drop_db": round(best_drop, 1),
        "hf_air_ratio_db": round(hf_air_ratio_db, 1),
        "sub_bass_ratio_db": round(sub_bass_ratio_db, 1),
        "spectral_hole_pct": round(spectral_hole_pct, 2),
    }


def measure_stereo_and_acoustics(wav_win: np.ndarray, sr: int = ANALYSIS_SR) -> dict[str, float]:
    """Stereo integrity, mono/fake-stereo detector, anti-phase, and our signature reverb/continuity probes."""
    L = wav_win[0].astype(np.float64)
    R = wav_win[1].astype(np.float64)
    M = 0.5 * (L + R)
    S = 0.5 * (L - R)

    rms_m = float(np.sqrt(np.mean(M * M) + 1e-12))
    rms_s = float(np.sqrt(np.mean(S * S) + 1e-12))
    side_mid_db = float(20.0 * np.log10((rms_s + 1e-12) / (rms_m + 1e-12)))
    lr_diff_db = float(20.0 * np.log10((abs(np.sqrt(np.mean(L * L) + 1e-12) - np.sqrt(np.mean(R * R) + 1e-12)) + 1e-12) / (rms_m + 1e-12)))
    lr_bal_db = float(20.0 * np.log10((np.sqrt(np.mean(L * L) + 1e-12)) / (np.sqrt(np.mean(R * R) + 1e-12))))

    # STFT-based bandwise correlation, anti-phase, valley widening, reverb bloom, and S/M noise
    n_fft, hop = 2048, 512
    SL = librosa.stft(L, n_fft=n_fft, hop_length=hop)
    SR_s = librosa.stft(R, n_fft=n_fft, hop_length=hop)
    SM = 0.5 * (SL + SR_s)
    SS = 0.5 * (SL - SR_s)
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)

    PM = np.abs(SM) ** 2 + 1e-16
    PS = np.abs(SS) ** 2 + 1e-16

    def band_corr(f0: float, f1: float) -> float:
        bm = (freqs >= f0) & (freqs <= f1)
        num = np.sum(np.real(SL[bm] * np.conj(SR_s[bm])))
        den = math.sqrt(float(np.sum(np.abs(SL[bm]) ** 2) * np.sum(np.abs(SR_s[bm]) ** 2)) + 1e-16)
        return float(np.clip(num / den, -1.0, 1.0))

    c_bass = band_corr(20.0, 200.0)
    c_lmid = band_corr(200.0, 1000.0)
    c_pres = band_corr(1000.0, 4000.0)
    c_air = band_corr(6000.0, 16000.0)

    # Framewise anti-phase & IACC jump (50 ms frames)
    fw = int(0.05 * sr)
    nf = len(L) // fw
    if nf >= 10:
        Lf = L[: nf * fw].reshape(nf, fw)
        Rf = R[: nf * fw].reshape(nf, fw)
        num_f = np.sum(Lf * Rf, axis=1)
        den_f = np.sqrt(np.sum(Lf * Lf, axis=1) * np.sum(Rf * Rf, axis=1) + 1e-16)
        act_f = np.mean(Lf * Lf + Rf * Rf, axis=1) > 1e-6
        cf = num_f[act_f] / den_f[act_f] if act_f.sum() >= 5 else num_f / den_f
        anti_pct = float(np.mean(cf < -0.1) * 100.0)
        # Chunk-to-chunk IACC stability over 0.5s blocks
        nb = max(1, len(cf) // 10)
        if nb >= 4:
            cb = np.array([float(np.median(cf[i * 10 : (i + 1) * 10])) for i in range(nb)])
            iacc_jump = float(np.median(np.abs(np.diff(cb))))
        else:
            iacc_jump = 0.0
    else:
        anti_pct, iacc_jump = 0.0, 0.0

    # Valley Stereo Widening (ValWid), SM_tail, Bloom (exact convention from FINDINGS.md)
    bm_mid = (freqs >= 300.0) & (freqs <= 4000.0)
    em_t = np.sum(PM[bm_mid], axis=0)
    es_t = np.sum(PS[bm_mid], axis=0)
    sm_t_db = 10.0 * np.log10((es_t + 1e-16) / (em_t + 1e-16))
    em_db = 10.0 * np.log10(em_t + 1e-16)
    act_t = em_db > (float(np.percentile(em_db, 90)) - 35.0)
    if act_t.sum() >= 20:
        em_a = em_db[act_t]
        sm_a = sm_t_db[act_t]
        p20, p80 = np.percentile(em_a, 20), np.percentile(em_a, 80)
        val_wid = float(np.median(sm_a[em_a <= p20]) - np.median(sm_a[em_a >= p80]))
        sm_tail = float(np.median(sm_a[em_a <= p20]))
        # Diffuse bloom: how much S/M rises 100-250ms after local onset peaks
        env = em_a - np.min(em_a)
        peaks, _ = signal.find_peaks(env, distance=max(4, int(0.15 * sr / hop)), prominence=3.0)
        d_shift = int(0.15 * sr / hop)
        blooms = [sm_a[pk + d_shift] - sm_a[pk] for pk in peaks if pk + d_shift < len(sm_a)]
        bloom = float(np.median(blooms)) if len(blooms) >= 3 else 0.0
    else:
        val_wid, sm_tail, bloom = 0.0, -40.0, 0.0

    # HF Air Modulation (ModA) & Side/Mid HF Noise Ratio (S/M_Noise)
    bm_air = (freqs >= 6000.0) & (freqs <= 16000.0)
    bm_voc = (freqs >= 300.0) & (freqs <= 3400.0)
    env_air = np.sqrt(np.sum(PM[bm_air], axis=0) + 1e-16)
    env_voc = np.sqrt(np.sum(PM[bm_voc], axis=0) + 1e-16)
    mod_air = float(np.std(env_air) / (np.mean(env_air) + 1e-12))
    mod_voc = float(np.std(env_voc) / (np.mean(env_voc) + 1e-12))

    # Spectral flatness of Side vs Mid in 4-16 kHz (catches MP3 joint-stereo HF ringing / harsh side noise)
    bm_sf = (freqs >= 4000.0) & (freqs <= 16000.0)
    sfm_m = float(np.median(np.exp(np.mean(np.log(PM[bm_sf]), axis=0)) / np.mean(PM[bm_sf], axis=0)))
    sfm_s = float(np.median(np.exp(np.mean(np.log(PS[bm_sf]), axis=0)) / np.mean(PS[bm_sf], axis=0)))
    sm_noise = float(sfm_s / (sfm_m + 1e-6))

    return {
        "side_mid_db": round(side_mid_db, 2),
        "lr_bal_db": round(lr_bal_db, 2),
        "c_bass": round(c_bass, 3),
        "c_lmid": round(c_lmid, 3),
        "c_pres": round(c_pres, 3),
        "c_air": round(c_air, 3),
        "anti_pct": round(anti_pct, 2),
        "iacc_jump": round(iacc_jump, 4),
        "sm_tail": round(sm_tail, 2),
        "bloom": round(bloom, 2),
        "val_wid": round(val_wid, 2),
        "mod_voc": round(mod_voc, 3),
        "mod_air": round(mod_air, 3),
        "sfm_s": round(sfm_s, 3),
        "sm_noise": round(sm_noise, 3),
    }


def measure_musicality_and_structure(wav_win: np.ndarray, sr: int = ANALYSIS_SR) -> dict[str, Any]:
    """Deterministic BPM, beat stability, key/mode, A440 tuning, tonality, transients, speech/drone heuristics."""
    m48 = 0.5 * (wav_win[0].astype(np.float64) + wav_win[1].astype(np.float64))
    # Downsample to 24 kHz for fast librosa MIR probes (zero impact on <=12 kHz musicology!)
    m24 = signal.resample_poly(m48, 1, 2).astype(np.float32)
    sr24 = sr // 2
    hop = 256  # 10.67 ms @ 24 kHz
    fps = sr24 / float(hop)

    S = np.abs(librosa.stft(m24, n_fft=1024, hop_length=hop))
    freqs = librosa.fft_frequencies(sr=sr24, n_fft=1024)

    # Tonality (1 - SFM in 200-4k Hz)
    bm = (freqs >= 200.0) & (freqs <= 4000.0)
    p_bm = S[bm] ** 2 + 1e-16
    sfm = float(np.median(np.exp(np.mean(np.log(p_bm), axis=0)) / np.mean(p_bm, axis=0)))
    tonality = float(1.0 - sfm)

    # 1-8 kHz transient / pick-attack sharpness (P95 / P50 positive log-spectral flux)
    b_atk = (freqs >= 1000.0) & (freqs <= 8000.0)
    Sb = np.log1p(10.0 * S[b_atk])
    flux = np.maximum(0.0, np.diff(Sb, axis=1)).mean(axis=0)
    atk_sharpness = float(np.percentile(flux, 95) / (np.percentile(flux, 50) + 1e-6)) if len(flux) > 10 else 1.0

    # Spectral centroid
    p_all = S ** 2 + 1e-16
    centroid_hz = float(np.median(np.sum(freqs[:, None] * p_all, axis=0) / np.sum(p_all, axis=0)))

    # HPSS harmonic vs percussive energy share
    H, P = librosa.decompose.hpss(S, margin=1.5)
    eh, ep = float(np.sum(H ** 2)), float(np.sum(P ** 2))
    hpss_harm_ratio = float(eh / (eh + ep + 1e-12))

    # Onset strength, PulseAC, global BPM & local tempo stability (CV across 10s chunks)
    ons = librosa.onset.onset_strength(S=librosa.amplitude_to_db(S + 1e-6), sr=sr24, hop_length=hop)
    ons_z = ons - np.mean(ons)
    ac = np.correlate(ons_z, ons_z, mode="full")[len(ons_z) - 1 :]
    ac = ac / (ac[0] + 1e-12)
    i0, i1 = int(0.30 * fps), min(len(ac), int(1.20 * fps))
    pulse_ac = float(np.max(ac[i0:i1])) if i1 > i0 else 0.0
    beat_strength = float(np.percentile(ons, 95) / (np.percentile(ons, 50) + 1e-6))
    onset_rate_hz = float(len(librosa.onset.onset_detect(onset_envelope=ons, sr=sr24, hop_length=hop)) / max(len(m24) / sr24, 1.0))

    try:
        tempo_arr = librosa.feature.tempo(onset_envelope=ons, sr=sr24, hop_length=hop)
        bpm = float(tempo_arr[0]) if np.ndim(tempo_arr) > 0 else float(tempo_arr)
    except Exception:
        bpm = 0.0

    # Local tempo stability across 10s sub-windows (catches tempo-drifting amateur jams & rubato)
    seg_f = int(10.0 * fps)
    local_bpms = []
    for k0 in range(0, len(ons) - seg_f + 1, seg_f // 2):
        try:
            t_loc = librosa.feature.tempo(onset_envelope=ons[k0 : k0 + seg_f], sr=sr24, hop_length=hop)
            tb = float(t_loc[0]) if np.ndim(t_loc) > 0 else float(t_loc)
            if tb > 20.0:
                # Fold octave errors onto global bpm
                if bpm > 20.0:
                    for mult in (0.5, 2.0):
                        if abs(tb * mult - bpm) < abs(tb - bpm):
                            tb *= mult
                local_bpms.append(tb)
        except Exception:
            pass
    tempo_cv = float(np.std(local_bpms) / (np.mean(local_bpms) + 1e-6)) if len(local_bpms) >= 3 else 0.0

    # Key/mode via Krumhansl-Schmuckler on harmonic chroma + A440 tuning deviation (cents)
    chroma = librosa.feature.chroma_stft(S=H ** 2, sr=sr24, n_fft=1024, hop_length=hop)
    c_mean = np.mean(chroma, axis=1).astype(np.float64)
    c_std = c_mean.std()
    if c_std > 1e-6:
        cn = (c_mean - c_mean.mean()) / c_std
        scores = []
        for shift in range(12):
            scores.append((float(np.dot(cn, np.roll(_KS_MAJOR, shift)) / 12.0), f"{_PITCH_NAMES[shift]} maj"))
            scores.append((float(np.dot(cn, np.roll(_KS_MINOR, shift)) / 12.0), f"{_PITCH_NAMES[shift]} min"))
        scores.sort(reverse=True)
        key_name = scores[0][1]
        key_conf = float(scores[0][0] - scores[1][0])
    else:
        key_name, key_conf = "unknown", 0.0

    try:
        tuning_cents = float(librosa.estimate_tuning(S=H, sr=sr24, n_fft=1024) * 100.0)
    except Exception:
        tuning_cents = 0.0

    # Speech / podcast & static-drone heuristics (pure DSP!)
    b_voc = (freqs >= 300.0) & (freqs <= 3400.0)
    voc_energy_ratio = float(np.sum(p_all[b_voc]) / (np.sum(p_all) + 1e-12))
    env_v = np.sqrt(np.sum(p_all[b_voc], axis=0) + 1e-16)
    env_v = env_v - np.mean(env_v)
    if len(env_v) >= 64:
        mod_spec = np.abs(np.fft.rfft(env_v)) ** 2
        mod_f = np.fft.rfftfreq(len(env_v), d=1.0 / fps)
        m_syll = (mod_f >= 3.0) & (mod_f <= 7.0)
        m_tot = (mod_f >= 0.5) & (mod_f <= 20.0)
        syllabic_mod_4hz = float(np.sum(mod_spec[m_syll]) / (np.sum(mod_spec[m_tot]) + 1e-12))
    else:
        syllabic_mod_4hz = 0.0

    # Structural richness: variance of 1-second timbral MFCC[1:13] vectors (drop c0 energy so cosine distance measures true timbre change!)
    mfcc = librosa.feature.mfcc(S=librosa.power_to_db(p_all + 1e-12), sr=sr24, n_mfcc=13)[1:]
    sec_step = max(1, int(fps))
    n_sec = mfcc.shape[1] // sec_step
    if n_sec >= 6:
        m_sec = np.array([mfcc[:, i * sec_step : (i + 1) * sec_step].mean(axis=1) for i in range(n_sec)])
        m_norm = m_sec / (np.linalg.norm(m_sec, axis=1, keepdims=True) + 1e-8)
        sim = m_norm @ m_norm.T
        # Mean off-diagonal cosine distance (0.0 = identical static loop/drone, ~0.08-0.50 = real evolving music)
        tri = sim[np.triu_indices(n_sec, k=2)]
        struct_diversity = float(1.0 - np.mean(tri))
        step_dist = np.linalg.norm(np.diff(m_norm, axis=0), axis=1)
        struct_change_rate = float(np.mean(step_dist))
    else:
        struct_diversity, struct_change_rate = 0.0, 0.0

    return {
        "bpm": round(bpm, 1),
        "pulse_ac": round(pulse_ac, 3),
        "beat_strength": round(beat_strength, 2),
        "tempo_cv": round(tempo_cv, 3),
        "onset_rate_hz": round(onset_rate_hz, 2),
        "tonality": round(tonality, 3),
        "atk_sharpness": round(atk_sharpness, 2),
        "centroid_hz": round(centroid_hz, 0),
        "hpss_harm_ratio": round(hpss_harm_ratio, 3),
        "key_name": key_name,
        "key_conf": round(key_conf, 3),
        "tuning_cents": round(tuning_cents, 1),
        "voc_energy_ratio": round(voc_energy_ratio, 3),
        "syllabic_mod_4hz": round(syllabic_mod_4hz, 3),
        "struct_diversity": round(struct_diversity, 4),
        "struct_change_rate": round(struct_change_rate, 3),
    }


def analyze_track(
    path: str | Path,
    extra_meta: dict[str, Any] | None = None,
    raw_bytes: bytes | None = None,
) -> dict[str, Any]:
    """Run the complete deterministic DSP forensic battery on one audio file (disk or RAM bytes)."""
    rec: dict[str, Any] = dict(extra_meta or {})
    rec["path"] = str(path)
    if raw_bytes is not None:
        meta, wav = probe_and_decode_bytes_48k(raw_bytes, path)
        rec.update(meta)
        if wav is None:
            # Rare container edge-case fallback to ffmpeg subprocess
            meta = probe_container(path)
            rec.update(meta)
            wav = decode_stereo_48k(path)
    else:
        meta = probe_container(path)
        rec.update(meta)
        wav = decode_stereo_48k(path)

    if wav is None:
        rec["decode_ok"] = False
        return rec

    rec["decode_ok"] = True
    rec.update(measure_loudness_clipping_and_activity(wav, sr=ANALYSIS_SR))
    win = extract_active_window(wav, sr=ANALYSIS_SR, max_win_s=60.0)
    rec.update(measure_bandwidth_and_lossy(win, sr=ANALYSIS_SR, native_sr=int(meta["native_sr"] or 48000)))
    rec.update(measure_stereo_and_acoustics(win, sr=ANALYSIS_SR))
    rec.update(measure_musicality_and_structure(win, sr=ANALYSIS_SR))
    return rec
