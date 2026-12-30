"""Time-domain, phase sensitivity, transient sharpness, and HPSS harmonic/percussive metrics."""

from __future__ import annotations

import librosa
import numpy as np
from scipy import signal

from codec_bench.audio import align_signals, match_length, peak_db, rms_db
from codec_bench.metrics.spectral import mr_stft_metrics


def _si_sdr(ref: np.ndarray, est: np.ndarray, eps: float = 1e-10) -> float:
    """Scale-invariant signal-to-distortion ratio in dB across all channels."""
    r = ref.reshape(-1).astype(np.float64)
    e = est.reshape(-1).astype(np.float64)
    r = r - np.mean(r)
    e = e - np.mean(e)
    r_energy = float(np.dot(r, r))
    if r_energy < eps:
        return 0.0
    alpha = float(np.dot(e, r)) / (r_energy + eps)
    target = alpha * r
    noise = e - target
    return float(10.0 * np.log10((np.dot(target, target) + eps) / (np.dot(noise, noise) + eps)))


def _envelope_correlation(ref: np.ndarray, est: np.ndarray, sr: int, win_ms: float = 5.0) -> float:
    """Phase-blind short-window RMS amplitude envelope Pearson correlation."""
    win = max(8, int(round(sr * win_ms / 1000.0)))
    hop = max(4, win // 2)
    r_m = np.mean(ref, axis=0).astype(np.float64)
    e_m = np.mean(est, axis=0).astype(np.float64)
    n_frames = (len(r_m) - win) // hop + 1
    if n_frames < 4:
        return 1.0
    env_r = np.array([np.sqrt(np.mean(r_m[i * hop : i * hop + win] ** 2)) for i in range(n_frames)])
    env_e = np.array([np.sqrt(np.mean(e_m[i * hop : i * hop + win] ** 2)) for i in range(n_frames)])
    if np.std(env_r) < 1e-12 or np.std(env_e) < 1e-12:
        return 1.0
    return float(np.corrcoef(env_r, env_e)[0, 1])


def waveform_and_phase_metrics(ref: np.ndarray, est: np.ndarray, sr: int) -> dict[str, float]:
    """Compute lag-aligned & raw SI-SDR, phase-blind envelope correlation, level drift, DC offset."""
    ref_raw, est_raw = match_length(ref, est)
    si_sdr_raw = _si_sdr(ref_raw, est_raw)

    ref_al, est_al, lag = align_signals(ref_raw, est_raw, max_lag=256)
    si_sdr_aligned = _si_sdr(ref_al, est_al)

    env_corr = _envelope_correlation(ref_al, est_al, sr, win_ms=5.0)
    rms_delta = rms_db(est_al) - rms_db(ref_al)
    crest_ref = peak_db(ref_al) - rms_db(ref_al)
    crest_est = peak_db(est_al) - rms_db(est_al)

    # DC offset introduced by codec (dBFS)
    dc_est = float(np.max(np.abs(np.mean(est_al, axis=-1))))
    dc_db = float(20.0 * np.log10(dc_est + 1e-12))

    # Peak overshoot (> 0 dBFS) on slammed masters
    est_peak_lin = float(np.max(np.abs(est_al)))
    peak_overshoot_db = float(max(0.0, 20.0 * np.log10(max(est_peak_lin, 1e-12))))
    overshoot_pct = float(np.mean(np.abs(est_al) > 1.0) * 100.0)

    # Waveform Pearson correlation (aligned)
    r_flat = ref_al.reshape(-1)
    e_flat = est_al.reshape(-1)
    if np.std(r_flat) > 1e-12 and np.std(e_flat) > 1e-12:
        wav_corr = float(np.corrcoef(r_flat, e_flat)[0, 1])
    else:
        wav_corr = 0.0

    # Phase resynthesis index: high envelope correlation but low waveform correlation indicates
    # a decoder that reconstructs plausible phase rather than preserving exact waveform phase!
    phase_resynthesis_gap = float(max(0.0, env_corr - max(0.0, wav_corr)))

    return {
        "estimated_lag_samples": float(lag),
        "si_sdr_db": si_sdr_aligned,
        "si_sdr_unaligned_db": si_sdr_raw,
        "waveform_corr": wav_corr,
        "envelope_corr": env_corr,
        "phase_resynthesis_gap": phase_resynthesis_gap,
        "rms_level_delta_db": rms_delta,
        "crest_factor_delta_db": crest_est - crest_ref,
        "peak_overshoot_db": peak_overshoot_db,
        "overshoot_samples_pct": overshoot_pct,
        "dc_offset_db": dc_db,
    }


def transient_and_hpss_metrics(ref: np.ndarray, est: np.ndarray, sr: int) -> dict[str, float]:
    """Onset sharpness preservation and Harmonic-Percussive Source Separation distortion split."""
    ref_al, est_al, _ = align_signals(ref, est, max_lag=256)
    ref_m = np.mean(ref_al, axis=0)
    est_m = np.mean(est_al, axis=0)

    # Spectral flux onset envelope correlation & peak sharpness ratio
    ons_ref = librosa.onset.onset_strength(y=ref_m, sr=sr, hop_length=256)
    ons_est = librosa.onset.onset_strength(y=est_m, sr=sr, hop_length=256)
    m = min(len(ons_ref), len(ons_est))
    ons_ref, ons_est = ons_ref[:m], ons_est[:m]
    if np.std(ons_ref) > 1e-8 and np.std(ons_est) > 1e-8:
        onset_corr = float(np.corrcoef(ons_ref, ons_est)[0, 1])
    else:
        onset_corr = 1.0

    # 95th percentile onset strength ratio (<1.0 = smeared/softened attacks)
    p95_ref = float(np.percentile(ons_ref, 95)) + 1e-8
    p95_est = float(np.percentile(ons_est, 95)) + 1e-8
    transient_sharpness_ratio = p95_est / p95_ref

    # HPSS split distortion: compare harmonic and percussive reconstructions separately
    h_ref, p_ref = librosa.effects.hpss(ref_m, margin=2.0)
    h_est, p_est = librosa.effects.hpss(est_m, margin=2.0)
    h_err = mr_stft_metrics(h_ref[np.newaxis, :], h_est[np.newaxis, :], sr, fft_sizes=(512, 2048))[
        "mr_stft_combined"
    ]
    p_err = mr_stft_metrics(p_ref[np.newaxis, :], p_est[np.newaxis, :], sr, fft_sizes=(256, 1024))[
        "mr_stft_combined"
    ]

    return {
        "onset_envelope_corr": onset_corr,
        "transient_sharpness_ratio": float(transient_sharpness_ratio),
        "hpss_harmonic_mrstft": float(h_err),
        "hpss_percussive_mrstft": float(p_err),
    }
