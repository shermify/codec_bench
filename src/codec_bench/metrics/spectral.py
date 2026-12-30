"""Spectral, multi-resolution STFT, auditory band, bandwidth, and timbre distortion metrics."""

from __future__ import annotations

from typing import Any

import librosa
import numpy as np
from scipy import signal

from codec_bench.audio import match_length


def _stft_mag(x: np.ndarray, n_fft: int, hop_length: int) -> np.ndarray:
    """Compute magnitude STFT for (C, T) -> (C, F, Frames)."""
    mags = []
    win = np.hanning(n_fft).astype(np.float32)
    for ch in range(x.shape[0]):
        _, _, z = signal.stft(
            x[ch],
            nperseg=n_fft,
            noverlap=n_fft - hop_length,
            window=win,
            boundary="zeros",
            padded=True,
        )
        mags.append(np.abs(z).astype(np.float32))
    return np.stack(mags, axis=0)


def mr_stft_metrics(
    ref: np.ndarray,
    est: np.ndarray,
    sr: int,
    fft_sizes: tuple[int, ...] = (256, 512, 1024, 2048),
) -> dict[str, float]:
    """Multi-resolution STFT spectral convergence, log-magnitude L1, and log-Mel L1."""
    ref, est = match_length(ref, est)
    eps = 1e-6

    sc_list: list[float] = []
    log_l1_list: list[float] = []

    for n_fft in fft_sizes:
        hop = n_fft // 4
        if ref.shape[-1] < n_fft:
            continue
        s_ref = _stft_mag(ref, n_fft, hop)
        s_est = _stft_mag(est, n_fft, hop)

        num = float(np.linalg.norm(s_ref - s_est))
        den = float(np.linalg.norm(s_ref)) + eps
        sc_list.append(num / den)

        log_l1 = float(np.mean(np.abs(np.log(s_ref + eps) - np.log(s_est + eps))))
        log_l1_list.append(log_l1)

    mr_sc = float(np.mean(sc_list)) if sc_list else 0.0
    mr_log = float(np.mean(log_l1_list)) if log_l1_list else 0.0

    # 128-bin Mel spectrogram dB L1 error (perceptually spaced frequency axis)
    mel_errs = []
    for ch in range(ref.shape[0]):
        m_ref = librosa.feature.melspectrogram(
            y=ref[ch], sr=sr, n_fft=2048, hop_length=512, n_mels=128, fmin=20.0, fmax=min(20000.0, sr * 0.49)
        )
        m_est = librosa.feature.melspectrogram(
            y=est[ch], sr=sr, n_fft=2048, hop_length=512, n_mels=128, fmin=20.0, fmax=min(20000.0, sr * 0.49)
        )
        db_ref = 10.0 * np.log10(np.maximum(m_ref, 1e-10))
        db_est = 10.0 * np.log10(np.maximum(m_est, 1e-10))
        mel_errs.append(float(np.mean(np.abs(db_ref - db_est))))

    return {
        "mr_stft_sc": mr_sc,
        "mr_stft_log_mag": mr_log,
        "mr_stft_combined": mr_sc + mr_log,
        "mel_l1_db": float(np.mean(mel_errs)) if mel_errs else 0.0,
    }


def bandwise_spectral_metrics(
    ref: np.ndarray,
    est: np.ndarray,
    sr: int,
) -> tuple[dict[str, float | None], dict[str, Any]]:
    """Compute musical-band spectral errors, HF energy retention, bandwidth rolloff, and timbre deltas."""
    ref, est = match_length(ref, est)
    eps = 1e-12

    n_fft = 4096
    hop = 1024
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    s_ref = _stft_mag(ref, n_fft, hop)  # (C, F, T)
    s_est = _stft_mag(est, n_fft, hop)

    # Power spectra averaged over channels and time
    psd_ref = np.mean(s_ref**2, axis=(0, 2)) + eps
    psd_est = np.mean(s_est**2, axis=(0, 2)) + eps
    psd_err = np.mean((s_ref - s_est) ** 2, axis=(0, 2)) + eps

    bands = [
        ("sub_20_80", 20.0, 80.0),
        ("bass_80_250", 80.0, 250.0),
        ("lowmid_250_1k", 250.0, 1000.0),
        ("highmid_1k_4k", 1000.0, 4000.0),
        ("presence_4k_10k", 4000.0, 10000.0),
        ("air_10k_20k", 10000.0, min(20000.0, sr * 0.49)),
    ]

    band_curve: list[dict[str, Any]] = []
    metrics: dict[str, float | None] = {}

    for bname, f_lo, f_hi in bands:
        mask = (freqs >= f_lo) & (freqs < f_hi)
        if not np.any(mask):
            continue
        p_r = float(np.sum(psd_ref[mask]))
        p_e = float(np.sum(psd_est[mask]))
        p_d = float(np.sum(psd_err[mask]))
        # Spectral SNR in band (higher = cleaner)
        band_snr_db = float(10.0 * np.log10((p_r + eps) / (p_d + eps)))
        # Energy retention ratio in dB (0 = matched, negative = attenuated/muffled, positive = boosted/fizzy)
        retention_db = float(10.0 * np.log10((p_e + eps) / (p_r + eps)))
        band_curve.append(
            {
                "band": bname,
                "f_lo": f_lo,
                "f_hi": f_hi,
                "snr_db": round(band_snr_db, 3),
                "retention_db": round(retention_db, 3),
            }
        )
        metrics[f"band_snr_{bname}_db"] = band_snr_db

    # Dedicated high-frequency retention metrics
    mask_10_20 = (freqs >= 10000.0) & (freqs <= min(20000.0, sr * 0.49))
    mask_14_20 = (freqs >= 14000.0) & (freqs <= min(20000.0, sr * 0.49))
    if np.any(mask_10_20) and np.sum(psd_ref[mask_10_20]) > 1e-10:
        metrics["hf_retention_10k_20k_db"] = float(
            10.0 * np.log10((np.sum(psd_est[mask_10_20]) + eps) / (np.sum(psd_ref[mask_10_20]) + eps))
        )
    else:
        metrics["hf_retention_10k_20k_db"] = None

    if np.any(mask_14_20) and np.sum(psd_ref[mask_14_20]) > 1e-10:
        metrics["hf_retention_14k_20k_db"] = float(
            10.0 * np.log10((np.sum(psd_est[mask_14_20]) + eps) / (np.sum(psd_ref[mask_14_20]) + eps))
        )
    else:
        metrics["hf_retention_14k_20k_db"] = None

    # Estimate -6 dB bandwidth cutoff on active reference frequencies (where ref PSD is within 55 dB of peak)
    peak_ref = float(np.max(psd_ref))
    active = (psd_ref > peak_ref * 1e-5) & (freqs >= 1000.0)
    cutoff_hz: float | None = None
    if np.any(active):
        # Smooth ratio across 15 frequency bins (~160 Hz) to avoid single-bin notches
        ratio_db = 10.0 * np.log10(psd_est / psd_ref)
        kernel = np.ones(15) / 15.0
        smooth_ratio = np.convolve(ratio_db, kernel, mode="same")
        active_idx = np.where(active)[0]
        # Scan downward from highest active frequency to find where response stays above -6 dB
        above = active_idx[smooth_ratio[active_idx] >= -6.0]
        if len(above) > 0:
            cutoff_hz = float(freqs[above[-1]])
        else:
            cutoff_hz = float(freqs[active_idx[0]])
    metrics["bandwidth_cutoff_m6db_hz"] = cutoff_hz

    # Spectral centroid delta (Hz) & Spectral flatness delta (dB) — metallicness/noisiness probe
    ref_mono = np.mean(ref, axis=0)
    est_mono = np.mean(est, axis=0)
    cent_ref = float(np.mean(librosa.feature.spectral_centroid(y=ref_mono, sr=sr, n_fft=2048, hop_length=512)))
    cent_est = float(np.mean(librosa.feature.spectral_centroid(y=est_mono, sr=sr, n_fft=2048, hop_length=512)))
    metrics["spectral_centroid_delta_hz"] = cent_est - cent_ref

    flat_ref = float(np.mean(librosa.feature.spectral_flatness(y=ref_mono, n_fft=2048, hop_length=512)))
    flat_est = float(np.mean(librosa.feature.spectral_flatness(y=est_mono, n_fft=2048, hop_length=512)))
    metrics["spectral_flatness_delta_db"] = float(
        10.0 * np.log10((flat_est + 1e-10) / (flat_ref + 1e-10))
    )

    return metrics, {"bandwise_spectral": band_curve}
