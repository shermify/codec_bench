"""Stereo imaging, Mid/Side drift, Inter-Channel Phase/Level Difference, and mono-sum forensics."""

from __future__ import annotations

import numpy as np
from scipy import signal

from codec_bench.audio import align_signals
from codec_bench.metrics.spectral import mr_stft_metrics


def stereo_geometry_metrics(ref: np.ndarray, est: np.ndarray, sr: int) -> dict[str, float | None]:
    """Evaluate stereo imaging, IPD/ILD fidelity, Mid/Side balance, and mono-sum compatibility."""
    if ref.shape[0] < 2 or est.shape[0] < 2:
        return {}

    ref_al, est_al, _ = align_signals(ref, est, max_lag=256)
    eps = 1e-10

    ref_l, ref_r = ref_al[0], ref_al[1]
    est_l, est_r = est_al[0], est_al[1]

    # Mid / Side decomposition
    mid_ref = 0.5 * (ref_l + ref_r)
    side_ref = 0.5 * (ref_l - ref_r)
    mid_est = 0.5 * (est_l + est_r)
    side_est = 0.5 * (est_l - est_r)

    e_mid_ref = float(np.mean(mid_ref**2))
    e_side_ref = float(np.mean(side_ref**2))
    e_mid_est = float(np.mean(mid_est**2))
    e_side_est = float(np.mean(side_est**2))

    # Side-to-Mid energy ratio drift in dB (negative = stereo collapse/narrowing, positive = spurious side energy)
    if e_side_ref > 1e-9 and e_mid_ref > 1e-9:
        sm_ref_db = 10.0 * np.log10((e_side_ref + eps) / (e_mid_ref + eps))
        sm_est_db = 10.0 * np.log10((e_side_est + eps) / (e_mid_est + eps))
        side_mid_drift_db: float | None = float(sm_est_db - sm_ref_db)
    else:
        side_mid_drift_db = None

    # Overall L/R correlation error
    def _corr(a: np.ndarray, b: np.ndarray) -> float:
        if np.std(a) < 1e-10 or np.std(b) < 1e-10:
            return 1.0
        return float(np.corrcoef(a, b)[0, 1])

    lr_corr_ref = _corr(ref_l, ref_r)
    lr_corr_est = _corr(est_l, est_r)
    lr_corr_abs_err = abs(lr_corr_est - lr_corr_ref)

    # STFT-domain Inter-Channel Phase Difference (IPD) & Level Difference (ILD)
    n_fft = 2048
    hop = 512
    win = np.hanning(n_fft).astype(np.float32)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)

    _, _, z_rl = signal.stft(ref_l, nperseg=n_fft, noverlap=n_fft - hop, window=win)
    _, _, z_rr = signal.stft(ref_r, nperseg=n_fft, noverlap=n_fft - hop, window=win)
    _, _, z_el = signal.stft(est_l, nperseg=n_fft, noverlap=n_fft - hop, window=win)
    _, _, z_er = signal.stft(est_r, nperseg=n_fft, noverlap=n_fft - hop, window=win)

    # Energy weights from reference (only evaluate where both channels carry meaningful energy)
    w_mag = np.sqrt(np.abs(z_rl) * np.abs(z_rr))
    energy_mask = w_mag > (np.max(w_mag) * 1e-3 + eps)

    # Complex cross-spectrum angle gives exact IPD = angle(L * conj(R))
    ipd_ref = np.angle(z_rl * np.conj(z_rr) + eps)
    ipd_est = np.angle(z_el * np.conj(z_er) + eps)
    # Circular phase difference in [0, pi]
    ipd_diff = np.abs(np.angle(np.exp(1j * (ipd_est - ipd_ref))))

    # ILD in dB = 20 * log10(|L| / |R|)
    ild_ref = 20.0 * np.log10((np.abs(z_rl) + 1e-6) / (np.abs(z_rr) + 1e-6))
    ild_est = 20.0 * np.log10((np.abs(z_el) + 1e-6) / (np.abs(z_er) + 1e-6))
    ild_err = np.abs(ild_est - ild_ref)

    def _band_weighted_mean(arr: np.ndarray, f_lo: float, f_hi: float) -> float | None:
        fmask = (freqs >= f_lo) & (freqs < f_hi)
        sub_mask = energy_mask[fmask, :]
        if not np.any(sub_mask):
            return None
        w = w_mag[fmask, :][sub_mask]
        v = arr[fmask, :][sub_mask]
        return float(np.sum(w * v) / (np.sum(w) + eps))

    ipd_low = _band_weighted_mean(ipd_diff, 30.0, 300.0)
    ipd_mid = _band_weighted_mean(ipd_diff, 300.0, 4000.0)
    ipd_high = _band_weighted_mean(ipd_diff, 4000.0, min(18000.0, sr * 0.48))
    ild_mean = _band_weighted_mean(ild_err, 40.0, min(18000.0, sr * 0.48))

    # Mono-sum compatibility penalty: if L/R phase drifts, summing to mono degrades worse than stereo!
    stereo_err = mr_stft_metrics(ref_al, est_al, sr, fft_sizes=(512, 2048))["mr_stft_combined"]
    if e_mid_ref > 1e-6:
        mono_err = mr_stft_metrics(
            mid_ref[np.newaxis, :], mid_est[np.newaxis, :], sr, fft_sizes=(512, 2048)
        )["mr_stft_combined"]
        mono_collapse_ratio = float(mono_err / max(stereo_err, 1e-6))
    else:
        mono_collapse_ratio = None

    return {
        "side_mid_drift_db": side_mid_drift_db,
        "lr_corr_abs_err": float(lr_corr_abs_err),
        "ipd_err_low_rad": ipd_low,
        "ipd_err_mid_rad": ipd_mid,
        "ipd_err_high_rad": ipd_high,
        "ild_err_db": ild_mean,
        "mono_collapse_ratio": mono_collapse_ratio,
    }
