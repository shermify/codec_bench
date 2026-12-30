"""Out-of-the-box forensic artifact detectors: grid/patch modulation, pre-ringing, IMD, aliasing, silence floor."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import signal

from codec_bench.audio import align_signals, rms_db
from codec_bench.metrics.spectral import mr_stft_metrics
from codec_bench.types import AudioSignal, CodecSpec


def detect_grid_modulation_artifacts(
    ref: np.ndarray,
    est: np.ndarray,
    sr: int,
    spec: CodecSpec,
) -> tuple[dict[str, float | None], dict[str, Any]]:
    """Detect periodic frame-boundary or patch-grid modulation artifacts (chugging / checkerboard buzz).

    Analyzes the modulation spectrum (FFT of the short-window residual energy envelope) at:
      - Codec latent frame rate (e.g., 10.77 Hz for SAME, 150 Hz for EnCodec) and harmonics
      - Codec patch rate (e.g., 172.27 Hz for SAME 256-sample patches)
      - Strongest anomalous periodic peak anywhere in 4–300 Hz.
    """
    ref_al, est_al, _ = align_signals(ref, est, max_lag=256)
    residual = np.mean(est_al - ref_al, axis=0).astype(np.float64)

    # Decimate residual envelope to ~1000 Hz sample rate so 4–350 Hz modulation is crisp & fast
    env_sr = 1000.0
    decim = max(1, int(round(sr / env_sr)))
    actual_env_sr = sr / decim
    # Instantaneous magnitude envelope with mild anti-alias smoothing
    abs_res = np.abs(residual)
    kernel = np.ones(decim, dtype=np.float64) / decim
    env = np.convolve(abs_res, kernel, mode="same")[::decim]
    env = env - np.mean(env)
    if len(env) < 128 or np.std(env) < 1e-10:
        return {
            "grid_frame_rate_prominence_db": 0.0,
            "grid_patch_rate_prominence_db": None,
            "grid_max_anomaly_db": 0.0,
            "grid_max_anomaly_hz": 0.0,
        }, {}

    win = np.hanning(len(env))
    spec_mag = np.abs(np.fft.rfft(env * win)) + 1e-12
    spec_db = 20.0 * np.log10(spec_mag)
    mod_freqs = np.fft.rfftfreq(len(env), d=1.0 / actual_env_sr)

    # Local median baseline across +-20 bins (~4–8 Hz) to isolate narrowband periodic spikes
    def _prominence_at(target_hz: float, tol_hz: float = 1.5) -> float | None:
        if target_hz <= 2.0 or target_hz >= actual_env_sr * 0.45:
            return None
        mask = np.abs(mod_freqs - target_hz) <= tol_hz
        bg_mask = (np.abs(mod_freqs - target_hz) > tol_hz) & (np.abs(mod_freqs - target_hz) <= max(12.0, tol_hz * 8))
        if not np.any(mask) or not np.any(bg_mask):
            return None
        peak = float(np.max(spec_db[mask]))
        bg = float(np.median(spec_db[bg_mask]))
        return peak - bg

    # Check codec latent frame rate and 2x harmonic
    f_lat = spec.latent_rate_hz
    prom_lat_1 = _prominence_at(f_lat, tol_hz=max(1.0, 0.03 * f_lat))
    prom_lat_2 = _prominence_at(2.0 * f_lat, tol_hz=max(1.5, 0.03 * 2.0 * f_lat))
    lat_proms = [p for p in (prom_lat_1, prom_lat_2) if p is not None]
    frame_prom = max(lat_proms) if lat_proms else None

    # Check sub-frame patch rate if applicable (e.g., 44100/256 = 172.27 Hz for SAME)
    patch_prom = None
    if spec.patch_size:
        f_patch = spec.sample_rate / float(spec.patch_size)
        patch_prom = _prominence_at(f_patch, tol_hz=max(1.5, 0.02 * f_patch))

    # Overall strongest periodic modulation spike in 5..300 Hz
    band = (mod_freqs >= 5.0) & (mod_freqs <= min(300.0, actual_env_sr * 0.45))
    max_anom_db = 0.0
    max_anom_hz = 0.0
    if np.any(band):
        b_idx = np.where(band)[0]
        # Compute sliding median baseline
        b_vals = spec_db[b_idx]
        med_bg = signal.medfilt(b_vals, kernel_size=min(21, len(b_vals) | 1))
        excess = b_vals - med_bg
        best_i = int(np.argmax(excess))
        max_anom_db = float(excess[best_i])
        max_anom_hz = float(mod_freqs[b_idx[best_i]])

    return (
        {
            "grid_frame_rate_prominence_db": frame_prom,
            "grid_patch_rate_prominence_db": patch_prom,
            "grid_max_anomaly_db": max_anom_db,
            "grid_max_anomaly_hz": max_anom_hz,
        },
        {
            "mod_spectrum_hz": [round(float(f), 2) for f in mod_freqs[band][::4]] if np.any(band) else [],
            "mod_spectrum_db": [round(float(v), 2) for v in spec_db[band][::4]] if np.any(band) else [],
        },
    )


def probe_specific_forensics(
    ref_sig: AudioSignal,
    est_sig: AudioSignal,
) -> dict[str, float | None]:
    """Run targeted precision diagnostics tailored to each synthetic probe's ground truth."""
    ptype = ref_sig.probe_type
    if not ptype or ptype == "real_music":
        return {}

    sr = ref_sig.sample_rate
    ref, est, _ = align_signals(ref_sig.waveform, est_sig.waveform, max_lag=256)
    meta = ref_sig.metadata
    eps = 1e-12

    if ptype == "impulse_train":
        positions = meta.get("impulse_positions", [])
        pre_ratios_db = []
        peak_attens_db = []
        width_ratios = []
        ref_m = np.mean(ref, axis=0)
        est_m = np.mean(est, axis=0)
        pre_lo = int(0.018 * sr)  # 18 ms before impulse
        pre_hi = int(0.002 * sr)  # 2 ms before impulse (outside main sinc lobe)
        post_w = int(0.015 * sr)
        for pos in positions:
            if pos - pre_lo < 0 or pos + post_w >= len(est_m):
                continue
            # Localize exact peak near pos within +-64 samples
            loc_win = est_m[pos - 64 : pos + 65]
            peak_est = float(np.max(np.abs(loc_win))) + eps
            peak_ref = float(np.max(np.abs(ref_m[pos - 64 : pos + 65]))) + eps
            peak_attens_db.append(float(20.0 * np.log10(peak_est / peak_ref)))

            # Pre-ringing energy in [-18ms, -2ms] relative to impulse peak
            pre_seg = est_m[pos - pre_lo : pos - pre_hi]
            pre_rms = float(np.sqrt(np.mean(pre_seg**2) + eps))
            pre_ratios_db.append(float(20.0 * np.log10(pre_rms / peak_est)))

            # Effective temporal width (energy / peak^2) ratio
            win_ref = ref_m[pos - 128 : pos + 129]
            win_est = est_m[pos - 128 : pos + 129]
            w_ref = float(np.sum(win_ref**2) / (peak_ref**2 + eps))
            w_est = float(np.sum(win_est**2) / (peak_est**2 + eps))
            width_ratios.append(w_est / max(w_ref, eps))

        # Hard-panned impulse crosstalk around 3.2s (L-only) and 3.7s (R-only)
        crosstalk_vals = []
        for t_sec, active_ch, silent_ch in [(3.2, 0, 1), (3.7, 1, 0)]:
            p = int(t_sec * sr)
            if p - 256 >= 0 and p + 256 < est.shape[-1]:
                e_act = float(np.sqrt(np.mean(est[active_ch, p - 256 : p + 256] ** 2) + eps))
                e_sil = float(np.sqrt(np.mean(est[silent_ch, p - 256 : p + 256] ** 2) + eps))
                crosstalk_vals.append(float(20.0 * np.log10(e_sil / e_act)))

        return {
            "probe_pre_ringing_db": float(np.mean(pre_ratios_db)) if pre_ratios_db else None,
            "probe_impulse_peak_atten_db": float(np.mean(peak_attens_db)) if peak_attens_db else None,
            "probe_impulse_smear_ratio": float(np.mean(width_ratios)) if width_ratios else None,
            "probe_impulse_crosstalk_db": float(np.mean(crosstalk_vals)) if crosstalk_vals else None,
        }

    if ptype == "log_chirp_sweep":
        out: dict[str, float | None] = {}
        sweep_n = min(int(meta.get("sweep_samples", int(4.5 * sr))), est.shape[-1])
        f0 = float(meta.get("f0", 20.0))
        f1 = float(meta.get("f1", 20000.0))
        dur = sweep_n / float(sr)

        # Measure off-track aliasing / harmonic distortion along the chirp spectrogram
        est_sw = np.mean(est[:, :sweep_n], axis=0)
        f_bins, t_bins, z = signal.stft(est_sw, fs=sr, nperseg=2048, noverlap=1536)
        pwr = np.abs(z) ** 2
        # Instantaneous log-chirp frequency at each STFT frame: f(t) = f0 * (f1/f0)^(t/dur)
        f_inst = f0 * ((f1 / f0) ** np.clip(t_bins / max(dur, 1e-6), 0.0, 1.0))
        track_energy = 0.0
        spurious_energy = 0.0
        for j, fc in enumerate(f_inst):
            if t_bins[j] < 0.08 or t_bins[j] > dur - 0.08:
                continue
            bw = max(180.0, 0.08 * fc)
            on_track = np.abs(f_bins - fc) <= bw
            track_energy += float(np.sum(pwr[on_track, j]))
            spurious_energy += float(np.sum(pwr[~on_track, j]))
        out["probe_chirp_aliasing_and_hd_db"] = float(
            10.0 * np.log10((spurious_energy + eps) / (track_energy + eps))
        )

        # Stepped HF pure tones attenuation
        for seg in meta.get("step_segments", []):
            s0, s1, freq = int(seg["start"]), int(seg["end"]), float(seg["freq_hz"])
            if s1 > est.shape[-1] or s1 - s0 < 256:
                continue
            # Trim fade edges
            pad = int(0.03 * sr)
            r_seg = np.mean(ref[:, s0 + pad : s1 - pad], axis=0)
            e_seg = np.mean(est[:, s0 + pad : s1 - pad], axis=0)
            # Narrowband power around target freq
            freqs_s = np.fft.rfftfreq(len(r_seg), d=1.0 / sr)
            win = np.hanning(len(r_seg))
            pr = np.abs(np.fft.rfft(r_seg * win)) ** 2
            pe = np.abs(np.fft.rfft(e_seg * win)) ** 2
            fmask = np.abs(freqs_s - freq) <= 100.0
            gain_db = float(10.0 * np.log10((np.sum(pe[fmask]) + eps) / (np.sum(pr[fmask]) + eps)))
            if abs(freq - 16000.0) < 500.0:
                out["probe_hf_16k_gain_db"] = gain_db
            elif abs(freq - 18000.0) < 500.0:
                out["probe_hf_18k_gain_db"] = gain_db
        return out

    if ptype == "two_tone_imd":
        out = {}
        pad = int(0.08 * sr)
        for seg in meta.get("segments", []):
            name = seg["name"]
            s0, s1 = int(seg["start"]) + pad, min(int(seg["end"]) - pad, est.shape[-1])
            if s1 - s0 < 1024:
                continue
            y = np.mean(est[:, s0:s1], axis=0).astype(np.float64)
            win = np.hanning(len(y))
            pwr = np.abs(np.fft.rfft(y * win)) ** 2
            freqs_s = np.fft.rfftfreq(len(y), d=1.0 / sr)

            fund_mask = np.zeros_like(freqs_s, dtype=bool)
            for f in seg["freqs"]:
                fund_mask |= np.abs(freqs_s - float(f)) <= 18.0
            fund_pwr = float(np.sum(pwr[fund_mask])) + eps
            dist_pwr = float(np.sum(pwr[~fund_mask & (freqs_s >= 20.0)])) + eps
            thdn_db = float(10.0 * np.log10(dist_pwr / fund_pwr))

            if name == "smpte":
                # Sidebands around 7000 Hz +- 60..240 Hz
                sb_mask = (np.abs(freqs_s - 7000.0) > 18.0) & (np.abs(freqs_s - 7000.0) <= 300.0)
                t7k_mask = np.abs(freqs_s - 7000.0) <= 18.0
                out["probe_smpte_sideband_imd_db"] = float(
                    10.0 * np.log10((np.sum(pwr[sb_mask]) + eps) / (np.sum(pwr[t7k_mask]) + eps))
                )
                out["probe_smpte_thdn_db"] = thdn_db
            elif name == "ccif":
                # 1 kHz difference tone (14k - 13k)
                diff_mask = np.abs(freqs_s - 1000.0) <= 25.0
                out["probe_ccif_diff_1k_db"] = float(
                    10.0 * np.log10((np.sum(pwr[diff_mask]) + eps) / fund_pwr)
                )
            elif name == "dyad":
                out["probe_dyad_thdn_db"] = thdn_db
        return out

    if ptype == "stereo_phase_geometry":
        seg = int(meta.get("seg_len", est.shape[-1] // 4))
        pad = int(0.06 * sr)
        out = {}
        # Seg 1: Hard-pan separation (L=261.63 Hz, R=392 Hz) -> measure bleed of 261.63 into R and 392 into L
        if seg <= est.shape[-1]:
            sl = est[0, pad : seg - pad]
            sr_ch = est[1, pad : seg - pad]
            win = np.hanning(len(sl))
            pl = np.abs(np.fft.rfft(sl * win)) ** 2
            pr = np.abs(np.fft.rfft(sr_ch * win)) ** 2
            fr = np.fft.rfftfreq(len(sl), d=1.0 / sr)
            m_c4 = np.abs(fr - 261.63) <= 12.0
            m_g4 = np.abs(fr - 392.00) <= 12.0
            bleed_l2r = 10.0 * np.log10((np.sum(pr[m_c4]) + eps) / (np.sum(pl[m_c4]) + eps))
            bleed_r2l = 10.0 * np.log10((np.sum(pl[m_g4]) + eps) / (np.sum(pr[m_g4]) + eps))
            out["probe_hardpan_crosstalk_db"] = float(0.5 * (bleed_l2r + bleed_r2l))

        # Seg 2: Haas ITD preservation (target ~20 samples)
        if 2 * seg <= est.shape[-1]:
            l2 = est[0, seg + pad : 2 * seg - pad]
            r2 = est[1, seg + pad : 2 * seg - pad]
            from codec_bench.audio import estimate_lag_samples

            est_itd, _ = estimate_lag_samples(l2, r2, max_lag=64)
            target_itd = int(meta.get("itd_samples", 20))
            out["probe_haas_itd_err_samples"] = float(abs(est_itd - target_itd))

        # Seg 3: Pure Side (L = -R) -> mono-sum leak relative to side energy
        if 3 * seg <= est.shape[-1]:
            l3 = est[0, 2 * seg + pad : 3 * seg - pad]
            r3 = est[1, 2 * seg + pad : 3 * seg - pad]
            mono_leak = 0.5 * (l3 + r3)
            side_sig = 0.5 * (l3 - r3)
            out["probe_pure_side_mono_leak_db"] = float(
                10.0 * np.log10((np.mean(mono_leak**2) + eps) / (np.mean(side_sig**2) + eps))
            )
        return out

    if ptype == "reverb_tail_silence":
        out = {}
        s0 = int(meta.get("silence_start", int(3.7 * sr)))
        s1 = min(int(meta.get("silence_end", int(4.8 * sr))), est.shape[-1])
        if s1 - s0 > 256:
            # Trim 100ms margins inside silence to exclude reverb tail leakage
            m = int(0.1 * sr)
            sil = est[:, s0 + m : s1 - m]
            out["probe_silence_floor_db"] = rms_db(sil)

        # Quiet portion of reverb tail (2.0s to 3.4s, roughly -45 to -75 dBFS)
        t0, t1 = int(2.0 * sr), min(int(3.4 * sr), est.shape[-1])
        if t1 - t0 > 2048:
            out["probe_quiet_reverb_mrstft"] = mr_stft_metrics(
                ref[:, t0:t1], est[:, t0:t1], sr, fft_sizes=(512, 2048)
            )["mr_stft_combined"]

        # -48 dBFS quiet 1 kHz tone survival
        q0 = int(meta.get("quiet_start", int(4.9 * sr))) + int(0.05 * sr)
        q1 = min(int(meta.get("quiet_end", est.shape[-1])) - int(0.05 * sr), est.shape[-1])
        if q1 - q0 > 1024:
            r_q = ref[:, q0:q1]
            e_q = est[:, q0:q1]
            out["probe_quiet_tone_level_err_db"] = rms_db(e_q) - rms_db(r_q)
            # Check tone SNR around 1000 Hz
            y = np.mean(e_q, axis=0)
            win = np.hanning(len(y))
            pwr = np.abs(np.fft.rfft(y * win)) ** 2
            fr = np.fft.rfftfreq(len(y), d=1.0 / sr)
            tm = np.abs(fr - 1000.0) <= 20.0
            out["probe_quiet_tone_1k_snr_db"] = float(
                10.0 * np.log10((np.sum(pwr[tm]) + eps) / (np.sum(pwr[~tm]) + eps))
            )
        return out

    return {}
