"""No-reference (blind) neural audio forensics for inspecting generated tracks (Suno, Udio, etc.)."""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import jinja2
import librosa
import matplotlib
import numpy as np
from scipy import signal

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from codec_bench.audio import load_audio, peak_db, rms_db, save_audio
from codec_bench.types import AudioSignal

PALETTE = [
    "#38bdf8",
    "#f472b6",
    "#34d399",
    "#fbbf24",
    "#a78bfa",
    "#fb7185",
    "#2dd4bf",
]


def _style_ax(ax: Any) -> None:
    ax.set_facecolor("#0f172a")
    ax.tick_params(colors="#cbd5e1", labelsize=8.5)
    for spine in ax.spines.values():
        spine.set_color("#334155")
    ax.xaxis.label.set_color("#e2e8f0")
    ax.yaxis.label.set_color("#e2e8f0")
    ax.title.set_color("#f8fafc")
    ax.grid(True, color="#1e293b", linestyle="--", linewidth=0.6, alpha=0.8)


def transcode_opus_control(sig: AudioSignal, bitrate_kbps: int = 128) -> AudioSignal:
    """Pass a reference track through ffmpeg libopus (e.g. 128k) as an exact container control."""
    import soundfile as sf

    with tempfile.TemporaryDirectory() as tmp:
        in_wav = Path(tmp) / "in.wav"
        out_m4a = Path(tmp) / "out.ogg"
        out_wav = Path(tmp) / "out.wav"
        sf.write(str(in_wav), np.clip(sig.waveform, -1.0, 1.0).T, sig.sample_rate, subtype="FLOAT")
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error", "-i", str(in_wav),
                "-c:a", "libopus", "-application", "audio", "-b:a", f"{bitrate_kbps}k", str(out_m4a),
            ],
            check=True,
        )
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error", "-i", str(out_m4a),
                "-ar", str(sig.sample_rate), "-ac", "2", "-c:a", "pcm_f32le", str(out_wav),
            ],
            check=True,
        )
        data, sr = sf.read(str(out_wav), dtype="float32", always_2d=True)
    return AudioSignal(
        waveform=data.T,
        sample_rate=int(sr),
        name=f"{sig.name}_opus{bitrate_kbps}k_ctrl",
        category="control",
        metadata={"description": f"Lossless {sig.name} transcoded via libopus {bitrate_kbps}k (container control)."},
    )


def analyze_blind_forensics(sig: AudioSignal) -> dict[str, Any]:
    """Compute comprehensive no-reference forensic metrics & curves on a stereo AudioSignal."""
    sr = sig.sample_rate
    wav = sig.to_stereo().waveform
    mono = sig.to_mono().astype(np.float64)
    l_ch = wav[0].astype(np.float64)
    r_ch = wav[1].astype(np.float64)
    eps = 1e-12

    # 1. STFT (4096-point for crisp frequency resolution: 11.7 Hz/bin @ 48 kHz)
    n_fft = 4096
    hop = 1024
    win = np.hanning(n_fft)
    freqs, times, z_m = signal.stft(mono, fs=sr, nperseg=n_fft, noverlap=n_fft - hop, window=win)
    _, _, z_l = signal.stft(l_ch, fs=sr, nperseg=n_fft, noverlap=n_fft - hop, window=win)
    _, _, z_r = signal.stft(r_ch, fs=sr, nperseg=n_fft, noverlap=n_fft - hop, window=win)

    mag_m = np.abs(z_m)
    psd_m = np.mean(mag_m**2, axis=1) + eps
    psd_db = 10.0 * np.log10(psd_m)
    # Normalize PSD relative to 1-4 kHz mean power so tracks at different loudness are directly comparable
    ref_band = (freqs >= 1000.0) & (freqs <= 4000.0)
    ref_lvl_db = float(10.0 * np.log10(np.mean(psd_m[ref_band]) + eps))
    psd_rel_db = psd_db - ref_lvl_db

    # Estimate high-frequency cliff (-30 dB and -45 dB below 1-4 kHz average)
    def _edge_hz(thresh_db: float) -> float:
        high_idx = np.where(freqs >= 4000.0)[0]
        smooth = np.convolve(psd_rel_db, np.ones(11) / 11.0, mode="same")
        above = high_idx[smooth[high_idx] >= thresh_db]
        return float(freqs[above[-1]]) if len(above) > 0 else 4000.0

    edge_m30 = _edge_hz(-30.0)
    edge_m45 = _edge_hz(-45.0)

    # 2. Bandwise Energy (rel to 1-4kHz), Spectral Flatness, L/R Correlation, and Side/Mid Ratio
    bands = [
        ("sub_20_80", 20.0, 80.0),
        ("bass_80_250", 80.0, 250.0),
        ("lowmid_250_1k", 250.0, 1000.0),
        ("highmid_1k_4k", 1000.0, 4000.0),
        ("pres_4k_10k", 4000.0, 10000.0),
        ("shimmer_10k_16k", 10000.0, 16000.0),
        ("air_16k_20k", 16000.0, 20000.0),
        ("ultra_20k_24k", 20000.0, min(24000.0, sr * 0.499)),
    ]

    band_stats: list[dict[str, Any]] = []
    for bname, f_lo, f_hi in bands:
        mask = (freqs >= f_lo) & (freqs < f_hi)
        if not np.any(mask):
            continue
        # Relative band power (dB per Hz relative to 1-4 kHz)
        rel_db = float(10.0 * np.log10(np.mean(psd_m[mask]) + eps) - ref_lvl_db)
        # Band spectral flatness (geometric mean / arithmetic mean of power per frame, averaged over time)
        p_sub = (mag_m[mask, :] ** 2) + eps
        geo = np.exp(np.mean(np.log(p_sub), axis=0))
        ari = np.mean(p_sub, axis=0)
        flat_db = float(10.0 * np.log10(np.mean(geo / (ari + eps)) + eps))

        # Bandwise L/R complex magnitude-squared coherence & real correlation
        zl_b = z_l[mask, :]
        zr_b = z_r[mask, :]
        cross = np.mean(zl_b * np.conj(zr_b))
        p_ll = float(np.mean(np.abs(zl_b) ** 2)) + eps
        p_rr = float(np.mean(np.abs(zr_b) ** 2)) + eps
        lr_real_corr = float(np.real(cross) / np.sqrt(p_ll * p_rr))
        lr_abs_coh = float(np.abs(cross) / np.sqrt(p_ll * p_rr))

        # Bandwise Side/Mid energy ratio (dB)
        mid_b = 0.5 * (zl_b + zr_b)
        side_b = 0.5 * (zl_b - zr_b)
        sm_db = float(10.0 * np.log10((np.mean(np.abs(side_b) ** 2) + eps) / (np.mean(np.abs(mid_b) ** 2) + eps)))

        band_stats.append(
            {
                "band": bname,
                "f_lo": f_lo,
                "f_hi": f_hi,
                "rel_db": round(rel_db, 2),
                "flatness_db": round(flat_db, 2),
                "lr_corr": round(lr_real_corr, 4),
                "lr_coherence": round(lr_abs_coh, 4),
                "side_mid_db": round(sm_db, 2),
            }
        )

    # 3. Shimmer-Specific Forensics (persistent 8-16 kHz wash, group-delay dispersion, spectral comb ripples)
    # 3a. Persistent 8-16 kHz floor vs peak (10ms RMS frames -> p10 - p90 dB; closer to 0 = persistent shimmer fog!)
    sos_sh = signal.butter(4, [8000.0 / (0.5 * sr), min(16000.0, 0.45 * sr) / (0.5 * sr)], btype="band", output="sos")
    hf_sh = signal.sosfilt(sos_sh, mono)
    w10 = max(32, int(round(sr * 0.010)))
    n_f = len(hf_sh) // w10
    hf_frames_db = 10.0 * np.log10(np.mean(hf_sh[: n_f * w10].reshape(n_f, w10) ** 2, axis=1) + eps)
    shimmer_dynamic_range_db = float(np.percentile(hf_frames_db, 90) - np.percentile(hf_frames_db, 10))
    shimmer_floor_rel_db = float(np.percentile(hf_frames_db, 10) - np.percentile(hf_frames_db, 90))

    # 3b. Group-delay / cross-frequency phase coherence in 4-14 kHz (small = locked transients, large = smeared shimmer)
    gd_mask = (freqs >= 4000.0) & (freqs <= 14000.0)
    z_gd = z_m[gd_mask, :]
    # Complex normalized cross-bin product z[f+1] * conj(z[f]) -> circular mean resultant length R in [0, 1]
    adj = z_gd[1:, :] * np.conj(z_gd[:-1, :])
    adj_unit = adj / (np.abs(adj) + eps)
    # Resultant length across frequency per frame -> high R means aligned transient group delay
    r_per_frame = np.abs(np.mean(adj_unit, axis=0))
    hf_phase_lock_p90 = float(np.percentile(r_per_frame, 90))
    hf_phase_lock_mean = float(np.mean(r_per_frame))

    # 3c. Spectral comb / metallic ripple detector (cepstrum of log-magnitude in 3-15 kHz)
    comb_mask = (freqs >= 3000.0) & (freqs <= 15000.0)
    log_spec_band = np.log(mag_m[comb_mask, :] + 1e-7)
    log_spec_band -= np.mean(log_spec_band, axis=0, keepdims=True)
    df = freqs[1] - freqs[0]
    cep = np.mean(np.abs(np.fft.rfft(log_spec_band, axis=0)), axis=1)
    quef_ms = np.fft.rfftfreq(log_spec_band.shape[0], d=df) * 1000.0  # delay in ms (1/Hz * 1000)
    # Inspect comb delays 1.0 ms .. 15.0 ms (i.e. spectral ripples spaced 67 Hz .. 1000 Hz!)
    q_mask = (quef_ms >= 1.0) & (quef_ms <= 15.0)
    cep_db = 20.0 * np.log10(cep + eps)
    q_vals = cep_db[q_mask]
    q_ms = quef_ms[q_mask]
    q_bg = signal.medfilt(q_vals, kernel_size=min(15, len(q_vals) | 1))
    q_exc = q_vals - q_bg
    best_q = int(np.argmax(q_exc))
    comb_peak_db = float(q_exc[best_q])
    comb_delay_ms = float(q_ms[best_q])
    comb_spacing_hz = float(1000.0 / max(comb_delay_ms, 1e-6))

    # 4. Hidden Codec Grid / Periodic Modulation Hunting in HF (>6 kHz) Envelope (5..350 Hz)
    sos_hf = signal.butter(4, 6000.0 / (0.5 * sr), btype="high", output="sos")
    hf_sig = signal.sosfilt(sos_hf, mono)
    env_target_sr = 1000.0
    decim = max(1, int(round(sr / env_target_sr)))
    env_sr = sr / decim
    abs_hf = np.abs(hf_sig)
    env = np.convolve(abs_hf, np.ones(decim) / decim, mode="same")[::decim]
    env = env - np.mean(env)
    mod_win = np.hanning(len(env))
    mod_mag = np.abs(np.fft.rfft(env * mod_win)) + eps
    mod_db = 20.0 * np.log10(mod_mag)
    mod_freqs = np.fft.rfftfreq(len(env), d=1.0 / env_sr)

    m_band = (mod_freqs >= 8.0) & (mod_freqs <= 320.0)
    m_f = mod_freqs[m_band]
    m_v = mod_db[m_band]
    m_bg = signal.medfilt(m_v, kernel_size=min(31, len(m_v) | 1))
    m_exc = m_v - m_bg

    # Extract top 5 narrowband modulation spikes separated by at least 4 Hz
    top_peaks: list[dict[str, float]] = []
    exc_work = m_exc.copy()
    for _ in range(5):
        idx = int(np.argmax(exc_work))
        if exc_work[idx] <= 3.0:
            break
        hz = float(m_f[idx])
        top_peaks.append({"hz": round(hz, 2), "prominence_db": round(float(exc_work[idx]), 2)})
        exc_work[np.abs(m_f - hz) <= 4.0] = -999.0

    # 5. Dynamics, Transients & HPSS
    ons = librosa.onset.onset_strength(y=mono.astype(np.float32), sr=sr, hop_length=256)
    onset_sharp = float(np.percentile(ons, 95) / (np.median(ons) + 1e-6))
    h_sig, p_sig = librosa.effects.hpss(mono.astype(np.float32), margin=2.0)
    perc_harm_db = float(10.0 * np.log10((np.mean(p_sig**2) + eps) / (np.mean(h_sig**2) + eps)))

    # Downsample PSD curve to clean ~200 points for plotting
    step_p = max(1, len(freqs) // 250)
    return {
        "name": sig.name,
        "category": sig.category,
        "sample_rate": sr,
        "duration_sec": round(sig.duration_sec, 2),
        "description": sig.metadata.get("description", ""),
        "summary": {
            "rms_db": round(rms_db(wav), 2),
            "peak_db": round(peak_db(wav), 2),
            "crest_factor_db": round(peak_db(wav) - rms_db(wav), 2),
            "edge_m30db_hz": round(edge_m30, 0),
            "edge_m45db_hz": round(edge_m45, 0),
            "shimmer_8_16k_dyn_range_db": round(shimmer_dynamic_range_db, 2),
            "hf_phase_lock_mean": round(hf_phase_lock_mean, 4),
            "hf_phase_lock_p90": round(hf_phase_lock_p90, 4),
            "comb_ripple_peak_db": round(comb_peak_db, 2),
            "comb_spacing_hz": round(comb_spacing_hz, 1),
            "onset_sharpness": round(onset_sharp, 2),
            "perc_to_harm_db": round(perc_harm_db, 2),
            "top_hf_mod_hz": top_peaks[0]["hz"] if top_peaks else 0.0,
            "top_hf_mod_db": top_peaks[0]["prominence_db"] if top_peaks else 0.0,
        },
        "top_mod_peaks": top_peaks,
        "bands": band_stats,
        "curves": {
            "psd_khz": [round(float(f / 1000.0), 3) for f in freqs[::step_p]],
            "psd_rel_db": [round(float(v), 2) for v in psd_rel_db[::step_p]],
            "mod_hz": [round(float(f), 2) for f in m_f[::3]],
            "mod_excess_db": [round(float(v), 2) for v in m_exc[::3]],
        },
    }


def generate_forensics_plots(
    signals: list[AudioSignal],
    results: list[dict[str, Any]],
    out_dir: Path,
) -> dict[str, str]:
    """Generate high-DPI blind-forensic comparison plots."""
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}

    # 1. Zoomed 4–24 kHz Shimmer & High-Frequency Spectrogram Comparison
    n = len(signals)
    fig, axes = plt.subplots(n, 2, figsize=(15, 2.5 * n + 0.6), facecolor="#020617", squeeze=False)
    for i, (sig, res) in enumerate(zip(signals, results)):
        sr = sig.sample_rate
        mono = sig.to_mono()
        f, t, z = signal.stft(mono, fs=sr, nperseg=2048, noverlap=1536, window="hann")
        db = 20.0 * np.log10(np.abs(z) + 1e-6)
        vmax = float(np.percentile(db, 99.5))
        vmin = max(vmax - 75.0, -95.0)

        ax_l = axes[i, 0]
        ax_l.pcolormesh(t, f / 1000.0, db, shading="auto", cmap="magma", vmin=vmin, vmax=vmax)
        ax_l.set_ylim(0, min(24.0, sr / 2000.0))
        ax_l.set_ylabel("kHz")
        ax_l.set_title(
            f"{sig.name} — Full Band (RMS {res['summary']['rms_db']:.1f} dB, Crest {res['summary']['crest_factor_db']:.1f} dB)",
            fontsize=9.5,
            fontweight="bold",
        )
        _style_ax(ax_l)

        ax_r = axes[i, 1]
        im = ax_r.pcolormesh(t, f / 1000.0, db, shading="auto", cmap="inferno", vmin=vmin + 5, vmax=vmax - 12)
        ax_r.set_ylim(6.0, min(24.0, sr / 2000.0))
        ax_r.set_ylabel("kHz")
        ax_r.set_title(
            f"{sig.name} — Zoomed 6–24 kHz Shimmer View (8–16k Dyn={res['summary']['shimmer_8_16k_dyn_range_db']:.1f} dB, PhaseLock={res['summary']['hf_phase_lock_p90']:.3f})",
            fontsize=9.2,
        )
        _style_ax(ax_r)
        cb = fig.colorbar(im, ax=ax_r, pad=0.01)
        cb.ax.tick_params(colors="#94a3b8", labelsize=7.5)

    axes[-1, 0].set_xlabel("Time (s)")
    axes[-1, 1].set_xlabel("Time (s)")
    fig.tight_layout(pad=1.0)
    p_spec = plots_dir / "shimmer_spectrograms.png"
    fig.savefig(p_spec, dpi=135, facecolor=fig.get_facecolor())
    plt.close(fig)
    paths["shimmer_spectrograms"] = "plots/shimmer_spectrograms.png"

    # 2. Spectral Roll-Off + Bandwise Flatness + Stereo L/R Correlation + Side/Mid
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.0), facecolor="#020617")
    ax_psd, ax_flat = axes[0, 0], axes[0, 1]
    ax_corr, ax_sm = axes[1, 0], axes[1, 1]

    b_labels = ["Sub", "Bass", "LoMid", "HiMid", "Pres\n4-10k", "Shim\n10-16k", "Air\n16-20k", "Ultra\n20-24k"]
    x_b = np.arange(len(b_labels))

    for i, res in enumerate(results):
        col = PALETTE[i % len(PALETTE)]
        ls = "--" if res["category"] != "suno" else "-"
        lw = 2.2 if res["category"] == "suno" else 1.7
        ax_psd.plot(res["curves"]["psd_khz"], res["curves"]["psd_rel_db"], color=col, ls=ls, lw=lw, label=res["name"])

        flats = [b["flatness_db"] for b in res["bands"]]
        corrs = [b["lr_corr"] for b in res["bands"]]
        sms = [b["side_mid_db"] for b in res["bands"]]
        xb = x_b[: len(flats)]
        ax_flat.plot(xb, flats, marker="o", color=col, ls=ls, lw=lw, label=res["name"])
        ax_corr.plot(xb, corrs, marker="s", color=col, ls=ls, lw=lw, label=res["name"])
        ax_sm.plot(xb, sms, marker="^", color=col, ls=ls, lw=lw, label=res["name"])

    ax_psd.set_title("Normalized Spectral Roll-Off (0 dB = 1–4 kHz Mean)", fontweight="bold")
    ax_psd.set_xlabel("Frequency (kHz)")
    ax_psd.set_ylabel("Relative Power (dB)")
    ax_psd.set_xlim(0, 24)
    ax_psd.set_ylim(-65, 18)
    _style_ax(ax_psd)
    ax_psd.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8)

    ax_flat.set_title("Bandwise Spectral Flatness (Higher/Closer to 0 dB = More Noise/Fizz)", fontweight="bold")
    ax_flat.set_xticks(x_b)
    ax_flat.set_xticklabels(b_labels, fontsize=8)
    ax_flat.set_ylabel("Flatness (dB)")
    _style_ax(ax_flat)
    ax_flat.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8)

    ax_corr.set_title("Bandwise Stereo L/R Correlation (0 = Uncorrelated/Decorrelated)", fontweight="bold")
    ax_corr.set_xticks(x_b)
    ax_corr.set_xticklabels(b_labels, fontsize=8)
    ax_corr.set_ylabel("L/R Correlation")
    ax_corr.axhline(0.0, color="#64748b", ls=":", lw=1)
    _style_ax(ax_corr)
    ax_corr.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8)

    ax_sm.set_title("Bandwise Stereo Width (Side / Mid Energy Ratio dB)", fontweight="bold")
    ax_sm.set_xticks(x_b)
    ax_sm.set_xticklabels(b_labels, fontsize=8)
    ax_sm.set_ylabel("Side / Mid (dB)")
    ax_sm.axhline(0.0, color="#64748b", ls=":", lw=1)
    _style_ax(ax_sm)
    ax_sm.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8)

    fig.tight_layout(pad=1.3)
    p_prof = plots_dir / "spectral_stereo_profiles.png"
    fig.savefig(p_prof, dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)
    paths["spectral_stereo_profiles"] = "plots/spectral_stereo_profiles.png"

    # 3. HF (>6 kHz) Envelope Modulation Spectrum (5–320 Hz) — Codec Grid & Shimmer Rate Hunt!
    fig, ax = plt.subplots(figsize=(14, 4.8), facecolor="#020617")
    for i, res in enumerate(results):
        col = PALETTE[i % len(PALETTE)]
        ls = "--" if res["category"] != "suno" else "-"
        offset = i * 8.0  # vertical waterfall offset for crystal-clear reading!
        ys = np.array(res["curves"]["mod_excess_db"]) + offset
        ax.plot(res["curves"]["mod_hz"], ys, color=col, ls=ls, lw=1.4, label=f"{res['name']} (+{offset:.0f} dB offset)")
    # Mark common neural/container grid rates as faint vertical guides
    for hz, lbl in [(25, "25Hz"), (50, "50Hz\n(Opus)"), (75, "75Hz"), (86.1, "86Hz\n(DAC)"), (150, "150Hz\n(EnC)"), (172.3, "172Hz")]:
        ax.axvline(hz, color="#475569", ls=":", lw=0.9, alpha=0.7)
        ax.text(hz + 1.5, -3.5, lbl, color="#94a3b8", fontsize=7.2, va="bottom")
    ax.set_title("HF (>6 kHz) Envelope Modulation Spectrum (Excess Above Local Median — Stacked Waterfall)", fontweight="bold")
    ax.set_xlabel("Modulation Frequency (Hz)")
    ax.set_ylabel("Excess Prominence + Track Offset (dB)")
    ax.set_xlim(8, 320)
    _style_ax(ax)
    ax.legend(loc="upper right", facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8)
    fig.tight_layout(pad=1.2)
    p_mod = plots_dir / "hf_modulation_waterfall.png"
    fig.savefig(p_mod, dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)
    paths["hf_modulation_waterfall"] = "plots/hf_modulation_waterfall.png"

    return paths


FORENSIC_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>codec-bench · Blind Forensics Lab</title>
<style>
  body { margin:0; background:#020617; color:#e2e8f0; font-family:Inter,system-ui,sans-serif; line-height:1.5; }
  header { background:linear-gradient(135deg,#0f172a,#1e1b4b); padding:22px 30px; border-bottom:1px solid #1e293b; }
  header h1 { margin:0 0 4px; font-size:1.55rem; }
  main { max-width:1460px; margin:0 auto; padding:22px 26px 60px; }
  section { background:#0f172a; border:1px solid #1e293b; border-radius:12px; padding:18px 22px; margin-bottom:22px; }
  h2 { margin:0 0 12px; font-size:1.15rem; border-bottom:1px solid #1e293b; padding-bottom:6px; }
  table { width:100%; border-collapse:collapse; font-size:0.84rem; }
  th, td { padding:7px 10px; border-bottom:1px solid #1e293b; text-align:right; white-space:nowrap; }
  th:first-child, td:first-child { text-align:left; font-weight:600; }
  th { background:#0b1224; color:#94a3b8; }
  .plot-img { width:100%; border-radius:8px; border:1px solid #1e293b; margin-top:8px; }
  .audio-grid { display:grid; grid-template-columns:repeat(auto-fill,minmax(320px,1fr)); gap:12px; }
  .card { background:#111c36; border:1px solid #1e293b; border-radius:8px; padding:12px 14px; }
  .card audio { width:100%; margin-top:6px; }
  .tag { font-size:0.74rem; padding:2px 8px; border-radius:99px; background:#1e293b; color:#38bdf8; margin-left:6px; }
</style>
</head>
<body>
<header>
  <h1>codec-bench · Blind Audio Forensics Report</h1>
  <div style="color:#94a3b8;font-size:0.88rem">No-reference spectral, shimmer, phase-coherence, stereo, and modulation-grid inspection</div>
</header>
<main>
  <section>
    <h2>1. Forensic Summary Metrics</h2>
    <div style="overflow-x:auto">
      <table>
        <thead>
          <tr>
            <th>Track</th>
            <th>Group</th>
            <th>RMS dB</th>
            <th>Crest dB</th>
            <th>-30dB Edge</th>
            <th>-45dB Edge</th>
            <th>8-16k Dyn (Shimmer ↓)</th>
            <th>HF PhaseLock (p90 ↑)</th>
            <th>Comb Peak / Hz</th>
            <th>Onset Sharp</th>
            <th>Top HF Mod Spike</th>
          </tr>
        </thead>
        <tbody>
          {% for r in results %}
          {% set s = r.summary %}
          <tr>
            <td><code>{{ r.name }}</code></td>
            <td>{{ r.category }}</td>
            <td>{{ s.rms_db }}</td>
            <td>{{ s.crest_factor_db }}</td>
            <td>{{ "%.0f"|format(s.edge_m30db_hz) }} Hz</td>
            <td>{{ "%.0f"|format(s.edge_m45db_hz) }} Hz</td>
            <td>{{ s.shimmer_8_16k_dyn_range_db }} dB</td>
            <td>{{ "%.3f"|format(s.hf_phase_lock_p90) }}</td>
            <td>+{{ s.comb_ripple_peak_db }} dB @ {{ s.comb_spacing_hz }} Hz</td>
            <td>{{ s.onset_sharpness }}×</td>
            <td>+{{ s.top_hf_mod_db }} dB @ {{ s.top_hf_mod_hz }} Hz</td>
          </tr>
          {% endfor %}
        </tbody>
      </table>
    </div>
  </section>

  <section>
    <h2>2. Listen to Analyzed Excerpts (Level-Safe WAVs)</h2>
    <div class="audio-grid">
      {% for r in results %}
      <div class="card">
        <strong>{{ r.name }}</strong><span class="tag">{{ r.category }}</span>
        <div style="color:#94a3b8;font-size:0.8rem">{{ r.description }}</div>
        <audio controls preload="metadata" src="{{ r.wav_rel }}"></audio>
      </div>
      {% endfor %}
    </div>
  </section>

  <section>
    <h2>3. Full-Band &amp; Zoomed 6–24 kHz Shimmer Spectrograms</h2>
    <img class="plot-img" src="{{ plots.shimmer_spectrograms }}" />
  </section>

  <section>
    <h2>4. Spectral Roll-Off, Flatness &amp; Stereo Geometry</h2>
    <img class="plot-img" src="{{ plots.spectral_stereo_profiles }}" />
  </section>

  <section>
    <h2>5. HF (&gt;6 kHz) Modulation Spectrum Waterfall (Grid / Shimmer Frequency Hunt)</h2>
    <img class="plot-img" src="{{ plots.hf_modulation_waterfall }}" />
  </section>
</main>
</body>
</html>
"""


def run_blind_forensics(
    target_paths: list[tuple[str, Path, str]],
    out_dir: Path,
    *,
    duration_sec: float = 20.0,
    target_sr: int = 48000,
    add_opus128_control_for: str | None = None,
) -> dict[str, Any]:
    """Run no-reference forensic inspection on a set of (label, path, category) tracks."""
    out_dir.mkdir(parents=True, exist_ok=True)
    signals: list[AudioSignal] = []

    for label, path, cat in target_paths:
        sig = load_audio(
            path,
            target_sr=target_sr,
            max_duration_sec=duration_sec,
            auto_peak_excerpt=True,
            force_stereo=True,
        )
        sig.name = label
        sig.category = cat
        signals.append(sig)
        if add_opus128_control_for and label == add_opus128_control_for:
            signals.append(transcode_opus_control(sig, bitrate_kbps=128))

    results: list[dict[str, Any]] = []
    for sig in signals:
        res = analyze_blind_forensics(sig)
        wav_rel = f"audio/{sig.name}.wav"
        # Save headroom-safe WAV for listening
        pk = float(np.max(np.abs(sig.waveform)))
        s_save = sig if pk <= 0.98 else AudioSignal(sig.waveform * (0.98 / pk), sig.sample_rate, sig.name)
        save_audio(s_save, out_dir / wav_rel)
        res["wav_rel"] = wav_rel
        results.append(res)

    plots = generate_forensics_plots(signals, results, out_dir)
    payload = {"results": results, "plots": plots}
    (out_dir / "forensics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    env = jinja2.Environment(autoescape=True)
    html = env.from_string(FORENSIC_HTML).render(results=results, plots=plots)
    (out_dir / "report.html").write_text(html, encoding="utf-8")
    return payload
