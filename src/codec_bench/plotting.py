"""Publication-grade dark-theme diagnostic plots for neural audio codec forensics."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
from scipy import signal

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from codec_bench.audio import align_signals
from codec_bench.types import AudioSignal

PALETTE = [
    "#38bdf8",  # sky
    "#f472b6",  # pink
    "#34d399",  # emerald
    "#fbbf24",  # amber
    "#a78bfa",  # violet
    "#fb7185",  # rose
    "#2dd4bf",  # teal
    "#f97316",  # orange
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


def _compute_log_spec(wav_mono: np.ndarray, sr: int, n_fft: int = 2048, hop: int = 512) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    freqs, times, z = signal.stft(wav_mono, fs=sr, nperseg=n_fft, noverlap=n_fft - hop, window="hann")
    db = 20.0 * np.log10(np.abs(z) + 1e-6)
    return freqs, times, db


def plot_item_spectrogram_grid(
    orig: AudioSignal,
    recons: dict[str, AudioSignal],
    out_path: Path,
) -> Path:
    """Plot Reference spectrogram + each codec's Reconstruction and Signed Spectral Error (dB).

    In the error panel:
      - Blue = codec LOST energy (attenuation / cutoff / smearing)
      - Red  = codec ADDED energy (aliasing / hallucination / pre-ringing / metallic noise)
    """
    codec_names = list(recons.keys())
    n_rows = 1 + len(codec_names)
    fig, axes = plt.subplots(
        n_rows,
        2,
        figsize=(14, 2.35 * n_rows + 0.6),
        facecolor="#020617",
        squeeze=False,
    )

    sr = orig.sample_rate
    ref_mono = orig.to_mono()
    freqs, times, ref_db = _compute_log_spec(ref_mono, sr)
    f_khz = freqs / 1000.0
    vmax = float(np.percentile(ref_db, 99.5))
    vmin = max(vmax - 80.0, -95.0)

    # Row 0: Reference spectrogram + Reference waveform envelope
    ax0 = axes[0, 0]
    im0 = ax0.pcolormesh(times, f_khz, ref_db, shading="auto", cmap="magma", vmin=vmin, vmax=vmax)
    ax0.set_title(f"ORIGINAL — {orig.name} ({orig.duration_sec:.1f}s @ {sr} Hz)", fontsize=10, fontweight="bold")
    ax0.set_ylabel("Freq (kHz)")
    ax0.set_ylim(0, min(22.0, sr / 2000.0))
    _style_ax(ax0)
    cbar0 = fig.colorbar(im0, ax=ax0, pad=0.01)
    cbar0.ax.tick_params(colors="#94a3b8", labelsize=7.5)
    cbar0.set_label("dB", color="#94a3b8", fontsize=8)

    ax0r = axes[0, 1]
    t_axis = np.linspace(0, orig.duration_sec, orig.num_samples)
    step = max(1, orig.num_samples // 4000)
    ax0r.plot(t_axis[::step], orig.waveform[0, ::step], color="#38bdf8", lw=0.6, alpha=0.85, label="L")
    if orig.channels > 1:
        ax0r.plot(t_axis[::step], orig.waveform[1, ::step], color="#f472b6", lw=0.5, alpha=0.65, label="R")
    ax0r.set_title("Original Stereo Waveform", fontsize=10, fontweight="bold")
    ax0r.set_ylabel("Amp")
    ax0r.set_ylim(-1.05, 1.05)
    ax0r.legend(loc="upper right", fontsize=7.5, facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0")
    _style_ax(ax0r)

    # Codec rows
    for idx, cname in enumerate(codec_names, start=1):
        rec = recons[cname]
        ref_al, est_al, lag = align_signals(orig.waveform, rec.waveform, max_lag=256)
        r_m = np.mean(ref_al, axis=0)
        e_m = np.mean(est_al, axis=0)
        f_r, t_r, db_r = _compute_log_spec(r_m, sr)
        _, _, db_e = _compute_log_spec(e_m, sr)
        diff_db = db_e - db_r  # + = added/hallucinated, - = lost/muffled

        ax_l = axes[idx, 0]
        im_l = ax_l.pcolormesh(t_r, f_r / 1000.0, db_e, shading="auto", cmap="magma", vmin=vmin, vmax=vmax)
        ax_l.set_title(f"{cname} — Reconstruction (lag {lag:+d} samp)", fontsize=9.5, fontweight="bold")
        ax_l.set_ylabel("Freq (kHz)")
        ax_l.set_ylim(0, min(22.0, sr / 2000.0))
        _style_ax(ax_l)
        cb_l = fig.colorbar(im_l, ax=ax_l, pad=0.01)
        cb_l.ax.tick_params(colors="#94a3b8", labelsize=7.5)

        ax_r = axes[idx, 1]
        im_r = ax_r.pcolormesh(t_r, f_r / 1000.0, diff_db, shading="auto", cmap="coolwarm", vmin=-24.0, vmax=24.0)
        ax_r.set_title(f"{cname} — Spectral Delta (Blue=Lost, Red=Added/Hallucinated)", fontsize=9.5)
        ax_r.set_ylim(0, min(22.0, sr / 2000.0))
        _style_ax(ax_r)
        cb_r = fig.colorbar(im_r, ax=ax_r, pad=0.01)
        cb_r.ax.tick_params(colors="#94a3b8", labelsize=7.5)
        cb_r.set_label("Δ dB", color="#94a3b8", fontsize=8)

    axes[-1, 0].set_xlabel("Time (s)")
    axes[-1, 1].set_xlabel("Time (s)")
    fig.tight_layout(pad=1.0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=135, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path


def plot_bandwise_profile(
    evaluations: list[dict[str, Any]],
    codec_names: list[str],
    out_path: Path,
) -> Path | None:
    """Plot average musical-band SNR (dB) and Energy Retention (dB) across codecs."""
    band_labels = ["Sub\n20–80", "Bass\n80–250", "LowMid\n250–1k", "HighMid\n1k–4k", "Pres\n4k–10k", "Air\n10k–20k"]
    band_keys = ["sub_20_80", "bass_80_250", "lowmid_250_1k", "highmid_1k_4k", "presence_4k_10k", "air_10k_20k"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.6), facecolor="#020617")
    x = np.arange(len(band_keys))
    any_data = False

    for ci, cname in enumerate(codec_names):
        color = PALETTE[ci % len(PALETTE)]
        snr_by_b: dict[str, list[float]] = {k: [] for k in band_keys}
        ret_by_b: dict[str, list[float]] = {k: [] for k in band_keys}
        for ev in evaluations:
            if ev["codec_name"] != cname:
                continue
            for entry in ev.get("curves", {}).get("bandwise_spectral", []):
                b = entry["band"]
                if b in snr_by_b:
                    if np.isfinite(entry["snr_db"]):
                        snr_by_b[b].append(float(entry["snr_db"]))
                    if np.isfinite(entry["retention_db"]):
                        ret_by_b[b].append(float(entry["retention_db"]))

        snr_means = [float(np.mean(snr_by_b[k])) if snr_by_b[k] else np.nan for k in band_keys]
        ret_means = [float(np.mean(ret_by_b[k])) if ret_by_b[k] else np.nan for k in band_keys]
        if any(np.isfinite(v) for v in snr_means):
            any_data = True
            ax1.plot(x, snr_means, marker="o", lw=2.2, color=color, label=cname)
            ax2.plot(x, ret_means, marker="s", lw=2.2, color=color, label=cname)

    if not any_data:
        plt.close(fig)
        return None

    ax1.set_title("Musical Band Spectral SNR (Higher = Cleaner)", fontsize=10.5, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(band_labels)
    ax1.set_ylabel("Spectral SNR (dB)")
    _style_ax(ax1)
    ax1.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8.5)

    ax2.axhline(0.0, color="#64748b", lw=1.0, ls=":")
    ax2.set_title("Band Energy Retention (0 dB = Neutral; <0 = Muffled, >0 = Boosted/Fizzy)", fontsize=10.5, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(band_labels)
    ax2.set_ylabel("Energy Ratio (dB)")
    _style_ax(ax2)
    ax2.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8.5)

    fig.tight_layout(pad=1.3)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path


def plot_iterated_drift(
    evaluations: list[dict[str, Any]],
    codec_names: list[str],
    out_path: Path,
) -> Path | None:
    """Plot multi-generation (N=1..10) encode-decode drift curves across codecs."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.5), facecolor="#020617")
    any_data = False

    for ci, cname in enumerate(codec_names):
        color = PALETTE[ci % len(PALETTE)]
        mr_curves = []
        hf_curves = []
        gens_ref: list[int] | None = None
        for ev in evaluations:
            if ev["codec_name"] != cname:
                continue
            ic = ev.get("curves", {}).get("iterated_idempotence")
            if not ic:
                continue
            gens_ref = ic["generations"]
            mr_curves.append(ic["mrstft_vs_orig"])
            hf_curves.append([v if v is not None else np.nan for v in ic["hf_retention_db"]])

        if not mr_curves or gens_ref is None:
            continue
        any_data = True
        mr_arr = np.array(mr_curves, dtype=np.float64)
        hf_arr = np.array(hf_curves, dtype=np.float64)
        mr_mean = np.nanmean(mr_arr, axis=0)
        mr_std = np.nanstd(mr_arr, axis=0)
        hf_mean = np.nanmean(hf_arr, axis=0)

        ax1.plot(gens_ref, mr_mean, marker="o", lw=2.2, color=color, label=cname)
        ax1.fill_between(gens_ref, mr_mean - 0.5 * mr_std, mr_mean + 0.5 * mr_std, color=color, alpha=0.12)
        ax2.plot(gens_ref, hf_mean, marker="s", lw=2.2, color=color, label=cname)

    if not any_data:
        plt.close(fig)
        return None

    ax1.set_title("Multi-Generation Encode-Decode Drift (Lower & Flatter = Idempotent)", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("Encode-Decode Generation N")
    ax1.set_ylabel("MR-STFT Loss vs Original")
    _style_ax(ax1)
    ax1.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8.5)

    ax2.axhline(0.0, color="#64748b", lw=1.0, ls=":")
    ax2.set_title("High-Frequency (10–20 kHz) Energy Drift Across Generations", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("Encode-Decode Generation N")
    ax2.set_ylabel("HF Retention vs Original (dB)")
    _style_ax(ax2)
    ax2.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8.5)

    fig.tight_layout(pad=1.3)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path


def plot_stress_curves(
    evaluations: list[dict[str, Any]],
    codec_names: list[str],
    out_path: Path,
) -> Path | None:
    """Plot (Left) Sub-frame Time-Shift Invariance and (Right) Latent Perturbation Stability."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.5), facecolor="#020617")
    any_data = False

    for ci, cname in enumerate(codec_names):
        color = PALETTE[ci % len(PALETTE)]
        # Shift invariance
        shift_map: dict[int, list[float]] = {}
        pert_map: dict[float, list[float]] = {}
        for ev in evaluations:
            if ev["codec_name"] != cname:
                continue
            for s_ent in ev.get("curves", {}).get("shift_invariance", []):
                shift_map.setdefault(int(s_ent["shift_samples"]), []).append(
                    float(s_ent["divergence_vs_unshifted_mrstft"])
                )
            for p_ent in ev.get("curves", {}).get("latent_perturbation", []):
                pert_map.setdefault(float(p_ent["level"]), []).append(float(p_ent["err_vs_clean_recon"]))

        if shift_map:
            any_data = True
            xs = sorted(shift_map.keys())
            ys = [float(np.mean(shift_map[k])) for k in xs]
            ax1.plot(range(len(xs)), ys, marker="o", lw=2.2, color=color, label=cname)
            ax1.set_xticks(range(len(xs)))
            ax1.set_xticklabels([f"{s}\n({1000*s/44100:.1f}ms)" for s in xs], fontsize=8)

        if pert_map:
            any_data = True
            px = sorted(pert_map.keys())
            py = [float(np.mean(pert_map[k])) for k in px]
            ax2.plot(px, py, marker="s", lw=2.2, color=color, label=cname)

    if not any_data:
        plt.close(fig)
        return None

    ax1.set_title("Sub-Frame Time-Shift Divergence (0 = Perfectly Shift-Invariant)", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("Input Shift (samples / ms @ 44.1 kHz)")
    ax1.set_ylabel("MR-STFT Divergence vs Unshifted Recon")
    _style_ax(ax1)
    ax1.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8.5)

    ax2.set_title("Decoder Stability Under Latent Perturbation (Generative-Model Readiness)", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("Perturbation Level (σ/std for Continuous; 0.2×level flip prob for RVQ)")
    ax2.set_ylabel("MR-STFT Shift vs Clean Recon (Lower = Smoother)")
    _style_ax(ax2)
    ax2.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8.5)

    fig.tight_layout(pad=1.3)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path
