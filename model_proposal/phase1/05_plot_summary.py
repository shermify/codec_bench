"""Phase 1 — Step 5: Generate diagnostic comparison plots from linear audit, Re-Bottleneck training, and eval metrics."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RUN_DIR = Path("/home/daniel/Projects/codec_bench/runs/phase1_bottleneck")
PLOT_DIR = RUN_DIR / "plots"


def main() -> None:
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    lin = json.loads((RUN_DIR / "linear_audit/linear_audit_summary.json").read_text())
    rb = json.loads((RUN_DIR / "models/rebottleneck_summary.json").read_text())
    ev = json.loads((RUN_DIR / "eval_metrics.json").read_text())
    agg = ev["aggregate_all_6"]

    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})

    # ------------------------------------------------------------------
    # Plot 1: Eigenvalue Spectra & Whitening Amplification
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=160)

    ace_eig = np.array(lin["acestep"]["eigvals"])
    codi_eig = np.array(lin["codicodec"]["eigvals"])

    ax = axes[0]
    ax.semilogy(np.linspace(0, 100, len(ace_eig)), ace_eig / ace_eig[0], label=f"ACE-Step 64D (eff rank {lin['acestep']['effective_rank_pct']:.1f}%)", lw=2.2)
    ax.semilogy(np.linspace(0, 100, len(codi_eig)), codi_eig / codi_eig[0], label=f"CoDiCodec 512D (eff rank {lin['codicodec']['effective_rank_pct']:.1f}%)", lw=2.2)
    ax.set_xlabel("Latent Dimension Percentile (%)")
    ax.set_ylabel("Normalized Eigenvalue (λ_i / λ_0)")
    ax.set_title("Normalized Eigenvalue Decay")
    ax.legend()

    ax = axes[1]
    ax.plot(np.linspace(0, 100, len(ace_eig)), lin["acestep"]["cum_var"], label="ACE-Step 64D", lw=2.2)
    ax.plot(np.linspace(0, 100, len(codi_eig)), lin["codicodec"]["cum_var"], label="CoDiCodec 512D", lw=2.2)
    ax.axvline(25, color="gray", ls="--", alpha=0.6, label="25% dims (16D / 128D)")
    ax.set_xlabel("Retained Dimensions (%)")
    ax.set_ylabel("Cumulative Explained Variance")
    ax.set_title("PCA Cumulative Variance")
    ax.legend()

    ax = axes[2]
    amp = np.array(lin["codicodec"]["whitening_amp_floor1e-6"])
    ax.plot(np.arange(1, 513), amp, color="#d62728", lw=2.2)
    ax.axvline(128, color="gray", ls="--", alpha=0.6, label="k=128 split")
    ax.set_xlabel("CoDiCodec PCA Axis Index")
    ax.set_ylabel("Whitening Scale Factor (√(λ_0 / λ_i))")
    ax.set_title("CoDiCodec Whitening Amplification (floor=1e-6)")
    ax.legend()

    fig.tight_layout()
    fig.savefig(PLOT_DIR / "01_eigenvalue_spectra.png")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Plot 2: CoDiCodec Linear (PCA / DSP-RRR) vs Nonlinear Re-Bottleneck
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=160)

    ks_c = [32, 64, 128, 256, 384, 512]
    ax = axes[0]
    for mkey, lbl, ls in [
        ("pca_floor1e-6", "GPT PCA (linear)", "--"),
        ("rrr_floor1e-6", "GPT DSP-RRR (floor=1e-6)", ":"),
        ("rrr_floor1e-2", "DSP-RRR (floor=1e-2)", "-."),
    ]:
        ys = [lin["codicodec"]["methods"][mkey]["by_k"][str(k)]["val_r2_latent"] for k in ks_c]
        ax.plot(ks_c, ys, marker="o", ls=ls, lw=2, label=lbl)
    ys_rb = [rb["codicodec_rebottleneck_cont"]["by_k"][str(k)]["val_r2_latent"] for k in ks_c]
    ys_rbd = [rb["codicodec_rebottleneck_dsp"]["by_k"][str(k)]["val_r2_latent"] for k in ks_c]
    ax.plot(ks_c, ys_rb, marker="s", lw=2.4, label="Nonlinear Re-Bottleneck")
    ax.plot(ks_c, ys_rbd, marker="^", lw=2.0, label="Nonlinear Re-Bottleneck + DSP")
    ax.set_xlabel("Coarse Dimensions (k / 512)")
    ax.set_ylabel("Held-out Latent R²")
    ax.set_title("CoDiCodec Latent Reconstruction (Val)")
    ax.legend(fontsize=8.5)

    # Subplot 2: DSP feature R^2 ceiling & k=128 breakdown
    ax = axes[1]
    fams = ["log_bands_6_r2", "mid_vocal_bands_r2", "ms_stereo_r2", "onset_flux_r2", "chroma_12_r2"]
    flabels = ["6 Bands", "Mid Vocal", "M/S Stereo", "Onset Flux", "Chroma 12"]
    x = np.arange(len(fams))
    w = 0.2
    v_ceil = [lin["codicodec"]["methods"]["pca_floor1e-6"]["by_k"]["512"]["dsp_r2"][f] for f in fams]
    v_pca = [lin["codicodec"]["methods"]["pca_floor1e-6"]["by_k"]["128"]["dsp_r2"][f] for f in fams]
    v_rrr6 = [lin["codicodec"]["methods"]["rrr_floor1e-6"]["by_k"]["128"]["dsp_r2"][f] for f in fams]
    v_rrr2 = [lin["codicodec"]["methods"]["rrr_floor1e-2"]["by_k"]["128"]["dsp_r2"][f] for f in fams]
    ax.bar(x - 1.5 * w, v_ceil, w, label="Full 512D linear ceiling")
    ax.bar(x - 0.5 * w, v_pca, w, label="PCA k=128")
    ax.bar(x + 0.5 * w, v_rrr6, w, label="RRR k=128 (1e-6)")
    ax.bar(x + 1.5 * w, v_rrr2, w, label="RRR k=128 (1e-2)")
    ax.set_xticks(x)
    ax.set_xticklabels(flabels, rotation=15)
    ax.set_ylabel("Held-out Linear R² (42.7 ms bins)")
    ax.set_title("CoDiCodec Linear DSP Predictability")
    ax.legend(fontsize=8)

    # Subplot 3: Decoded audio Phrasing vs MR-STFT on CoDiCodec k=64,128,256
    ax = axes[2]
    for prefix, lbl, col in [
        ("codi_pca_k", "PCA", "#1f77b4"),
        ("codi_rrr_1e-6_k", "DSP-RRR (1e-6)", "#ff7f0e"),
        ("codi_rebottleneck_k", "Re-Bottleneck", "#2ca02c"),
    ]:
        ks_d = [64, 128, 256]
        phr = [agg[f"{prefix}{k:03d}"]["phrasing_score"] for k in ks_d]
        ax.plot(ks_d, phr, marker="o", lw=2.2, color=col, label=lbl)
    ax.axhline(agg["codi_00_full_512d"]["phrasing_score"], color="black", ls="--", lw=1.4, label="Full CoDiCodec ceiling")
    ax.scatter([128], [agg["codi_rebottleneck_dsp_k128"]["phrasing_score"]], marker="*", s=160, color="#d62728", zorder=5, label="Re-Bottleneck+DSP k=128")
    ax.set_xlabel("Coarse Dimensions (k / 512)")
    ax.set_ylabel("Decoded Audio Phrasing Score ↑")
    ax.set_title("CoDiCodec Decoded Phrasing (6 Held-Out Tracks)")
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(PLOT_DIR / "02_codicodec_linear_vs_nonlinear.png")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Plot 3: ACE-Step 25 Hz Bottleneck Curves (PCA vs Re-Bottleneck vs FSQ)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=160)

    ks_a = [4, 8, 12, 16, 24, 32, 48, 64]
    ax = axes[0]
    ax.plot(ks_a, [lin["acestep"]["pca_by_k"][str(k)]["val_r2_latent"] for k in ks_a], "o--", lw=2, label="Linear PCA")
    ax.plot(ks_a, [rb["acestep_rebottleneck_cont"]["by_k"][str(k)]["val_r2_latent"] for k in ks_a], "s-", lw=2.4, label="Nonlinear Re-Bottleneck")
    fsq_pts = [
        (4, rb["acestep_fsq"]["acestep_fsq_4d_0.30kbps"]["val_r2_latent"], "FSQ 0.30k (4D)"),
        (8, rb["acestep_fsq"]["acestep_fsq_8d_0.56kbps"]["val_r2_latent"], "FSQ 0.56k (8D)"),
        (16, rb["acestep_fsq"]["acestep_fsq_16d_0.93kbps"]["val_r2_latent"], "FSQ 0.93k (16D)"),
    ]
    ax.scatter([p[0] for p in fsq_pts], [p[1] for p in fsq_pts], marker="D", s=85, color="#d62728", zorder=5, label="FSQ Quantized")
    for xd, yd, txt in fsq_pts:
        ax.annotate(txt, (xd, yd), textcoords="offset points", xytext=(5, -12), fontsize=8)
    ax.set_xlabel("Coarse Dimensions per 40 ms Frame (k / 64)")
    ax.set_ylabel("Held-out Latent R²")
    ax.set_title("ACE-Step 25 Hz Latent Compression")
    ax.legend(fontsize=8.5)

    # Subplot 2: Decoded Phrasing Breakdown vs k (Re-Bottleneck)
    ax = axes[1]
    ks_ad = [4, 8, 12, 16, 24, 32, 64]
    for mk, lbl, col in [
        ("chroma_cos", "Chroma (pitch/harmony)", "#1f77b4"),
        ("onset_corr", "Onset (rhythm/attacks)", "#ff7f0e"),
        ("rms_env_corr", "RMS Env (dynamics)", "#2ca02c"),
        ("mid_prosody_corr", "Mid 0.25-3.5k (prosody)", "#9467bd"),
        ("hf_texture_corr", "HF 4-16k (air/texture)", "#d62728"),
    ]:
        ys = [agg[f"ace_rebottleneck_k{k:02d}"][mk] for k in ks_ad]
        ax.plot(ks_ad, ys, marker="o", lw=2.1, color=col, label=lbl)
    ax.set_xlabel("Re-Bottleneck Coarse Dims (k / 64)")
    ax.set_ylabel("Correlation / Cosine vs Original ↑")
    ax.set_title("ACE-Step Phrasing vs HF Texture Retention")
    ax.legend(fontsize=8)

    # Subplot 3: Continuous vs FSQ at matched dim (4D, 8D, 16D)
    ax = axes[2]
    dims = [4, 8, 16]
    cont_phr = [agg[f"ace_rebottleneck_k{k:02d}"]["phrasing_score"] for k in dims]
    cont_hf = [agg[f"ace_rebottleneck_k{k:02d}"]["hf_texture_corr"] for k in dims]
    fsq_keys = ["ace_fsq_0.30kbps_4d", "ace_fsq_0.56kbps_8d", "ace_fsq_0.93kbps_16d"]
    fsq_phr = [agg[fk]["phrasing_score"] for fk in fsq_keys]
    fsq_hf = [agg[fk]["hf_texture_corr"] for fk in fsq_keys]
    x = np.arange(3)
    w = 0.2
    ax.bar(x - 1.5 * w, cont_phr, w, color="#1f77b4", label="Cont Phrasing")
    ax.bar(x - 0.5 * w, fsq_phr, w, color="#ff7f0e", label="FSQ Phrasing")
    ax.bar(x + 0.5 * w, cont_hf, w, color="#aec7e8", label="Cont HF Texture")
    ax.bar(x + 1.5 * w, fsq_hf, w, color="#ffbb78", label="FSQ HF Texture")
    ax.axhline(agg["ace_00_full_64d"]["phrasing_score"], color="black", ls="--", lw=1.2, label="Full 64D Phrasing")
    ax.set_xticks(x)
    ax.set_xticklabels(["4D\n(0.30k FSQ)", "8D\n(0.56k FSQ)", "16D\n(0.93k FSQ)"])
    ax.set_ylabel("Score vs Original ↑")
    ax.set_title("Continuous vs FSQ Bottleneck (Decoded)")
    ax.legend(fontsize=7.5, ncol=2)

    fig.tight_layout()
    fig.savefig(PLOT_DIR / "03_acestep_bottleneck_curves.png")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Plot 4: Cross-Codec Pareto — Floats/sec vs Phrasing & Acoustic Error
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0), dpi=160)

    ace_rates = [(k * 25.0, f"ace_rebottleneck_k{k:02d}", f"A-k{k}") for k in (4, 8, 12, 16, 24, 32, 64)]
    codi_rates = [(k * (48000.0 / 32768.0), f"codi_rebottleneck_k{k:03d}", f"C-k{k}") for k in (64, 128, 256, 512)]
    codi_lin = [(k * (48000.0 / 32768.0), f"codi_rrr_1e-6_k{k:03d}", f"RRR-{k}") for k in (64, 128, 256)]
    fsq_rates = [
        (4 * 25.0, "ace_fsq_0.30kbps_4d", "FSQ-0.30k"),
        (8 * 25.0, "ace_fsq_0.56kbps_8d", "FSQ-0.56k"),
        (16 * 25.0, "ace_fsq_0.93kbps_16d", "FSQ-0.93k"),
    ]

    for ax_i, (metric_key, ylabel, title) in enumerate([
        ("phrasing_score", "Decoded Phrasing Score ↑ (Chroma + Onset + RMS + Mid)", "Coarse Bandwidth vs Phrasing Preservation"),
        ("mr_stft", "Decoded MR-STFT Error ↓", "Coarse Bandwidth vs Acoustic Reconstruction Error"),
    ]):
        ax = axes[ax_i]
        ax.plot([r for r, _, _ in ace_rates], [agg[k][metric_key] for _, k, _ in ace_rates], "o-", lw=2.2, label="ACE-Step 25Hz Re-Bottleneck")
        ax.plot([r for r, _, _ in codi_rates], [agg[k][metric_key] for _, k, _ in codi_rates], "s-", lw=2.2, label="CoDiCodec 1.46Hz Re-Bottleneck")
        ax.plot([r for r, _, _ in codi_lin], [agg[k][metric_key] for _, k, _ in codi_lin], "^--", lw=1.8, label="CoDiCodec GPT DSP-RRR (linear)")
        ax.scatter([r for r, _, _ in fsq_rates], [agg[k][metric_key] for _, k, _ in fsq_rates], marker="D", s=85, color="#d62728", zorder=5, label="ACE-Step 25Hz FSQ")
        for r, k, lbl in ace_rates[:5] + codi_rates[:3] + fsq_rates:
            ax.annotate(lbl, (r, agg[k][metric_key]), textcoords="offset points", xytext=(4, 4), fontsize=7.5)
        ax.set_xlabel("Coarse Latent Bandwidth (floats / sec)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(PLOT_DIR / "04_phrasing_vs_texture_pareto.png")
    plt.close(fig)
    print(f"Saved 4 plots to {PLOT_DIR}")


if __name__ == "__main__":
    main()
