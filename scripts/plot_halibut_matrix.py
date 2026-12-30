#!/usr/bin/env python3
"""Plot 3x3 chirp-halibut (/resample) forensic matrix vs source and MCP clip."""
from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path("/home/daniel/Projects/codec_bench/runs/halibut_probe")
DATA = json.loads((ROOT / "halibut_matrix_metrics.json").read_text())
CLIPS = DATA["clips"]


def main():
    orig = CLIPS[0]
    rems = CLIPS[1:10]  # 01..09
    mcp1 = CLIPS[10]

    fig, axes = plt.subplots(2, 2, figsize=(15, 10.5), dpi=150)
    fig.suptitle(
        "Suno v6 (chirp-hawk) → chirp-halibut (/resample) 3×3 Matrix & MCP Forensics\n"
        "Track: One Last Sunrise v9 (297.60 s, 48 kHz _paid_wm.wav)",
        fontsize=13,
        fontweight="bold",
    )

    # Panel 1: Multi-band Mid phase cancellation (fixed lag=0 dB)
    ax = axes[0, 0]
    band_keys = ["sub_20_120", "low_120_500", "mid_500_2k", "prs_2k_6k", "brl_6k_12k", "air_12k_16k", "b20_16k_20k"]
    band_lbls = ["20-120", "120-500", "0.5-2k", "2-6k", "6-12k", "12-16k", "16-20k"]
    x = np.arange(len(band_keys))
    colors = ["#1f77b4", "#2ca02c", "#d62728"]
    styles = ["-", "--", ":"]
    for idx, c in enumerate(rems):
        grp = idx // 3  # variation group 0,1,2
        col = idx % 3   # profile column 0,1,2
        vals = [c["phase_mid"][k]["fix_db"] for k in band_keys]
        ax.plot(
            x,
            vals,
            marker="o",
            markersize=4,
            color=colors[grp],
            linestyle=styles[col],
            alpha=0.85,
            label=f"R{idx+1} (G{grp+1}/C{col+1})",
        )
    vals_mcp = [mcp1["phase_mid"][k]["fix_db"] for k in band_keys]
    ax.plot(x, vals_mcp, marker="s", markersize=6, color="black", linewidth=2.0, linestyle="-.", label="10_mcp1")
    ax.axhline(3.53, color="gray", linestyle="--", linewidth=1.2, label="v5.5 flounder (20-120)")
    ax.set_xticks(x)
    ax.set_xticklabels(band_lbls)
    ax.set_ylabel("Fixed lag=0 Phase Cancel SNR (dB)")
    ax.set_title("1. Mid-Channel Phase Lock vs Frequency Band")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.5, ncol=2, loc="upper right")

    # Panel 2: Identity vs Phase Lock (Variation Axis separation)
    ax = axes[0, 1]
    for idx, c in enumerate(rems):
        grp = idx // 3
        col = idx % 3
        markers = ["o", "^", "D"]
        ax.scatter(
            c["identity"]["onset_corr"],
            c["phase_mid"]["sub_20_120"]["fix_db"],
            c=colors[grp],
            marker=markers[col],
            s=95,
            edgecolors="k",
            linewidths=0.6,
            zorder=4,
        )
        ax.annotate(
            f"R{idx+1}",
            (c["identity"]["onset_corr"], c["phase_mid"]["sub_20_120"]["fix_db"]),
            textcoords="offset points",
            xytext=(5, 4),
            fontsize=8.5,
        )
    ax.scatter(
        mcp1["identity"]["onset_corr"],
        mcp1["phase_mid"]["sub_20_120"]["fix_db"],
        c="black",
        marker="*",
        s=180,
        zorder=5,
        label="10_mcp1",
    )
    ax.annotate(
        "MCP1",
        (mcp1["identity"]["onset_corr"], mcp1["phase_mid"]["sub_20_120"]["fix_db"]),
        textcoords="offset points",
        xytext=(-28, -12),
        fontsize=8.5,
        fontweight="bold",
    )
    ax.set_xlabel("Onset Envelope Correlation (vs 00_orig)")
    ax.set_ylabel("20–120 Hz Fixed-Lag Phase Cancel (dB)")
    ax.set_title("2. Clean 3-Tier Variation Separation (Colors = G1/G2/G3, Shapes = C1/C2/C3)")
    ax.grid(True, alpha=0.3)

    # Panel 3: Stereo Width (SM_tail) vs Presence Coherence (cPres) & Side Noise (SFM_S)
    ax = axes[1, 0]
    markers = ["o", "^", "D"]
    ax.scatter(
        orig["acoustics"]["c_pres"],
        orig["acoustics"]["sm_tail"],
        c="gold",
        marker="P",
        s=180,
        edgecolors="k",
        zorder=5,
        label="00_orig (v6 hawk)",
    )
    for idx, c in enumerate(rems):
        grp = idx // 3
        col = idx % 3
        ax.scatter(
            c["acoustics"]["c_pres"],
            c["acoustics"]["sm_tail"],
            c=colors[grp],
            marker=markers[col],
            s=100,
            edgecolors="k",
            linewidths=0.6,
            zorder=4,
        )
        ax.annotate(
            f"R{idx+1}",
            (c["acoustics"]["c_pres"], c["acoustics"]["sm_tail"]),
            textcoords="offset points",
            xytext=(5, 3),
            fontsize=8.5,
        )
    ax.scatter(
        mcp1["acoustics"]["c_pres"],
        mcp1["acoustics"]["sm_tail"],
        c="black",
        marker="*",
        s=180,
        zorder=5,
        label="10_mcp1",
    )
    ax.annotate(
        "MCP1",
        (mcp1["acoustics"]["c_pres"], mcp1["acoustics"]["sm_tail"]),
        textcoords="offset points",
        xytext=(-30, -11),
        fontsize=8.5,
        fontweight="bold",
    )
    ax.invert_xaxis()
    ax.set_xlabel("Presence Stereo Coherence cPres (lower/right = wider)")
    ax.set_ylabel("Post-Transient Room Width SM_tail (dB, higher = wider)")
    ax.set_title("3. Style Profile Separation: Stereo Width & Room Tail")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5, loc="lower right")

    # Panel 4: Bandwise Stereo Coherence Profile (Orig vs Column averages vs MCP1)
    ax = axes[1, 1]
    coh_keys = ["c_bass", "c_lmid", "c_pres", "c_bril", "c_air", "c_b20"]
    coh_lbls = ["Bass\n40-200", "LMid\n200-1k", "Pres\n1-4k", "Bril\n4-10k", "Air\n10-15.2k", "Band20\n16-19.5k"]
    xc = np.arange(len(coh_keys))
    ax.plot(xc, [orig["acoustics"][k] for k in coh_keys], marker="P", color="goldenrod", lw=2.5, label="00_orig (v6 hawk)")
    col_colors = ["#1f77b4", "#ff7f0e", "#9467bd"]
    for col in range(3):
        sub = [rems[col], rems[col + 3], rems[col + 6]]
        means = [float(np.mean([c["acoustics"][k] for c in sub])) for k in coh_keys]
        ax.plot(xc, means, marker=markers[col], color=col_colors[col], lw=2.0, label=f"Col {col+1} mean (R{col+1}/R{col+4}/R{col+7})")
    ax.plot(xc, [mcp1["acoustics"][k] for k in coh_keys], marker="*", color="black", lw=1.8, linestyle="--", label="10_mcp1")
    ax.axhline(0.0, color="gray", linestyle=":", lw=1.0)
    ax.set_xticks(xc)
    ax.set_xticklabels(coh_lbls)
    ax.set_ylabel("L/R Band Correlation")
    ax.set_title("4. Stereo Width Profile Across Frequency (incl. 16-19.5 kHz Band 20)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="lower left")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_png = ROOT / "halibut_matrix_forensics.png"
    plt.savefig(out_png)
    print(f"Saved {out_png}")


if __name__ == "__main__":
    main()
