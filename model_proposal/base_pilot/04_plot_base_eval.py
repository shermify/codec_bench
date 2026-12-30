"""Milestone 1 — Step 4: Visualize Base Flow-DiT training curve and acoustic/stereo/artifact
comparison against CoDiCodec Oracle, Commercial Calibration, ACE-Step Flash, and Suno v5.5/v6.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

CKPT_DIR = Path("/home/daniel/Projects/codec_bench/runs/base_pilot/checkpoints")
EVAL_DIR = Path("/home/daniel/Projects/codec_bench/runs/base_pilot/eval")
COMM_PATH = Path("/home/daniel/Projects/codec_bench/runs/acoustics_audit/commercial_calibration.json")


def main() -> None:
    hist = json.loads((CKPT_DIR / "train_history.json").read_text())
    ev = json.loads((EVAL_DIR / "base_eval_metrics.json").read_text())
    summ = ev["summary_median"]

    comm = json.loads(COMM_PATH.read_text()) if COMM_PATH.exists() else {}

    fig, axes = plt.subplots(2, 2, figsize=(15, 10.5), dpi=150)
    fig.suptitle(
        f"Milestone 1: Full-Space Joint-Stereo CoDiCodec Base Flow-DiT (Step {ev['ckpt_step']})\n"
        "Evaluated on 8 Held-Out Unseen-Artist Studio Tracks (ODE vs Mild-SDE, Continuation vs Cold)",
        fontsize=13,
        fontweight="bold",
    )

    # Panel 1: Held-out Val Loss curves
    ax = axes[0, 0]
    steps = [h["step"] for h in hist]
    ax.plot(steps, [h["val_cont_6c"] for h in hist], "o-", label="Val Prefix Cont (6c -> 26c)", lw=2)
    ax.plot(steps, [h["val_cold_ref"] for h in hist], "s-", label="Val Cold (4s z_ref + a + genre)", lw=2)
    ax.plot(steps, [h["val_uncond"] for h in hist], "^--", label="Val Unconditional Prior", lw=1.6, alpha=0.8)
    ax.set_xlabel("Training Step")
    ax.set_ylabel("Flow-Matching Velocity MSE (Held-Out Artists)")
    ax.set_title("1. Unseen-Artist Generalization Curves")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5)

    # Panel 2: Acoustic Continuity (Fill% vs ModA) — compare against Flash collapse & Studio
    ax = axes[0, 1]
    modes = list(summ.keys())
    colors = ["#2ca02c", "#1f77b4", "#ff7f0e", "#9467bd", "#d62728", "#8c564b", "#e377c2"]
    for idx, m in enumerate(modes):
        mk = "P" if m == "codi_oracle_gt" else "o"
        sz = 170 if m == "codi_oracle_gt" else 105
        ax.scatter(summ[m]["mod_air"], summ[m]["fill_pct"], c=colors[idx % len(colors)], marker=mk, s=sz, edgecolors="k", zorder=4, label=m)
    # Reference anchors from commercial_calibration / findings
    ax.scatter(0.49, 81.0, c="red", marker="X", s=160, edgecolors="k", zorder=5, label="ACE-Step Flash (Metal ref)")
    ax.scatter(0.31, 95.0, c="gold", marker="*", s=200, edgecolors="k", zorder=5, label="Commercial Studio target")
    ax.set_xlabel("Air Modulation Depth ModA (lower = smoother sustain)")
    ax.set_ylabel("STFT Time-Frequency Fill% (higher = denser bed)")
    ax.set_title("2. Acoustic Continuity & Sustain Glue (Target: Top-Left)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.5, loc="lower left")

    # Panel 3: Stereo Room Width (SM_tail) & Bloom vs Presence Coherence (cPres)
    ax = axes[1, 0]
    for idx, m in enumerate(modes):
        mk = "P" if m == "codi_oracle_gt" else "o"
        sz = 170 if m == "codi_oracle_gt" else 105
        ax.scatter(summ[m]["c_pres"], summ[m]["sm_tail"], c=colors[idx % len(colors)], marker=mk, s=sz, edgecolors="k", zorder=4, label=m)
    ax.axhspan(-8.5, -3.0, color="green", alpha=0.08, label="Commercial SM_tail band")
    ax.axhspan(-12.5, -9.1, color="orange", alpha=0.08, label="Suno v5.5 SM_tail band")
    ax.invert_xaxis()
    ax.set_xlabel("Presence Stereo Coherence cPres (right = wider)")
    ax.set_ylabel("Post-Transient Room Width SM_tail (dB, higher = wider)")
    ax.set_title("3. Native Stereo Placement & Post-Transient Room Width")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.5, loc="lower right")

    # Panel 4: Anti-Artifact & Seam Quality Bars (S/M_Noise, Anti%/10, ChnkJ)
    ax = axes[1, 1]
    x = np.arange(len(modes))
    w = 0.26
    ax.bar(x - w, [summ[m]["sm_noise"] for m in modes], width=w, label="S/M HF Noise Ratio (target ≤1.0)")
    ax.bar(x, [summ[m]["chnk_j"] for m in modes], width=w, label="683ms Seam Jump ChnkJ (target ~1.0)")
    ax.bar(x + w, [summ[m]["anti_pct"] / 10.0 for m in modes], width=w, label="Anti-Phase % / 10 (target ≤1.0)")
    ax.axhline(1.0, color="k", linestyle="--", lw=1.0, alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels([m.replace("_cfg", "\ncfg").replace("_", "\n", 1) for m in modes], fontsize=7.5)
    ax.set_ylabel("Normalized Ratio (1.0 = Reference Ceiling)")
    ax.set_title("4. Anti-Artifact Audit (HF Side Haze, Chunk Seams, Anti-Phase)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_png = EVAL_DIR / "base_eval_summary.png"
    plt.savefig(out_png)
    print(f"Saved {out_png}")


if __name__ == "__main__":
    main()
