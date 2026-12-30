"""Experiment 1 + 2 — Step 6: Head-to-Head Comparison Plot (CoDiCodec 1.46 Hz Holistic vs ACE-Step 1.5 VAE 25 Hz Localized).

Reads:
  - runs/base_pilot/checkpoints_v3/train_history.json
  - runs/base_pilot/eval_v3/base_v3_codi_metrics.json
  - runs/acestep_pilot/checkpoints_v3/train_history.json
  - runs/acestep_pilot/eval_v3/base_v3_acestep_metrics.json

Outputs:
  - runs/acestep_pilot/eval_v3/codi_vs_acestep_v3_head2head.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

CODI_HIST = Path("/home/daniel/Projects/codec_bench/runs/base_pilot/checkpoints_v3/train_history.json")
CODI_EVAL = Path("/home/daniel/Projects/codec_bench/runs/base_pilot/eval_v3/base_v3_codi_metrics.json")
ACE_HIST = Path("/home/daniel/Projects/codec_bench/runs/acestep_pilot/checkpoints_v3/train_history.json")
ACE_EVAL = Path("/home/daniel/Projects/codec_bench/runs/acestep_pilot/eval_v3/base_v3_acestep_metrics.json")
OUT_PNG = Path("/home/daniel/Projects/codec_bench/runs/acestep_pilot/eval_v3/codi_vs_acestep_v3_head2head.png")


def short_label(slug: str) -> str:
    s = slug.lower()
    if "ghost" in s:
        return "Ghost"
    if "killswitch" in s:
        return "Killswitch"
    if "childish" in s or "redbone" in s:
        return "Redbone"
    if "winehouse" in s or "rehab" in s:
        return "Rehab"
    if "alicia" in s or "fallin" in s:
        return "Fallin'"
    if "violin" in s:
        return "Violin"
    if "visage" in s or "fade" in s:
        return "Fade2Grey"
    if "corey" in s or "sunglasses" in s:
        return "Sunglasses"
    return slug[:10]


def main() -> None:
    ch = json.loads(CODI_HIST.read_text())
    ce = json.loads(CODI_EVAL.read_text())
    ah = json.loads(ACE_HIST.read_text())
    ae = json.loads(ACE_EVAL.read_text())

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "grid.alpha": 0.28,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.5), dpi=160)
    fig.patch.set_facecolor("#ffffff")

    c_codi = "#d95f02"
    c_ace = "#1b7837"
    c_gt = "#3b4cc0"

    # ------------------------------------------------------------------
    # Panel 1: Held-Out Unseen-Artist Validation Curves
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    cs = [r["step"] for r in ch]
    car = [r["val_ar_clean"] for r in ch]
    cun = [r["val_uncond"] for r in ch]
    as_ = [r["step"] for r in ah]
    aar = [r["val_ar_clean"] for r in ah]
    aun = [r["val_uncond"] for r in ah]

    ax.plot(cs, car, "-o", color=c_codi, lw=2.3, ms=5.5, label=f"CoDiCodec V3 AR Clean (best {min(car):.3f} @ {cs[int(np.argmin(car))]})")
    ax.plot(cs, cun, "--", color=c_codi, lw=1.4, alpha=0.65, label="CoDiCodec V3 Uncond")
    ax.plot(as_, aar, "-s", color=c_ace, lw=2.3, ms=5.5, label=f"ACE-Step 25Hz V3 AR Clean (best {min(aar):.3f} @ {as_[int(np.argmin(aar))]})")
    ax.plot(as_, aun, "--", color=c_ace, lw=1.4, alpha=0.65, label="ACE-Step 25Hz V3 Uncond")

    # Mark best steps
    ax.scatter([cs[int(np.argmin(car))]], [min(car)], s=90, color=c_codi, zorder=6, edgecolor="k")
    ax.scatter([as_[int(np.argmin(aar))]], [min(aar)], s=90, color=c_ace, zorder=6, edgecolor="k")

    # Annotate continuation gains at best step
    cgain = cun[int(np.argmin(car))] - min(car)
    again = aun[int(np.argmin(aar))] - min(aar)
    ax.text(
        0.98, 0.05,
        f"Best History Gain (Uncond - AR):\n  CoDiCodec: -{cgain:.3f} MSE\n  ACE-Step:  -{again:.3f} MSE",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=9.2,
        bbox=dict(boxstyle="round,pad=0.35", fc="#f7f7f7", ec="#cccccc"),
    )
    ax.set_title("1. Held-Out Unseen-Artist Validation Flow-MSE")
    ax.set_xlabel("Training Step (batch=48, identical 60.2h train / 4.05h val)")
    ax.set_ylabel("Stratified Velocity MSE (lower = better)")
    ax.legend(loc="upper right", fontsize=8.5, frameon=True, framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel 2: Per-Timestep Denoising Gain (% below trivial i.i.d. LMMSE)
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    t_keys = ["0.05", "0.20", "0.40", "0.60", "0.80", "0.90", "0.95"]
    ts = [float(k) for k in t_keys]
    cg = [ce["per_t_audit"][k]["gain_pct"] for k in t_keys]
    ag = [ae["per_t_audit"][k]["gain_pct"] for k in t_keys]

    ax.axhline(0.0, color="#444444", lw=1.1, ls=":", label="Trivial Zero-Knowledge LMMSE Floor (0%)")
    ax.axvspan(0.75, 0.98, color="#fff3cd", alpha=0.55, label="Fine Micro-Timing Zone (t=0.80–0.95)")
    ax.plot(ts, cg, "-o", color=c_codi, lw=2.5, ms=6.5, label="CoDiCodec V3 (1.46 Hz holistic 683 ms)")
    ax.plot(ts, ag, "-s", color=c_ace, lw=2.5, ms=6.5, label="ACE-Step 1.5 VAE V3 (25 Hz localized 80 ms)")

    for x, yc, ya in zip(ts, cg, ag):
        ax.annotate(f"{yc:+.1f}%", (x, yc), textcoords="offset points", xytext=(0, -14 if yc < ya else 7),
                    ha="center", fontsize=8.3, color=c_codi, fontweight="bold")
        ax.annotate(f"{ya:+.1f}%", (x, ya), textcoords="offset points", xytext=(0, 8 if ya >= yc else -14),
                    ha="center", fontsize=8.3, color=c_ace, fontweight="bold")

    ax.set_title("2. Per-Timestep Denoising Gain vs Trivial LMMSE (Unseen Artists)")
    ax.set_xlabel("Flow Timestep t  (0 = pure noise -> 1 = clean latent)")
    ax.set_ylabel("MSE Gain Below LMMSE (%)  (higher = stronger structure)")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(min(-5.0, min(cg + ag) - 6.0), max(cg + ag) + 9.0)
    ax.legend(loc="lower left", fontsize=8.5, frameon=True, framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel 3: Acoustic Continuity, Stereo Field & Anti-Artifact Balance
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    cm = ce["summary_median"]
    am = ae["summary_median"]

    metric_specs = [
        ("SM_tail\n(dB)", "sm_tail", 1.0),
        ("Bloom\n(dB)", "bloom", 1.0),
        ("ValWid\n(dB)", "val_wid", 1.0),
        ("S/M_Noise\n(×10)", "sm_noise", 10.0),
        ("Anti%\n(%)", "anti_pct", 1.0),
        ("BlkSeam\n(×10)", "chnk_j", 10.0),
    ]
    x = np.arange(len(metric_specs))
    w = 0.14
    series = [
        ("CoDi GT", cm["codi_oracle_gt"], "#999999", "//"),
        ("ACE GT", am["acestep_oracle_gt"], "#555555", ""),
        ("CoDi Pure SDE", cm["cont_pure_sde25_cfg10"], "#fdae6b", ""),
        ("CoDi HCFG1.25", cm["cont_hcfg125_sde25"], c_codi, ""),
        ("ACE Pure SDE", am["cont_pure_sde25_cfg10"], "#74c476", ""),
        ("ACE HCFG1.25", am["cont_hcfg125_sde25"], c_ace, ""),
    ]
    for idx, (lbl, d, col, hatch) in enumerate(series):
        vals = [d[k] * sc for _, k, sc in metric_specs]
        offset = (idx - (len(series) - 1) / 2.0) * w
        ax.bar(x + offset, vals, width=w * 0.94, label=lbl, color=col, hatch=hatch, edgecolor="#222222", linewidth=0.5)

    ax.axhline(0.0, color="#222222", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([m[0] for m in metric_specs], fontsize=9)
    ax.set_title("3. Acoustic Continuity & Stereo Fidelity (8-Track Medians)")
    ax.set_ylabel("Metric Value (see axis units)")
    ax.legend(ncol=3, loc="upper left", fontsize=8.0, frameon=True, framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel 4: Per-Track Rhythmic Pulse (PulseAC) & Tonality Across 8 Unseen Anchors
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    codi_gt_rows = ce["per_track"]["codi_oracle_gt"]
    codi_sde_rows = ce["per_track"]["cont_hcfg125_sde25"]
    ace_sde_rows = ae["per_track"]["cont_hcfg125_sde25"]
    ace_pure_rows = ae["per_track"]["cont_pure_sde25_cfg10"]

    labels = [short_label(r["slug"]) for r in codi_gt_rows]
    xt = np.arange(len(labels))
    bw = 0.20

    gt_p = [r["pulse_ac"] for r in codi_gt_rows]
    cp = [r["pulse_ac"] for r in codi_sde_rows]
    ap_pure = [r["pulse_ac"] for r in ace_pure_rows]
    ap_hcfg = [r["pulse_ac"] for r in ace_sde_rows]

    ax.bar(xt - 1.5 * bw, gt_p, width=bw * 0.92, color=c_gt, alpha=0.85, label=f"Studio GT (med {np.median(gt_p):.3f})")
    ax.bar(xt - 0.5 * bw, cp, width=bw * 0.92, color=c_codi, label=f"CoDi HCFG1.25 SDE (med {np.median(cp):.3f})")
    ax.bar(xt + 0.5 * bw, ap_pure, width=bw * 0.92, color="#74c476", label=f"ACE Pure SDE (med {np.median(ap_pure):.3f})")
    ax.bar(xt + 1.5 * bw, ap_hcfg, width=bw * 0.92, color=c_ace, label=f"ACE HCFG1.25 SDE (med {np.median(ap_hcfg):.3f})")

    # Also summarize Tonality medians in inset
    c_ton = cm["cont_hcfg125_sde25"]["tonality"]
    a_ton_p = am["cont_pure_sde25_cfg10"]["tonality"]
    a_ton_h = am["cont_hcfg125_sde25"]["tonality"]
    gt_ton = cm["codi_oracle_gt"]["tonality"]
    ax.text(
        0.02, 0.97,
        f"Median Harmonic Tonality:\n  GT: {gt_ton:.3f} | CoDi HCFG: {c_ton:.3f}\n  ACE Pure: {a_ton_p:.3f} | ACE HCFG: {a_ton_h:.3f}",
        transform=ax.transAxes, ha="left", va="top", fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.32", fc="#f7f7f7", ec="#cccccc"),
    )

    ax.set_xticks(xt)
    ax.set_xticklabels(labels, rotation=18, ha="right", fontsize=9)
    ax.set_title("4. Per-Track Rhythmic Pulse Continuity (PulseAC, 8 Unseen Anchors)")
    ax.set_ylabel("Onset Autocorrelation Peak (0.3–1.2s lag)")
    ax.set_ylim(0.0, max(gt_p + cp + ap_pure + ap_hcfg) * 1.24)
    ax.legend(loc="upper right", fontsize=8.0, frameon=True, framealpha=0.92)

    fig.suptitle(
        "Head-to-Head Controlled Pilot: CoDiCodec (1.46 Hz Holistic 683 ms) vs ACE-Step 1.5 VAE (25 Hz Localized 80 ms)\n"
        "Matched ~100M Two-Stream Teacher-Forced Flow-DiT + LMMSE Skip + Identical 64.3 hrs Studio Dataset & 8 Unseen Artists",
        fontsize=13, fontweight="bold", y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.945])
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=160)
    print(f"Saved head-to-head figure -> {OUT_PNG}")


if __name__ == "__main__":
    main()
