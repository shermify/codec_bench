"""Parallel Multi-Core Deterministic DSP Dataset Auditor & Forensic Dashboard Generator.

Reads any manifest JSONL (default: runs/dataset_audit/samples_manifest.jsonl) — or scans a
directory of audio files directly via `--dir` — runs `dsp_forensics.analyze_track` +
`quality_gates.classify_track` across 12 CPU workers, and writes:
  - audit_records.jsonl & audit_records.parquet (full per-track structured dataset!)
  - audit_summary.json (per-dataset yields, failure rates, & acoustic/mastering distributions)
  - dataset_forensic_dashboard.png (6-panel visual comparison vs Studio Lossless anchors)
  - listen_clips/<dataset>/ (20 s best/median/worst WAV slices for direct ear verification)
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
import time
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data_prep.dsp_forensics import ANALYSIS_SR, analyze_track, decode_stereo_48k, extract_active_window
from data_prep.quality_gates import classify_track

AUDIT_ROOT = Path("/home/daniel/Projects/codec_bench/runs/dataset_audit")
AUDIO_EXTS = {".flac", ".wav", ".mp3", ".ogg", ".m4a", ".opus", ".aac"}

DS_ORDER = [
    "studio_ref",
    "musdb18_hq",
    "suno_ref",
    "mtg_jamendo",
    "jamendo_maxcaps",
    "jam_alt",
    "song_describer",
    "fma_full",
]
DS_LABELS = {
    "studio_ref": "Studio\n(FLAC)",
    "musdb18_hq": "MUSDB18\n(WAV)",
    "suno_ref": "Suno\n(Ref)",
    "mtg_jamendo": "MTG-Jamendo\n(CDN 320k)",
    "jamendo_maxcaps": "Jamendo\nMaxCaps",
    "jam_alt": "Jam-ALT\n(Vocal)",
    "song_describer": "Song\nDescriber",
    "fma_full": "FMA Full\n(CC)",
}


def _worker(row: dict[str, Any]) -> dict[str, Any]:
    path = row["path"]
    rec = analyze_track(path, extra_meta=row)
    gate = classify_track(rec)
    rec.update(gate)
    return rec


def summarize_dataset(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    ok_rows = [r for r in rows if r.get("decode_ok")]
    tiers = Counter(r["tier"] for r in rows)
    hard_c = Counter(f for r in rows for f in r.get("hard_rejects", []))
    warn_c = Counter(w for r in rows for w in r.get("warnings", []))
    codecs = Counter(r.get("codec_name", "?") for r in rows)

    def med(key: str) -> float:
        vals = [float(r[key]) for r in ok_rows if key in r and np.isfinite(r[key])]
        return round(float(np.median(vals)), 3) if vals else 0.0

    def p10_p90(key: str) -> list[float]:
        vals = [float(r[key]) for r in ok_rows if key in r and np.isfinite(r[key])]
        if not vals:
            return [0.0, 0.0]
        return [round(float(np.percentile(vals, 10)), 2), round(float(np.percentile(vals, 90)), 2)]

    bw_cliff_165 = sum(1 for r in ok_rows if 0.0 < float(r.get("brickwall_cliff_hz", 0.0)) <= 16500.0)
    bw_cliff_any = sum(1 for r in ok_rows if float(r.get("brickwall_cliff_hz", 0.0)) > 0.0)
    mono_cnt = sum(1 for r in ok_rows if int(r.get("native_channels", 2)) < 2 or float(r.get("side_mid_db", -40.0)) < -34.0)
    usable = tiers["GOLD"] + tiers["SILVER"]

    return {
        "n_tracks": n,
        "n_decoded": len(ok_rows),
        "tiers": {t: tiers[t] for t in ("GOLD", "SILVER", "BRONZE", "REJECT")},
        "pct_gold": round(100.0 * tiers["GOLD"] / max(1, n), 1),
        "pct_silver": round(100.0 * tiers["SILVER"] / max(1, n), 1),
        "pct_usable": round(100.0 * usable / max(1, n), 1),
        "pct_bronze": round(100.0 * tiers["BRONZE"] / max(1, n), 1),
        "pct_reject": round(100.0 * tiers["REJECT"] / max(1, n), 1),
        "codecs": dict(codecs.most_common(5)),
        "pct_mono_or_fake_stereo": round(100.0 * mono_cnt / max(1, len(ok_rows)), 1),
        "pct_cliff_le165k": round(100.0 * bw_cliff_165 / max(1, len(ok_rows)), 1),
        "pct_cliff_any": round(100.0 * bw_cliff_any / max(1, len(ok_rows)), 1),
        "medians": {
            "duration_sec": med("decoded_dur_s"),
            "bit_rate_kbps": med("bit_rate_kbps"),
            "eff_bw_40db_hz": med("eff_bw_40db_hz"),
            "hf_air_ratio_db": med("hf_air_ratio_db"),
            "spectral_hole_pct": med("spectral_hole_pct"),
            "lufs_i": med("lufs_i"),
            "lra_db": med("lra_db"),
            "crest_db": med("crest_db"),
            "clip_runs_per_min": med("clip_runs_per_min"),
            "side_mid_db": med("side_mid_db"),
            "anti_pct": med("anti_pct"),
            "sm_tail": med("sm_tail"),
            "bloom": med("bloom"),
            "val_wid": med("val_wid"),
            "mod_air": med("mod_air"),
            "sm_noise": med("sm_noise"),
            "iacc_jump": med("iacc_jump"),
            "bpm": med("bpm"),
            "tempo_cv": med("tempo_cv"),
            "pulse_ac": med("pulse_ac"),
            "tonality": med("tonality"),
            "atk_sharpness": med("atk_sharpness"),
            "quality_score": med("quality_score"),
        },
        "p10_p90": {
            "eff_bw_40db_hz": p10_p90("eff_bw_40db_hz"),
            "lufs_i": p10_p90("lufs_i"),
            "crest_db": p10_p90("crest_db"),
            "val_wid": p10_p90("val_wid"),
            "sm_tail": p10_p90("sm_tail"),
        },
        "top_hard_rejects": hard_c.most_common(6),
        "top_warnings": warn_c.most_common(6),
    }


def export_representative_clips(records: list[dict[str, Any]], out_dir: Path) -> dict[str, list[dict[str, Any]]]:
    """Export 20 s active interior WAV clips of best, median, and worst track per dataset for ear inspection."""
    out_dir.mkdir(parents=True, exist_ok=True)
    exported: dict[str, list[dict[str, Any]]] = {}
    by_ds: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        if r.get("decode_ok"):
            by_ds.setdefault(r["dataset"], []).append(r)

    for ds, rows in by_ds.items():
        if ds in ("studio_ref", "suno_ref"):
            continue
        rows_s = sorted(rows, key=lambda x: (x["quality_score"], x.get("eff_bw_40db_hz", 0.0)))
        picks = [
            ("worst", rows_s[0]),
            ("median", rows_s[len(rows_s) // 2]),
            ("best", rows_s[-1]),
        ]
        ds_dir = out_dir / ds
        ds_dir.mkdir(parents=True, exist_ok=True)
        for old_wav in ds_dir.glob("*.wav"):
            old_wav.unlink()
        ex_list = []
        for role, rec in picks:
            wav = decode_stereo_48k(rec["path"], max_sec=240.0)
            if wav is None:
                continue
            win = extract_active_window(wav, sr=ANALYSIS_SR, max_win_s=20.0)
            fname = f"{role}_{rec['tier'].lower()}_q{int(round(rec['quality_score']))}_{rec['track_id']}.wav"
            dst = ds_dir / fname
            sf.write(dst, np.clip(win.T, -1.0, 1.0), ANALYSIS_SR, subtype="PCM_16")
            ex_list.append({
                "role": role,
                "tier": rec["tier"],
                "score": rec["quality_score"],
                "track_id": rec["track_id"],
                "source_info": rec.get("source_info", ""),
                "bw40_hz": rec.get("eff_bw_40db_hz", 0),
                "cliff_hz": rec.get("brickwall_cliff_hz", 0),
                "hard_rejects": rec.get("hard_rejects", []),
                "warnings": rec.get("warnings", []),
                "clip_path": str(dst),
            })
        exported[ds] = ex_list
    return exported


def plot_dashboard(records: list[dict[str, Any]], summary: dict[str, Any], out_png: Path) -> None:
    plt.rcParams.update({
        "font.size": 9.2, "axes.titlesize": 10.8, "axes.titleweight": "bold",
        "axes.grid": True, "grid.alpha": 0.25, "axes.spines.top": False, "axes.spines.right": False,
    })
    ds_keys = [k for k in DS_ORDER if k in summary] + [k for k in summary if k not in DS_ORDER]
    labels = [DS_LABELS.get(k, k) for k in ds_keys]
    x = np.arange(len(ds_keys))

    fig, axes = plt.subplots(2, 3, figsize=(21.5, 11.4), dpi=160)

    # Panel 1: Stacked Tier Yield (GOLD / SILVER / BRONZE / REJECT)
    ax = axes[0, 0]
    g = np.array([summary[k]["pct_gold"] for k in ds_keys])
    s = np.array([summary[k]["pct_silver"] for k in ds_keys])
    b = np.array([summary[k]["pct_bronze"] for k in ds_keys])
    r = np.array([summary[k]["pct_reject"] for k in ds_keys])
    ax.bar(x, g, color="#2ca02c", edgecolor="#222", lw=0.5, label="GOLD (Studio-ready)")
    ax.bar(x, s, bottom=g, color="#74c476", edgecolor="#222", lw=0.5, label="SILVER (Usable HQ)")
    ax.bar(x, b, bottom=g + s, color="#fdae6b", edgecolor="#222", lw=0.5, label="BRONZE (Degraded)")
    ax.bar(x, r, bottom=g + s + b, color="#d62728", edgecolor="#222", lw=0.5, label="REJECT (Unusable)")
    for i, k in enumerate(ds_keys):
        u = summary[k]["pct_usable"]
        ax.text(i, min(97, u + 2), f"{u:.0f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7.6)
    ax.set_ylim(0, 108)
    ax.set_ylabel("% of Sampled Tracks")
    ax.set_title("1. Usable Yield (GOLD + SILVER Annotated Above Bar)")
    ax.legend(fontsize=7.8, loc="lower left", ncol=2, frameon=True)

    # Panel 2: True Bandwidth Distribution (eff_bw_40db_hz)
    ax = axes[0, 1]
    bw_data = [
        [float(rec["eff_bw_40db_hz"]) / 1000.0 for rec in records if rec["dataset"] == k and rec.get("decode_ok")]
        for k in ds_keys
    ]
    bp = ax.boxplot(bw_data, positions=x, widths=0.55, patch_artist=True, showfliers=True,
                    flierprops=dict(marker="o", markersize=3.5, alpha=0.45))
    pal = ["#1f77b4", "#17becf", "#9467bd", "#ff7f0e", "#e377c2", "#bcbd22", "#8c564b", "#d62728"]
    for patch, col in zip(bp["boxes"], pal * 2):
        patch.set_facecolor(col); patch.set_alpha(0.70)
    ax.axhline(20.0, color="#2ca02c", ls="--", lw=1.1, label="320k MP3 / Lossless (~20 kHz)")
    ax.axhline(16.0, color="#d62728", ls="--", lw=1.1, label="128k MP3 Brickwall (16 kHz)")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7.6)
    ax.set_ylim(4, 23.5)
    ax.set_ylabel("Effective -40 dB Bandwidth (kHz)")
    ax.set_title("2. True Acoustic Bandwidth (Deep-Fry / MP3 Cutoff Check)")
    ax.legend(fontsize=7.8, loc="lower left")

    # Panel 3: Mastering Dynamics (LUFS-I & Crest Factor medians + IQR)
    ax = axes[0, 2]
    lufs_m = [summary[k]["medians"]["lufs_i"] for k in ds_keys]
    crest_m = [summary[k]["medians"]["crest_db"] for k in ds_keys]
    ax.bar(x - 0.19, [-v for v in lufs_m], width=0.36, color="#4e79a7", edgecolor="#222", lw=0.5, label="|LUFS-I| (lower = louder)")
    ax.bar(x + 0.19, crest_m, width=0.36, color="#f28e2b", edgecolor="#222", lw=0.5, label="Crest Factor (dB, higher = dynamic)")
    ax.axhline(10.0, color="#555", ls=":", lw=1.0)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7.6)
    ax.set_ylabel("dB / |LUFS|")
    ax.set_title("3. Loudness & Dynamic Range (ITU-R BS.1770-4)")
    ax.legend(fontsize=7.8, loc="upper right")

    # Panel 4: Acoustic Space & Stereo Integrity (ValWid, SM_tail, S/M_Noise vs Studio Anchor)
    ax = axes[1, 0]
    vw = [summary[k]["medians"]["val_wid"] for k in ds_keys]
    sm = [summary[k]["medians"]["sm_tail"] for k in ds_keys]
    smn = [summary[k]["medians"]["sm_noise"] * 5.0 for k in ds_keys]
    ax.bar(x - 0.25, vw, width=0.24, color="#2ca02c", edgecolor="#222", lw=0.5, label="ValWid (dB, reverb widening)")
    ax.bar(x, sm, width=0.24, color="#1f77b4", edgecolor="#222", lw=0.5, label="SM_tail (dB, late room width)")
    ax.bar(x + 0.25, smn, width=0.24, color="#d62728", alpha=0.8, edgecolor="#222", lw=0.5, label="S/M_Noise (×5, HF side swirl)")
    ax.axhline(0.0, color="#222", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7.6)
    ax.set_ylabel("dB / Scaled Ratio")
    ax.set_title("4. Reverb & Stereo Continuity (Testing 'Deep-Fried Open Data')")
    ax.legend(fontsize=7.6, loc="lower left")

    # Panel 5: Musicality, Rhythm & Transient Crispness
    ax = axes[1, 1]
    ton = [summary[k]["medians"]["tonality"] for k in ds_keys]
    pls = [summary[k]["medians"]["pulse_ac"] for k in ds_keys]
    atk = [summary[k]["medians"]["atk_sharpness"] / 4.0 for k in ds_keys]
    ax.bar(x - 0.25, ton, width=0.24, color="#9467bd", edgecolor="#222", lw=0.5, label="Tonality (1-SFM)")
    ax.bar(x, pls, width=0.24, color="#17becf", edgecolor="#222", lw=0.5, label="PulseAC (Beat Lock)")
    ax.bar(x + 0.25, atk, width=0.24, color="#e377c2", edgecolor="#222", lw=0.5, label="Atk Sharpness (/4.0)")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7.6)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Normalized Score")
    ax.set_title("5. Musicality, Beat Stability & 1–8 kHz Transient Crispness")
    ax.legend(fontsize=7.8, loc="upper right")

    # Panel 6: Failure-Mode Heatmap (% of tracks triggering each defect!)
    ax = axes[1, 2]
    defect_cols = [
        ("Mono/Fake\nStereo", lambda r: "MONO_OR_FAKE_STEREO" in r["hard_rejects"]),
        ("Cliff\n≤16.5k", lambda r: 0.0 < float(r.get("brickwall_cliff_hz", 0.0)) <= 16500.0),
        ("HF Stereo\nCollapse", lambda r: "HF_STEREO_COLLAPSE" in r["warnings"]),
        ("Spectral\nHoles", lambda r: "LOSSY_SPECTRAL_HOLES" in r["warnings"] or "SEVERE_SPECTRAL_HOLES" in r["hard_rejects"]),
        ("Clipping\nDamage", lambda r: "SEVERE_DIGITAL_CLIPPING" in r["hard_rejects"] or "HEAVY_CLIPPING" in r["warnings"]),
        ("Anti-\nPhase", lambda r: float(r.get("anti_pct", 0.0)) > 8.0),
        ("Speech/\nNoise/Drone", lambda r: any(f in r["hard_rejects"] for f in ("NONMUSIC_NOISE", "LIKELY_SPEECH_OR_PODCAST", "STATIC_DRONE_OR_TEST_TONE"))),
        ("Short/\nDead Air", lambda r: any(f in r["hard_rejects"] for f in ("TOO_SHORT_<25S", "SILENT_OR_MOSTLY_DEAD", "LONG_MID_DEAD_GAP"))),
    ]
    mat = np.zeros((len(ds_keys), len(defect_cols)), dtype=np.float64)
    for i, k in enumerate(ds_keys):
        sub = [rec for rec in records if rec["dataset"] == k]
        for j, (_, fn) in enumerate(defect_cols):
            mat[i, j] = 100.0 * sum(1 for rec in sub if fn(rec)) / max(1, len(sub))
    im = ax.imshow(mat, cmap="YlOrRd", vmin=0, vmax=68, aspect="auto")
    ax.set_xticks(np.arange(len(defect_cols)))
    ax.set_xticklabels([d[0] for d in defect_cols], fontsize=7.2)
    ax.set_yticks(np.arange(len(ds_keys)))
    ax.set_yticklabels([k for k in ds_keys], fontsize=8.3)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            ax.text(j, i, f"{v:.0f}%", ha="center", va="center", fontsize=8.0,
                    color=("white" if v >= 38 else "#111"), fontweight=("bold" if v >= 15 else "normal"))
    ax.set_title("6. Deterministic Defect Incidence by Dataset (%)")
    plt.colorbar(im, ax=ax, fraction=0.045, pad=0.03, label="% tracks")

    fig.suptitle(
        "Deterministic DSP Forensic Audit of Open Music Datasets vs. Studio Lossless Anchors (Zero-LLM Pipeline)\n"
        "True Bandwidth / MP3 Brickwalls, ITU-R BS.1770-4 Dynamics, Stereo/Reverb Continuity, Clipping & Contamination",
        fontsize=12.8, fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=AUDIT_ROOT / "samples_manifest.jsonl")
    ap.add_argument("--dir", type=Path, default=None, help="Optional: scan a local directory directly instead of manifest")
    ap.add_argument("--from-jsonl", type=Path, default=None, help="Skip DSP pass and re-summarize/re-plot from existing audit_records.jsonl")
    ap.add_argument("--dataset-name", type=str, default="custom_dir")
    ap.add_argument("--out-dir", type=Path, default=AUDIT_ROOT)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.from_jsonl is not None:
        records = [json.loads(line) for line in args.from_jsonl.read_text().splitlines() if line.strip()]
        # Re-apply quality gates cleanly in case thresholds were tuned
        for r in records:
            r.update(classify_track(r))
        print(f"Loaded {len(records)} pre-computed DSP records from {args.from_jsonl}.", flush=True)
    else:
        if args.dir is not None:
            files = sorted(p for p in args.dir.rglob("*") if p.is_file() and p.suffix.lower() in AUDIO_EXTS)
            jobs = [
                {"dataset": args.dataset_name, "track_id": f"{args.dataset_name}_{i:04d}", "path": str(p), "source_info": str(p.relative_to(args.dir))}
                for i, p in enumerate(files)
            ]
        else:
            jobs = [json.loads(line) for line in args.manifest.read_text().splitlines() if line.strip()]

        print(f"Auditing {len(jobs)} tracks across {args.workers} CPU workers (zero LLM, deterministic DSP)...", flush=True)
        records = []
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for i, rec in enumerate(ex.map(_worker, jobs, chunksize=2), 1):
                records.append(rec)
                if i % 30 == 0 or i == len(jobs):
                    print(f"  processed {i:3d}/{len(jobs)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Save JSONL + Parquet (coerce mixed-type metadata columns cleanly to strings for uniform Arrow schema)
    jsonl_p = args.out_dir / "audit_records.jsonl"
    with jsonl_p.open("w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    all_keys = sorted({k for r in records for k in r.keys()})
    # Detect columns that contain mixed numeric/string or list/dict types
    str_cols = set()
    for k in all_keys:
        types = {type(r[k]) for r in records if k in r and r[k] is not None}
        if any(t in (list, dict, str) for t in types) and len(types) > 1:
            str_cols.add(k)
        elif any(t in (list, dict) for t in types):
            str_cols.add(k)
    flat_rows = []
    for r in records:
        fr = {}
        for k in all_keys:
            v = r.get(k)
            if v is None:
                fr[k] = None
            elif k in str_cols:
                fr[k] = json.dumps(v) if isinstance(v, (list, dict)) else str(v)
            else:
                fr[k] = v
        flat_rows.append(fr)
    pq.write_table(pa.Table.from_pylist(flat_rows), args.out_dir / "audit_records.parquet")

    # Summarize per dataset
    by_ds: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        by_ds.setdefault(r["dataset"], []).append(r)

    summary = {ds: summarize_dataset(rows) for ds, rows in by_ds.items()}
    clips_meta = export_representative_clips(records, args.out_dir / "listen_clips")
    full_out = {"summary": summary, "exported_clips": clips_meta, "elapsed_sec": round(time.perf_counter() - t0, 1)}
    (args.out_dir / "audit_summary.json").write_text(json.dumps(full_out, indent=2))

    plot_dashboard(records, summary, args.out_dir / "dataset_forensic_dashboard.png")

    print("\n================ DETERMINISTIC DATASET AUDIT SCORECARD ================")
    hdr = f"{'Dataset':16s} {'N':>3s} | {'GOLD':>5s} {'SILV':>5s} {'USBL':>5s} {'BRNZ':>5s} {'REJ':>5s} | {'kbps':>5s} {'BW40k':>5s} {'Clf16':>5s} {'Hole%':>5s} | {'LUFS':>5s} {'Crst':>4s} {'Mono%':>5s} {'SMtl':>5s} {'ValW':>5s} {'S/MN':>4s} | {'Ton':>5s} {'Pls':>5s} {'Atk':>4s}"
    print(hdr)
    print("-" * len(hdr))
    ds_keys = [k for k in DS_ORDER if k in summary] + [k for k in summary if k not in DS_ORDER]
    for k in ds_keys:
        s = summary[k]
        m = s["medians"]
        print(
            f"{k:16s} {s['n_tracks']:3d} | {s['pct_gold']:4.0f}% {s['pct_silver']:4.0f}% {s['pct_usable']:4.0f}% {s['pct_bronze']:4.0f}% {s['pct_reject']:4.0f}% | "
            f"{m['bit_rate_kbps']:5.0f} {m['eff_bw_40db_hz']/1000:5.1f} {s['pct_cliff_le165k']:4.0f}% {m['spectral_hole_pct']:5.1f} | "
            f"{m['lufs_i']:5.1f} {m['crest_db']:4.1f} {s['pct_mono_or_fake_stereo']:4.0f}% {m['sm_tail']:5.1f} {m['val_wid']:+5.1f} {m['sm_noise']:4.2f} | "
            f"{m['tonality']:5.3f} {m['pulse_ac']:5.3f} {m['atk_sharpness']:4.2f}"
        )
    print(f"\nAudit complete in {time.perf_counter()-t0:.1f}s -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
