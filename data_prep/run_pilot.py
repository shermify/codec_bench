"""End-to-End Stratified Pilot Runner & 20k-Track Throughput / Economics Profiler.

Selects a diverse moderate pilot batch (default: 100 tracks across Metal, 80s Pop/Rock,
2000s Various, Power Metal, Classical/Instrumental, FLAC + M4A + WAV) from `music/`, runs
Stages 0 -> 4 cleanly into a dedicated SQLite catalog, exports `dataset_manifest.parquet`,
and builds:
  - `pilot_economics.json` (exact measured sec/track + 20,000-track projections for local
    20-core + RTX 5090 vs 200-core GCP CPU VM!)
  - `pilot_inspection_report.md` (human-auditable spot-check of gating, MusicBrainz genres/years,
    MuQ-MuLan open-vocab tags, DSP tags, downbeats/time-sig, and aligned lyric lines!)
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data_prep.pipeline_db import export_manifest_parquet, open_db
from data_prep.stage0_ingest import AUDIO_EXTS, default_cpu_workers, run_stage0_ingest
from data_prep.stage1_dsp import run_stage1_dsp
from data_prep.stage2_metadata import run_stage2_metadata
from data_prep.stage3_lyrics import run_stage3_lyrics
from data_prep.stage4_gpu import run_stage4_gpu

MUSIC_ROOT = Path("/home/daniel/Projects/codec_bench/music")
PILOT_ROOT = Path("/home/daniel/Projects/codec_bench/runs/pipeline_pilot_100")


def pick_stratified_pilot(music_root: Path, target_n: int = 100, seed: int = 42) -> list[Path]:
    """Pick a diverse stratified batch spanning genres, eras, vocal styles, instrumental, and formats."""
    rng = random.Random(seed)
    buckets: dict[str, list[Path]] = {}
    anchors: list[Path] = []

    for p in sorted(music_root.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in AUDIO_EXTS:
            continue
        rel = p.relative_to(music_root)
        # Exclude our own tiny Suno folder from the commercial catalog pilot
        if "suno" in str(rel).lower():
            continue
        if len(rel.parts) == 1:
            anchors.append(p)  # ghost.flac, killswitch.flac, violin_concerto.flac
            continue
        # Group by parent directory (so flat folders like metal_narrow/ stay 1 bucket instead of 1 per file!)
        grp = str(rel.parent)
        buckets.setdefault(grp, []).append(p)

    chosen: list[Path] = list(anchors)
    # Round-robin stratified sample across every folder bucket so every style & format is represented
    for k in buckets:
        rng.shuffle(buckets[k])
    keys = sorted(buckets.keys())
    idx = 0
    while len(chosen) < target_n:
        progressed = False
        for k in keys:
            if len(chosen) >= target_n:
                break
            if idx < len(buckets[k]):
                chosen.append(buckets[k][idx])
                progressed = True
        if not progressed:
            break
        idx += 1
    return sorted(chosen)


def build_economics_and_report(
    db_path: Path,
    manifest_parquet: Path,
    out_dir: Path,
    stage_stats: dict[str, Any],
    n_target_scale: int = 20000,
) -> dict[str, Any]:
    conn = open_db(db_path)
    rows = conn.execute("SELECT * FROM tracks WHERE is_duplicate=0 ORDER BY track_id").fetchall()
    run_rows = conn.execute("SELECT stage, n_processed, wall_s, notes_json FROM stage_runs ORDER BY run_id").fetchall()
    conn.close()

    # Aggregate true cumulative per-stage timing across resumed runs
    agg: dict[str, dict[str, Any]] = {}
    for rr in run_rows:
        st = rr["stage"]
        a = agg.setdefault(st, {"n": 0, "wall_s": 0.0, "loop_wall_s": 0.0, "last_notes": {}})
        notes = json.loads(rr["notes_json"]) if rr["notes_json"] else {}
        a["n"] += int(rr["n_processed"] or 0)
        a["wall_s"] += float(rr["wall_s"] or 0.0)
        a["loop_wall_s"] += float(notes.get("loop_wall_s", rr["wall_s"] or 0.0))
        a["last_notes"] = notes

    def _spt(stage: str, fallback: float, use_loop: bool = False) -> float:
        a = agg.get(stage)
        if not a or a["n"] <= 0:
            return fallback
        w = a["loop_wall_s"] if use_loop else a["wall_s"]
        return w / float(a["n"])

    cpu_w = default_cpu_workers()
    gcp_w = 198  # 200-core GCP VM at total_cores - 2

    # Compute exact per-stage steady-state timing & 20k-track projections
    s0_spt = _spt("stage0_ingest", 0.004)
    s1_spt = _spt("stage1_dsp", 0.42)
    s2_spt_live = _spt("stage2_metadata", 4.8)
    s3_spt_live = _spt("stage3_lyrics", 0.08)
    s4_spt = _spt("stage4_gpu", 1.0, use_loop=True)
    s4_sub_means = (agg.get("stage4_gpu", {}).get("last_notes") or {}).get("substage_mean_s", {})

    scale_factor_gcp = cpu_w / float(gcp_w)
    proj = {
        "target_tracks": n_target_scale,
        "local_cpu_workers": cpu_w,
        "gcp_cpu_workers": gcp_w,
        "stage0_ingest": {
            "measured_sec_per_track": round(s0_spt, 4),
            "local_20k_min": round(s0_spt * n_target_scale / 60.0, 1),
            "gcp_200c_20k_min": round(s0_spt * scale_factor_gcp * n_target_scale / 60.0, 1),
        },
        "stage1_dsp": {
            "measured_sec_per_track": round(s1_spt, 4),
            "local_20k_hrs": round(s1_spt * n_target_scale / 3600.0, 2),
            "gcp_200c_20k_min": round(s1_spt * scale_factor_gcp * n_target_scale / 60.0, 1),
        },
        "stage2_metadata": {
            "measured_live_api_sec_per_track": round(s2_spt_live, 3),
            "live_api_20k_hrs": round(s2_spt_live * n_target_scale / 3600.0, 2),
            "local_mb_dump_20k_min_est": 2.5,  # Local Postgres/SQLite indexed join
        },
        "stage3_lyrics": {
            "measured_live_api_sec_per_track": round(s3_spt_live, 3),
            "live_api_20k_hrs": round(s3_spt_live * n_target_scale / 3600.0, 2),
            "local_lrclib_sqlite_20k_min_est": 0.5,
        },
        "stage4_gpu_rtx5090": {
            "measured_sec_per_track_steady": round(s4_spt, 4),
            "substage_mean_s": s4_sub_means or stage_stats["stage4_gpu"].get("substage_mean_s", {}),
            "local_5090_20k_hrs": round(s4_spt * n_target_scale / 3600.0, 2),
            "tracks_per_hour_5090": int(round(3600.0 / max(1e-3, s4_spt))),
        },
    }

    # Quality & coverage summary
    tiers = Counter(r["tier"] for r in rows)
    mb_methods = Counter()
    lyr_sources = Counter()
    align_methods = Counter()
    time_sigs = Counter()
    align_confs: list[float] = []
    lrc_maes: list[float] = []
    n_inst = 0
    n_year_fixed = 0
    examples: list[dict[str, Any]] = []

    for r in rows:
        ing = json.loads(r["ingest_json"]) if r["ingest_json"] else {}
        dsp = json.loads(r["dsp_json"]) if r["dsp_json"] else {}
        meta = json.loads(r["meta_json"]) if r["meta_json"] else {}
        gpu = json.loads(r["gpu_json"]) if r["gpu_json"] else {}

        mb_methods[meta.get("match_method", "none")] += 1
        lyr_sources[gpu.get("lyrics_source_final", "none")] += 1
        align_methods[gpu.get("align_method", "none")] += 1
        if gpu.get("time_sig_est"):
            time_sigs[gpu["time_sig_est"]] += 1
        if gpu.get("is_instrumental"):
            n_inst += 1
        if gpu.get("align_conf", 0) > 0:
            align_confs.append(float(gpu["align_conf"]))
        if gpu.get("align_lrc_mae_s") is not None and gpu["align_lrc_mae_s"] >= 0:
            lrc_maes.append(float(gpu["align_lrc_mae_s"]))
        tag_yr = int(str(ing.get("date", "0"))[:4]) if str(ing.get("date", ""))[:4].isdigit() else 0
        mb_yr = int(meta.get("first_release_year", 0) or 0)
        if tag_yr > 0 and mb_yr > 0 and mb_yr < tag_yr - 1:
            n_year_fixed += 1

        examples.append({
            "track_id": r["track_id"],
            "artist": r["artist"],
            "title": r["title"],
            "ext": r["file_ext"],
            "tier": r["tier"],
            "q": r["quality_score"],
            "bw40": dsp.get("eff_bw_40db_hz", 0),
            "lufs": dsp.get("lufs_i", 0),
            "crest": dsp.get("crest_db", 0),
            "key": dsp.get("key_name", ""),
            "bpm_bt": gpu.get("bpm_beat_this", 0),
            "ts": gpu.get("time_sig_est", ""),
            "tag_yr": tag_yr,
            "mb_yr": mb_yr,
            "mb_genres": meta.get("mb_genres", [])[:4],
            "mb_tags": meta.get("mb_tags", [])[:6],
            "mulan": gpu.get("mulan_tags", {}),
            "dsp_tags": gpu.get("dsp_prod_tags", []),
            "voc_r": gpu.get("vocal_rms_ratio", 0),
            "is_inst": gpu.get("is_instrumental", False),
            "lyr_src": gpu.get("lyrics_source_final", "none"),
            "align_m": gpu.get("align_method", "none"),
            "align_c": gpu.get("align_conf", 0),
            "lrc_mae": gpu.get("align_lrc_mae_s", None),
            "sidecar": gpu.get("sidecar_path", ""),
            "warnings": dsp.get("warnings", []),
            "rejects": dsp.get("hard_rejects", []),
        })

    econ = {
        "pilot_n_unique": len(rows),
        "stage_stats": stage_stats,
        "projections_20k": proj,
        "coverage": {
            "tiers": dict(tiers),
            "mb_match": dict(mb_methods),
            "remaster_years_corrected": n_year_fixed,
            "lyrics_source_final": dict(lyr_sources),
            "align_methods": dict(align_methods),
            "time_signatures": dict(time_sigs),
            "n_instrumental": n_inst,
            "align_conf_median": round(float(np.median(align_confs)), 3) if align_confs else 0.0,
            "align_lrc_mae_median_s": round(float(np.median(lrc_maes)), 3) if lrc_maes else -1.0,
        },
    }
    (out_dir / "pilot_economics.json").write_text(json.dumps(econ, indent=2))

    # Build concise, rich human inspection Markdown report
    lines = [
        f"# Data Prep Pilot Report ({len(rows)} Unique Stratified Tracks)\n",
        "## 1. Measured Throughput & 20,000-Track Economics\n",
        "| Stage | Compute | Measured `s/track` | Local 20k Est (`18c + 5090`) | Scaled 20k Est (`200c GCP` / Local Dumps) |",
        "|---|---|---:|---:|---:|",
        f"| Stage 0 Ingest & Dedup | CPU ({cpu_w}c) | `{s0_spt:.4f}s` | `{proj['stage0_ingest']['local_20k_min']} min` | `{proj['stage0_ingest']['gcp_200c_20k_min']} min` |",
        f"| Stage 1 DSP Forensics | CPU ({cpu_w}c) | `{s1_spt:.3f}s` | `{proj['stage1_dsp']['local_20k_hrs']} hrs` | **`{proj['stage1_dsp']['gcp_200c_20k_min']} min`** |",
        f"| Stage 2 Metadata (MB) | Net / DB | `{s2_spt_live:.2f}s` (API) | `{proj['stage2_metadata']['live_api_20k_hrs']} hrs` (API) | **`~2.5 min`** (Local MB Dump) |",
        f"| Stage 3 Lyrics (LRCLIB)| Net / DB | `{s3_spt_live:.2f}s` (API) | `{proj['stage3_lyrics']['live_api_20k_hrs']} hrs` (API) | **`~0.5 min`** (Local LRCLIB SQLite) |",
        f"| **Stage 4 Unified GPU** | **RTX 5090** | **`{s4_spt:.3f}s`** | **`{proj['stage4_gpu_rtx5090']['local_5090_20k_hrs']} hrs`** (`{proj['stage4_gpu_rtx5090']['tracks_per_hour_5090']:,} trk/hr`) | *(No cloud GPU needed!)* |",
        "",
        "### Stage 4 GPU Sub-Stage Breakdown (Steady-State Mean per Track)",
    ]
    for k, v in proj["stage4_gpu_rtx5090"]["substage_mean_s"].items():
        lines.append(f"- `{k}`: `{v:.3f} s`")

    lines += [
        "",
        "## 2. Coverage & Quality Gating Summary",
        f"- **DSP Quality Tiers:** `{dict(tiers)}`",
        f"- **MusicBrainz Match:** `{dict(mb_methods)}` (`{n_year_fixed}` remaster/compilation years corrected to original release year!)",
        f"- **Lyrics Final Sources:** `{dict(lyr_sources)}` | **Instrumental detected:** `{n_inst}`",
        f"- **Alignment Methods:** `{dict(align_methods)}` | **Median CTC Conf:** `{econ['coverage']['align_conf_median']}` | **Median LRCLIB MAE:** `{econ['coverage']['align_lrc_mae_median_s']} s`",
        f"- **Estimated Time Signatures:** `{dict(time_sigs)}`",
        "",
        "## 3. Spot-Check Samples (Manual Quality Audit)",
    ]

    # Pick 10 maximally informative tracks across styles (anchors + harsh metal + 80s pop + 2000s + whisper + reject)
    def _pick_spot(pred) -> dict[str, Any] | None:
        for e in examples:
            if pred(e):
                return e
        return None

    spots = []
    for fn in [
        lambda e: "square hammer" in e["title"].lower(),
        lambda e: "violin" in e["title"].lower() or "concerto" in e["title"].lower(),
        lambda e: "killswitch" in e["artist"].lower(),
        lambda e: "lamb of god" in e["artist"].lower() and e["align_m"] == "lrc_guided_mms_fa",
        lambda e: "trivium" in e["artist"].lower() and e["align_m"] != "none",
        lambda e: e["mb_yr"] and 1980 <= e["mb_yr"] <= 1989 and e["align_m"] != "none",
        lambda e: e["mb_yr"] and 2000 <= e["mb_yr"] <= 2009 and e["align_m"] != "none",
        lambda e: e["lyr_src"] == "whisper_vocals",
        lambda e: e["align_m"] == "global_mms_fa",
        lambda e: e["tier"] in ("BRONZE", "REJECT"),
    ]:
        s = _pick_spot(fn)
        if s and s["track_id"] not in {x["track_id"] for x in spots}:
            spots.append(s)

    for e in spots:
        lines.append(f"\n### `{e['artist']} — {e['title']}` (`{e['ext']}`, `{e['tier']}` q=`{e['q']}`)")
        lines.append(
            f"- **DSP/Grid:** BW40=`{e['bw40']/1000:.1f} kHz`, LUFS=`{e['lufs']:.1f}`, Crest=`{e['crest']:.1f} dB`, "
            f"BPM=`{e['bpm_bt']}`, Meter=`{e['ts']}`, Key=`{e['key']}`, VocRMS=`{e['voc_r']:.3f}`, Inst=`{e['is_inst']}`"
        )
        if e["warnings"] or e["rejects"]:
            lines.append(f"- **Flags:** rejects=`{e['rejects']}` warnings=`{e['warnings']}`")
        lines.append(
            f"- **MusicBrainz:** year=`{e['mb_yr']}` (file tag `{e['tag_yr']}`), genres=`{e['mb_genres']}`, tags=`{e['mb_tags']}`"
        )
        m_compact = {cat: [f"{x['tag']}({x['score']:.2f})" for x in lst] for cat, lst in (e["mulan"] or {}).items() if lst}
        lines.append(f"- **MuQ-MuLan Open-Vocab:** `{json.dumps(m_compact)}`")
        lines.append(f"- **Deterministic DSP Tags:** `{e['dsp_tags']}`")
        lines.append(
            f"- **Lyrics/Alignment:** src=`{e['lyr_src']}`, method=`{e['align_m']}`, conf=`{e['align_c']}`, lrc_mae=`{e['lrc_mae']}s`"
        )
        if e["sidecar"] and Path(e["sidecar"]).exists():
            sc = json.loads(Path(e["sidecar"]).read_text())
            al_lines = sc.get("aligned_lines") or []
            if al_lines:
                lines.append("- **First 4 Aligned Lines (with Bar Index & Word Timestamps):**")
                for ln in al_lines[:4]:
                    w_preview = " ".join(f"{w['word']}[{w['t_start']:.2f}]" for w in (ln.get("words") or [])[:6])
                    lines.append(
                        f"  - `[{ln['t_start']:6.2f}–{ln['t_end']:6.2f}s | bar {ln['bar_idx']:3d} ({ln['bar_offset_s']:+.2f}s) | conf {ln['conf']:.2f}]` {ln['text']}"
                    )
                    if w_preview:
                        lines.append(f"    - words: `{w_preview}`")

    (out_dir / "pilot_inspection_report.md").write_text("\n".join(lines) + "\n")
    return econ


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--music-root", type=Path, default=MUSIC_ROOT)
    ap.add_argument("--out-dir", type=Path, default=PILOT_ROOT)
    ap.add_argument("--n-tracks", type=int, default=100)
    ap.add_argument("--workers", type=int, default=default_cpu_workers())
    ap.add_argument("--lrclib-sqlite", type=Path, default=None)
    ap.add_argument("--mb-mirror", type=str, default="https://musicbrainz.org/ws/2")
    ap.add_argument("--no-whisper", action="store_true")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    db_path = args.out_dir / "catalog.sqlite"
    sidecar_dir = args.out_dir / "sidecars"
    emb_npz = args.out_dir / "muq_embeddings.npz"
    manifest_pq = args.out_dir / "dataset_manifest.parquet"

    files = pick_stratified_pilot(args.music_root, target_n=args.n_tracks)
    print(f"=== DATA PREP PILOT ({len(files)} stratified tracks | CPU workers={args.workers}/{os.cpu_count()}) ===", flush=True)

    stats: dict[str, Any] = {}
    print("\n--- Stage 0: Multi-Core Ingest, Tag Extraction & Lossless-First Dedup ---", flush=True)
    stats["stage0_ingest"] = run_stage0_ingest(db_path, files, args.music_root, workers=args.workers)
    print("  ->", stats["stage0_ingest"], flush=True)

    print("\n--- Stage 1: Multi-Core Deterministic DSP Forensics & Quality Gating ---", flush=True)
    stats["stage1_dsp"] = run_stage1_dsp(db_path, workers=args.workers)
    print("  ->", stats["stage1_dsp"], flush=True)

    print("\n--- Stage 2: MusicBrainz Metadata Enrichment (ISRC-First + Artist-Cached) ---", flush=True)
    stats["stage2_metadata"] = run_stage2_metadata(db_path, mb_mirror=args.mb_mirror)
    print("  ->", stats["stage2_metadata"], flush=True)

    print("\n--- Stage 3: Lyrics Waterfall (LRCLIB Synced/Plain -> Embedded) ---", flush=True)
    stats["stage3_lyrics"] = run_stage3_lyrics(db_path, lrclib_sqlite=args.lrclib_sqlite)
    print("  ->", stats["stage3_lyrics"], flush=True)

    print("\n--- Stage 4: Unified Async GPU Pass (beat_this + HDEMUCS + MuQ-MuLan + MMS_FA/Whisper) ---", flush=True)
    stats["stage4_gpu"] = run_stage4_gpu(
        db_path, sidecar_dir, emb_npz, enable_whisper_fallback=(not args.no_whisper)
    )
    print("  ->", stats["stage4_gpu"], flush=True)

    conn = open_db(db_path)
    n_exp = export_manifest_parquet(conn, manifest_pq)
    conn.close()
    print(f"\nExported {n_exp} unique tracks -> {manifest_pq}", flush=True)

    econ = build_economics_and_report(db_path, manifest_pq, args.out_dir, stats)
    print("\n=== PILOT SUMMARY ===", flush=True)
    print(json.dumps(econ["coverage"], indent=2), flush=True)
    print("\n=== 20,000-TRACK PROJECTIONS ===", flush=True)
    print(json.dumps(econ["projections_20k"], indent=2), flush=True)


if __name__ == "__main__":
    main()
