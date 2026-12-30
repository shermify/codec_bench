"""Production End-to-End Music Data-Prep CLI (20k+ Track Scale).

Orchestrates all 6 resumable stages against a single SQLite catalog -> Parquet manifest:
  Stage 0: Multi-core ingest, SHA-256 hash, embedded tags & lossless-first dedup (`total_cores - 2`)
  Stage 1: Multi-core deterministic DSP forensics & quality gating (`GOLD/SILVER/BRONZE/REJECT`)
  Stage 2: MusicBrainz enrichment (`--mb-sqlite` offline dump for 20k+ OR cached live API)
  Stage 3: Lyrics waterfall (`--lrclib-sqlite` offline dump OR LRCLIB API -> embedded tags)
  Stage 4: Unified async RTX 5090 GPU pass (`beat_this` downbeats + `HDEMUCS` 4-stem +
           deterministic Slot 5 arrangement/windows + `MMS_FA` CTC alignment + `faster-whisper`)
  Stage 5: `gemini-embedding-2` (Batch API 50% off OR Sync) + 6-Slot Suno-style Bag-of-Tags prompt

Examples:
  # 20k+ corpus using local MusicBrainz & LRCLIB dumps + Gemini Batch API (50% off):
  OMP_NUM_THREADS=1 uv run python -u data_prep/run_pipeline.py \\
      --music-root /data/music_20k \\
      --out-dir runs/corpus_20k \\
      --mb-sqlite /data/dumps/musicbrainz_local.sqlite \\
      --lrclib-sqlite /data/dumps/lrclib-dump.sqlite3 \\
      --gemini-mode batch

  # Poll & finalize Gemini Batch API jobs after submission:
  uv run python -u data_prep/run_pipeline.py \\
      --music-root /data/music_20k \\
      --out-dir runs/corpus_20k \\
      --gemini-mode poll --wait-batch
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data_prep.pipeline_db import export_manifest_parquet, open_db
from data_prep.section_tagger import DEFAULT_SECTION_MODEL, run_stage6_sections
from data_prep.stage0_ingest import AUDIO_EXTS, default_cpu_workers, run_stage0_ingest
from data_prep.stage1_dsp import run_stage1_dsp
from data_prep.stage2_metadata import run_stage2_metadata
from data_prep.stage3_lyrics import run_stage3_lyrics
from data_prep.stage4_gpu import run_stage4_gpu
from data_prep.stage5_gemini_tags import (
    poll_and_ingest_batches,
    run_gemini_sync,
    score_and_assemble_6slot,
    submit_gemini_batch_jobs,
)


def main() -> None:
    ap = argparse.ArgumentParser(description="End-to-end deterministic + Gemini-2 6-slot music data-prep pipeline.")
    ap.add_argument("--music-root", type=Path, default=None, help="Root folder containing audio files (optional for --stage5-only / poll / score_only)")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for catalog.sqlite, Parquet, sidecars, embeddings")
    ap.add_argument("--workers", type=int, default=default_cpu_workers(), help="CPU workers (default: total_cores - 2)")
    ap.add_argument("--mb-sqlite", type=Path, default=None, help="Local MusicBrainz SQLite DB built via data_prep/mb_local.py")
    ap.add_argument("--mb-fallback-api", action="store_true", help="Fallback to live MB API if local SQLite misses")
    ap.add_argument("--skip-mb", action="store_true", help="Skip Stage 2 MusicBrainz (e.g. if testing DSP/GPU only)")
    ap.add_argument("--lrclib-sqlite", type=Path, default=None, help="Local LRCLIB SQLite dump path")
    ap.add_argument("--no-whisper", action="store_true", help="Disable Whisper fallback on lyrics-less vocal tracks")
    ap.add_argument("--vocal-stem-embed", action="store_true", help="Export 20s isolated HDEMUCS vocal clips onto NVMe (0 GPU overhead!) & include in Gemini Stage 5")
    ap.add_argument("--dual-window", action="store_true", help="Embed both 45s main + 30s contrasting bar-aligned windows in Gemini")
    ap.add_argument("--subcrop-sec", type=float, default=0.0, help="Optional multi-crop length in seconds (e.g. 15.0 to slice cached 45s NVMe clips into N sub-crops)")
    ap.add_argument("--n-subcrops", type=int, default=2, help="Number of evenly spaced sub-crops when --subcrop-sec > 0 (e.g. 2x15s or 3x15s)")
    ap.add_argument("--z-thresh", type=float, default=1.85, help="Abstention-first CSLS Z-score threshold for Stage 5 tag acceptance")
    ap.add_argument("--margin-thresh", type=float, default=0.06, help="Contrastive foil margin threshold for Stage 5 tag acceptance")
    ap.add_argument("--stage5-only", action="store_true", help="Skip Stages 0-4 and run Stage 5 directly on cached NVMe clips (no HDD mount needed!)")
    ap.add_argument("--stage6-only", action="store_true", help="Skip Stages 0-5 and run Stage 6 lyric section tagging directly on NVMe sidecars")
    ap.add_argument("--section-mode", choices=["batch", "poll", "sync", "det", "off"], default="batch", help="Stage 6 bar-snapped lyric section tagging mode (default: batch via gemini-3.8-flash)")
    ap.add_argument("--section-model", type=str, default=DEFAULT_SECTION_MODEL, help="Gemini model for Stage 6 lyric section tagging")
    ap.add_argument("--section-min-conf", type=float, default=0.75, help="Abstention confidence threshold for Stage 6 sections")
    ap.add_argument("--no-cache-gemini-clips", action="store_true", help="Skip caching 45s Gemini MP3 clips on NVMe during Stage 4")
    ap.add_argument("--gemini-mode", choices=["batch", "sync", "local_distill", "poll", "score_only", "off"], default="batch")
    ap.add_argument("--distill-models-dir", type=Path, default=None, help="Directory with distilled MERT-v2 checkpoints (used by --gemini-mode local_distill)")
    ap.add_argument("--max-gemini-tracks", type=int, default=0, help="Limit Gemini Stage 5 to a diverse artist-stratified GOLD/SILVER teacher subset (0 = all)")
    ap.add_argument("--batch-shard-size", type=int, default=300, help="Audio clips per Gemini Batch JSONL shard")
    ap.add_argument("--wait-batch", action="store_true", help="Block and poll until Gemini Batch jobs finish")
    ap.add_argument("--max-tracks", type=int, default=0, help="Optional limit for quick smoke tests (0 = all)")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    db_path = args.out_dir / "catalog.sqlite"
    sidecar_dir = args.out_dir / "sidecars"
    voc_dir = (args.out_dir / "vocal_clips") if args.vocal_stem_embed else None
    # Cache 45s Gemini MP3 clips onto NVMe even when --gemini-mode off so later Stage 5 / distillation NEVER re-reads the 12 TB HDD!
    gem_clips_dir = None if args.no_cache_gemini_clips else (args.out_dir / "gemini_clips")
    gem_npz = args.out_dir / "gemini_embeddings_1536.npz"
    batch_dir = args.out_dir / "gemini_batch_tmp"
    manifest_pq = args.out_dir / "dataset_manifest.parquet"

    if args.stage6_only:
        print(f"\n--- Stage 6: Bar-Snapped Lyric Section Tagging ({args.section_mode}, {args.section_model}) ---", flush=True)
        res6 = run_stage6_sections(
            db_path, batch_dir, mode=args.section_mode, model=args.section_model,
            min_conf=args.section_min_conf, max_tracks=args.max_tracks, wait_batch=args.wait_batch,
        )
        print("  ->", res6, flush=True)
        conn = open_db(db_path)
        n_exp = export_manifest_parquet(conn, manifest_pq)
        conn.close()
        print(f"Exported {n_exp} unique tracks -> {manifest_pq}", flush=True)
        return

    if args.gemini_mode in ("poll", "score_only"):
        if args.gemini_mode == "poll":
            print("\n--- Stage 5: Polling & Ingesting Gemini Batch Jobs ---", flush=True)
            res_p = poll_and_ingest_batches(db_path, gem_npz, wait_until_done=args.wait_batch)
            print("  ->", res_p, flush=True)
        print("\n--- Stage 5: Corpus-Calibrated CSLS+Foil Scoring & 6-Slot Assembly ---", flush=True)
        res_s = score_and_assemble_6slot(
            db_path, gem_npz, z_thresh=args.z_thresh, margin_thresh=args.margin_thresh
        )
        print("  ->", res_s, flush=True)
        conn = open_db(db_path)
        n_exp = export_manifest_parquet(conn, manifest_pq)
        conn.close()
        print(f"Exported {n_exp} unique tracks -> {manifest_pq}", flush=True)
        return

    if not args.stage5_only:
        if args.music_root is None:
            ap.error("--music-root is required unless --stage5-only or --gemini-mode poll/score_only is set.")
        files = sorted(
            p for p in args.music_root.rglob("*")
            if p.is_file() and not p.name.startswith("._") and p.suffix.lower() in AUDIO_EXTS and p.stat().st_size >= 4096
        )
        if args.max_tracks > 0:
            files = files[: args.max_tracks]
        print(f"=== MUSIC DATA PREP PIPELINE ({len(files)} files | CPU workers={args.workers}/{os.cpu_count()}) ===", flush=True)

        print("\n--- Stage 0: Multi-Core Ingest & Lossless-First Dedup ---", flush=True)
        print("  ->", run_stage0_ingest(db_path, files, args.music_root, workers=args.workers), flush=True)

        print("\n--- Stage 1: Multi-Core Deterministic DSP Forensics & Gating ---", flush=True)
        print("  ->", run_stage1_dsp(db_path, workers=args.workers), flush=True)

        if not args.skip_mb:
            print("\n--- Stage 2: MusicBrainz Metadata Enrichment ---", flush=True)
            print(
                "  ->",
                run_stage2_metadata(db_path, mb_sqlite=args.mb_sqlite, fallback_live_api=args.mb_fallback_api),
                flush=True,
            )

        print("\n--- Stage 3: Lyrics Waterfall (LRCLIB -> Embedded) ---", flush=True)
        print("  ->", run_stage3_lyrics(db_path, lrclib_sqlite=args.lrclib_sqlite), flush=True)

        print("\n--- Stage 4: Unified Async RTX 5090 GPU Pass (beat_this + HDEMUCS + Arrangement + MMS_FA/Whisper) ---", flush=True)
        print(
            "  ->",
            run_stage4_gpu(
                db_path,
                sidecar_dir,
                enable_mulan=False,
                enable_whisper_fallback=(not args.no_whisper),
                vocal_clips_dir=voc_dir,
                gemini_clips_dir=gem_clips_dir,
                dual_window=args.dual_window,
            ),
            flush=True,
        )

    if args.gemini_mode == "batch":
        print("\n--- Stage 5: Gemini Embedding 2 Batch API Submit (50% discount) ---", flush=True)
        print(
            "  ->",
            submit_gemini_batch_jobs(
                db_path, gem_npz, batch_dir,
                shard_size=args.batch_shard_size,
                dual_window=args.dual_window,
                include_vocal_stem=args.vocal_stem_embed,
                max_tracks=args.max_gemini_tracks,
                subcrop_sec=args.subcrop_sec,
                n_subcrops=args.n_subcrops,
                cpu_workers=args.workers,
            ),
            flush=True,
        )
        if args.wait_batch:
            print("  Polling until batch jobs complete...", flush=True)
            print("  ->", poll_and_ingest_batches(db_path, gem_npz, wait_until_done=True), flush=True)
            print("  ->", score_and_assemble_6slot(db_path, gem_npz, z_thresh=args.z_thresh, margin_thresh=args.margin_thresh), flush=True)
        else:
            print("  Batch job(s) queued! Re-run with `--gemini-mode poll --wait-batch` once finished.", flush=True)
    elif args.gemini_mode == "sync":
        print("\n--- Stage 5: Gemini Embedding 2 Sync Mode + 6-Slot Assembly ---", flush=True)
        print(
            "  ->",
            run_gemini_sync(
                db_path, gem_npz,
                dual_window=args.dual_window,
                include_vocal_stem=args.vocal_stem_embed,
                max_tracks=args.max_gemini_tracks,
                subcrop_sec=args.subcrop_sec,
                n_subcrops=args.n_subcrops,
            ),
            flush=True,
        )
        print("  ->", score_and_assemble_6slot(db_path, gem_npz, z_thresh=args.z_thresh, margin_thresh=args.margin_thresh), flush=True)
    elif args.gemini_mode == "local_distill":
        print("\n--- Stage 5: Local Zero-Cost Distilled MERT-v2 Inference + CSLS/Foil 6-Slot Assembly ---", flush=True)
        from data_prep.label_local_distill import run_local_distill_inference
        run_local_distill_inference(
            args.out_dir,
            models_dir=args.distill_models_dir,
            backend="auto",
            subcrop_sec=args.subcrop_sec if args.subcrop_sec > 0 else 15.0,
            n_subcrops=args.n_subcrops,
            z_thresh=args.z_thresh,
            margin_thresh=args.margin_thresh,
        )
    else:
        # Even with Gemini off, assemble deterministic Slots 1, 2, 4, 5!
        print("\n--- Stage 5: Deterministic 6-Slot Assembly (Gemini off) ---", flush=True)
        print("  ->", score_and_assemble_6slot(db_path, gem_npz, z_thresh=args.z_thresh, margin_thresh=args.margin_thresh), flush=True)

    if args.section_mode != "off":
        print(f"\n--- Stage 6: Bar-Snapped Lyric Section Tagging ({args.section_mode}, {args.section_model}) ---", flush=True)
        print(
            "  ->",
            run_stage6_sections(
                db_path, batch_dir, mode=args.section_mode, model=args.section_model,
                min_conf=args.section_min_conf, max_tracks=args.max_tracks, wait_batch=args.wait_batch,
            ),
            flush=True,
        )

    conn = open_db(db_path)
    n_exp = export_manifest_parquet(conn, manifest_pq)
    conn.close()
    print(f"\nExported {n_exp} unique tracks -> {manifest_pq}", flush=True)


if __name__ == "__main__":
    main()
