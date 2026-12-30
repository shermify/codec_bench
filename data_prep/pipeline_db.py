"""SQLite-backed Resumable Catalog & Parquet Exporter for the Music Data Prep Pipeline.

Designed for 20k+ tracks:
  - WAL-mode SQLite catalog (`catalog.sqlite`) tracks every file by content `track_id` (sha256[:16])
  - Each stage (`ingest`, `dsp`, `meta`, `lyrics`, `gpu`) is idempotent & resumable
  - Persistent API caches (`mb_cache`, `lrclib_cache`) prevent duplicate network calls across runs
  - Timing telemetry (`stage_runs`) logs exact per-stage wall-clock, worker count, and throughput
  - Exports a single flat training-ready `dataset_manifest.parquet` + per-track JSON sidecars
"""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq


SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;
PRAGMA temp_store=MEMORY;

CREATE TABLE IF NOT EXISTS tracks (
    track_id        TEXT PRIMARY KEY,
    path            TEXT NOT NULL UNIQUE,
    rel_path        TEXT,
    file_ext        TEXT,
    file_size_bytes INTEGER,
    inode           INTEGER DEFAULT 0,
    sha256          TEXT,
    -- Deduplication
    dedup_group     TEXT,
    is_duplicate    INTEGER DEFAULT 0,
    -- Stage completion flags (0=pending, 1=done, -1=failed)
    st_ingest       INTEGER DEFAULT 0,
    st_dsp          INTEGER DEFAULT 0,
    st_meta         INTEGER DEFAULT 0,
    st_lyrics       INTEGER DEFAULT 0,
    st_gpu          INTEGER DEFAULT 0,
    st_gemini       INTEGER DEFAULT 0,
    st_sections     INTEGER DEFAULT 0,
    -- Stage JSON payloads (kept cleanly normalized by stage)
    ingest_json     TEXT,
    dsp_json        TEXT,
    meta_json       TEXT,
    lyrics_json     TEXT,
    gpu_json        TEXT,
    gemini_json     TEXT,
    sections_json   TEXT,
    prompt_6slot    TEXT,
    -- Fast indexed summary fields
    artist          TEXT,
    title           TEXT,
    album           TEXT,
    isrc            TEXT,
    duration_s      REAL,
    tier            TEXT,
    quality_score   REAL,
    updated_at      REAL
);

CREATE INDEX IF NOT EXISTS idx_tracks_tier ON tracks(tier);
CREATE INDEX IF NOT EXISTS idx_tracks_dup ON tracks(is_duplicate);
CREATE INDEX IF NOT EXISTS idx_tracks_isrc ON tracks(isrc);

CREATE TABLE IF NOT EXISTS api_cache (
    provider        TEXT NOT NULL,
    cache_key       TEXT NOT NULL,
    payload_json    TEXT NOT NULL,
    fetched_at      REAL NOT NULL,
    PRIMARY KEY (provider, cache_key)
);

CREATE TABLE IF NOT EXISTS stage_runs (
    run_id          INTEGER PRIMARY KEY AUTOINCREMENT,
    stage           TEXT NOT NULL,
    started_at      REAL NOT NULL,
    finished_at     REAL NOT NULL,
    n_processed     INTEGER NOT NULL,
    n_succeeded     INTEGER NOT NULL,
    workers         INTEGER NOT NULL,
    wall_s          REAL NOT NULL,
    notes_json      TEXT
);

CREATE TABLE IF NOT EXISTS batch_jobs (
    job_name        TEXT PRIMARY KEY,
    provider        TEXT NOT NULL,
    shard_idx       INTEGER NOT NULL,
    state           TEXT NOT NULL,
    n_items         INTEGER NOT NULL,
    input_file      TEXT,
    keys_json       TEXT,
    responses_file  TEXT,
    created_at      REAL NOT NULL,
    updated_at      REAL NOT NULL
);
"""


def open_db(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=60.0)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA_SQL)
    # Safe additive migration for catalogs created prior to Stage 5 Gemini support
    existing_cols = {r[1] for r in conn.execute("PRAGMA table_info(tracks)").fetchall()}
    for col, ddl in [
        ("inode", "INTEGER DEFAULT 0"),
        ("st_gemini", "INTEGER DEFAULT 0"),
        ("gemini_json", "TEXT"),
        ("st_sections", "INTEGER DEFAULT 0"),
        ("sections_json", "TEXT"),
        ("prompt_6slot", "TEXT"),
    ]:
        if col not in existing_cols:
            conn.execute(f"ALTER TABLE tracks ADD COLUMN {col} {ddl}")
    conn.commit()
    return conn


def cache_get(conn: sqlite3.Connection, provider: str, key: str) -> dict[str, Any] | None:
    row = conn.execute(
        "SELECT payload_json FROM api_cache WHERE provider=? AND cache_key=?",
        (provider, key),
    ).fetchone()
    if row is None:
        return None
    return json.loads(row["payload_json"])


def cache_put(conn: sqlite3.Connection, provider: str, key: str, payload: dict[str, Any]) -> None:
    conn.execute(
        "INSERT OR REPLACE INTO api_cache(provider, cache_key, payload_json, fetched_at) VALUES (?, ?, ?, ?)",
        (provider, key, json.dumps(payload, ensure_ascii=False), time.time()),
    )


def log_stage_run(
    conn: sqlite3.Connection,
    stage: str,
    started_at: float,
    finished_at: float,
    n_processed: int,
    n_succeeded: int,
    workers: int,
    notes: dict[str, Any] | None = None,
) -> None:
    conn.execute(
        """INSERT INTO stage_runs(stage, started_at, finished_at, n_processed, n_succeeded, workers, wall_s, notes_json)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            stage,
            started_at,
            finished_at,
            n_processed,
            n_succeeded,
            workers,
            finished_at - started_at,
            json.dumps(notes or {}, ensure_ascii=False),
        ),
    )
    conn.commit()


def export_manifest_parquet(conn: sqlite3.Connection, out_parquet: Path) -> int:
    """Flatten all completed catalog stages into a clean, uniform-schema Parquet manifest."""
    rows = conn.execute("SELECT * FROM tracks WHERE is_duplicate=0 ORDER BY track_id").fetchall()
    flat: list[dict[str, Any]] = []

    for r in rows:
        ing = json.loads(r["ingest_json"]) if r["ingest_json"] else {}
        dsp = json.loads(r["dsp_json"]) if r["dsp_json"] else {}
        meta = json.loads(r["meta_json"]) if r["meta_json"] else {}
        lyr = json.loads(r["lyrics_json"]) if r["lyrics_json"] else {}
        gpu = json.loads(r["gpu_json"]) if r["gpu_json"] else {}
        gem = json.loads(r["gemini_json"]) if ("gemini_json" in r.keys() and r["gemini_json"]) else {}
        sec = json.loads(r["sections_json"]) if ("sections_json" in r.keys() and r["sections_json"]) else {}
        sec_list = sec.get("sections") or []
        sec_struct = " > ".join(s.get("label", "").title() for s in sec_list if s.get("label"))

        # Merge unified structured tag bank (no prose descriptions!)
        mb_genres = meta.get("mb_genres") or []
        mb_tags = meta.get("mb_tags") or []
        emb_genre = [g.strip() for g in str(ing.get("genre", "")).split(",") if g.strip()]
        mulan_tags = gpu.get("mulan_tags") or {}
        dsp_tags = gpu.get("dsp_prod_tags") or []
        arr_tags = gpu.get("arrangement_tags") or []
        gem_tags = gem.get("gemini_tags") or {}
        slots = gem.get("slots") or {}
        prompt_6slot = (r["prompt_6slot"] if "prompt_6slot" in r.keys() else "") or gem.get("prompt_6slot", "")

        rec: dict[str, Any] = {
            "track_id": r["track_id"],
            "path": r["path"],
            "rel_path": r["rel_path"] or "",
            "file_ext": r["file_ext"] or "",
            "file_size_mb": round((r["file_size_bytes"] or 0) / 1e6, 3),
            # Identity & Metadata
            "artist": r["artist"] or "",
            "album_artist": ing.get("album_artist", ""),
            "title": r["title"] or "",
            "album": r["album"] or "",
            "isrc": r["isrc"] or "",
            "tag_date": ing.get("date", ""),
            "first_release_year": meta.get("first_release_year") or 0,
            "artist_country": meta.get("artist_country", ""),
            "work_language": meta.get("work_language", ""),
            "mb_recording_id": meta.get("mb_recording_id", ""),
            "mb_artist_id": meta.get("mb_artist_id", ""),
            "mb_match_method": meta.get("match_method", ""),
            "mb_match_score": float(meta.get("match_score", 0.0) or 0.0),
            # DSP Quality & Technical Forensics
            "tier": dsp.get("tier", r["tier"] or ""),
            "quality_score": float(dsp.get("quality_score", 0.0) or 0.0),
            "hard_rejects": json.dumps(dsp.get("hard_rejects", [])),
            "warnings": json.dumps(dsp.get("warnings", [])),
            "codec_name": dsp.get("codec_name", ""),
            "bit_rate_kbps": float(dsp.get("bit_rate_kbps", 0.0) or 0.0),
            "native_sr": int(dsp.get("native_sr", 0) or 0),
            "decoded_dur_s": float(dsp.get("decoded_dur_s", r["duration_s"] or 0.0) or 0.0),
            "lufs_i": float(dsp.get("lufs_i", -70.0) or -70.0),
            "lra_db": float(dsp.get("lra_db", 0.0) or 0.0),
            "true_peak_db": float(dsp.get("true_peak_db", 0.0) or 0.0),
            "crest_db": float(dsp.get("crest_db", 0.0) or 0.0),
            "eff_bw_40db_hz": float(dsp.get("eff_bw_40db_hz", 0.0) or 0.0),
            "brickwall_cliff_hz": float(dsp.get("brickwall_cliff_hz", 0.0) or 0.0),
            "spectral_hole_pct": float(dsp.get("spectral_hole_pct", 0.0) or 0.0),
            "side_mid_db": float(dsp.get("side_mid_db", -40.0) or -40.0),
            "anti_pct": float(dsp.get("anti_pct", 0.0) or 0.0),
            "sm_tail": float(dsp.get("sm_tail", 0.0) or 0.0),
            "val_wid": float(dsp.get("val_wid", 0.0) or 0.0),
            "sm_noise": float(dsp.get("sm_noise", 0.0) or 0.0),
            "tonality": float(dsp.get("tonality", 0.0) or 0.0),
            "atk_sharpness": float(dsp.get("atk_sharpness", 0.0) or 0.0),
            "key_name": dsp.get("key_name", ""),
            "key_conf": float(dsp.get("key_conf", 0.0) or 0.0),
            "tuning_cents": float(dsp.get("tuning_cents", 0.0) or 0.0),
            # Beat & Downbeat (GPU beat_this)
            "bpm_dsp": float(dsp.get("bpm", 0.0) or 0.0),
            "bpm_beat_this": float(gpu.get("bpm_beat_this", 0.0) or 0.0),
            "time_sig_est": gpu.get("time_sig_est", ""),
            "n_beats": int(gpu.get("n_beats", 0) or 0),
            "n_downbeats": int(gpu.get("n_downbeats", 0) or 0),
            "beat_stability": float(gpu.get("beat_stability", 0.0) or 0.0),
            # Stem Energy & Instrumental Detection (GPU HDEMUCS)
            "vocal_rms_ratio": float(gpu.get("vocal_rms_ratio", 0.0) or 0.0),
            "drums_rms_ratio": float(gpu.get("drums_rms_ratio", 0.0) or 0.0),
            "bass_rms_ratio": float(gpu.get("bass_rms_ratio", 0.0) or 0.0),
            "other_rms_ratio": float(gpu.get("other_rms_ratio", 0.0) or 0.0),
            "vocal_active_s": float(gpu.get("vocal_active_s", 0.0) or 0.0),
            "vocal_active_pct": float(gpu.get("vocal_active_pct", 0.0) or 0.0),
            "is_instrumental": bool(gpu.get("is_instrumental", False)),
            # Lyrics & Forced Alignment
            "lyrics_source": gpu.get("lyrics_source_final") or lyr.get("source", "none"),
            "has_lrc_synced": bool(lyr.get("has_synced", False)),
            "lyrics_n_lines": int(gpu.get("align_n_lines", 0) or 0),
            "lyrics_n_words": int(gpu.get("align_n_words", 0) or 0),
            "align_method": gpu.get("align_method", "none"),
            "align_conf": float(gpu.get("align_conf", 0.0) or 0.0),
            "align_lrc_mae_s": float(gpu.get("align_lrc_mae_s", -1.0) if gpu.get("align_lrc_mae_s") is not None else -1.0),
            "sidecar_path": gpu.get("sidecar_path", ""),
            # Structured Open-Vocabulary Tags & 6-Slot Suno-Style Bag-of-Tags Conditioning
            "embedded_genres": json.dumps(emb_genre, ensure_ascii=False),
            "mb_genres": json.dumps(mb_genres, ensure_ascii=False),
            "mb_tags": json.dumps(mb_tags, ensure_ascii=False),
            "mulan_tags": json.dumps(mulan_tags, ensure_ascii=False),
            "dsp_prod_tags": json.dumps(dsp_tags, ensure_ascii=False),
            "arrangement_tags": json.dumps(arr_tags, ensure_ascii=False),
            "gemini_tags": json.dumps(gem_tags, ensure_ascii=False),
            "emb_source": gem.get("emb_source", "none"),
            # Stage 6 Bar-Snapped Lyric Section Structure
            "has_sections": bool(len(sec_list) > 0),
            "n_sections": int(len(sec_list)),
            "section_conf": float(sec.get("section_conf", 0.0) or 0.0),
            "section_det_iou": float(sec.get("section_det_iou", -1.0) if sec.get("section_det_iou") is not None else -1.0),
            "section_structure": sec_struct,
            "sections_json": json.dumps(sec_list, ensure_ascii=False),
            "slots_json": json.dumps(slots, ensure_ascii=False),
            "prompt_6slot": prompt_6slot,
        }
        flat.append(rec)

    if not flat:
        return 0
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(flat), out_parquet)
    return len(flat)
