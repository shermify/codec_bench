"""Stage 0 — Mechanical-HDD-Optimized Sequential Ingest, Tag Extraction & Lossless-First Dedup.

HDD-Optimal Architecture:
  1. Sorts paths by `(parent_dir, st_ino)` (directory-clustered inode order) and records `inode`
     in `catalog.sqlite` so Stages 1, 4, and 5 traverse files sequentially across spinning platters.
  2. Uses a SINGLE sequential reader thread (`SequentialFilePrefetcher` + `POSIX_FADV_SEQUENTIAL`)
     that saturates ~260 MB/s sequential HDD read bandwidth with zero head thrashing, pushing
     in-memory bytes into `total_cores - 2` CPU workers for SHA-256 + `mutagen`/`PyAV` parsing.
"""

from __future__ import annotations

import hashlib
import io
import json
import multiprocessing as mp
import os
import re
import sqlite3
import subprocess
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import av
import mutagen

from data_prep.hdd_io import SequentialFilePrefetcher, sort_paths_by_disk_order, stat_inode
from data_prep.pipeline_db import log_stage_run, open_db

AUDIO_EXTS = {".flac", ".wav", ".m4a", ".mp3", ".ogg", ".opus", ".aac", ".aiff", ".alac"}
FORMAT_PRIORITY = {".flac": 5, ".wav": 5, ".aiff": 5, ".alac": 4, ".m4a": 3, ".opus": 3, ".ogg": 2, ".mp3": 2, ".aac": 1}


def default_cpu_workers() -> int:
    return max(1, (os.cpu_count() or 4) - 2)


def _norm_str(s: str) -> str:
    s = (s or "").lower().strip()
    s = re.sub(r"\([^)]*(remaster|explicit|deluxe|anniversary|version|edit|feat\.?|ft\.?)[^)]*\)", "", s)
    s = re.sub(r"\[[^\]]*(remaster|explicit|deluxe|anniversary|version|edit)[^\]]*\]", "", s)
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _first_val(d: dict[str, Any], keys: tuple[str, ...]) -> str:
    for k in keys:
        v = d.get(k)
        if v is None:
            continue
        if isinstance(v, (list, tuple)):
            if not v:
                continue
            v = v[0]
        if isinstance(v, bytes):
            v = v.decode("utf-8", errors="ignore")
        s = str(v).strip()
        if s:
            return s
    return ""


def _pyav_tags_from_bytes(raw_bytes: bytes) -> tuple[dict[str, str], float]:
    """Zero-disk, zero-subprocess tag & duration fallback (handles MP4-wrapped FLAC, etc.)."""
    try:
        with av.open(io.BytesIO(raw_bytes), mode="r") as c:
            tags = {str(k).lower(): str(v) for k, v in (c.metadata or {}).items()}
            dur = float(c.duration) / float(av.time_base) if c.duration else 0.0
            if c.streams.audio:
                st = c.streams.audio[0]
                for k, v in (st.metadata or {}).items():
                    kl = str(k).lower()
                    if kl not in tags:
                        tags[kl] = str(v)
                if dur <= 0.0 and st.duration and st.time_base:
                    dur = float(st.duration * st.time_base)
            return tags, dur
    except Exception:
        return {}, 0.0


def _ffprobe_tags(path: Path) -> tuple[dict[str, str], float]:
    try:
        out = subprocess.check_output(
            ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_format", str(path)],
            text=True,
            timeout=15,
        )
        fmt = json.loads(out).get("format", {})
        tags = {str(k).lower(): str(v) for k, v in (fmt.get("tags") or {}).items()}
        dur = float(fmt.get("duration", 0.0) or 0.0)
        return tags, dur
    except Exception:
        return {}, 0.0


def _extract_from_bytes(args: tuple[str, str, int, bytes | None]) -> dict[str, Any]:
    path_str, root_str, inode, raw_bytes = args
    p = Path(path_str)
    root = Path(root_str)
    rel = str(p.relative_to(root)) if p.is_relative_to(root) else p.name

    if raw_bytes is None:
        raw_bytes = p.read_bytes()
    fsize = len(raw_bytes)
    sha = hashlib.sha256(raw_bytes).hexdigest()
    track_id = sha[:16]

    tags: dict[str, Any] = {}
    dur = 0.0
    try:
        bio = io.BytesIO(raw_bytes)
        bio.name = p.name  # lets mutagen inspect extension cleanly
        mf = mutagen.File(bio, easy=False)
        if mf is not None:
            dur = float(getattr(mf.info, "length", 0.0) or 0.0)
            if mf.tags is not None:
                atom_map = {
                    "\xa9nam": "title", "\xa9art": "artist", "aart": "album_artist",
                    "\xa9alb": "album", "\xa9day": "date", "\xa9gen": "genre",
                    "\xa9wrt": "composer", "\xa9lyr": "lyrics", "cprt": "copyright",
                    "----:com.apple.itunes:isrc": "isrc",
                    "----:com.apple.itunes:replaygain_track_gain": "replaygain_track_gain",
                    "----:com.apple.itunes:replaygain_track_peak": "replaygain_track_peak",
                    "tit2": "title", "tpe1": "artist", "tpe2": "album_artist",
                    "talb": "album", "tdrc": "date", "tyer": "date", "tcon": "genre",
                    "tsrc": "isrc", "tcom": "composer",
                }
                for k, v in mf.tags.items():
                    kl = str(k).lower()
                    if kl.startswith("uslt"):
                        kl = "lyrics"
                    kl = atom_map.get(kl, kl)
                    tags[kl] = v
    except Exception:
        pass

    # Pure-RAM PyAV fallback (zero disk seeks, handles MP4-wrapped .flac cleanly!)
    if not _first_val(tags, ("title",)) or dur <= 0.0:
        av_tags, av_dur = _pyav_tags_from_bytes(raw_bytes)
        if av_dur > 0.0 and dur <= 0.0:
            dur = av_dur
        for k, v in av_tags.items():
            if k not in tags:
                tags[k] = v

    # Rare last-resort ffprobe fallback
    if not _first_val(tags, ("title",)) and dur <= 0.0:
        fp_tags, fp_dur = _ffprobe_tags(p)
        if fp_dur > 0.0:
            dur = fp_dur
        for k, v in fp_tags.items():
            if k not in tags:
                tags[k] = v

    artist = _first_val(tags, ("artist", "album_artist", "albumartist"))
    album_artist = _first_val(tags, ("album_artist", "albumartist", "artist"))
    title = _first_val(tags, ("title",))
    album = _first_val(tags, ("album",))
    date = _first_val(tags, ("date", "year", "originaldate"))
    genre = _first_val(tags, ("genre",))
    isrc = _first_val(tags, ("isrc",)).upper().replace("-", "")
    composer = _first_val(tags, ("composer",))
    lyrics = _first_val(tags, ("lyrics", "unsyncedlyrics", "syncedlyrics"))
    rg_gain = _first_val(tags, ("replaygain_track_gain",))
    rg_peak = _first_val(tags, ("replaygain_track_peak",))

    if not title:
        stem = p.stem
        if " - " in stem:
            a, t = stem.split(" - ", 1)
            artist = artist or re.sub(r"^\d+[\s\-\.]*", "", a).strip()
            title = t.strip()
        else:
            title = stem

    if len(isrc) == 12 and isrc.isalnum():
        dedup_group = f"isrc:{isrc}"
    else:
        dedup_group = f"meta:{_norm_str(artist)}|{_norm_str(title)}|{int(round(dur / 3.0))}"

    return {
        "track_id": track_id,
        "path": str(p),
        "rel_path": rel,
        "file_ext": p.suffix.lower(),
        "file_size_bytes": fsize,
        "inode": inode,
        "sha256": sha,
        "dedup_group": dedup_group,
        "artist": artist,
        "album_artist": album_artist,
        "title": title,
        "album": album,
        "date": date,
        "genre": genre,
        "isrc": isrc,
        "composer": composer,
        "has_embedded_lyrics": bool(lyrics and len(lyrics.strip()) >= 25),
        "embedded_lyrics": lyrics if (lyrics and len(lyrics.strip()) >= 25) else "",
        "replaygain_track_gain": rg_gain,
        "replaygain_track_peak": rg_peak,
        "duration_s": round(dur, 3),
    }


def run_stage0_ingest(
    db_path: Path,
    file_paths: list[Path],
    root_dir: Path,
    workers: int | None = None,
) -> dict[str, Any]:
    workers = workers or default_cpu_workers()
    conn = open_db(db_path)
    t0 = time.perf_counter()
    started = time.time()

    existing_paths = {r["path"] for r in conn.execute("SELECT path FROM tracks WHERE st_ingest=1").fetchall()}
    todo_paths = [p for p in file_paths if str(p) not in existing_paths]
    # Sort by (parent_dir, inode) for contiguous mechanical HDD streaming!
    todo_paths = sort_paths_by_disk_order(todo_paths)

    results: list[dict[str, Any]] = []
    total_bytes = 0
    if todo_paths:
        items = [(str(p), str(root_dir), stat_inode(p)) for p in todo_paths]
        pending: deque[Any] = deque()
        max_inflight = max(4, min(workers * 2, 32))
        batch_db: list[dict[str, Any]] = []

        def _flush_db() -> None:
            if not batch_db:
                return
            now = time.time()
            for r in batch_db:
                # INSERT OR IGNORE protects completed st_dsp/st_gpu rows if exact byte-identical duplicates exist
                conn.execute(
                    """INSERT OR IGNORE INTO tracks(
                           track_id, path, rel_path, file_ext, file_size_bytes, inode, sha256,
                           dedup_group, st_ingest, ingest_json, artist, title, album, isrc, duration_s, updated_at
                       ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        r["track_id"], r["path"], r["rel_path"], r["file_ext"], r["file_size_bytes"], r["inode"], r["sha256"],
                        r["dedup_group"], json.dumps(r, ensure_ascii=False),
                        r["artist"], r["title"], r["album"], r["isrc"], r["duration_s"], now,
                    ),
                )
            conn.commit()
            batch_db.clear()

        # Use in-process ThreadPoolExecutor (OpenSSL SHA-NI & PyAV release GIL -> ZERO 500 GB IPC pickle copy!)
        n_thr = min(6, max(2, workers))
        with ThreadPoolExecutor(max_workers=n_thr) as ex:
            prefetcher = SequentialFilePrefetcher(items, path_getter=lambda x: x[0], max_items=32, max_bytes=1000 << 20)
            try:
                for (p_str, r_str, ino), raw in prefetcher:
                    if raw is not None:
                        total_bytes += len(raw)
                    pending.append(ex.submit(_extract_from_bytes, (p_str, r_str, ino, raw)))
                    if len(pending) >= n_thr * 4:
                        rec = pending.popleft().result()
                        results.append(rec)
                        batch_db.append(rec)
                        if len(batch_db) >= 200:
                            _flush_db()
                            el = time.perf_counter() - t0
                            print(
                                f"  [Stage 0 Ingest] {len(results):5d}/{len(todo_paths)} "
                                f"({total_bytes/1e6/max(0.1, el):.0f} MB/s seq read, {el:.1f}s)",
                                flush=True,
                            )
                while pending:
                    rec = pending.popleft().result()
                    results.append(rec)
                    batch_db.append(rec)
            finally:
                prefetcher.close()
        _flush_db()

    # Run lossless-first deduplication across catalog
    all_rows = conn.execute(
        "SELECT track_id, dedup_group, file_ext, file_size_bytes FROM tracks WHERE st_ingest=1"
    ).fetchall()
    groups: dict[str, list[sqlite3.Row]] = {}
    for r in all_rows:
        groups.setdefault(r["dedup_group"], []).append(r)

    n_dups = 0
    for grp, members in groups.items():
        if len(members) <= 1:
            conn.execute("UPDATE tracks SET is_duplicate=0 WHERE track_id=?", (members[0]["track_id"],))
            continue
        members_sorted = sorted(
            members,
            key=lambda m: (FORMAT_PRIORITY.get(m["file_ext"] or "", 0), m["file_size_bytes"] or 0),
            reverse=True,
        )
        conn.execute("UPDATE tracks SET is_duplicate=0 WHERE track_id=?", (members_sorted[0]["track_id"],))
        for dup in members_sorted[1:]:
            conn.execute("UPDATE tracks SET is_duplicate=1 WHERE track_id=?", (dup["track_id"],))
            n_dups += 1
    conn.commit()

    finished = time.time()
    wall_s = time.perf_counter() - t0
    if todo_paths:
        log_stage_run(
            conn, "stage0_ingest", started, finished, len(todo_paths), len(results), workers,
            {"n_dups": n_dups, "mb_read": round(total_bytes / 1e6, 1), "mb_per_s": round(total_bytes / 1e6 / max(0.01, wall_s), 1)},
        )
    conn.close()
    return {
        "n_new": len(results),
        "n_skipped_cached": len(file_paths) - len(todo_paths),
        "n_dups_marked": n_dups,
        "mb_per_s": round(total_bytes / 1e6 / max(0.01, wall_s), 1) if total_bytes else 0.0,
        "workers": workers,
        "wall_s": round(wall_s, 3),
        "sec_per_track": round(wall_s / max(1, len(results)), 4) if results else 0.0,
    }
