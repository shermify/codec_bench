"""Stage 3 — Lyrics Acquisition Waterfall (LRCLIB Synced/Plain -> Embedded File Lyrics -> Local Dump).

Priority waterfall:
  1. Local LRCLIB SQLite dump (`--lrclib-sqlite`, instant zero-network for 20k+ tracks!) OR live
     LRCLIB REST API (`https://lrclib.net/api/get` + `/api/search`) -> returns human-verified
     line-synced LRC timestamps (`[mm:ss.xx]`), plain lyrics, and `instrumental` flag!
  2. Embedded file `lyrics` tag (already present on ~67% of user's local library!)
  3. Tracks with NO lyrics remain marked `source="none"` — Stage 4 GPU checks HDEMUCS `vocal_rms_ratio`
     and runs `faster-whisper` ONLY on genuinely vocal tracks missing lyrics!
"""

from __future__ import annotations

import json
import re
import sqlite3
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import requests

from data_prep.pipeline_db import cache_get, cache_put, log_stage_run, open_db
from data_prep.stage2_metadata import _clean_query_title, _primary_artist

LRCLIB_BASE = "https://lrclib.net/api"
LRCLIB_UA = "CodecBenchDataPrep/0.2 (https://github.com/local-research-pipeline)"
LRC_LINE_RE = re.compile(r"\[(\d+):(\d+(?:\.\d+)?)\]\s*(.*)")


def _fold_ascii(s: str) -> str:
    """Fold diacritics & typographic punctuation (e.g., JAŸ-Z -> jay-z, Blue Öyster Cult -> blue oyster cult)."""
    s = (s or "").replace("’", "'").replace("‘", "'").replace("`", "'").replace("“", '"').replace("”", '"').replace("–", "-").replace("—", "-")
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"\s+", " ", s).strip().lower()


def _strip_all_parens(s: str) -> str:
    """Fallback title cleaner stripping any trailing parenthetical/bracketed edition/live/mix tags."""
    s = re.sub(r"\s*[\(\[][^\)\]]*[\)\]]\s*", " ", s or "")
    s = re.sub(r"\s*-\s*(?:\d{4}\s+)?(?:remaster|live|mono|stereo|acoustic|demo|radio edit|single version|album version|mix|edit).*$", "", s, flags=re.I)
    return re.sub(r"\s+", " ", s).strip()


def parse_lrc(lrc_text: str) -> list[dict[str, Any]]:
    """Parse standard `[mm:ss.xx] lyric text` LRC into sorted line segments."""
    raw: list[tuple[float, str]] = []
    for ln in (lrc_text or "").splitlines():
        matches = list(LRC_LINE_RE.finditer(ln.strip()))
        if not matches:
            continue
        # Handle multi-timestamp lines like `[00:12.00][01:12.00] chorus`
        last_text = matches[-1].group(3).strip()
        for m in matches:
            mins = int(m.group(1))
            secs = float(m.group(2))
            t = round(mins * 60.0 + secs, 3)
            raw.append((t, last_text))
    raw.sort(key=lambda x: x[0])

    lines: list[dict[str, Any]] = []
    for i, (t, txt) in enumerate(raw):
        if not txt:
            continue
        t_next = raw[i + 1][0] if i + 1 < len(raw) else t + 6.0
        t_end = min(t_next, t + 12.0)
        if t_end <= t + 0.15:
            t_end = t + 1.5
        lines.append({"t_start": round(t, 3), "t_end": round(t_end, 3), "text": txt})
    return lines


class LocalLRCLibIndex:
    """Schema-adaptive local LRCLIB SQLite dump reader (handles all LRCLIB migration versions)."""

    def __init__(self, db_path: Path):
        self.conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        # Keep hot B-tree index pages pinned in RAM (critical for 30+ GB LRCLIB SQLite on spinning HDD!)
        self.conn.execute("PRAGMA cache_size=-4000000;")       # 4 GiB page cache
        self.conn.execute("PRAGMA mmap_size=34359738368;")     # 32 GiB mmap
        self.conn.execute("PRAGMA query_only=ON;")
        self.t_cols = {r[1] for r in self.conn.execute("PRAGMA table_info(tracks)").fetchall()}
        self.l_cols = {r[1] for r in self.conn.execute("PRAGMA table_info(lyrics)").fetchall()}
        self.has_last_id = "last_lyrics_id" in self.t_cols
        self.inst_expr = (
            "COALESCE(l.instrumental, 0)" if "instrumental" in self.l_cols
            else ("COALESCE(t.instrumental, 0)" if "instrumental" in self.t_cols else "0")
        )
        self.has_isrc = "isrc" in self.l_cols

    def close(self) -> None:
        self.conn.close()

    def lookup(
        self,
        artist: str,
        title: str,
        dur: float,
        isrc: str = "",
        *,
        alt_artist: str = "",
        alt_title: str = "",
    ) -> dict[str, Any] | None:
        join_sql = (
            "FROM tracks t JOIN lyrics l ON l.id = t.last_lyrics_id"
            if self.has_last_id
            else "FROM tracks t JOIN lyrics l ON l.track_id = t.id"
        )
        rows = []
        clean_isrc = (isrc or "").upper().replace("-", "")
        if self.has_isrc and len(clean_isrc) == 12:
            rows = self.conn.execute(
                f"SELECT t.name, t.artist_name, t.album_name, t.duration, l.plain_lyrics, l.synced_lyrics, {self.inst_expr} {join_sql} WHERE l.isrc = ? LIMIT 10",
                (clean_isrc,),
            ).fetchall()

        if not rows:
            # Ordered unique candidate (artist, title) pairs — all hit 3-col B-tree index idx_tracks_metadata_no_album!
            raw_pairs = [(artist, title)]
            if alt_artist or alt_title:
                raw_pairs.append((alt_artist or artist, alt_title or title))

            cand_pairs: list[tuple[str, str]] = []
            seen_pairs: set[tuple[str, str]] = set()
            for a_raw, t_raw in raw_pairs:
                if not a_raw or not t_raw:
                    continue
                a_clean = _primary_artist(a_raw).lower()
                a_fold = _fold_ascii(_primary_artist(a_raw))
                t_clean = _clean_query_title(t_raw).lower()
                t_fold = _fold_ascii(_clean_query_title(t_raw))
                t_noparen = _fold_ascii(_strip_all_parens(t_raw))
                for qa, qt in (
                    (a_clean, t_clean),
                    (a_fold, t_fold),
                    (a_clean, t_noparen),
                    (a_fold, t_noparen),
                ):
                    if qa and qt and (qa, qt) not in seen_pairs:
                        seen_pairs.add((qa, qt))
                        cand_pairs.append((qa, qt))

            for q_art, q_tit in cand_pairs:
                if dur > 0:
                    rows = self.conn.execute(
                        f"""SELECT t.name, t.artist_name, t.album_name, t.duration, l.plain_lyrics, l.synced_lyrics, {self.inst_expr}
                            {join_sql}
                            WHERE t.name_lower = ? AND t.artist_name_lower = ?
                              AND t.duration BETWEEN ? AND ?
                            LIMIT 20""",
                        (q_tit, q_art, dur - 15.0, dur + 15.0),
                    ).fetchall()
                else:
                    rows = self.conn.execute(
                        f"""SELECT t.name, t.artist_name, t.album_name, t.duration, l.plain_lyrics, l.synced_lyrics, {self.inst_expr}
                            {join_sql}
                            WHERE t.name_lower = ? AND t.artist_name_lower = ?
                            LIMIT 20""",
                        (q_tit, q_art),
                    ).fetchall()
                if rows:
                    break
        if not rows:
            return None

        # Prefer synced_lyrics + closest duration within ±15s
        valid = [r for r in rows if dur <= 0 or not r[3] or abs(float(r[3]) - dur) <= 15.0]
        if not valid:
            return None
        best = max(
            valid,
            key=lambda r: (
                1 if (r[5] and str(r[5]).strip()) else 0,
                1 if (r[4] and str(r[4]).strip()) else 0,
                -abs(float(r[3] or dur) - dur) if dur > 0 else 0.0,
            ),
        )
        return {
            "trackName": best[0],
            "artistName": best[1],
            "albumName": best[2],
            "duration": best[3],
            "plainLyrics": best[4],
            "syncedLyrics": best[5],
            "instrumental": bool(best[6]),
        }


def _fetch_lrclib_http(artist: str, title: str, album: str, dur: float) -> dict[str, Any]:
    sess = requests.Session()
    sess.headers.update({"User-Agent": LRCLIB_UA})
    q_art = _primary_artist(artist)
    q_tit = _clean_query_title(title)

    # 1. Exact /api/get
    if q_art and q_tit and dur > 0:
        try:
            params = {
                "artist_name": q_art,
                "track_name": q_tit,
                "album_name": _clean_query_title(album) if album else "",
                "duration": int(round(dur)),
            }
            r = sess.get(f"{LRCLIB_BASE}/get", params=params, timeout=12)
            if r.status_code == 200:
                return r.json()
        except Exception:
            pass

    # 2. Fallback /api/search filtered by duration
    if q_art and q_tit:
        try:
            r = sess.get(
                f"{LRCLIB_BASE}/search",
                params={"artist_name": q_art, "track_name": q_tit},
                timeout=12,
            )
            if r.status_code == 200:
                cands = r.json() or []
                if isinstance(cands, list) and cands:
                    # Prefer syncedLyrics + closest duration within ±12s
                    valid = [
                        c for c in cands
                        if dur <= 0 or not c.get("duration") or abs(float(c["duration"]) - dur) <= 12.0
                    ]
                    if valid:
                        valid.sort(
                            key=lambda c: (
                                1 if c.get("syncedLyrics") else 0,
                                1 if c.get("plainLyrics") else 0,
                                -abs(float(c.get("duration") or dur) - dur),
                            ),
                            reverse=True,
                        )
                        return valid[0]
        except Exception:
            pass
    return {"_not_found": True}


def run_stage3_lyrics(
    db_path: Path,
    lrclib_sqlite: Path | None = None,
    http_workers: int = 4,
) -> dict[str, Any]:
    conn = open_db(db_path)
    t0 = time.perf_counter()
    started = time.time()

    # Sort by (title, artist) to walk idx_tracks_metadata_no_album(name_lower, artist_name_lower, duration) sequentially!
    todo = conn.execute(
        """SELECT track_id, artist, title, album, isrc, duration_s, ingest_json, meta_json FROM tracks
           WHERE is_duplicate=0 AND st_ingest=1 AND st_lyrics=0
           ORDER BY lower(COALESCE(title, '')), lower(COALESCE(artist, ''))"""
    ).fetchall()

    lrc_idx = LocalLRCLibIndex(lrclib_sqlite) if (lrclib_sqlite and lrclib_sqlite.exists()) else None

    # Identify which rows need HTTP lookup vs already cached in SQLite api_cache
    http_jobs: list[tuple[str, str, str, str, str, float]] = []
    cached_map: dict[str, dict[str, Any]] = {}
    for li, r in enumerate(todo, 1):
        key = f"{_primary_artist(r['artist'] or '').lower()}|{_clean_query_title(r['title'] or '').lower()}|{int(round((r['duration_s'] or 0) / 5.0))}"
        if lrc_idx is not None:
            meta = json.loads(r["meta_json"]) if r["meta_json"] else {}
            res = lrc_idx.lookup(
                r["artist"] or "",
                r["title"] or "",
                float(r["duration_s"] or 0.0),
                isrc=r["isrc"] or "",
                alt_artist=meta.get("mb_artist_name") or "",
                alt_title=meta.get("mb_title") or "",
            )
            cached_map[r["track_id"]] = res or {"_not_found": True}
            if li % 1000 == 0 or li == len(todo):
                print(f"  [Stage 3 Lyrics] local SQLite looked up {li:5d}/{len(todo)} ({time.perf_counter()-t0:.1f}s)", flush=True)
        else:
            c = cache_get(conn, "lrclib", key)
            if c is not None:
                cached_map[r["track_id"]] = c
            else:
                http_jobs.append((r["track_id"], key, r["artist"] or "", r["title"] or "", r["album"] or "", float(r["duration_s"] or 0.0)))

    if http_jobs:
        def _worker(job: tuple[str, str, str, str, str, float]) -> tuple[str, str, dict[str, Any]]:
            tid, key, art, tit, alb, dur = job
            res = _fetch_lrclib_http(art, tit, alb, dur)
            return tid, key, res

        with ThreadPoolExecutor(max_workers=http_workers) as ex:
            for i, (tid, key, res) in enumerate(ex.map(_worker, http_jobs), 1):
                cached_map[tid] = res
                cache_put(conn, "lrclib", key, res)
                if i % 25 == 0 or i == len(http_jobs):
                    conn.commit()
                    print(f"  [Stage 3 Lyrics] fetched {i:4d}/{len(http_jobs)} from LRCLIB ({time.perf_counter()-t0:.1f}s)", flush=True)

    counts = {"lrclib_synced": 0, "lrclib_plain": 0, "lrclib_instrumental": 0, "embedded": 0, "none": 0}
    for r in todo:
        tid = r["track_id"]
        ing = json.loads(r["ingest_json"]) if r["ingest_json"] else {}
        emb_lyr = (ing.get("embedded_lyrics") or "").strip()
        lrc_res = cached_map.get(tid) or {"_not_found": True}

        synced_raw = (lrc_res.get("syncedLyrics") or "").strip()
        plain_raw = (lrc_res.get("plainLyrics") or "").strip()
        lrc_inst = bool(lrc_res.get("instrumental", False))
        synced_lines = parse_lrc(synced_raw) if synced_raw else []

        if synced_lines:
            source = "lrclib_synced"
            plain_text = plain_raw or "\n".join(x["text"] for x in synced_lines)
        elif plain_raw and len(plain_raw) >= 25:
            source = "lrclib_plain"
            plain_text = plain_raw
        elif emb_lyr and len(emb_lyr) >= 25:
            source = "embedded"
            plain_text = emb_lyr
        elif lrc_inst:
            source = "lrclib_instrumental"
            plain_text = ""
        else:
            source = "none"
            plain_text = ""

        counts[source] += 1
        payload = {
            "source": source,
            "has_synced": bool(synced_lines),
            "lrclib_instrumental": lrc_inst,
            "synced_lines": synced_lines,
            "plain_lyrics": plain_text,
            "n_lines_raw": len([x for x in plain_text.splitlines() if x.strip()]),
        }
        conn.execute(
            "UPDATE tracks SET st_lyrics=1, lyrics_json=?, updated_at=? WHERE track_id=?",
            (json.dumps(payload, ensure_ascii=False), time.time(), tid),
        )
    conn.commit()

    if lrc_idx is not None:
        lrc_idx.close()

    finished = time.time()
    wall_s = time.perf_counter() - t0
    if todo:
        log_stage_run(conn, "stage3_lyrics", started, finished, len(todo), len(todo) - counts["none"], http_workers, counts)
    conn.close()
    return {
        "n_processed": len(todo),
        "counts": counts,
        "http_fetched": len(http_jobs),
        "wall_s": round(wall_s, 3),
        "sec_per_track": round(wall_s / max(1, len(todo)), 4) if todo else 0.0,
    }
