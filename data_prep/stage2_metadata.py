"""Stage 2 — Canonical Metadata Enrichment via MusicBrainz (ISRC-first + Artist-Cached Tags).

Pulls canonical ground-truth metadata that NEVER appears reliably in raw file tags:
  - Canonical MusicBrainz genres + community voted sub-genre tags (recording + release-group + artist)
  - True original `first_release_year` (fixes remaster/reissue date corruption!)
  - Artist country / origin area, recording MBID, artist MBID, work language

Caching & Scale Design:
  - Every API response (recording + artist) is cached permanently in `catalog.sqlite:api_cache`
  - Artist genres/tags are fetched ONCE per unique artist MBID (huge savings on multi-track albums)
  - Polite 1.05 s rate limit + automatic 503/429 backoff for live API (<5k tracks)
  - For 20k+ tracks, point `--mb-mirror` at a local MusicBrainz/PostgreSQL mirror (zero rate limit!)
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

import requests

from data_prep.pipeline_db import cache_get, cache_put, log_stage_run, open_db

MB_BASE = "https://musicbrainz.org/ws/2"
MB_UA = "CodecBenchDataPrep/0.2 (https://github.com/local-research-pipeline)"


def _clean_query_title(s: str) -> str:
    s = re.sub(r"\([^)]*(remaster|explicit|deluxe|anniversary|version|edit|feat\.?|ft\.?|bonus)[^)]*\)", "", s, flags=re.I)
    s = re.sub(r"\[[^\]]*\]", "", s)
    return re.sub(r"\s+", " ", s).strip()


def _primary_artist(s: str) -> str:
    # Split multi-featured artists like "Lamb of God, Kublai Khan TX" -> "Lamb of God"
    # IMPORTANT: require word boundaries around feat/ft so "Daft Punk" or "Taylor Swift" are never split on "ft"!
    s = re.split(r"\s*(?:,|&|;|\bfeat\.?|\bft\.?|\bfeaturing\b)\s*", s or "", maxsplit=1, flags=re.I)[0]
    return s.strip()


def _parse_year(date_str: str) -> int:
    m = re.match(r"(\d{4})", str(date_str or "").strip())
    return int(m.group(1)) if m else 0


class MusicBrainzClient:
    def __init__(self, conn, base_url: str = MB_BASE, min_interval_s: float = 1.05):
        self.conn = conn
        self.base_url = base_url.rstrip("/")
        self.min_interval = 0.0 if ("localhost" in base_url or "127.0.0.1" in base_url) else min_interval_s
        self.last_req = 0.0
        self.sess = requests.Session()
        self.sess.headers.update({"User-Agent": MB_UA, "Accept": "application/json"})
        self.n_http_calls = 0
        self.n_cache_hits = 0

    def _get(self, endpoint: str, params: dict[str, Any], cache_key: str) -> dict[str, Any]:
        cached = cache_get(self.conn, "mb", cache_key)
        if cached is not None:
            self.n_cache_hits += 1
            return cached

        for attempt in range(4):
            wait = self.min_interval - (time.perf_counter() - self.last_req)
            if wait > 0:
                time.sleep(wait)
            self.last_req = time.perf_counter()
            self.n_http_calls += 1
            try:
                resp = self.sess.get(f"{self.base_url}/{endpoint}", params={**params, "fmt": "json"}, timeout=20)
                if resp.status_code == 200:
                    data = resp.json()
                    cache_put(self.conn, "mb", cache_key, data)
                    return data
                if resp.status_code == 404:
                    data = {"_not_found": True}
                    cache_put(self.conn, "mb", cache_key, data)
                    return data
                if resp.status_code in (429, 503):
                    time.sleep(2.0 * (attempt + 1))
                    continue
                return {"_error": resp.status_code}
            except Exception as e:
                time.sleep(1.5 * (attempt + 1))
                if attempt == 3:
                    return {"_error": str(e)}
        return {"_error": "max_retries"}

    def lookup_track(self, *, isrc: str, artist: str, title: str, duration_s: float) -> dict[str, Any]:
        rec_cand: dict[str, Any] | None = None
        match_method = "none"
        match_score = 0.0

        # 1. Exact ISRC lookup (100% precision)
        if len(isrc) == 12 and isrc.isalnum():
            d = self._get("recording", {"query": f"isrc:{isrc}", "limit": 5}, f"isrc:{isrc}")
            recs = d.get("recordings") or []
            if recs:
                rec_cand = self._pick_best(recs, duration_s)
                match_method = "isrc"
                match_score = 100.0

        # 2. Clean normalized artist + title lookup
        if rec_cand is None and artist and title:
            q_art = _primary_artist(artist).replace('"', "")
            q_tit = _clean_query_title(title).replace('"', "")
            q = f'recording:"{q_tit}" AND artist:"{q_art}"'
            d = self._get("recording", {"query": q, "limit": 8}, f"search:{q_art.lower()}|{q_tit.lower()}")
            recs = d.get("recordings") or []
            if recs:
                best = self._pick_best(recs, duration_s)
                sc = float(best.get("score", 0))
                # Verify duration sanity if both known
                rec_dur = (best.get("length") or 0) / 1000.0
                dur_ok = (rec_dur <= 0 or duration_s <= 0 or abs(rec_dur - duration_s) <= 25.0)
                if sc >= 80.0 and dur_ok:
                    rec_cand = best
                    match_method = "fuzzy"
                    match_score = sc

        if rec_cand is None:
            return {"match_method": "none", "match_score": 0.0, "mb_genres": [], "mb_tags": [], "first_release_year": 0}

        rec_id = rec_cand["id"]
        # Extract artist MBID & earliest release date directly from search response first
        ac = rec_cand.get("artist-credit") or []
        art_obj = ac[0].get("artist", {}) if ac and isinstance(ac[0], dict) else {}
        art_id = art_obj.get("id", "")

        # Compute earliest year across all candidate releases + recording first-release-date
        years = [_parse_year(rel.get("date", "")) for rel in (rec_cand.get("releases") or [])]
        frd = _parse_year(rec_cand.get("first-release-date", ""))
        if frd:
            years.append(frd)
        years = [y for y in years if 1900 <= y <= 2030]
        first_year = min(years) if years else 0

        # Collect recording-level tags from search result
        rec_tags: dict[str, int] = {}
        for t in (rec_cand.get("tags") or []):
            name = str(t.get("name", "")).strip().lower()
            if name:
                rec_tags[name] = max(rec_tags.get(name, 0), int(t.get("count", 1)))

        # Fetch canonical Artist genres + tags + country (CACHED ONCE PER ARTIST -> ~1 call per 10-50 songs!)
        art_genres: dict[str, int] = {}
        art_tags: dict[str, int] = {}
        art_country = ""
        if art_id:
            ad = self._get(f"artist/{art_id}", {"inc": "genres+tags"}, f"artist:{art_id}")
            art_country = str(ad.get("country") or (ad.get("area") or {}).get("name") or "")
            for g in (ad.get("genres") or []):
                name = str(g.get("name", "")).strip().lower()
                if name:
                    art_genres[name] = max(art_genres.get(name, 0), int(g.get("count", 1)))
            for t in (ad.get("tags") or []):
                name = str(t.get("name", "")).strip().lower()
                if name and int(t.get("count", 0)) >= 1:
                    art_tags[name] = max(art_tags.get(name, 0), int(t.get("count", 1)))

        # Merge & rank canonical genres + open community tags (strip junk personal tags)
        junk = {"seen live", "favorites", "favourite", "my favorites", "fixme", "american", "british", "swedish", "german", "english"}
        genres_sorted = [k for k, _ in sorted(art_genres.items(), key=lambda x: -x[1])[:6]]
        merged_tags = dict(art_tags)
        for k, v in rec_tags.items():
            merged_tags[k] = merged_tags.get(k, 0) + v * 2  # boost track-specific tags
        tags_sorted = [
            k for k, v in sorted(merged_tags.items(), key=lambda x: -x[1])
            if k not in junk and len(k) <= 32 and v >= 1
        ][:12]

        return {
            "match_method": match_method,
            "match_score": match_score,
            "mb_recording_id": rec_id,
            "mb_artist_id": art_id,
            "mb_artist_name": art_obj.get("name", ""),
            "mb_title": rec_cand.get("title", ""),
            "first_release_year": first_year,
            "artist_country": art_country,
            "work_language": "",
            "mb_genres": genres_sorted,
            "mb_tags": tags_sorted,
        }

    @staticmethod
    def _pick_best(recs: list[dict[str, Any]], duration_s: float) -> dict[str, Any]:
        if duration_s <= 0:
            return recs[0]

        def rank_key(r: dict[str, Any]) -> tuple[float, float]:
            sc = float(r.get("score", 100.0))
            rd = (r.get("length") or 0) / 1000.0
            dur_pen = abs(rd - duration_s) if rd > 0 else 15.0
            # Penalize live / karaoke / instrumental variants unless exact
            dis = str(r.get("disambiguation", "")).lower()
            live_pen = 20.0 if ("live" in dis or "karaoke" in dis) else 0.0
            return (sc - live_pen - min(20.0, dur_pen * 0.5), -dur_pen)

        return max(recs, key=rank_key)


def run_stage2_metadata(
    db_path: Path,
    mb_mirror: str = MB_BASE,
    min_interval_s: float = 1.05,
    mb_sqlite: Path | None = None,
    fallback_live_api: bool = False,
) -> dict[str, Any]:
    conn = open_db(db_path)
    t0 = time.perf_counter()
    started = time.time()

    todo = conn.execute(
        """SELECT track_id, artist, title, isrc, duration_s FROM tracks
           WHERE is_duplicate=0 AND st_ingest=1 AND st_meta=0
           ORDER BY lower(COALESCE(artist, '')), lower(COALESCE(title, ''))"""
    ).fetchall()

    local_idx = None
    if mb_sqlite is not None and mb_sqlite.exists():
        from data_prep.mb_local import LocalMusicBrainzIndex
        local_idx = LocalMusicBrainzIndex(mb_sqlite)

    client = MusicBrainzClient(conn, base_url=mb_mirror, min_interval_s=min_interval_s) if (local_idx is None or fallback_live_api) else None
    n_matched = 0
    n_local_hits = 0
    for i, r in enumerate(todo, 1):
        meta = {"match_method": "none", "match_score": 0.0, "mb_genres": [], "mb_tags": [], "first_release_year": 0}
        if local_idx is not None:
            meta = local_idx.lookup_track(
                isrc=r["isrc"] or "",
                artist=r["artist"] or "",
                title=r["title"] or "",
                duration_s=float(r["duration_s"] or 0.0),
            )
            if meta.get("match_method") != "none":
                n_local_hits += 1
        if meta.get("match_method") == "none" and client is not None:
            meta = client.lookup_track(
                isrc=r["isrc"] or "",
                artist=r["artist"] or "",
                title=r["title"] or "",
                duration_s=float(r["duration_s"] or 0.0),
            )
        if meta.get("match_method") != "none":
            n_matched += 1
        conn.execute(
            "UPDATE tracks SET st_meta=1, meta_json=?, updated_at=? WHERE track_id=?",
            (json.dumps(meta, ensure_ascii=False), time.time(), r["track_id"]),
        )
        commit_step = 500 if (local_idx is not None and not fallback_live_api) else 10
        if i % commit_step == 0 or i == len(todo):
            conn.commit()
        if i % (1000 if local_idx and not fallback_live_api else 25) == 0 or i == len(todo):
            http_c = client.n_http_calls if client else 0
            cache_c = client.n_cache_hits if client else 0
            print(
                f"  [Stage 2 Meta] {i:5d}/{len(todo)} matched={n_matched} "
                f"(local={n_local_hits}, http={http_c}, cache={cache_c}, {time.perf_counter()-t0:.1f}s)",
                flush=True,
            )

    if local_idx is not None:
        local_idx.close()

    finished = time.time()
    wall_s = time.perf_counter() - t0
    http_c = client.n_http_calls if client else 0
    cache_c = client.n_cache_hits if client else 0
    if todo:
        log_stage_run(
            conn, "stage2_metadata", started, finished, len(todo), n_matched, 1,
            {"local_hits": n_local_hits, "http_calls": http_c, "cache_hits": cache_c, "mb_sqlite": str(mb_sqlite or "")},
        )
    conn.close()
    return {
        "n_processed": len(todo),
        "n_matched": n_matched,
        "local_hits": n_local_hits,
        "http_calls": http_c,
        "cache_hits": cache_c,
        "wall_s": round(wall_s, 3),
        "sec_per_track": round(wall_s / max(1, len(todo)), 4) if todo else 0.0,
    }
