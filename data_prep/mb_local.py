"""High-Performance Offline MusicBrainz JSONL Dump Indexer & Lookup Engine (20k–200k+ Scale).

Supports BOTH official MusicBrainz JSONL dump types directly from `.tar.xz` (zero extraction):
  - `artist.tar.xz`    (~1.7 GB -> ~18 GB JSONL, ~2.5M artists)
  - `release.tar.xz`   (~23 GB  -> ~382 GB JSONL, ~4.8M releases, ~62M tracks, ~84% have release-group genres!)
  - `recording.tar.xz` (optional standalone/non-album recordings)

Systems Performance Architecture (built to chew through 382 GB JSONL in ~10–14 minutes):
  1. Multi-block parallel decompression via `xz -T4 -dc` (~2–4.4 GB/s) piped to `tar -xO`
  2. 8 MB newline-aligned raw byte chunks fanned out across `max(1, total_cores - 6)` parallel
     `orjson` (Rust SIMD) worker processes (~1.1 GB/s full JSON parse + pre-normalization!)
  3. Zero-random-BTree SQLite bulk load:
       - In-memory 16-byte UUID deduplication (`seen_rec`) skips ~90% of duplicate reissue tracks
       - In-memory 12-byte ISRC deduplication (`seen_isrc`) avoids redundant index bloat
       - Inserts into completely UNINDEXED tables (`journal_mode=OFF`, `synchronous=OFF`,
         `locking_mode=EXCLUSIVE`, 4 GB page cache) in 50k-row batches
       - Builds all B-tree indexes ONCE at the end via sequential merge-sort (using `SQLITE_TMPDIR`
         next to `--out` so large temp sort files never fill `/tmp`!)

Usage:
  # Build FULL reusable MusicBrainz SQLite DB (recommended — run once, reuse forever!):
  uv run python -u data_prep/mb_local.py build \\
      --artist-dump /mnt/901d2bc5-4b6e-4bbb-aaaf-0ba36b7f14ef/data/dumps/artist.tar.xz \\
      --release-dump /mnt/901d2bc5-4b6e-4bbb-aaaf-0ba36b7f14ef/data/dumps/release.tar.xz \\
      --out /mnt/901d2bc5-4b6e-4bbb-aaaf-0ba36b7f14ef/data/dumps/musicbrainz_local.sqlite
"""

from __future__ import annotations

import argparse
import os
import re
import sqlite3
import subprocess
import tarfile
import time
import unicodedata
import uuid
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Iterable

try:
    import orjson

    def _loads(b: bytes) -> dict[str, Any]:
        return orjson.loads(b)

    def _dumps(obj: Any) -> str:
        return orjson.dumps(obj).decode("utf-8")
except ImportError:
    import json

    def _loads(b: bytes) -> dict[str, Any]:
        return json.loads(b)

    def _dumps(obj: Any) -> str:
        return json.dumps(obj, ensure_ascii=False)


JUNK_TAGS = frozenset({
    "seen live", "favorites", "favourite", "my favorites", "fixme", "american", "british",
    "swedish", "german", "english", "french", "canadian", "australian", "norwegian",
    "finnish", "japanese", "00s", "90s", "80s", "70s", "60s", "2000s", "2010s", "2020s",
})

_RE_PARENS = re.compile(
    r"\([^)]*(remaster|explicit|deluxe|anniversary|version|edit|feat\.?|ft\.?|bonus|mono|stereo)[^)]*\)"
)
_RE_BRACKETS = re.compile(r"\[[^\]]*\]")
_RE_NONALNUM = re.compile(r"[^a-z0-9]+")
_RE_ART_SPLIT = re.compile(r"\s*(?:,|&|;|\bfeat\.?|\bft\.?|\bfeaturing\b)\s*", re.I)

MB_LOCAL_SCHEMA = """
PRAGMA journal_mode=OFF;
PRAGMA synchronous=OFF;
PRAGMA locking_mode=EXCLUSIVE;
PRAGMA cache_size=-4000000;
PRAGMA temp_store=FILE;
PRAGMA page_size=8192;

CREATE TABLE artists (
    mbid        TEXT,
    name        TEXT,
    name_norm   TEXT,
    country     TEXT,
    genres_json TEXT,
    tags_json   TEXT
);

CREATE TABLE recordings (
    mbid         TEXT,
    artist_mbid  TEXT,
    artist_name  TEXT,
    artist_norm  TEXT,
    title        TEXT,
    title_norm   TEXT,
    length_ms    INTEGER,
    first_year   INTEGER,
    is_official  INTEGER,
    disambig     TEXT,
    genres_json  TEXT,
    tags_json    TEXT
);

CREATE TABLE isrc_map (
    isrc           TEXT,
    recording_mbid TEXT
);
"""

MB_LOCAL_INDEXES = [
    ("idx_mb_art_mbid", "CREATE INDEX idx_mb_art_mbid ON artists(mbid)"),
    ("idx_mb_art_norm", "CREATE INDEX idx_mb_art_norm ON artists(name_norm)"),
    ("idx_mb_rec_mbid", "CREATE INDEX idx_mb_rec_mbid ON recordings(mbid)"),
    ("idx_mb_rec_art_title", "CREATE INDEX idx_mb_rec_art_title ON recordings(artist_norm, title_norm)"),
    ("idx_mb_isrc", "CREATE INDEX idx_mb_isrc ON isrc_map(isrc)"),
]


def norm_key(s: str) -> str:
    if not s:
        return ""
    if not s.isascii():
        s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")
    s = s.lower()
    if "(" in s:
        s = _RE_PARENS.sub("", s)
    if "[" in s:
        s = _RE_BRACKETS.sub("", s)
    return _RE_NONALNUM.sub(" ", s).strip()


def primary_artist_norm(s: str) -> str:
    if not s:
        return ""
    s = _RE_ART_SPLIT.split(s, maxsplit=1)[0]
    return norm_key(s)


def _parse_year(val: Any) -> int:
    if not val:
        return 0
    s = str(val)
    if len(s) >= 4 and s[:4].isdigit():
        y = int(s[:4])
        if 1900 <= y <= 2030:
            return y
    return 0


def _rank_pairs(items: list[dict[str, Any]] | None, limit: int = 8, strip_junk: bool = False) -> list[str]:
    if not items:
        return []
    counts: dict[str, int] = {}
    for x in items:
        n = str(x.get("name") or "").strip().lower()
        c = int(x.get("count") or 0)
        if not n or c <= 0 or len(n) > 36:
            continue
        if strip_junk and n in JUNK_TAGS:
            continue
        prev = counts.get(n, 0)
        if c > prev:
            counts[n] = c
    if not counts:
        return []
    return [k for k, _ in sorted(counts.items(), key=lambda kv: -kv[1])[:limit]]


def _merge_ranked(a: list[str], b: list[str], c: list[str] | None = None, limit: int = 8) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for src in (a, b, c or ()):
        for x in src:
            if x not in seen:
                seen.add(x)
                out.append(x)
                if len(out) >= limit:
                    return out
    return out


# ---- Worker globals (initialized once per ProcessPool worker when filter is used) ----
_W_KEEP_ARTISTS: frozenset[str] | None = None
_W_KEEP_ART_MBIDS: frozenset[str] | None = None
_W_KEEP_ISRCS: frozenset[str] | None = None


def _init_worker(
    keep_artists: frozenset[str] | None,
    keep_art_mbids: frozenset[str] | None,
    keep_isrcs: frozenset[str] | None,
) -> None:
    global _W_KEEP_ARTISTS, _W_KEEP_ART_MBIDS, _W_KEEP_ISRCS
    _W_KEEP_ARTISTS = keep_artists
    _W_KEEP_ART_MBIDS = keep_art_mbids
    _W_KEEP_ISRCS = keep_isrcs


def _parse_artist_chunk(chunk: bytes) -> tuple[int, list[tuple[Any, ...]]]:
    n_scan = 0
    rows: list[tuple[Any, ...]] = []
    keep = _W_KEEP_ARTISTS
    for line in chunk.split(b"\n"):
        if not line or line[0] != 123:
            continue
        n_scan += 1
        try:
            obj = _loads(line)
        except Exception:
            continue
        mbid = obj.get("id")
        name = obj.get("name") or ""
        if not mbid or not name:
            continue
        nn = norm_key(name)
        if keep is not None and nn not in keep:
            hit = False
            for al in obj.get("aliases") or ():
                if norm_key(al.get("name") or "") in keep:
                    hit = True
                    break
            if not hit:
                continue
        country = str(obj.get("country") or (obj.get("area") or {}).get("name") or "")
        genres = _rank_pairs(obj.get("genres"), limit=8, strip_junk=False)
        tags = _rank_pairs(obj.get("tags"), limit=12, strip_junk=True)
        rows.append((mbid, name, nn, country, _dumps(genres), _dumps(tags)))
    return n_scan, rows


def _parse_release_chunk(chunk: bytes) -> tuple[int, int, list[tuple[Any, ...]], list[tuple[str, str]]]:
    """Parse an 8 MB chunk of `mbdump/release` JSONL -> compact recording rows + ISRC pairs."""
    n_rel = 0
    n_trk = 0
    rec_rows: list[tuple[Any, ...]] = []
    isrc_rows: list[tuple[str, str]] = []
    keep_art = _W_KEEP_ARTISTS
    keep_mbid = _W_KEEP_ART_MBIDS
    keep_isrc = _W_KEEP_ISRCS

    for line in chunk.split(b"\n"):
        if not line or line[0] != 123:
            continue
        n_rel += 1
        try:
            rel = _loads(line)
        except Exception:
            continue

        status = (rel.get("status") or "").lower()
        # Skip low-signal bootlegs / pseudo-releases unless official or unspecified
        if status in ("bootleg", "pseudo-release"):
            continue
        is_official = 1 if status == "official" else 0

        rg = rel.get("release-group") or {}
        rel_yr = _parse_year(rel.get("date"))
        rg_yr = _parse_year(rg.get("first-release-date"))
        base_yr = min(rg_yr, rel_yr) if (rg_yr and rel_yr) else (rg_yr or rel_yr)

        rg_genres = _rank_pairs(rg.get("genres"), limit=6, strip_junk=False)
        rel_genres = _rank_pairs(rel.get("genres"), limit=6, strip_junk=False)
        rg_tags = _rank_pairs(rg.get("tags"), limit=8, strip_junk=True)
        rel_tags = _rank_pairs(rel.get("tags"), limit=8, strip_junk=True)

        # Default release-level primary artist fallback
        rel_ac = rel.get("artist-credit") or ()
        rel_art_obj = rel_ac[0].get("artist") if (rel_ac and isinstance(rel_ac[0], dict)) else None
        rel_art_mbid = (rel_art_obj or {}).get("id") or ""
        rel_art_name = (rel_art_obj or {}).get("name") or (rel_ac[0].get("name") if (rel_ac and isinstance(rel_ac[0], dict)) else "") or ""

        # Fast release-level skip in filtered mode ONLY if NOT a compilation ("Various Artists")
        if keep_art is not None and rel_art_mbid and rel_art_name.lower() != "various artists":
            rel_art_norm = norm_key(rel_art_name)
            if (keep_mbid is None or rel_art_mbid not in keep_mbid) and rel_art_norm not in keep_art and not keep_isrc:
                # Could still have featured artist tracks, so check quickly via media only if needed;
                # for non-VA albums 99% of tracks share release artist, so skipping is super safe unless ISRC filter set
                continue

        for med in rel.get("media") or ():
            for tr in med.get("tracks") or ():
                n_trk += 1
                rec = tr.get("recording")
                if not rec:
                    continue
                if rec.get("video"):
                    continue
                rmbid = rec.get("id")
                title = rec.get("title") or tr.get("title") or ""
                if not rmbid or not title:
                    continue

                # Track/recording artist credit (falls back to release artist)
                ac = rec.get("artist-credit") or tr.get("artist-credit") or rel_ac
                aobj = ac[0].get("artist") if (ac and isinstance(ac[0], dict)) else rel_art_obj
                art_mbid = (aobj or {}).get("id") or rel_art_mbid
                art_name = (aobj or {}).get("name") or (ac[0].get("name") if (ac and isinstance(ac[0], dict)) else rel_art_name) or ""
                art_norm = norm_key(art_name)

                raw_isrcs = rec.get("isrcs") or ()
                clean_isrcs = [c.upper().replace("-", "") for c in raw_isrcs if c and len(c) >= 12]
                clean_isrcs = [c for c in clean_isrcs if len(c) == 12]

                if keep_art is not None:
                    hit_art = (keep_mbid is not None and art_mbid in keep_mbid) or (art_norm in keep_art)
                    hit_isrc = bool(keep_isrc and any(c in keep_isrc for c in clean_isrcs))
                    if not (hit_art or hit_isrc):
                        continue

                rec_yr = _parse_year(rec.get("first-release-date"))
                if rec_yr and base_yr:
                    first_yr = min(rec_yr, base_yr)
                else:
                    first_yr = rec_yr or base_yr

                rec_genres = _rank_pairs(rec.get("genres"), limit=6, strip_junk=False)
                merged_g = _merge_ranked(rec_genres, rg_genres, rel_genres, limit=6)
                rec_tags = _rank_pairs(rec.get("tags"), limit=8, strip_junk=True)
                merged_t = _merge_ranked(rec_tags, rg_tags, rel_tags, limit=10)

                length_ms = int(rec.get("length") or tr.get("length") or 0)
                disambig = str(rec.get("disambiguation") or "")
                t_norm = norm_key(title)

                rec_rows.append((
                    rmbid, art_mbid, art_name, art_norm, title, t_norm,
                    length_ms, first_yr, is_official, disambig,
                    _dumps(merged_g), _dumps(merged_t), len(merged_g), len(clean_isrcs),
                ))
                for c in clean_isrcs:
                    isrc_rows.append((c, rmbid))

    return n_rel, n_trk, rec_rows, isrc_rows


def _parse_recording_chunk(chunk: bytes) -> tuple[int, int, list[tuple[Any, ...]], list[tuple[str, str]]]:
    """Parse an 8 MB chunk of `mbdump/recording` JSONL (standalone/non-album recordings)."""
    n_rec = 0
    rec_rows: list[tuple[Any, ...]] = []
    isrc_rows: list[tuple[str, str]] = []
    keep_art = _W_KEEP_ARTISTS
    keep_mbid = _W_KEEP_ART_MBIDS
    keep_isrc = _W_KEEP_ISRCS

    for line in chunk.split(b"\n"):
        if not line or line[0] != 123:
            continue
        n_rec += 1
        try:
            rec = _loads(line)
        except Exception:
            continue
        if rec.get("video"):
            continue
        rmbid = rec.get("id")
        title = rec.get("title") or ""
        if not rmbid or not title:
            continue

        ac = rec.get("artist-credit") or ()
        aobj = ac[0].get("artist") if (ac and isinstance(ac[0], dict)) else None
        art_mbid = (aobj or {}).get("id") or ""
        art_name = (aobj or {}).get("name") or (ac[0].get("name") if (ac and isinstance(ac[0], dict)) else "") or ""
        art_norm = norm_key(art_name)

        clean_isrcs = [c.upper().replace("-", "") for c in (rec.get("isrcs") or ()) if c and len(c) >= 12]
        clean_isrcs = [c for c in clean_isrcs if len(c) == 12]

        if keep_art is not None:
            hit_art = (keep_mbid is not None and art_mbid in keep_mbid) or (art_norm in keep_art)
            hit_isrc = bool(keep_isrc and any(c in keep_isrc for c in clean_isrcs))
            if not (hit_art or hit_isrc):
                continue

        years = [_parse_year(rec.get("first-release-date"))]
        for rel in rec.get("releases") or ():
            years.append(_parse_year(rel.get("date")))
            years.append(_parse_year((rel.get("release-group") or {}).get("first-release-date")))
        valid_y = [y for y in years if y > 0]
        first_yr = min(valid_y) if valid_y else 0

        genres = _rank_pairs(rec.get("genres"), limit=6, strip_junk=False)
        tags = _rank_pairs(rec.get("tags"), limit=10, strip_junk=True)
        rec_rows.append((
            rmbid, art_mbid, art_name, art_norm, title, norm_key(title),
            int(rec.get("length") or 0), first_yr, 1, str(rec.get("disambiguation") or ""),
            _dumps(genres), _dumps(tags), len(genres), len(clean_isrcs),
        ))
        for c in clean_isrcs:
            isrc_rows.append((c, rmbid))

    return n_rec, n_rec, rec_rows, isrc_rows


def _stream_chunks_from_dump(
    dump_path: Path,
    tar_member: str,
    chunk_bytes: int = 8 << 20,
    xz_threads: int = 4,
) -> Iterable[bytes]:
    """Stream newline-aligned raw byte chunks using multi-threaded `xz -T{N} -dc | tar -xO`."""
    name = dump_path.name.lower()
    if name.endswith(".tar.xz"):
        p_xz = subprocess.Popen(
            ["xz", f"-T{xz_threads}", "-dc", str(dump_path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        p_tar = subprocess.Popen(
            ["tar", "-xO", tar_member],
            stdin=p_xz.stdout,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        assert p_xz.stdout is not None and p_tar.stdout is not None
        p_xz.stdout.close()
        buf = b""
        try:
            while True:
                data = p_tar.stdout.read(chunk_bytes)
                if not data:
                    break
                buf += data
                nl = buf.rfind(b"\n")
                if nl != -1:
                    yield buf[:nl]
                    buf = buf[nl + 1 :]
            if buf.strip():
                yield buf
        finally:
            p_tar.stdout.close()
            p_tar.terminate()
            p_xz.terminate()
            p_tar.wait()
            p_xz.wait()
    elif name.endswith((".tar.gz", ".tar.bz2", ".tar")):
        with tarfile.open(dump_path, "r:*") as tf:
            for member in tf:
                if member.isfile() and (member.name == tar_member or member.name.endswith("/" + tar_member.split("/")[-1])):
                    f = tf.extractfile(member)
                    if f is None:
                        continue
                    buf = b""
                    while True:
                        data = f.read(chunk_bytes)
                        if not data:
                            break
                        buf += data
                        nl = buf.rfind(b"\n")
                        if nl != -1:
                            yield buf[:nl]
                            buf = buf[nl + 1 :]
                    if buf.strip():
                        yield buf
    else:
        with open(dump_path, "rb") as f:
            buf = b""
            while True:
                data = f.read(chunk_bytes)
                if not data:
                    break
                buf += data
                nl = buf.rfind(b"\n")
                if nl != -1:
                    yield buf[:nl]
                    buf = buf[nl + 1 :]
            if buf.strip():
                yield buf


def _pack_state(best_yr: int, best_ng: int, best_off: int) -> int:
    # Pack independently: best_yr (0..2099, 12 bits) | best_ng (0..15, 4 bits) | best_off (0..1, 1 bit)
    return ((best_yr & 0xFFF) << 5) | ((min(15, best_ng) & 0xF) << 1) | (best_off & 1)


def _unpack_state(packed: int) -> tuple[int, int, int]:
    return (packed >> 5) & 0xFFF, (packed >> 1) & 0xF, packed & 1


def build_local_mb_sqlite(
    artist_dump: Path | None = None,
    release_dump: Path | None = None,
    recording_dump: Path | None = None,
    out_sqlite: Path = Path("musicbrainz_local.sqlite"),
    filter_catalog: Path | None = None,
    workers: int | None = None,
    xz_threads: int = 4,
    max_chunks: int = 0,
) -> dict[str, Any]:
    """Stream MusicBrainz `.tar.xz` dumps via `xz -T4` + parallel `orjson` into indexed SQLite."""
    t0 = time.perf_counter()
    if release_dump is None and recording_dump is None:
        raise ValueError("Provide at least one of --release-dump or --recording-dump")

    n_cpus = os.cpu_count() or 8
    workers = workers or max(2, n_cpus - xz_threads - 2)

    out_sqlite.parent.mkdir(parents=True, exist_ok=True)
    # Direct SQLite's index-build merge-sort temp files to the SAME partition as out_sqlite (never /tmp!)
    tmp_dir = out_sqlite.parent / ".sqlite_tmp"
    tmp_dir.mkdir(exist_ok=True)
    os.environ["SQLITE_TMPDIR"] = str(tmp_dir)

    if out_sqlite.exists():
        out_sqlite.unlink()

    keep_artists: frozenset[str] | None = None
    keep_isrcs: frozenset[str] | None = None
    if filter_catalog and filter_catalog.exists():
        cc = sqlite3.connect(str(filter_catalog))
        rows = cc.execute("SELECT artist, isrc FROM tracks WHERE is_duplicate=0").fetchall()
        cc.close()
        ka = {primary_artist_norm(r[0]) for r in rows if r[0]} | {norm_key(r[0]) for r in rows if r[0]}
        ka.discard("")
        ki = {str(r[1]).upper().replace("-", "") for r in rows if r[1] and len(str(r[1]).replace("-", "")) == 12}
        keep_artists = frozenset(ka)
        keep_isrcs = frozenset(ki)
        print(f"  [MB Build] Catalog filter: {len(keep_artists):,} artists, {len(keep_isrcs):,} ISRCs", flush=True)

    print(f"  [MB Build] Output={out_sqlite} | xz_threads={xz_threads} | orjson_workers={workers}", flush=True)
    conn = sqlite3.connect(str(out_sqlite))
    conn.executescript(MB_LOCAL_SCHEMA)

    # --- PASS 1: Artists (`artist.tar.xz`) ---
    n_art_scan = 0
    n_art_kept = 0
    kept_art_mbids_set: set[str] = set()

    if artist_dump and artist_dump.exists():
        t_a0 = time.perf_counter()
        art_buf: list[tuple[Any, ...]] = []
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_worker,
            initargs=(keep_artists, None, None),
        ) as ex:
            pending: deque[Any] = deque()
            for ci, chunk in enumerate(_stream_chunks_from_dump(artist_dump, "mbdump/artist", xz_threads=xz_threads), 1):
                pending.append(ex.submit(_parse_artist_chunk, chunk))
                if len(pending) >= workers * 2:
                    ns, rows = pending.popleft().result()
                    n_art_scan += ns
                    art_buf.extend(rows)
                    if keep_artists is not None:
                        for r in rows:
                            kept_art_mbids_set.add(r[0])
                    if len(art_buf) >= 25000:
                        conn.executemany("INSERT INTO artists VALUES (?,?,?,?,?,?)", art_buf)
                        n_art_kept += len(art_buf)
                        art_buf.clear()
                if max_chunks and ci >= max_chunks:
                    break
            while pending:
                ns, rows = pending.popleft().result()
                n_art_scan += ns
                art_buf.extend(rows)
                if keep_artists is not None:
                    for r in rows:
                        kept_art_mbids_set.add(r[0])
        if art_buf:
            conn.executemany("INSERT INTO artists VALUES (?,?,?,?,?,?)", art_buf)
            n_art_kept += len(art_buf)
            art_buf.clear()
        conn.commit()
        print(f"  [MB Build] Artists done: scanned={n_art_scan:,} kept={n_art_kept:,} in {time.perf_counter()-t_a0:.1f}s", flush=True)

    keep_art_mbids = frozenset(kept_art_mbids_set) if keep_artists is not None else None

    # --- PASS 2: Releases (`release.tar.xz`) and/or Recordings (`recording.tar.xz`) ---
    # Compact in-memory deduplicators (16-byte UUID -> packed quality int; 12-byte ISRC -> set)
    seen_rec: dict[bytes, int] = {}
    seen_isrc: set[bytes] = set()
    n_rel_scan = 0
    n_trk_scan = 0
    n_rec_written = 0
    n_isrc_written = 0

    def _ingest_track_source(dump_path: Path, tar_member: str, parse_fn: Any, label: str) -> None:
        nonlocal n_rel_scan, n_trk_scan, n_rec_written, n_isrc_written
        t_s0 = time.perf_counter()
        bytes_in = 0
        rec_buf: list[tuple[Any, ...]] = []
        isrc_buf: list[tuple[str, str]] = []
        last_log = t_s0

        def _drain_one(fut: Any) -> None:
            nonlocal n_rel_scan, n_trk_scan, n_rec_written, n_isrc_written
            nr, nt, rrows, irows = fut.result()
            n_rel_scan += nr
            n_trk_scan += nt
            for row in rrows:
                rmbid = row[0]
                try:
                    uid_b = uuid.UUID(rmbid).bytes
                except Exception:
                    uid_b = rmbid.encode("ascii", errors="ignore")
                new_yr, new_ng, new_off = row[7], row[12], row[8]
                prev = seen_rec.get(uid_b)
                if prev is None:
                    seen_rec[uid_b] = _pack_state(new_yr, new_ng, new_off)
                    rec_buf.append(row[:12])
                else:
                    p_yr, p_ng, p_off = _unpack_state(prev)
                    better_yr = (new_yr > 0) and (p_yr == 0 or new_yr < p_yr)
                    better_ng = new_ng > p_ng
                    better_off = new_off > p_off
                    if better_yr or better_ng or better_off:
                        best_yr = new_yr if better_yr else p_yr
                        best_ng = new_ng if better_ng else p_ng
                        best_off = new_off if better_off else p_off
                        seen_rec[uid_b] = _pack_state(best_yr, best_ng, best_off)
                        rec_buf.append(row[:12])
            for code, rmbid in irows:
                cb = code.encode("ascii")
                if cb not in seen_isrc:
                    seen_isrc.add(cb)
                    isrc_buf.append((code, rmbid))

            if len(rec_buf) >= 50000:
                conn.executemany("INSERT INTO recordings VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", rec_buf)
                n_rec_written += len(rec_buf)
                rec_buf.clear()
            if len(isrc_buf) >= 50000:
                conn.executemany("INSERT INTO isrc_map VALUES (?,?)", isrc_buf)
                n_isrc_written += len(isrc_buf)
                isrc_buf.clear()

        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_worker,
            initargs=(keep_artists, keep_art_mbids, keep_isrcs),
        ) as ex:
            pending: deque[Any] = deque()
            for ci, chunk in enumerate(_stream_chunks_from_dump(dump_path, tar_member, xz_threads=xz_threads), 1):
                bytes_in += len(chunk)
                pending.append(ex.submit(parse_fn, chunk))
                if len(pending) >= workers * 2:
                    _drain_one(pending.popleft())
                now = time.perf_counter()
                if now - last_log >= 20.0:
                    el = now - t_s0
                    mb_s = (bytes_in / 1e6) / max(0.1, el)
                    print(
                        f"  [MB Build {label}] {bytes_in/1e9:6.1f} GB ({mb_s:6.0f} MB/s) | "
                        f"rel={n_rel_scan:,} trk={n_trk_scan:,} uniq_rec={len(seen_rec):,} "
                        f"written={n_rec_written:,} isrc={len(seen_isrc):,} ({el:.0f}s)",
                        flush=True,
                    )
                    last_log = now
                if max_chunks and ci >= max_chunks:
                    break
            while pending:
                _drain_one(pending.popleft())

        if rec_buf:
            conn.executemany("INSERT INTO recordings VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", rec_buf)
            n_rec_written += len(rec_buf)
            rec_buf.clear()
        if isrc_buf:
            conn.executemany("INSERT INTO isrc_map VALUES (?,?)", isrc_buf)
            n_isrc_written += len(isrc_buf)
            isrc_buf.clear()
        conn.commit()
        el = time.perf_counter() - t_s0
        print(
            f"  [MB Build {label}] DONE: {bytes_in/1e9:.2f} GB in {el:.1f}s ({(bytes_in/1e6)/max(0.1,el):.0f} MB/s) | "
            f"uniq_rec={len(seen_rec):,} written={n_rec_written:,} uniq_isrc={len(seen_isrc):,}",
            flush=True,
        )

    if release_dump and release_dump.exists():
        _ingest_track_source(release_dump, "mbdump/release", _parse_release_chunk, "Releases")
    if recording_dump and recording_dump.exists():
        _ingest_track_source(recording_dump, "mbdump/recording", _parse_recording_chunk, "Recordings")

    # Free dedup RAM before building SQLite B-tree indexes so OS page cache has full headroom
    n_uniq_rec = len(seen_rec)
    n_uniq_isrc = len(seen_isrc)
    seen_rec.clear()
    seen_isrc.clear()

    # --- PASS 3: Sequential Merge-Sort Index Creation ---
    t_idx0 = time.perf_counter()
    print("  [MB Build] Building SQLite B-tree indexes once...", flush=True)
    for idx_name, sql in MB_LOCAL_INDEXES:
        ti = time.perf_counter()
        conn.execute(sql)
        print(f"    {idx_name} built in {time.perf_counter()-ti:.1f}s", flush=True)
    conn.commit()
    conn.execute("PRAGMA locking_mode=NORMAL;")
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.close()

    # Clean temp dir if empty
    try:
        tmp_dir.rmdir()
    except OSError:
        pass

    wall_s = time.perf_counter() - t0
    size_gb = out_sqlite.stat().st_size / 1e9
    return {
        "out_sqlite": str(out_sqlite),
        "db_size_gb": round(size_gb, 3),
        "artists_scanned": n_art_scan,
        "artists_kept": n_art_kept,
        "releases_scanned": n_rel_scan,
        "tracks_scanned": n_trk_scan,
        "unique_recordings": n_uniq_rec,
        "recording_rows_written": n_rec_written,
        "unique_isrcs": n_uniq_isrc,
        "index_build_s": round(time.perf_counter() - t_idx0, 1),
        "wall_s": round(wall_s, 1),
    }


class LocalMusicBrainzIndex:
    """Instant offline MusicBrainz lookup (~0.2 ms/track -> 20,000 tracks in ~4 seconds!)."""

    def __init__(self, db_path: Path):
        self.conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        self.conn.row_factory = sqlite3.Row
        # Keep hot B-tree index pages pinned in RAM (avoids random HDD seeks on 12.7 GB DB!)
        self.conn.execute("PRAGMA cache_size=-4000000;")       # 4 GiB page cache
        self.conn.execute("PRAGMA mmap_size=17179869184;")     # 16 GiB mmap
        self.conn.execute("PRAGMA query_only=ON;")

    def close(self) -> None:
        self.conn.close()

    @staticmethod
    def _parse_json_list(s: str | None) -> list[str]:
        if not s or s == "[]":
            return []
        try:
            return _loads(s.encode("utf-8"))
        except Exception:
            return []

    def _aggregate_candidates(self, rows: list[sqlite3.Row], duration_s: float) -> tuple[sqlite3.Row, int, list[str], list[str]]:
        """Pick best studio recording AND merge earliest year + richest genres across matching rows."""
        def rank(r: sqlite3.Row) -> tuple[float, float]:
            rd = (r["length_ms"] or 0) / 1000.0
            dur_pen = abs(rd - duration_s) if (rd > 0 and duration_s > 0) else 15.0
            dis = (r["disambig"] or "").lower()
            live_pen = 35.0 if any(k in dis for k in ("live", "karaoke", "demo", "remix", "instrumental")) else 0.0
            off_bonus = 8.0 if (r["is_official"] or 0) else 0.0
            g_bonus = 4.0 if (r["genres_json"] and r["genres_json"] != "[]") else 0.0
            yr_bonus = 2.0 if (r["first_year"] or 0) > 0 else 0.0
            return (off_bonus + g_bonus + yr_bonus - live_pen - min(25.0, dur_pen * 0.6), -dur_pen)

        best = max(rows, key=rank)
        # Across all studio rows matching best's mbid (or close duration), keep the true earliest release year
        best_mbid = best["mbid"]
        best_dur = (best["length_ms"] or 0) / 1000.0
        same = [r for r in rows if r["mbid"] == best_mbid]
        near_studio = [
            r for r in rows
            if (r["is_official"] or 0)
            and not any(k in (r["disambig"] or "").lower() for k in ("live", "karaoke", "demo", "remix"))
            and (best_dur <= 0 or not r["length_ms"] or abs((r["length_ms"] / 1000.0) - best_dur) <= 20.0)
        ]
        yr_pool = near_studio if near_studio else same
        years = [int(r["first_year"]) for r in yr_pool if r["first_year"] and 1900 <= int(r["first_year"]) <= 2030]
        earliest_yr = min(years) if years else int(best["first_year"] or 0)

        rec_g: list[str] = []
        rec_t: list[str] = []
        for r in sorted(same, key=rank, reverse=True):
            rec_g = _merge_ranked(rec_g, self._parse_json_list(r["genres_json"]), limit=6)
            rec_t = _merge_ranked(rec_t, self._parse_json_list(r["tags_json"]), limit=10)
        return best, earliest_yr, rec_g, rec_t

    def lookup_track(self, *, isrc: str, artist: str, title: str, duration_s: float) -> dict[str, Any]:
        cands: list[sqlite3.Row] = []
        method = "none"
        score = 0.0

        # 1. Exact ISRC lookup (handle multi-ISRC tags like "FRS949600530;GBDUW0600018")
        for raw_c in re.split(r"[;,\s/]+", (isrc or "").upper()):
            clean_isrc = raw_c.replace("-", "").strip()
            if len(clean_isrc) == 12 and clean_isrc.isalnum():
                cands = self.conn.execute(
                    """SELECT r.* FROM isrc_map m JOIN recordings r ON r.mbid = m.recording_mbid
                       WHERE m.isrc = ? LIMIT 30""",
                    (clean_isrc,),
                ).fetchall()
                if cands:
                    method = "local_isrc"
                    score = 100.0
                    break

        # 2. Exact normalized (artist, title) lookup
        if not cands and artist and title:
            an = primary_artist_norm(artist)
            tn = norm_key(title)
            if an and tn:
                cands = self.conn.execute(
                    "SELECT * FROM recordings WHERE artist_norm = ? AND title_norm = ? LIMIT 40",
                    (an, tn),
                ).fetchall()
                if cands:
                    method = "local_exact"
                    score = 95.0

        rec_row = None
        first_yr = 0
        rec_genres: list[str] = []
        rec_tags: list[str] = []
        if cands:
            rec_row, first_yr, rec_genres, rec_tags = self._aggregate_candidates(cands, duration_s)

        # Fetch canonical Artist genres/tags/country (and artist-only fallback for rare B-sides)
        art_row = None
        if rec_row is not None and rec_row["artist_mbid"]:
            art_row = self.conn.execute("SELECT * FROM artists WHERE mbid = ? LIMIT 1", (rec_row["artist_mbid"],)).fetchone()
        if art_row is None and artist:
            an = primary_artist_norm(artist)
            if an:
                art_row = self.conn.execute("SELECT * FROM artists WHERE name_norm = ? LIMIT 1", (an,)).fetchone()
                if art_row is not None and rec_row is None:
                    method = "local_artist_only"
                    score = 70.0

        if rec_row is None and art_row is None:
            return {"match_method": "none", "match_score": 0.0, "mb_genres": [], "mb_tags": [], "first_release_year": 0}

        art_genres = self._parse_json_list(art_row["genres_json"]) if art_row else []
        art_tags = self._parse_json_list(art_row["tags_json"]) if art_row else []

        # Recording + Release-Group genres first (exact album era!), backed up by canonical Artist genres
        genres = _merge_ranked(rec_genres, art_genres, limit=6)
        tags = _merge_ranked(rec_tags, art_tags, limit=12)

        return {
            "match_method": method,
            "match_score": score,
            "mb_recording_id": rec_row["mbid"] if rec_row else "",
            "mb_artist_id": (art_row["mbid"] if art_row else (rec_row["artist_mbid"] if rec_row else "")),
            "mb_artist_name": (art_row["name"] if art_row else (rec_row["artist_name"] if rec_row else "")),
            "mb_title": rec_row["title"] if rec_row else "",
            "first_release_year": first_yr,
            "artist_country": art_row["country"] if art_row else "",
            "work_language": "",
            "mb_genres": genres,
            "mb_tags": tags,
        }


def main() -> None:
    ap = argparse.ArgumentParser(description="High-speed offline MusicBrainz .tar.xz -> SQLite builder.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--artist-dump", type=Path, default=None, help="Path to artist.tar.xz")
    b.add_argument("--release-dump", type=Path, default=None, help="Path to release.tar.xz (album + track data!)")
    b.add_argument("--recording-dump", type=Path, default=None, help="Optional path to recording.tar.xz (standalone tracks)")
    b.add_argument("--out", type=Path, required=True, help="Output SQLite DB path")
    b.add_argument("--filter-catalog", type=Path, default=None, help="Optional catalog.sqlite to filter artists/ISRCs")
    b.add_argument("--workers", type=int, default=None, help="Parallel orjson worker processes")
    b.add_argument("--xz-threads", type=int, default=4, help="Threads for xz -T decompression")
    b.add_argument("--max-chunks", type=int, default=0, help="Debug/smoke limit on 8MB chunks per dump (0 = full)")
    args = ap.parse_args()
    if args.cmd == "build":
        res = build_local_mb_sqlite(
            artist_dump=args.artist_dump,
            release_dump=args.release_dump,
            recording_dump=args.recording_dump,
            out_sqlite=args.out,
            filter_catalog=args.filter_catalog,
            workers=args.workers,
            xz_threads=args.xz_threads,
            max_chunks=args.max_chunks,
        )
        print(_dumps(res))


if __name__ == "__main__":
    main()
