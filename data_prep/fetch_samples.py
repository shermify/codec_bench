"""Stratified HTTP-streaming sample fetcher for open music datasets + local studio/Suno anchors.

Fetches representative, unmodified audio samples (no re-encoding!) into:
  /home/daniel/Projects/codec_bench/runs/dataset_audit/samples/<dataset>/

Datasets sampled:
  1. studio_ref      (40 local diverse commercial lossless FLACs — calibration ground truth)
  2. suno_ref        (20 local Suno tracks — synthetic generative anchor)
  3. musdb18_hq      (25 uncompressed 44.1 kHz WAV full mixes via danjacobellis/musdb18HQ)
  4. mtg_jamendo     (40 official unmodified MP3s streamed from UPF/Freesound CDN across 4 shards + official autotagging.tsv tags)
  5. jamendo_maxcaps (40 tracks across 4 shards via amaai-lab/JamendoMaxCaps)
  6. jam_alt         (35 full vocal Jamendo songs via jamendolyrics/jam-alt)
  7. song_describer  (30 unique curated MTG-Jamendo tracks via renumics/song-describer-dataset)
  8. fma_full        (40 tracks across 4 shards via benjamin-paine/free-music-archive-full)
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import random
import tarfile
import time
from typing import Any
import urllib.request

from huggingface_hub import HfApi, hf_hub_url
import pyarrow.parquet as pq

AUDIT_ROOT = Path("/home/daniel/Projects/codec_bench/runs/dataset_audit")
SAMPLES_DIR = AUDIT_ROOT / "samples"
MUSIC_DIR = Path("/home/daniel/Projects/codec_bench/music")

AUDIO_EXTS = {".flac", ".wav", ".mp3", ".ogg", ".m4a", ".opus", ".aac"}


class HttpRangeFile(io.RawIOBase):
    """Seekable HTTP Range file for reading Parquet metadata & single row groups without full shard download."""

    def __init__(self, url: str, timeout: int = 45) -> None:
        self.url = url
        self.timeout = timeout
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=timeout) as r:
            self._size = int(r.headers["Content-Length"])
        self._pos = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self._pos = offset
        elif whence == io.SEEK_CUR:
            self._pos += offset
        elif whence == io.SEEK_END:
            self._pos = self._size + offset
        return self._pos

    def read(self, n: int = -1) -> bytes:
        if self._pos >= self._size:
            return b""
        end = self._size - 1 if n < 0 else min(self._size - 1, self._pos + n - 1)
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self._pos}-{end}"})
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    data = r.read()
                self._pos += len(data)
                return data
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(1.5 * (attempt + 1))
        return b""


def guess_ext(path_hint: str | None, raw_bytes: bytes) -> str:
    if path_hint:
        ext = Path(path_hint).suffix.lower()
        if ext in AUDIO_EXTS:
            return ext
    if raw_bytes[:4] == b"fLaC":
        return ".flac"
    if raw_bytes[:4] == b"RIFF":
        return ".wav"
    if raw_bytes[:4] == b"OggS":
        return ".ogg"
    if raw_bytes[:3] == b"ID3" or (len(raw_bytes) >= 2 and raw_bytes[0] == 0xFF and (raw_bytes[1] & 0xE0) == 0xE0):
        return ".mp3"
    return ".bin"


def build_studio_ref(n_target: int = 40) -> list[dict[str, Any]]:
    """Select a diverse multi-genre commercial lossless studio FLAC anchor from local music/."""
    rng = random.Random(42)
    buckets: list[tuple[str, list[Path]]] = []
    # Standalone high-diversity anchors
    standalone = [p for p in [MUSIC_DIR / "ghost.flac", MUSIC_DIR / "killswitch.flac", MUSIC_DIR / "violin_concerto.flac"] if p.exists()]
    if standalone:
        buckets.append(("anchors", standalone))
    var_dir = MUSIC_DIR / "various"
    for sub in sorted(var_dir.iterdir()):
        if not sub.is_dir() or sub.name.lower() == "suno":
            continue
        flacs = sorted(p for p in sub.rglob("*") if p.is_file() and p.suffix.lower() in {".flac", ".wav"})
        if flacs:
            buckets.append((sub.name[:32], flacs))
    mn_flacs = sorted(p for p in (MUSIC_DIR / "metal_narrow").glob("*") if p.is_file() and p.suffix.lower() in {".flac", ".wav"})
    if mn_flacs:
        buckets.append(("metal_narrow", mn_flacs))

    picked: list[tuple[str, Path]] = []
    # Always include standalone anchors
    if buckets and buckets[0][0] == "anchors":
        for p in buckets[0][1]:
            picked.append(("anchors", p))
        buckets = buckets[1:]

    # Round-robin random picks across all genre folders so pop/rock/80s/2000s/2016/metal are evenly represented
    shuffled = [(name, rng.sample(files, len(files))) for name, files in buckets]
    idx = 0
    while len(picked) < n_target:
        added_any = False
        for name, files in shuffled:
            if idx < len(files) and len(picked) < n_target:
                picked.append((name, files[idx]))
                added_any = True
        if not added_any:
            break
        idx += 1

    rows = []
    for i, (subname, p) in enumerate(picked):
        rows.append({
            "dataset": "studio_ref",
            "track_id": f"studio_{i:03d}",
            "path": str(p),
            "source_info": f"{subname}/{p.name}",
            "tags": [subname],
        })
    print(f"  [studio_ref] {len(rows)} local lossless commercial masters across {len(buckets)+1} collections", flush=True)
    return rows


def build_suno_ref(n_target: int = 20) -> list[dict[str, Any]]:
    suno_dir = MUSIC_DIR / "various" / "suno"
    if not suno_dir.exists():
        return []
    files = sorted(p for p in suno_dir.rglob("*") if p.is_file() and p.suffix.lower() in AUDIO_EXTS)
    rng = random.Random(42)
    chosen = rng.sample(files, min(n_target, len(files)))
    rows = [
        {
            "dataset": "suno_ref",
            "track_id": f"suno_{i:03d}",
            "path": str(p),
            "source_info": p.name,
            "tags": ["suno"],
        }
        for i, p in enumerate(chosen)
    ]
    print(f"  [suno_ref] {len(rows)} local Suno tracks", flush=True)
    return rows


def fetch_mtg_jamendo_cdn(n_per_shard: int = 10, shards: tuple[str, ...] = ("00", "25", "50", "75")) -> list[dict[str, Any]]:
    """Stream unmodified official MTG-Jamendo raw_30s/audio MP3s from UPF/Freesound CDN + official autotagging.tsv."""
    out_dir = SAMPLES_DIR / "mtg_jamendo"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Fetch official autotagging.tsv metadata from MTG GitHub once
    tsv_path = AUDIT_ROOT / "mtg_autotagging.tsv"
    if not tsv_path.exists():
        print("  [mtg_jamendo] Downloading official autotagging.tsv metadata...", flush=True)
        url = "https://raw.githubusercontent.com/MTG/mtg-jamendo-dataset/master/data/autotagging.tsv"
        urllib.request.urlretrieve(url, tsv_path)

    meta_map: dict[str, dict[str, Any]] = {}
    for line in tsv_path.read_text(errors="ignore").splitlines()[1:]:
        parts = line.split("\t")
        if len(parts) >= 6:
            tid = parts[0].replace("track_", "")
            meta_map[tid] = {
                "artist_id": parts[1],
                "album_id": parts[2],
                "rel_path": parts[3],
                "duration_tsv": float(parts[4]),
                "tags": parts[5:],
            }

    rows: list[dict[str, Any]] = []
    for sh in shards:
        # Check if we already downloaded n_per_shard tracks for this shard
        existing = sorted(out_dir.glob(f"sh{sh}_*"))
        if len(existing) >= n_per_shard:
            for p in existing[:n_per_shard]:
                tid = p.stem.split("_", 1)[1]
                info = meta_map.get(tid, {})
                rows.append({
                    "dataset": "mtg_jamendo",
                    "track_id": f"mtg_{tid}",
                    "path": str(p),
                    "source_info": f"cdn_shard_{sh}/{tid}.mp3",
                    "tags": info.get("tags", []),
                    "artist_id": info.get("artist_id"),
                })
            print(f"  [mtg_jamendo] shard {sh}: reused {n_per_shard} cached tracks", flush=True)
            continue

        url = f"https://cdn.freesound.org/mtg-jamendo/raw_30s/audio/raw_30s_audio-{sh}.tar"
        print(f"  [mtg_jamendo] streaming {n_per_shard} unmodified MP3s from shard {sh}...", flush=True)
        grabbed = 0
        with urllib.request.urlopen(url, timeout=60) as resp:
            with tarfile.open(fileobj=resp, mode="r|") as tf:
                for member in tf:
                    if not member.isfile() or not member.name.lower().endswith(".mp3"):
                        continue
                    fobj = tf.extractfile(member)
                    if fobj is None:
                        continue
                    data = fobj.read()
                    tid = Path(member.name).stem
                    dst = out_dir / f"sh{sh}_{tid}.mp3"
                    dst.write_bytes(data)
                    info = meta_map.get(tid, {})
                    rows.append({
                        "dataset": "mtg_jamendo",
                        "track_id": f"mtg_{tid}",
                        "path": str(dst),
                        "source_info": f"cdn_shard_{sh}/{member.name}",
                        "tags": info.get("tags", []),
                        "artist_id": info.get("artist_id"),
                    })
                    grabbed += 1
                    if grabbed >= n_per_shard:
                        break
        print(f"    -> shard {sh}: grabbed {grabbed} tracks", flush=True)
    return rows


def fetch_hf_parquet_samples(
    ds_name: str,
    repo_id: str,
    shard_files: list[str],
    audio_col: str,
    n_per_shard: int,
    *,
    filter_col: str | None = None,
    filter_val: Any = None,
    dedup_col: str | None = None,
    meta_cols: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Stream row group 0 of selected HF Parquet shards via HTTP Range and save raw unmodified audio bytes."""
    out_dir = SAMPLES_DIR / ds_name
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_cache = out_dir / "_fetch_meta.json"
    if meta_cache.exists():
        cached = json.loads(meta_cache.read_text())
        if len(cached) >= len(shard_files) * min(n_per_shard, 3) and all(Path(r["path"]).exists() for r in cached):
            print(f"  [{ds_name}] reused {len(cached)} cached tracks", flush=True)
            return cached

    rows: list[dict[str, Any]] = []
    seen_dedup: set[Any] = set()
    rng = random.Random(42)

    for si, fname in enumerate(shard_files):
        url = hf_hub_url(repo_id, fname, repo_type="dataset")
        print(f"  [{ds_name}] reading shard {si+1}/{len(shard_files)} ({Path(fname).name})...", flush=True)
        rf = HttpRangeFile(url)
        pf = pq.ParquetFile(rf)
        cols = [audio_col] + [c for c in (meta_cols or []) if c in pf.schema_arrow.names]
        if filter_col and filter_col not in cols and filter_col in pf.schema_arrow.names:
            cols.append(filter_col)
        if dedup_col and dedup_col not in cols and dedup_col in pf.schema_arrow.names:
            cols.append(dedup_col)

        # Read row group 0 only (avoids downloading full shard when >1 row group)
        tbl = pf.read_row_group(0, columns=cols)
        n_rows = tbl.num_rows
        idxs = list(range(n_rows))
        rng.shuffle(idxs)

        grabbed = 0
        for r_i in idxs:
            if filter_col is not None:
                val = tbl[filter_col][r_i].as_py()
                if val != filter_val:
                    continue
            if dedup_col is not None:
                dk = tbl[dedup_col][r_i].as_py()
                if dk in seen_dedup:
                    continue
                seen_dedup.add(dk)

            aud = tbl[audio_col][r_i].as_py()
            if not isinstance(aud, dict) or not aud.get("bytes"):
                continue
            raw = aud["bytes"]
            phint = aud.get("path") or ""
            ext = guess_ext(phint, raw)
            tid = f"{ds_name}_s{si:02d}_r{r_i:04d}"
            dst = out_dir / f"{tid}{ext}"
            dst.write_bytes(raw)

            rec: dict[str, Any] = {
                "dataset": ds_name,
                "track_id": tid,
                "path": str(dst),
                "source_info": phint or f"{Path(fname).name}#row{r_i}",
            }
            for mc in (meta_cols or []):
                if mc in tbl.column_names:
                    v = tbl[mc][r_i].as_py()
                    if isinstance(v, (str, int, float, bool, list)) or v is None:
                        key_out = f"meta_{mc}" if mc in ("path", "dataset", "track_id", "source_info") else mc
                        rec[key_out] = v
            rows.append(rec)
            grabbed += 1
            if grabbed >= n_per_shard:
                break
        print(f"    -> grabbed {grabbed} tracks (total {len(rows)})", flush=True)

    meta_cache.write_text(json.dumps(rows, indent=2))
    return rows


def fetch_jam_alt(n_target: int = 35) -> list[dict[str, Any]]:
    """Fetch evenly-spaced real vocal Jamendo MP3s from jamendolyrics/jam-alt subsets/*/audio/."""
    out_dir = SAMPLES_DIR / "jam_alt"
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_cache = out_dir / "_fetch_meta.json"
    if meta_cache.exists():
        cached = json.loads(meta_cache.read_text())
        if len(cached) >= n_target and all(Path(r["path"]).exists() and Path(r["path"]).stat().st_size > 10000 for r in cached):
            print(f"  [jam_alt] reused {len(cached)} cached tracks", flush=True)
            return cached

    api = HfApi()
    files: list[str] = []
    for lang in ("en", "es", "fr", "de"):
        try:
            fs = api.list_repo_tree("jamendolyrics/jam-alt", path_in_repo=f"subsets/{lang}/audio", repo_type="dataset")
            files.extend(f.path for f in fs if f.path.lower().endswith((".mp3", ".wav", ".flac", ".ogg")))
        except Exception:
            pass
    files = sorted(files)
    step = max(1, len(files) // n_target)
    chosen = files[::step][:n_target]
    print(f"  [jam_alt] downloading {len(chosen)}/{len(files)} full vocal Jamendo songs...", flush=True)

    def _dl(item: tuple[int, str]) -> dict[str, Any]:
        i, fpath = item
        url = hf_hub_url("jamendolyrics/jam-alt", fpath, repo_type="dataset")
        ext = Path(fpath).suffix.lower() or ".mp3"
        dst = out_dir / f"jamalt_{i:03d}{ext}"
        if not dst.exists() or dst.stat().st_size < 10000:
            urllib.request.urlretrieve(url, dst)
        return {
            "dataset": "jam_alt",
            "track_id": f"jamalt_{i:03d}",
            "path": str(dst),
            "source_info": fpath,
            "tags": ["vocal", "jamendo_lyrics"],
        }

    with ThreadPoolExecutor(max_workers=6) as ex:
        rows = list(ex.map(_dl, enumerate(chosen)))
    meta_cache.write_text(json.dumps(rows, indent=2))
    print(f"    -> downloaded {len(rows)} vocal Jamendo tracks", flush=True)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", type=str, default="all", help="Comma-separated dataset keys or 'all'")
    args = ap.parse_args()
    wanted = None if args.only == "all" else {x.strip() for x in args.only.split(",")}

    AUDIT_ROOT.mkdir(parents=True, exist_ok=True)
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    all_rows: list[dict[str, Any]] = []
    manifest_path = AUDIT_ROOT / "samples_manifest.jsonl"
    # If running --only subset, preserve existing entries from other datasets
    if wanted is not None and manifest_path.exists():
        for line in manifest_path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if r["dataset"] not in wanted:
                    all_rows.append(r)

    def want(k: str) -> bool:
        return wanted is None or k in wanted

    if want("studio_ref"):
        all_rows.extend(build_studio_ref(40))
    if want("suno_ref"):
        all_rows.extend(build_suno_ref(20))
    if want("mtg_jamendo"):
        all_rows.extend(fetch_mtg_jamendo_cdn(10, ("00", "25", "50", "75")))
    if want("jamendo_maxcaps"):
        all_rows.extend(fetch_hf_parquet_samples(
            "jamendo_maxcaps",
            "amaai-lab/JamendoMaxCaps",
            [
                "data/train-00000-of-02272.parquet",
                "data/train-00500-of-02272.parquet",
                "data/train-01100-of-02272.parquet",
                "data/train-01700-of-02272.parquet",
            ],
            audio_col="audio",
            n_per_shard=10,
        ))
    if want("jam_alt"):
        all_rows.extend(fetch_jam_alt(35))
    if want("song_describer"):
        all_rows.extend(fetch_hf_parquet_samples(
            "song_describer",
            "renumics/song-describer-dataset",
            [
                "data/train-00000-of-00008.parquet",
                "data/train-00003-of-00008.parquet",
                "data/train-00006-of-00008.parquet",
            ],
            audio_col="path",
            n_per_shard=10,
            dedup_col="track_id",
            meta_cols=["track_id", "artist_id", "is_valid_subset", "duration"],
        ))
    if want("fma_full"):
        all_rows.extend(fetch_hf_parquet_samples(
            "fma_full",
            "benjamin-paine/free-music-archive-full",
            [
                "data/train-00000-of-00972.parquet",
                "data/train-00250-of-00972.parquet",
                "data/train-00500-of-00972.parquet",
                "data/train-00750-of-00972.parquet",
            ],
            audio_col="audio",
            n_per_shard=10,
            meta_cols=["title", "artist", "genres", "tags", "listens", "instrumental", "allow_commercial_use"],
        ))
    if want("musdb18_hq"):
        # Each shard has ~13 rows (~2-3 mixtures among 5 stems/song, ~550MB/shard); 5 spread shards -> ~12-15 lossless WAV mixes
        musdb_shards = [f"data/train-{i:05d}-of-00041.parquet" for i in range(0, 40, 8)]
        all_rows.extend(fetch_hf_parquet_samples(
            "musdb18_hq",
            "danjacobellis/musdb18HQ",
            musdb_shards,
            audio_col="audio",
            n_per_shard=3,
            filter_col="instrument",
            filter_val="mixture",
            meta_cols=["path", "instrument"],
        ))

    with manifest_path.open("w") as f:
        for r in all_rows:
            f.write(json.dumps(r) + "\n")

    counts: dict[str, int] = {}
    for r in all_rows:
        counts[r["dataset"]] = counts.get(r["dataset"], 0) + 1
    print(f"\nManifest saved -> {manifest_path} ({len(all_rows)} tracks in {time.perf_counter()-t0:.1f}s): {counts}", flush=True)


if __name__ == "__main__":
    main()
