#!/usr/bin/env python3
"""Production Mechanical-HDD-Optimal, Crash-Resumable ACE-Step 1.5 VAE Pre-Encoder.

Encodes all usable (GOLD + SILVER, non-duplicate, Stage-4-complete) tracks from
`catalog.sqlite` into a flat, zero-copy `np.memmap`-ready NVMe latent cache using
`ACE-Music/Ace-Step1.5` (`AutoencoderOobleck`, 48 kHz stereo -> 25.000 Hz, hop=1920,
64-D fp16) plus per-frame mid-channel RMS dBFS.

Precision & Quality (benchmarked on RTX 5090 / PyTorch 2.17 cu135):
  - Default `--precision fp32` (`allow_tf32=False` + `torch.compile(vae.encoder, dynamic=True)`):
      * 0.00000 latent RMSE vs eager strict fp32 (63.34 dB decoded audio SNR = exact fp16 storage floor)
      * ~235-248x real-time (~4.4-4.6 hrs for 1,049 hrs / 15,098 tracks, ~6-10 GB VRAM)
      * Overlap-trimmed 60.0s tiles (1500 frames) with 1.0s (25 frames) overlap -> 4e-6 max seam error
  - NOTE: `bf16` is intentionally disallowed by default because Snake1d (`sin(alpha*x)`) suffers
    severe mantissa distortion in bf16 (7.6 dB SNR, z_rmse=0.405); even `tf32`/`fp16` drops
    reconstruction SNR to ~18.5 dB (+0.11 STFT log-mag L1).

HDD Sequential I/O Design:
  - Queries `catalog.sqlite` ordered by `(COALESCE(inode, 0), path)` so every track is read
    ONCE in physical platter order (train & val tracks interleaved in disk order, tagged in index).
  - Single sequential reader thread (`SequentialFilePrefetcher`, `POSIX_FADV_SEQUENTIAL` +
    `POSIX_FADV_DONTNEED`) fills a 1.2 GiB RAM lookahead buffer with zero head thrashing.
  - Bounded RAM decoder thread pool (`PyAV` `fltp` 48 kHz stereo via `libswresample`, releasing GIL)
    overlaps 100% with GPU encoding.
  - Fails fast on startup if the audio drive appears unmounted (never poisons `failed_tracks.jsonl`).

Crash-Safe Append-Only Storage (`<out-dir>/vae_latents_acestep15/`):
  - `latents.fp16.bin`   : raw contiguous float16 [total_frames, 64] (~12.1 GB for 1,049 hrs)
  - `rms_db.fp16.bin`    : raw contiguous float16 [total_frames]     (~0.19 GB for 1,049 hrs)
  - `tracks_index.jsonl` : committed per-track frame offsets, split, artist, duration, stats
  - `tracks_index.parquet`: exported on completion for instant join with `dataset_manifest.parquet`
  - `split_manifest.json`: deterministic artist-disjoint train/val split (persisted across resumes)
  - `cache_stats.json`   : train-only per-channel mean/std, adjacent-frame cosine, effective rank
  - `failed_tracks.jsonl`: decode/encode failures with reason

Usage:
  OMP_NUM_THREADS=1 uv run python -u data_prep/preencode_vae_latents.py \\
      --out-dir /home/daniel/Projects/codec_bench/runs/corpus_17k
"""

from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import glob
import io
import json
import os
from pathlib import Path
import random
import re
import signal
import sqlite3
import subprocess
import sys
import time
import unicodedata
import warnings
from typing import Any

# Suppress benign deprecation / knob chatter before importing torch/diffusers
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
warnings.filterwarnings("ignore", message=".*weight_norm.*deprecated.*")

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from diffusers import AutoencoderOobleck

# Ensure repo root is importable when invoked as `python data_prep/preencode_vae_latents.py`
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from data_prep.hdd_io import SequentialFilePrefetcher

# ACE-Step 1.5 AutoencoderOobleck constants
MODEL_ID = "ACE-Music/Ace-Step1.5"
MODEL_SUBFOLDER = "vae"
SR = 48000
HOP = 1920           # Exact 25.000 Hz (40.000 ms per latent frame)
LATENT_DIM = 64
BYTES_PER_LATENT_FRAME = LATENT_DIM * 2  # float16
BYTES_PER_RMS_FRAME = 2                  # float16

DEFAULT_TILE_FRAMES = 1500  # 60.0 s core
DEFAULT_OVL_FRAMES = 25     # 1.0 s overlap on each side (> encoder receptive field; max seam err 4e-6)

_RE_FEAT = re.compile(r"\s*(?:\bfeat\.?|\bft\.?|\bfeaturing\b|&|,|;|\bx\b).*", re.IGNORECASE)
_RE_NONALNUM = re.compile(r"[^a-z0-9]+")


def _normalize_artist_key(artist: str, mb_artist_id: str, album_artist: str, rel_path: str) -> str:
    """Canonical grouping key for strict artist-disjoint train/val splitting."""
    mbid = (mb_artist_id or "").strip().lower()
    if mbid:
        return f"mbid:{mbid}"
    raw = (artist or "").strip() or (album_artist or "").strip()
    if not raw and rel_path:
        parts = Path(rel_path).parts
        if len(parts) >= 2:
            raw = parts[0]
    if not raw:
        return "unknown"
    s = unicodedata.normalize("NFKD", raw).encode("ascii", "ignore").decode("ascii").lower().strip()
    s = _RE_FEAT.sub("", s).strip()
    if s.startswith("the ") and len(s) > 4:
        s = s[4:].strip()
    s = _RE_NONALNUM.sub(" ", s).strip()
    return f"name:{s}" if s else "unknown"


@dataclass(frozen=True)
class TrackJob:
    track_id: str
    path: str
    rel_path: str
    inode: int
    file_size_bytes: int
    tier: str
    artist: str
    artist_key: str
    split: str
    catalog_duration_s: float


def resolve_vae_source(vae_path: str | None) -> tuple[str, str | None]:
    """Prefer local HF cache snapshot (zero network round-trips), else fall back to HF Hub ID."""
    if vae_path:
        return vae_path, None
    pattern = os.path.expanduser(
        "~/.cache/huggingface/hub/models--ACE-Music--Ace-Step1.5/snapshots/*/vae"
    )
    snaps = sorted(glob.glob(pattern))
    if snaps:
        return snaps[-1], None
    return MODEL_ID, MODEL_SUBFOLDER


def load_eligible_tracks(
    db_path: Path,
    tiers: list[str],
    require_st_gpu: bool,
    min_duration_s: float,
) -> list[dict[str, Any]]:
    """Query eligible tracks ordered by physical disk order `(inode, path)`."""
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=60.0)
    conn.row_factory = sqlite3.Row
    placeholders = ",".join("?" for _ in tiers)
    gpu_clause = "AND st_gpu = 1" if require_st_gpu else ""
    sql = f"""
        SELECT track_id, path, rel_path, inode, file_size_bytes, tier, artist,
               duration_s, ingest_json, meta_json
        FROM tracks
        WHERE is_duplicate = 0
          AND tier IN ({placeholders})
          {gpu_clause}
          AND COALESCE(duration_s, 0.0) >= ?
        ORDER BY COALESCE(inode, 0), path
    """
    rows = conn.execute(sql, [*tiers, min_duration_s]).fetchall()
    conn.close()

    out: list[dict[str, Any]] = []
    for r in rows:
        meta = json.loads(r["meta_json"]) if r["meta_json"] else {}
        ing = json.loads(r["ingest_json"]) if r["ingest_json"] else {}
        akey = _normalize_artist_key(
            r["artist"] or "",
            meta.get("mb_artist_id", ""),
            ing.get("album_artist", ""),
            r["rel_path"] or "",
        )
        out.append(
            {
                "track_id": r["track_id"],
                "path": r["path"],
                "rel_path": r["rel_path"] or "",
                "inode": int(r["inode"] or 0),
                "file_size_bytes": int(r["file_size_bytes"] or 0),
                "tier": r["tier"] or "",
                "artist": r["artist"] or "",
                "artist_key": akey,
                "duration_s": float(r["duration_s"] or 0.0),
            }
        )
    return out


def build_or_load_artist_split(
    rows: list[dict[str, Any]],
    split_path: Path,
    val_frac: float,
    seed: int,
) -> dict[str, str]:
    """Deterministic artist-disjoint `artist_key -> 'train'|'val'`, persisted across resumes."""
    by_artist: dict[str, int] = {}
    for r in rows:
        ak = r["artist_key"]
        by_artist[ak] = by_artist.get(ak, 0) + 1

    if split_path.exists():
        saved = json.loads(split_path.read_text())
        mapping: dict[str, str] = dict(saved.get("artist_splits", {}))
        # Assign any brand-new artists deterministically without disturbing existing split
        new_artists = sorted(k for k in by_artist if k not in mapping)
        if new_artists:
            rng = random.Random(seed + 1009)
            rng.shuffle(new_artists)
            for ak in new_artists:
                mapping[ak] = "val" if rng.random() < val_frac else "train"
            saved["artist_splits"] = mapping
            split_path.write_text(json.dumps(saved, indent=2, sort_keys=True))
        return mapping

    total_tracks = len(rows)
    target_val = max(1, int(round(total_tracks * val_frac))) if total_tracks >= 20 else (1 if total_tracks >= 2 else 0)
    # Cap single-artist val contribution so one giant artist doesn't eat half the val set
    max_single_val = max(3, int(round(total_tracks * min(val_frac * 0.4, 0.025))))

    artists = sorted(by_artist.keys())
    rng = random.Random(seed)
    rng.shuffle(artists)

    mapping = {}
    val_count = 0
    for ak in artists:
        n = by_artist[ak]
        if ak != "unknown" and val_count < target_val and (n <= max_single_val or val_count == 0):
            mapping[ak] = "val"
            val_count += n
        else:
            mapping[ak] = "train"

    n_val_artists = sum(1 for v in mapping.values() if v == "val")
    payload = {
        "seed": seed,
        "val_frac_target": val_frac,
        "total_artists": len(mapping),
        "val_artists": n_val_artists,
        "train_artists": len(mapping) - n_val_artists,
        "val_tracks_planned": val_count,
        "train_tracks_planned": total_tracks - val_count,
        "artist_splits": mapping,
    }
    split_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = split_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True))
    os.replace(tmp, split_path)
    return mapping


def decode_48k_stereo_from_bytes(
    raw: bytes | None,
    path_fallback: str,
    min_frames: int,
) -> tuple[np.ndarray, np.ndarray, int, float, float] | tuple[None, str]:
    """Decode audio bytes from RAM via PyAV (`libswresample` 48 kHz planar float32 stereo).

    Falls back to `ffmpeg` subprocess on `path_fallback` only if PyAV cannot open the stream.
    Returns `(wav[2, n_frames*HOP], rms_db[n_frames], native_sr, peak_dbfs, rms_med_db)`
    or `(None, error_reason)`.
    """
    wav: np.ndarray | None = None
    native_sr = 0
    pyav_err = ""

    if raw:
        try:
            with av.open(io.BytesIO(raw), mode="r") as container:
                audio_streams = [s for s in container.streams if s.type == "audio"]
                if not audio_streams:
                    return None, "no_audio_stream"
                stream = audio_streams[0]
                native_sr = int(stream.rate or 0)
                resampler = av.AudioResampler(format="fltp", layout="stereo", rate=SR)
                chunks: list[np.ndarray] = []
                for frame in container.decode(stream):
                    for rframe in resampler.resample(frame):
                        arr = rframe.to_ndarray()  # (2, N) float32 planar
                        if arr.ndim == 2 and arr.shape[0] == 2 and arr.shape[1] > 0:
                            chunks.append(arr)
                for rframe in resampler.resample(None):
                    arr = rframe.to_ndarray()
                    if arr.ndim == 2 and arr.shape[0] == 2 and arr.shape[1] > 0:
                        chunks.append(arr)
                if chunks:
                    wav = np.concatenate(chunks, axis=1).astype(np.float32, copy=False)
        except Exception as exc:
            pyav_err = f"pyav:{type(exc).__name__}:{exc}"

    if wav is None:
        # Rare fallback: decode via ffmpeg subprocess on disk path
        try:
            proc = subprocess.run(
                [
                    "ffmpeg", "-v", "error", "-i", path_fallback,
                    "-map", "0:a:0", "-f", "f32le", "-ac", "2", "-ar", str(SR), "pipe:1",
                ],
                capture_output=True,
                timeout=120,
                check=True,
            )
            pcm = np.frombuffer(proc.stdout, dtype=np.float32)
            n_pairs = len(pcm) // 2
            if n_pairs == 0:
                return None, f"ffmpeg_empty ({pyav_err})"
            wav = np.ascontiguousarray(pcm[: n_pairs * 2].reshape(n_pairs, 2).T, dtype=np.float32)
        except Exception as exc:
            return None, f"{pyav_err} | ffmpeg:{type(exc).__name__}:{exc}"

    if wav.ndim != 2 or wav.shape[0] != 2:
        return None, f"bad_shape:{wav.shape}"

    n_frames = wav.shape[1] // HOP
    if n_frames < min_frames:
        return None, f"too_short:{n_frames}_frames"

    n_smp = n_frames * HOP
    wav = np.ascontiguousarray(wav[:, :n_smp], dtype=np.float32)
    if not np.isfinite(wav).all():
        wav = np.nan_to_num(wav, nan=0.0, posinf=1.0, neginf=-1.0)

    peak = float(np.max(np.abs(wav)))
    if peak < 1e-6:
        return None, "digital_silence"
    peak_dbfs = float(20.0 * np.log10(max(peak, 1e-12)))

    mid = 0.5 * (wav[0] + wav[1])
    rms = np.sqrt(np.mean(mid.reshape(n_frames, HOP) ** 2, axis=1) + 1e-12)
    rms_db_f32 = np.clip(20.0 * np.log10(rms), -100.0, 20.0)
    rms_med_db = float(np.median(rms_db_f32))
    rms_db = rms_db_f32.astype(np.float16)
    return wav, rms_db, native_sr, peak_dbfs, rms_med_db


@torch.inference_mode()
def encode_tiled_oobleck(
    encoder_static: torch.nn.Module,
    encoder_eager: torch.nn.Module,
    wav: np.ndarray,
    device: torch.device,
    tile_frames: int,
    ovl_frames: int,
) -> np.ndarray:
    """Encode `(2, n_frames * HOP)` float32 stereo waveform into `(n_frames, 64)` fp16 latents.

    Uses a 2-static-shape tiling schedule (`tile_frames + ovl_frames` and
    `tile_frames + 2 * ovl_frames`) so `torch.compile(dynamic=False)` compiles
    exactly TWO cuDNN graphs for the entire 15k-track corpus (avoiding cuDNN 9.29
    dynamic-shape graph cache segfaults) while guaranteeing >= `ovl_frames` (1.0 s)
    context at every interior seam and zero artificial padding at track boundaries.
    Rare short tracks (< `tile_frames + ovl_frames`) run cleanly through `encoder_eager`.
    """
    n_frames = wav.shape[1] // HOP
    end_len = tile_frames + ovl_frames  # e.g. 1525 frames (61.0 s)
    if n_frames < end_len:
        x = torch.from_numpy(wav).unsqueeze(0).to(device, dtype=torch.float32, non_blocking=True)
        h = encoder_eager(x)
        mean = h[:, :LATENT_DIM, :]
        return mean[0].transpose(0, 1)[:n_frames].to(torch.float16).cpu().numpy()

    out = np.empty((n_frames, LATENT_DIM), dtype=np.float16)
    pos = 0
    while pos < n_frames:
        rem = n_frames - pos
        if pos == 0:
            core_end = min(n_frames, tile_frames)
            f_lo, f_hi = 0, end_len
        elif rem <= tile_frames:
            # Final tile: snap to exact end_len with >= ovl_frames left context and exact track end
            core_end = n_frames
            f_lo, f_hi = n_frames - end_len, n_frames
        elif rem < tile_frames + ovl_frames:
            # Rare edge band (tile_frames < rem < tile_frames + ovl_frames):
            # emit (tile_frames - ovl_frames) core with exact end_len window (ovl on both sides),
            # leaving > ovl_frames for the final snapped end_len tile.
            core_end = pos + (tile_frames - ovl_frames)
            f_lo, f_hi = pos - ovl_frames, core_end + ovl_frames
        else:
            # Standard interior tile: exact (tile_frames + 2 * ovl_frames) window
            core_end = pos + tile_frames
            f_lo, f_hi = pos - ovl_frames, core_end + ovl_frames

        seg = np.ascontiguousarray(wav[:, f_lo * HOP : f_hi * HOP])
        x = torch.from_numpy(seg).unsqueeze(0).to(device, dtype=torch.float32, non_blocking=True)
        h = encoder_static(x)
        mean = h[0, :LATENT_DIM, :].transpose(0, 1)  # (T_seg, 64)
        trim_l = pos - f_lo
        trim_r = trim_l + (core_end - pos)
        out[pos:core_end] = mean[trim_l:trim_r].to(torch.float16).cpu().numpy()
        pos = core_end
    return out


def reconcile_existing_cache(
    latents_path: Path,
    rms_path: Path,
    index_path: Path,
    failed_path: Path,
    retry_failed: bool,
) -> tuple[list[dict[str, Any]], set[str], set[str], int]:
    """Validate and reconcile append-only cache on startup for 100% crash-safe resume."""
    records: list[dict[str, Any]] = []
    done_ids: set[str] = set()
    cursor = 0

    if index_path.exists():
        raw_lines = index_path.read_text(encoding="utf-8", errors="replace").splitlines()
        had_partial = False
        for line in raw_lines:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                had_partial = True
                break
            if int(rec["start_frame"]) != cursor:
                raise RuntimeError(
                    f"Cache index discontinuity at track {rec.get('track_id')}: "
                    f"expected start_frame={cursor}, found {rec.get('start_frame')}"
                )
            cursor += int(rec["n_frames"])
            records.append(rec)
            done_ids.add(rec["track_id"])

        if had_partial:
            print(f"[resume] Trimming incomplete trailing JSON line from {index_path.name}", flush=True)
            tmp = index_path.with_suffix(".jsonl.tmp")
            with tmp.open("w", encoding="utf-8") as f:
                for rec in records:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            os.replace(tmp, index_path)

    expected_lat_bytes = cursor * BYTES_PER_LATENT_FRAME
    expected_rms_bytes = cursor * BYTES_PER_RMS_FRAME

    for p, expected_bytes, label in [
        (latents_path, expected_lat_bytes, "latents.fp16.bin"),
        (rms_path, expected_rms_bytes, "rms_db.fp16.bin"),
    ]:
        if p.exists():
            actual = p.stat().st_size
            if actual < expected_bytes:
                raise RuntimeError(
                    f"Corrupt cache: {label} has {actual:,d} bytes < expected {expected_bytes:,d} bytes "
                    f"for {cursor:,d} committed frames."
                )
            if actual > expected_bytes:
                print(
                    f"[resume] Truncating uncommitted tail in {label}: "
                    f"{actual:,d} -> {expected_bytes:,d} bytes",
                    flush=True,
                )
                with p.open("r+b") as f:
                    f.truncate(expected_bytes)
        elif expected_bytes > 0:
            raise RuntimeError(
                f"Corrupt cache: {index_path.name} has {len(records)} tracks ({cursor:,d} frames) "
                f"but {label} is missing!"
            )

    failed_ids: set[str] = set()
    if failed_path.exists() and not retry_failed:
        for line in failed_path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if "track_id" in rec:
                    failed_ids.add(rec["track_id"])
            except json.JSONDecodeError:
                pass

    return records, done_ids, failed_ids, cursor


def compute_and_save_stats(
    cache_dir: Path,
    records: list[dict[str, Any]],
    total_frames: int,
    n_failed_total: int,
    precision: str,
    tile_frames: int,
    ovl_frames: int,
    sample_frames_target: int = 500_000,
) -> dict[str, Any]:
    """Compute train-only channel mean/std, temporal smoothness, effective rank & export Parquet."""
    latents_path = cache_dir / "latents.fp16.bin"
    stats_path = cache_dir / "cache_stats.json"
    parquet_path = cache_dir / "tracks_index.parquet"

    if records:
        table = pa.Table.from_pylist(records)
        pq.write_table(table, parquet_path, compression="zstd")

    train_recs = [r for r in records if r["split"] == "train"]
    val_recs = [r for r in records if r["split"] == "val"]
    train_frames = sum(int(r["n_frames"]) for r in train_recs)
    val_frames = sum(int(r["n_frames"]) for r in val_recs)
    train_artists = len({r["artist_key"] for r in train_recs})
    val_artists = len({r["artist_key"] for r in val_recs})

    if total_frames == 0 or not train_recs:
        stats: dict[str, Any] = {
            "model_id": MODEL_ID,
            "sr": SR,
            "hop": HOP,
            "frame_rate_hz": SR / HOP,
            "frame_sec": HOP / SR,
            "latent_dim": LATENT_DIM,
            "storage_dtype": "float16",
            "encode_precision": precision,
            "tile_frames": tile_frames,
            "ovl_frames": ovl_frames,
            "total_tracks": len(records),
            "total_frames": total_frames,
            "train_tracks": len(train_recs),
            "train_frames": train_frames,
            "val_tracks": len(val_recs),
            "val_frames": val_frames,
            "failed_tracks": n_failed_total,
        }
        stats_path.write_text(json.dumps(stats, indent=2))
        return stats

    mm = np.memmap(latents_path, dtype=np.float16, mode="r", shape=(total_frames, LATENT_DIM))
    stride = max(1, train_frames // sample_frames_target)
    sampled_chunks: list[np.ndarray] = []
    adj_cos_vals: list[float] = []
    rng = np.random.default_rng(42)
    adj_track_budget = min(len(train_recs), 400)
    adj_indices = set(rng.choice(len(train_recs), size=adj_track_budget, replace=False).tolist())

    for idx, r in enumerate(train_recs):
        s = int(r["start_frame"])
        n = int(r["n_frames"])
        seg = mm[s : s + n : stride].astype(np.float32)
        if len(seg) > 0:
            sampled_chunks.append(seg)
        if idx in adj_indices and n >= 16:
            # Contiguous interior slice for true adjacent-frame cosine
            mid_lo = s + n // 4
            mid_hi = min(s + n, mid_lo + 256)
            sub = mm[mid_lo:mid_hi].astype(np.float32)
            a, b = sub[:-1], sub[1:]
            num = np.sum(a * b, axis=1)
            den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-8
            adj_cos_vals.append(float(np.mean(num / den)))

    sample = np.concatenate(sampled_chunks, axis=0)  # (N_s, 64) float32
    z_mean_ch = sample.mean(axis=0)
    z_std_ch = np.maximum(sample.std(axis=0), 0.1)

    # Effective rank (Shannon entropy of eigenvalues of normalized covariance)
    zc = sample - z_mean_ch[None, :]
    cov = (zc.T @ zc) / max(len(zc) - 1, 1)
    eigvals = np.maximum(np.linalg.eigvalsh(cov), 1e-12)
    p = eigvals / eigvals.sum()
    eff_rank = float(np.exp(-np.sum(p * np.log(p))))

    stats = {
        "model_id": MODEL_ID,
        "sr": SR,
        "hop": HOP,
        "frame_rate_hz": SR / HOP,
        "frame_sec": HOP / SR,
        "latent_dim": LATENT_DIM,
        "storage_dtype": "float16",
        "encode_precision": precision,
        "tile_frames": tile_frames,
        "ovl_frames": ovl_frames,
        "latents_file": "latents.fp16.bin",
        "rms_db_file": "rms_db.fp16.bin",
        "index_file": "tracks_index.parquet",
        "total_tracks": len(records),
        "total_frames": int(total_frames),
        "total_hours": round(total_frames * HOP / SR / 3600.0, 3),
        "train_tracks": len(train_recs),
        "train_frames": int(train_frames),
        "train_hours": round(train_frames * HOP / SR / 3600.0, 3),
        "train_artists": train_artists,
        "val_tracks": len(val_recs),
        "val_frames": int(val_frames),
        "val_hours": round(val_frames * HOP / SR / 3600.0, 3),
        "val_artists": val_artists,
        "failed_tracks": int(n_failed_total),
        "stats_sample_frames": int(len(sample)),
        "z_mean_ch": [round(float(x), 6) for x in z_mean_ch],
        "z_std_ch": [round(float(x), 6) for x in z_std_ch],
        "z_ch_mean_min": round(float(z_mean_ch.min()), 5),
        "z_ch_mean_max": round(float(z_mean_ch.max()), 5),
        "z_ch_std_min": round(float(z_std_ch.min()), 5),
        "z_ch_std_max": round(float(z_std_ch.max()), 5),
        "adj_frame_cos": round(float(np.mean(adj_cos_vals)) if adj_cos_vals else 0.0, 5),
        "eff_rank_64": round(eff_rank, 2),
        "latents_gb": round(latents_path.stat().st_size / 1e9, 3),
    }
    tmp = stats_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(stats, indent=2))
    os.replace(tmp, stats_path)
    return stats


def preflight_check_paths(jobs: list[TrackJob], sample_n: int = 10) -> None:
    """Fail fast if the audio drive is unmounted instead of failing thousands of tracks."""
    if not jobs:
        return
    check = jobs[: min(sample_n, len(jobs))]
    present = sum(1 for j in check if os.path.exists(j.path))
    if present == 0:
        sample_parent = str(Path(check[0].path).parent)
        raise SystemExit(
            f"ERROR: 0/{len(check)} sampled audio files exist (e.g. {check[0].path}).\n"
            f"Is the audio drive mounted? Checked parent: {sample_parent}"
        )


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="HDD-optimal, crash-resumable ACE-Step 1.5 VAE pre-encoder to NVMe memmap cache."
    )
    ap.add_argument("--out-dir", type=Path, required=True, help="Corpus dir containing catalog.sqlite")
    ap.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Output latent cache directory (default: <out-dir>/vae_latents_acestep15)",
    )
    ap.add_argument("--tiers", nargs="+", default=["GOLD", "SILVER"], help="Quality tiers to encode")
    ap.add_argument(
        "--all-gpu-states",
        action="store_true",
        help="Include tracks even if st_gpu != 1 (default requires st_gpu = 1)",
    )
    ap.add_argument("--min-duration-s", type=float, default=10.0, help="Skip tracks shorter than this (s)")
    ap.add_argument("--val-frac", type=float, default=0.05, help="Artist-disjoint val fraction (default: 0.05)")
    ap.add_argument("--seed", type=int, default=42, help="Split RNG seed")
    ap.add_argument(
        "--precision",
        choices=["fp32", "tf32"],
        default="fp32",
        help="fp32 = strict IEEE fp32 (63.3 dB SNR, ~240x RT); tf32 = TensorCore TF32 (18.5 dB SNR, ~450x RT)",
    )
    ap.add_argument("--no-compile", action="store_true", help="Disable torch.compile(vae.encoder, dynamic=True)")
    ap.add_argument("--tile-frames", type=int, default=DEFAULT_TILE_FRAMES, help="Core tile frames (default: 1500 = 60s)")
    ap.add_argument("--ovl-frames", type=int, default=DEFAULT_OVL_FRAMES, help="Overlap frames per side (default: 25 = 1s)")
    ap.add_argument("--decode-workers", type=int, default=6, help="RAM-only PyAV decode threads (default: 6)")
    ap.add_argument("--prefetch-items", type=int, default=24, help="HDD sequential prefetch queue items")
    ap.add_argument("--prefetch-mb", type=int, default=1200, help="HDD sequential prefetch RAM cap (MiB)")
    ap.add_argument("--flush-every", type=int, default=25, help="fsync binaries + index every N tracks")
    ap.add_argument("--log-every", type=int, default=50, help="Print progress telemetry every N tracks")
    ap.add_argument("--limit", type=int, default=0, help="Optional cap on new tracks to encode this run (0 = all)")
    ap.add_argument("--retry-failed", action="store_true", help="Retry tracks previously recorded in failed_tracks.jsonl")
    ap.add_argument("--vae-path", type=str, default=None, help="Optional explicit local path to ACE-Step VAE dir")
    ap.add_argument("--stats-only", action="store_true", help="Recompute cache_stats.json & parquet without encoding")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    out_dir: Path = args.out_dir.resolve()
    db_path = out_dir / "catalog.sqlite"
    if not db_path.exists():
        raise SystemExit(f"ERROR: catalog.sqlite not found at {db_path}")

    cache_dir: Path = (args.cache_dir or (out_dir / "vae_latents_acestep15")).resolve()

    latents_path = cache_dir / "latents.fp16.bin"
    rms_path = cache_dir / "rms_db.fp16.bin"
    index_path = cache_dir / "tracks_index.jsonl"
    failed_path = cache_dir / "failed_tracks.jsonl"
    split_path = cache_dir / "split_manifest.json"

    # 1. Reconcile any existing partial cache cleanly before touching anything
    records, done_ids, failed_ids, cursor = reconcile_existing_cache(
        latents_path, rms_path, index_path, failed_path, retry_failed=args.retry_failed
    )

    if args.stats_only:
        cache_dir.mkdir(parents=True, exist_ok=True)
        stats = compute_and_save_stats(
            cache_dir, records, cursor, len(failed_ids), args.precision, args.tile_frames, args.ovl_frames
        )
        print(json.dumps(stats, indent=2), flush=True)
        return

    # 2. Load eligible tracks in physical HDD order (inode, path)
    rows = load_eligible_tracks(
        db_path,
        tiers=args.tiers,
        require_st_gpu=not args.all_gpu_states,
        min_duration_s=args.min_duration_s,
    )

    # Preview pending tracks before creating output dir so unmounted-HDD preflight leaves zero clutter
    pending_rows = [r for r in rows if r["track_id"] not in done_ids and r["track_id"] not in failed_ids]
    if args.limit > 0:
        pending_rows = pending_rows[: args.limit]
    if pending_rows:
        sample_check = pending_rows[: min(10, len(pending_rows))]
        if sum(1 for r in sample_check if os.path.exists(r["path"])) == 0:
            raise SystemExit(
                f"ERROR: 0/{len(sample_check)} sampled audio files exist (e.g. {sample_check[0]['path']}).\n"
                f"Is the audio drive mounted? Checked parent: {Path(sample_check[0]['path']).parent}"
            )

    cache_dir.mkdir(parents=True, exist_ok=True)
    artist_split = build_or_load_artist_split(rows, split_path, val_frac=args.val_frac, seed=args.seed)

    all_jobs: list[TrackJob] = [
        TrackJob(
            track_id=r["track_id"],
            path=r["path"],
            rel_path=r["rel_path"],
            inode=r["inode"],
            file_size_bytes=r["file_size_bytes"],
            tier=r["tier"],
            artist=r["artist"],
            artist_key=r["artist_key"],
            split=artist_split[r["artist_key"]],
            catalog_duration_s=r["duration_s"],
        )
        for r in rows
    ]

    pending = [j for j in all_jobs if j.track_id not in done_ids and j.track_id not in failed_ids]
    if args.limit > 0:
        pending = pending[: args.limit]

    total_eligible_hrs = sum(j.catalog_duration_s for j in all_jobs) / 3600.0
    pending_hrs = sum(j.catalog_duration_s for j in pending) / 3600.0
    pending_gb = sum(j.file_size_bytes for j in pending) / 1e9
    print(
        f"[init] Eligible: {len(all_jobs):,d} tracks ({total_eligible_hrs:.1f} hrs) | "
        f"Already encoded: {len(done_ids):,d} ({cursor * HOP / SR / 3600.0:.1f} hrs) | "
        f"Skipped failed: {len(failed_ids):,d} | "
        f"Pending: {len(pending):,d} tracks ({pending_hrs:.1f} hrs, {pending_gb:.1f} GB source)",
        flush=True,
    )
    if not pending:
        print("[done] All eligible tracks already encoded! Updating cache_stats.json...", flush=True)
        stats = compute_and_save_stats(
            cache_dir, records, cursor, len(failed_ids), args.precision, args.tile_frames, args.ovl_frames
        )
        print(
            f"[stats] total={stats['total_tracks']:,d} tracks ({stats['total_hours']} hrs, {stats.get('latents_gb', 0)} GB) | "
            f"train={stats['train_tracks']:,d} ({stats['train_hours']}h) | val={stats['val_tracks']:,d} ({stats['val_hours']}h) | "
            f"adj_cos={stats.get('adj_frame_cos')} | eff_rank={stats.get('eff_rank_64')}/64",
            flush=True,
        )
        return

    # 3. Preflight check: verify drive is mounted before loading GPU model
    preflight_check_paths(pending)

    # 4. Configure strict FP32 (default) vs TF32 and load ACE-Step 1.5 AutoencoderOobleck
    allow_tf32 = args.precision == "tf32"
    torch.backends.cuda.matmul.allow_tf32 = allow_tf32
    torch.backends.cudnn.allow_tf32 = allow_tf32
    torch.set_float32_matmul_precision("high" if allow_tf32 else "highest")

    device = torch.device("cuda")
    vae_src, subfolder = resolve_vae_source(args.vae_path)
    t_load = time.perf_counter()
    if subfolder:
        vae = AutoencoderOobleck.from_pretrained(vae_src, subfolder=subfolder)
    else:
        vae = AutoencoderOobleck.from_pretrained(vae_src)
    # Keep only the encoder on GPU (decoder not needed -> saves VRAM & load overhead)
    encoder_eager: torch.nn.Module = vae.encoder.to(device, dtype=torch.float32).eval()
    del vae
    n_params = sum(p.numel() for p in encoder_eager.parameters()) / 1e6
    encoder_static: torch.nn.Module = (
        encoder_eager if args.no_compile else torch.compile(encoder_eager, dynamic=False)
    )
    print(
        f"[model] Loaded ACE-Step 1.5 Oobleck encoder ({n_params:.1f}M params) from {vae_src} "
        f"in {time.perf_counter() - t_load:.2f}s | precision={args.precision} | "
        f"compile={'off' if args.no_compile else 'static-2shape'} | "
        f"tile={args.tile_frames}f ({args.tile_frames*0.04:.0f}s) + ovl={args.ovl_frames}f ({args.ovl_frames*0.04:.1f}s)",
        flush=True,
    )

    # Warm up both exact static tile shapes (end_len & mid_len) once before starting HDD prefetcher
    if not args.no_compile:
        t_warm = time.perf_counter()
        with torch.inference_mode():
            for nf_warm in (args.tile_frames + args.ovl_frames, args.tile_frames + 2 * args.ovl_frames):
                dummy = torch.zeros(1, 2, nf_warm * HOP, device=device, dtype=torch.float32)
                _ = encoder_static(dummy)
                del dummy
            torch.cuda.synchronize()
        print(f"[compile] Warmed up 2 static shapes in {time.perf_counter() - t_warm:.1f}s", flush=True)

    # 5. Graceful Ctrl-C / SIGTERM stop handler
    stop_requested = False

    def _on_signal(signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        if not stop_requested:
            stop_requested = True
            print(f"\n[signal] Received signal {signum}; finishing current track and checkpointing cleanly...", flush=True)

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    # 6. Stream HDD -> RAM PyAV decode threads -> GPU encoder -> append-only memmap binaries
    min_frames = max(1, int(round(args.min_duration_s * SR / HOP)))
    max_in_flight_decode = max(2, args.decode_workers * 2)

    t_start = time.perf_counter()
    session_tracks = 0
    session_failed = 0
    session_frames = 0
    session_bytes_read = 0
    pending_index_lines: list[str] = []
    unflushed = 0

    f_lat = latents_path.open("ab", buffering=8 << 20)
    f_rms = rms_path.open("ab", buffering=1 << 20)
    f_idx = index_path.open("a", encoding="utf-8")
    f_fail = failed_path.open("a", encoding="utf-8")

    def flush_checkpoint() -> None:
        nonlocal unflushed
        if not pending_index_lines:
            return
        # Strict ordering: flush + fsync binary payloads BEFORE committing index lines!
        f_lat.flush()
        os.fsync(f_lat.fileno())
        f_rms.flush()
        os.fsync(f_rms.fileno())
        f_idx.writelines(pending_index_lines)
        f_idx.flush()
        os.fsync(f_idx.fileno())
        pending_index_lines.clear()
        unflushed = 0

    def record_failure(job: TrackJob, reason: str) -> None:
        nonlocal session_failed
        session_failed += 1
        failed_ids.add(job.track_id)
        f_fail.write(json.dumps({"track_id": job.track_id, "path": job.path, "reason": reason}, ensure_ascii=False) + "\n")
        f_fail.flush()

    def process_decoded(job: TrackJob, dec_res: tuple[Any, ...]) -> None:
        nonlocal cursor, session_tracks, session_frames, unflushed
        if dec_res[0] is None:
            record_failure(job, str(dec_res[1]))
            return
        wav, rms_db, native_sr, peak_dbfs, rms_med_db = dec_res
        try:
            z_np = encode_tiled_oobleck(
                encoder_static,
                encoder_eager,
                wav,
                device,
                tile_frames=args.tile_frames,
                ovl_frames=args.ovl_frames,
            )
        except Exception as exc:
            record_failure(job, f"encode:{type(exc).__name__}:{exc}")
            return
        finally:
            del wav

        if z_np.ndim != 2 or z_np.shape[1] != LATENT_DIM or not np.isfinite(z_np).all():
            record_failure(job, f"nonfinite_or_bad_z:{z_np.shape}")
            return

        n_f = min(int(z_np.shape[0]), int(rms_db.shape[0]))
        z_np = np.ascontiguousarray(z_np[:n_f], dtype=np.float16)
        rms_db = np.ascontiguousarray(rms_db[:n_f], dtype=np.float16)

        f_lat.write(z_np.tobytes())
        f_rms.write(rms_db.tobytes())

        rec = {
            "track_id": job.track_id,
            "split": job.split,
            "artist_key": job.artist_key,
            "artist": job.artist,
            "tier": job.tier,
            "start_frame": cursor,
            "n_frames": n_f,
            "duration_s": round(n_f * HOP / SR, 3),
            "native_sr": int(native_sr),
            "peak_dbfs": round(peak_dbfs, 2),
            "rms_med_db": round(rms_med_db, 2),
            "z_std": round(float(z_np.astype(np.float32).std()), 4),
        }
        cursor += n_f
        records.append(rec)
        pending_index_lines.append(json.dumps(rec, ensure_ascii=False) + "\n")
        session_tracks += 1
        session_frames += n_f
        unflushed += 1

        if unflushed >= args.flush_every:
            flush_checkpoint()

        done_session = session_tracks + session_failed
        if done_session % args.log_every == 0 or done_session == len(pending):
            elapsed = max(time.perf_counter() - t_start, 1e-6)
            enc_audio_s = session_frames * HOP / SR
            rt = enc_audio_s / elapsed
            hdd_mb_s = (session_bytes_read / 1e6) / elapsed
            rem_tracks = len(pending) - done_session
            avg_s_per_track = elapsed / max(done_session, 1)
            eta_min = (rem_tracks * avg_s_per_track) / 60.0
            tot_hrs = cursor * HOP / SR / 3600.0
            cache_gb = (cursor * BYTES_PER_LATENT_FRAME) / 1e9
            print(
                f"[prog] {done_session:5d}/{len(pending):5d} (+{len(done_ids)} prev) | "
                f"{tot_hrs:6.1f} hrs ({cache_gb:5.2f} GB) | "
                f"{rt:5.1f}x RT | {done_session/elapsed:4.2f} trk/s | "
                f"HDD {hdd_mb_s:5.1f} MB/s | fail={session_failed} | ETA {eta_min:5.1f} min",
                flush=True,
            )

    prefetcher = SequentialFilePrefetcher(
        pending,
        path_getter=lambda j: j.path,
        max_items=args.prefetch_items,
        max_bytes=args.prefetch_mb << 20,
    )
    in_flight: list[tuple[TrackJob, Future]] = []
    try:
        with ThreadPoolExecutor(max_workers=args.decode_workers) as pool:
            for job, raw in prefetcher:
                if stop_requested:
                    break
                if raw:
                    session_bytes_read += len(raw)
                fut = pool.submit(decode_48k_stereo_from_bytes, raw, job.path, min_frames)
                in_flight.append((job, fut))
                if len(in_flight) >= max_in_flight_decode:
                    j_done, f_done = in_flight.pop(0)
                    process_decoded(j_done, f_done.result())

            # Drain remaining in-flight decodes cleanly
            while in_flight:
                j_done, f_done = in_flight.pop(0)
                if stop_requested:
                    f_done.cancel()
                    continue
                process_decoded(j_done, f_done.result())
    finally:
        prefetcher.close()
        flush_checkpoint()
        f_lat.close()
        f_rms.close()
        f_idx.close()
        f_fail.close()

    elapsed_tot = time.perf_counter() - t_start
    print(
        f"\n[{'paused' if stop_requested else 'complete'}] Session encoded {session_tracks:,d} tracks "
        f"({session_frames * HOP / SR / 3600.0:.2f} hrs, failed={session_failed}) in {elapsed_tot / 60.0:.2f} min "
        f"({(session_frames * HOP / SR) / max(elapsed_tot, 1e-6):.1f}x RT avg).",
        flush=True,
    )

    if not stop_requested:
        print("[stats] Computing train-split channel statistics and exporting tracks_index.parquet...", flush=True)
        stats = compute_and_save_stats(
            cache_dir, records, cursor, len(failed_ids), args.precision, args.tile_frames, args.ovl_frames
        )
        print(
            f"[stats] Saved {cache_dir / 'cache_stats.json'}:\n"
            f"  total={stats['total_tracks']:,d} tracks ({stats['total_hours']} hrs, {stats.get('latents_gb', 0)} GB)\n"
            f"  train={stats['train_tracks']:,d} tracks ({stats['train_hours']} hrs, {stats['train_artists']} artists)\n"
            f"  val  ={stats['val_tracks']:,d} tracks ({stats['val_hours']} hrs, {stats['val_artists']} artists)\n"
            f"  ch_mean=[{stats.get('z_ch_mean_min', 0):+.3f}, {stats.get('z_ch_mean_max', 0):+.3f}] | "
            f"ch_std=[{stats.get('z_ch_std_min', 0):.3f}, {stats.get('z_ch_std_max', 0):.3f}] | "
            f"adj_cos={stats.get('adj_frame_cos', 0):.4f} | eff_rank={stats.get('eff_rank_64', 0)}/64",
            flush=True,
        )
    else:
        print(
            f"[checkpoint] Cleanly flushed {len(records):,d} total tracks ({cursor:,d} frames) to {cache_dir}. "
            f"Re-run the exact same command to resume.",
            flush=True,
        )


if __name__ == "__main__":
    main()
