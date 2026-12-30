"""Milestone 1 — Step 1: Encode the entire filtered studio dataset (749 train + 54 val tracks,
~64.3 hrs) into full-track contiguous CoDiCodec continuous latents [N_chunks, 8, 64] fp16
plus per-chunk RMS energy, track-level 9D acoustics, and coarse genre buckets.

Zero synthetic drying, zero PCA split, zero stem splitting.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import subprocess
import time
from typing import Any

import numpy as np
import scipy.signal as sig
import soundfile as sf
import torch

from codicodec import EncoderDecoder

MANIFEST_PATH = Path("/home/daniel/Projects/codec_bench/runs/refiner_pilot/dataset_manifest.json")
OUT_DIR = Path("/home/daniel/Projects/codec_bench/runs/base_pilot/cache")

SR = 48000
CHUNK_SAMPLES = 32768  # 0.6826667 s per chunk
ACOUSTIC_KEYS = ["sm_tail", "bloom", "mod_voc", "mod_air", "fill_pct", "crest_db", "c_pres", "c_bril", "c_air"]

GENRE_NAMES = ["metal_hardrock", "pop_rock_80s", "alt_pop_2000s", "modern_pop_2016"]


def map_collection_to_genre(collection: str, rel: str) -> int:
    c = collection.lower()
    r = rel.lower()
    if any(k in c for k in ("metal", "fife", "space 199", "terrorvortex", "10,000 days", "periphery")):
        return 0
    if "anni 80" in c:
        return 1
    if "2000s" in c or "vitalogy" in c:
        return 2
    if "2016" in c:
        return 3
    # Canonical anchors in root music/
    if any(k in r for k in ("killswitch", "ghost")):
        return 0
    if any(k in r for k in ("rehab", "fallin")):
        return 2
    if "redbone" in r:
        return 3
    return 0


def load_full_track_48k(path_str: str) -> tuple[np.ndarray, np.ndarray] | None:
    """CPU worker: load full stereo 48 kHz waveform trimmed to exact CHUNK_SAMPLES multiple,
    plus per-chunk RMS in dBFS."""
    path = Path(path_str)
    try:
        y, sr = sf.read(str(path), dtype="float32", always_2d=True)
        if y.shape[1] == 1:
            y = np.repeat(y, 2, axis=1)
        elif y.shape[1] > 2:
            y = y[:, :2]
        if sr != SR:
            if sr == 44100:
                y = np.stack(
                    [sig.resample_poly(y[:, 0], 160, 147), sig.resample_poly(y[:, 1], 160, 147)],
                    axis=1,
                )
            else:
                g = int(np.gcd(SR, sr))
                y = np.stack(
                    [sig.resample_poly(y[:, 0], SR // g, sr // g), sig.resample_poly(y[:, 1], SR // g, sr // g)],
                    axis=1,
                )
    except Exception:
        try:
            raw = subprocess.check_output(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-i",
                    str(path),
                    "-f",
                    "f32le",
                    "-ac",
                    "2",
                    "-ar",
                    str(SR),
                    "pipe:1",
                ]
            )
            y = np.frombuffer(raw, dtype=np.float32).reshape(-1, 2)
        except Exception:
            return None

    n_chunks = len(y) // CHUNK_SAMPLES
    if n_chunks < 40:  # Need at least ~27.3 s so we can form 32-chunk windows + distant ref
        return None
    n_smp = n_chunks * CHUNK_SAMPLES
    wav = np.ascontiguousarray(y[:n_smp].T, dtype=np.float32)  # (2, n_smp)

    # Compute per-chunk Mid RMS (dBFS)
    mid = 0.5 * (wav[0] + wav[1])
    rms = np.sqrt(np.mean(mid.reshape(n_chunks, CHUNK_SAMPLES) ** 2, axis=1) + 1e-12)
    rms_db = (20.0 * np.log10(rms)).astype(np.float16)
    return wav, rms_db


@torch.inference_mode()
def encode_split(ed: EncoderDecoder, tracks: list[dict[str, Any]], split_name: str) -> dict[str, Any]:
    t0 = time.perf_counter()
    z_chunks_all: list[np.ndarray] = []
    rms_all: list[np.ndarray] = []
    meta_records: list[dict[str, Any]] = []
    cursor = 0
    n_failed = 0

    batch_cpu = 16
    with ProcessPoolExecutor(max_workers=12) as ex:
        for i0 in range(0, len(tracks), batch_cpu):
            sub = tracks[i0 : i0 + batch_cpu]
            res_list = list(ex.map(load_full_track_48k, [t["path"] for t in sub]))
            for t, res in zip(sub, res_list):
                if res is None:
                    n_failed += 1
                    continue
                wav, rms_db = res
                n_chunks = len(rms_db)
                # Encode full track in batches of 64 chunks on GPU
                z = ed.encode(wav, max_batch_size=64, discrete=False, preprocess_on_gpu=True)
                z_np = z.detach().cpu().to(torch.float16).numpy()
                if z_np.ndim != 3 or z_np.shape[1:] != (8, 64):
                    n_failed += 1
                    continue
                n_c = min(len(z_np), n_chunks)
                z_np = z_np[:n_c]
                rms_db = rms_db[:n_c]
                if not np.isfinite(z_np).all():
                    n_failed += 1
                    continue

                a9 = [float(t[k]) for k in ACOUSTIC_KEYS]
                gid = map_collection_to_genre(t["collection"], t["rel"])
                z_chunks_all.append(z_np)
                rms_all.append(rms_db)
                meta_records.append(
                    {
                        "track_idx": len(meta_records),
                        "start_idx": cursor,
                        "n_chunks": int(n_c),
                        "duration_sec": round(n_c * CHUNK_SAMPLES / SR, 2),
                        "artist": t["artist"],
                        "collection": t["collection"],
                        "genre_id": gid,
                        "genre_name": GENRE_NAMES[gid],
                        "rel": t["rel"],
                        "path": t["path"],
                        "is_anchor": bool(t.get("is_anchor", False)),
                        "acoustics_9d": a9,
                    }
                )
                cursor += int(n_c)

            done = min(i0 + batch_cpu, len(tracks))
            if (i0 // batch_cpu) % 4 == 0 or done == len(tracks):
                dt = time.perf_counter() - t0
                hrs = cursor * CHUNK_SAMPLES / SR / 3600.0
                print(
                    f"  [{split_name}] {done:3d}/{len(tracks)} tracks | {cursor:,d} chunks ({hrs:.2f} hrs) | "
                    f"failed={n_failed} | {dt:.1f}s",
                    flush=True,
                )

    z_cat = np.concatenate(z_chunks_all, axis=0)  # (N_tot, 8, 64) fp16
    rms_cat = np.concatenate(rms_all, axis=0)  # (N_tot,) fp16
    np.save(OUT_DIR / f"{split_name}_latents.npy", z_cat)
    np.save(OUT_DIR / f"{split_name}_rms_db.npy", rms_cat)
    (OUT_DIR / f"{split_name}_tracks.json").write_text(json.dumps(meta_records, indent=2))

    hrs = len(z_cat) * CHUNK_SAMPLES / SR / 3600.0
    print(
        f"Saved {split_name}: {len(meta_records)} tracks, {len(z_cat):,d} chunks ({hrs:.2f} hrs), "
        f"{z_cat.nbytes / 1e6:.1f} MB in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    return {"n_tracks": len(meta_records), "n_chunks": int(len(z_cat)), "hours": round(hrs, 3), "tracks": meta_records}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST_PATH.read_text())
    print(f"Loaded manifest: {len(manifest['train_tracks'])} train, {len(manifest['val_tracks'])} val", flush=True)

    ed = EncoderDecoder(device="cuda")
    ed.gen.eval()

    val_info = encode_split(ed, manifest["val_tracks"], "val")
    train_info = encode_split(ed, manifest["train_tracks"], "train")

    # Compute exact global + per-dim stats on train split
    z_tr = np.load(OUT_DIR / "train_latents.npy", mmap_mode="r")
    sample = z_tr[:: max(1, len(z_tr) // 30000)].astype(np.float32)  # ~30k chunks
    z_mean = float(sample.mean())
    z_std = float(sample.std())
    dim_std = sample.std(axis=0)  # (8, 64)

    a_arr = np.array([t["acoustics_9d"] for t in train_info["tracks"]], dtype=np.float32)
    stats = {
        "sr": SR,
        "chunk_samples": CHUNK_SAMPLES,
        "chunk_sec": CHUNK_SAMPLES / SR,
        "acoustic_keys": ACOUSTIC_KEYS,
        "genre_names": GENRE_NAMES,
        "z_mean": z_mean,
        "z_std": z_std,
        "z_dim_std_min": float(dim_std.min()),
        "z_dim_std_max": float(dim_std.max()),
        "a_mean": a_arr.mean(0).tolist(),
        "a_std": [max(float(s), 1e-4) for s in a_arr.std(0)],
        "train_tracks": train_info["n_tracks"],
        "train_chunks": train_info["n_chunks"],
        "train_hours": train_info["hours"],
        "val_tracks": val_info["n_tracks"],
        "val_chunks": val_info["n_chunks"],
        "val_hours": val_info["hours"],
    }
    (OUT_DIR / "cache_stats.json").write_text(json.dumps(stats, indent=2))
    print("\nCache stats:", json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
