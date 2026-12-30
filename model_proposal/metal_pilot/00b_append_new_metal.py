"""Step 0b: Incrementally encode ONLY the ~116 newly added in-distribution metal tracks
(Lamb of God, Avenged Sevenfold, Disturbed, etc.) through ACE-Step 1.5 Oobleck VAE (25 Hz)
and merge with the existing runs/metal_pilot/cache/ into runs/metal_pilot/cache_v2/.

Keeps the exact same 66-track validation split (55 unseen-album + 11 unseen-band) untouched
so all validation metrics & 8 metal anchors remain 100% directly comparable!
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import importlib.util
import json
from pathlib import Path
import re
import time
from typing import Any

from diffusers import AutoencoderOobleck
import numpy as np
import torch

_sp_c = importlib.util.spec_from_file_location(
    "build_ace", Path("/home/daniel/Projects/codec_bench/model_proposal/acestep_pilot/01_build_acestep_cache.py")
)
_bc = importlib.util.module_from_spec(_sp_c)
_sp_c.loader.exec_module(_bc)
load_full_track_48k = _bc.load_full_track_48k
encode_tiled_oobleck = _bc.encode_tiled_oobleck
SR = _bc.SR
HOP = _bc.HOP
LATENT_DIM = _bc.LATENT_DIM
ACOUSTIC_KEYS = _bc.ACOUSTIC_KEYS

_sp_ev1 = importlib.util.spec_from_file_location(
    "eval_base_v1", Path("/home/daniel/Projects/codec_bench/model_proposal/base_pilot/03_eval_base_dit.py")
)
_ev1 = importlib.util.module_from_spec(_sp_ev1)
_sp_ev1.loader.exec_module(_ev1)
measure_audio_metrics = _ev1.measure_audio_metrics

SRC_CACHE = Path("/home/daniel/Projects/codec_bench/runs/metal_pilot/cache")
OUT_CACHE = Path("/home/daniel/Projects/codec_bench/runs/metal_pilot/cache_v2")
MN_DIR = Path("/home/daniel/Projects/codec_bench/music/metal_narrow")


def norm_key(filename: str) -> tuple[str, str]:
    stem = Path(filename).stem
    s = re.sub(r"^\d+\s*[-–]?\s*", "", stem).strip()
    parts = s.split(" - ", 1)
    if len(parts) == 2:
        art, title = parts[0].strip().lower(), parts[1].strip().lower()
    else:
        art, title = "unknown", s.lower()
    art = re.sub(r"\s+", " ", art)
    title = re.sub(r"\s+", " ", title)
    return art, title


def load_and_score(path_str: str) -> tuple[np.ndarray, np.ndarray, list[float]] | None:
    res = load_full_track_48k(path_str)
    if res is None:
        return None
    wav, rms_db = res
    # Compute 9D acoustics on a 30s active interior slice (same convention as acoustics_probe)
    n_smp = wav.shape[1]
    seg_len = min(n_smp, 30 * SR)
    s0 = max(0, (n_smp - seg_len) // 2)
    m = measure_audio_metrics(wav[:, s0 : s0 + seg_len], sr=SR)
    a9 = [float(m[k]) for k in ACOUSTIC_KEYS]
    if not all(np.isfinite(a9)):
        return None
    return wav, rms_db, a9


def main() -> None:
    t0 = time.perf_counter()
    OUT_CACHE.mkdir(parents=True, exist_ok=True)

    tr_meta = json.loads((SRC_CACHE / "train_tracks.json").read_text())
    va_meta = json.loads((SRC_CACHE / "val_tracks.json").read_text())
    tr_lat = np.load(SRC_CACHE / "train_latents.npy")
    tr_rms = np.load(SRC_CACHE / "train_rms_db.npy")

    # Copy val files verbatim so val is 100% identical!
    va_lat = np.load(SRC_CACHE / "val_latents.npy")
    va_rms = np.load(SRC_CACHE / "val_rms_db.npy")
    np.save(OUT_CACHE / "val_latents.npy", va_lat)
    np.save(OUT_CACHE / "val_rms_db.npy", va_rms)
    (OUT_CACHE / "val_tracks.json").write_text(json.dumps(va_meta, indent=2))

    existing_keys = {norm_key(Path(t["rel"]).name) for t in (tr_meta + va_meta)}
    # Also check bare titles per artist for 2010s Metal dup check
    val_artists_band = {t["artist"].lower() for t in va_meta if t.get("val_stratum") == "val_band"}

    new_files: list[tuple[Path, str, str]] = []
    for p in sorted(MN_DIR.glob("*")):
        if not p.is_file():
            continue
        art, title = norm_key(p.name)
        if (art, title) in existing_keys:
            continue
        assert art not in val_artists_band, f"Leak into unseen val_band: {art}"
        # Skip if exact same artist+title prefix exists in train (e.g. 2010s Metal dup)
        dup = False
        for t in tr_meta:
            if t["artist"].lower() == art and title[:18] in Path(t["rel"]).stem.lower():
                dup = True
                break
        if dup:
            print(f"  Skipping duplicate: {p.name}")
            continue
        new_files.append((p, art, title))

    print(f"Encoding {len(new_files)} brand-new in-distribution metal tracks...", flush=True)
    device = torch.device("cuda")
    vae = AutoencoderOobleck.from_pretrained("ACE-Music/Ace-Step1.5", subfolder="vae").to(device, dtype=torch.float32).eval()

    z_add, r_add = [], []
    new_meta = list(tr_meta)
    cursor = int(len(tr_lat))
    n_failed = 0
    batch_cpu = 16

    with ProcessPoolExecutor(max_workers=12) as ex:
        for i0 in range(0, len(new_files), batch_cpu):
            sub = new_files[i0 : i0 + batch_cpu]
            res_list = list(ex.map(load_and_score, [str(x[0]) for x in sub]))
            for (p, art, title), res in zip(sub, res_list):
                if res is None:
                    n_failed += 1
                    continue
                wav, rms_db, a9 = res
                z_np = encode_tiled_oobleck(vae, wav, device)
                if z_np.ndim != 2 or z_np.shape[1] != LATENT_DIM or not np.isfinite(z_np).all():
                    n_failed += 1
                    continue
                n_f = min(len(z_np), len(rms_db))
                z_np = z_np[:n_f]
                rms_db = rms_db[:n_f]
                z_add.append(z_np)
                r_add.append(rms_db)
                new_meta.append(
                    {
                        "track_idx": len(new_meta),
                        "start_idx": cursor,
                        "n_frames": int(n_f),
                        "duration_sec": round(n_f * HOP / SR, 2),
                        "artist": art,
                        "collection": "metal_narrow",
                        "genre_id": 0,
                        "genre_name": "metal_hardrock",
                        "rel": f"metal_narrow/{p.name}",
                        "path": str(p),
                        "is_anchor": False,
                        "acoustics_9d": a9,
                        "val_stratum": "train",
                    }
                )
                cursor += int(n_f)
            done = min(i0 + batch_cpu, len(new_files))
            print(f"  [{done:3d}/{len(new_files)}] encoded (+{len(z_add)} ok, failed={n_failed}) | {time.perf_counter()-t0:.1f}s", flush=True)

    z_all = np.concatenate([tr_lat] + z_add, axis=0)
    r_all = np.concatenate([tr_rms] + r_add, axis=0)
    np.save(OUT_CACHE / "train_latents.npy", z_all)
    np.save(OUT_CACHE / "train_rms_db.npy", r_all)
    (OUT_CACHE / "train_tracks.json").write_text(json.dumps(new_meta, indent=2))

    # Recompute exact channel & acoustic stats on expanded train pool
    sample = z_all[:: max(1, len(z_all) // 350000)].astype(np.float32)
    z_mean_ch = sample.mean(axis=0)
    z_std_ch = np.maximum(sample.std(axis=0), 0.1)
    a_arr = np.array([t["acoustics_9d"] for t in new_meta], dtype=np.float32)
    tr_hrs = len(z_all) * HOP / SR / 3600.0
    va_hrs = len(va_lat) * HOP / SR / 3600.0
    n_alb = sum(1 for t in va_meta if t.get("val_stratum") == "val_album")
    n_bnd = sum(1 for t in va_meta if t.get("val_stratum") == "val_band")

    stats = {
        "sr": SR,
        "hop": HOP,
        "frame_sec": HOP / SR,
        "latent_dim": LATENT_DIM,
        "acoustic_keys": ACOUSTIC_KEYS,
        "z_mean_ch": z_mean_ch.tolist(),
        "z_std_ch": z_std_ch.tolist(),
        "z_ch_std_min": float(z_std_ch.min()),
        "z_ch_std_max": float(z_std_ch.max()),
        "a_mean": a_arr.mean(0).tolist(),
        "a_std": [max(float(s), 1e-4) for s in a_arr.std(0)],
        "train_tracks": len(new_meta),
        "train_frames": int(len(z_all)),
        "train_hours": round(tr_hrs, 3),
        "val_tracks": len(va_meta),
        "val_album_tracks": n_alb,
        "val_band_tracks": n_bnd,
        "val_frames": int(len(va_lat)),
        "val_hours": round(va_hrs, 3),
    }
    (OUT_CACHE / "cache_stats.json").write_text(json.dumps(stats, indent=2))
    print(
        f"\nSaved expanded metal cache_v2 in {time.perf_counter()-t0:.1f}s: "
        f"train={len(new_meta)} tracks ({tr_hrs:.2f} hrs, {z_all.nbytes/1e6:.1f} MB) | "
        f"val={len(va_meta)} tracks ({va_hrs:.2f} hrs, identical!) | "
        f"ch_std=[{z_std_ch.min():.3f}, {z_std_ch.max():.3f}]",
        flush=True,
    )


if __name__ == "__main__":
    main()
