"""Experiment 2 — Step 1: Encode the exact same 803 filtered studio tracks (749 train + 54 val,
~64.3 hrs) into full-track contiguous ACE-Step 1.5 Oobleck VAE latents [N_frames, 64] fp16
at exact 25.000 Hz (40.000 ms / 1,920-sample hop @ 48 kHz) plus per-frame RMS energy.

Uses overlap-trimmed 60s tiled encoding so VRAM stays <2 GB with zero seam error.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import subprocess
import time
from typing import Any

from diffusers import AutoencoderOobleck
import numpy as np
import scipy.signal as sig
import soundfile as sf
import torch

MANIFEST_PATH = Path("/home/daniel/Projects/codec_bench/runs/refiner_pilot/dataset_manifest.json")
OUT_DIR = Path("/home/daniel/Projects/codec_bench/runs/acestep_pilot/cache")

SR = 48000
HOP = 1920  # 25.000 Hz = 40.000 ms per latent frame
LATENT_DIM = 64
ACOUSTIC_KEYS = ["sm_tail", "bloom", "mod_voc", "mod_air", "fill_pct", "crest_db", "c_pres", "c_bril", "c_air"]
GENRE_NAMES = ["metal_hardrock", "pop_rock_80s", "alt_pop_2000s", "modern_pop_2016"]

# Tile encoding params: 60s core + 1.0s (25 frames) overlap on each side -> exact conv context
TILE_FRAMES = 1500   # 60.0 s
OVL_FRAMES = 25      #  1.0 s overlap (> receptive field of Oobleck encoder)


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
    if any(k in r for k in ("killswitch", "ghost")):
        return 0
    if any(k in r for k in ("rehab", "fallin")):
        return 2
    if "redbone" in r:
        return 3
    return 0


def load_full_track_48k(path_str: str) -> tuple[np.ndarray, np.ndarray] | None:
    """Load full stereo 48 kHz waveform trimmed to exact HOP multiple + per-frame RMS dBFS."""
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
                    "ffmpeg", "-v", "error", "-i", str(path),
                    "-f", "f32le", "-ac", "2", "-ar", str(SR), "pipe:1",
                ]
            )
            y = np.frombuffer(raw, dtype=np.float32).reshape(-1, 2)
        except Exception:
            return None

    n_frames = len(y) // HOP
    if n_frames < 640:  # >= 25.6 s (need >= 512 win + 96 ref frames)
        return None
    n_smp = n_frames * HOP
    wav = np.ascontiguousarray(y[:n_smp].T, dtype=np.float32)  # (2, n_smp)
    mid = 0.5 * (wav[0] + wav[1])
    rms = np.sqrt(np.mean(mid.reshape(n_frames, HOP) ** 2, axis=1) + 1e-12)
    rms_db = np.clip(20.0 * np.log10(rms), -100.0, 20.0).astype(np.float16)
    return wav, rms_db


@torch.inference_mode()
def encode_tiled_oobleck(vae: AutoencoderOobleck, wav: np.ndarray, device: torch.device) -> np.ndarray:
    """Encode (2, n_frames * HOP) stereo waveform into (n_frames, 64) fp16 latents cleanly."""
    n_frames = wav.shape[1] // HOP
    if n_frames <= TILE_FRAMES + 2 * OVL_FRAMES:
        x = torch.from_numpy(wav).unsqueeze(0).to(device, dtype=torch.float32)
        z = vae.encode(x, return_dict=True).latent_dist.mode()[0]  # (64, T)
        return z.transpose(0, 1)[:n_frames].detach().cpu().to(torch.float16).numpy()

    out = np.empty((n_frames, LATENT_DIM), dtype=np.float16)
    pos = 0
    while pos < n_frames:
        core_end = min(n_frames, pos + TILE_FRAMES)
        f_lo = max(0, pos - OVL_FRAMES)
        f_hi = min(n_frames, core_end + OVL_FRAMES)
        seg = wav[:, f_lo * HOP : f_hi * HOP]
        x = torch.from_numpy(seg).unsqueeze(0).to(device, dtype=torch.float32)
        z = vae.encode(x, return_dict=True).latent_dist.mode()[0].transpose(0, 1)  # (T_seg, 64)
        trim_l = pos - f_lo
        trim_r = trim_l + (core_end - pos)
        out[pos:core_end] = z[trim_l:trim_r].detach().cpu().to(torch.float16).numpy()
        pos = core_end
    return out


@torch.inference_mode()
def encode_split(vae: AutoencoderOobleck, tracks: list[dict[str, Any]], split_name: str, device: torch.device) -> dict[str, Any]:
    t0 = time.perf_counter()
    z_all: list[np.ndarray] = []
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
                z_np = encode_tiled_oobleck(vae, wav, device)  # (n_frames, 64) fp16
                if z_np.ndim != 2 or z_np.shape[1] != LATENT_DIM or not np.isfinite(z_np).all():
                    n_failed += 1
                    continue
                n_f = min(len(z_np), len(rms_db))
                z_np = z_np[:n_f]
                rms_db = rms_db[:n_f]

                a9 = [float(t[k]) for k in ACOUSTIC_KEYS]
                gid = map_collection_to_genre(t["collection"], t["rel"])
                z_all.append(z_np)
                rms_all.append(rms_db)
                meta_records.append(
                    {
                        "track_idx": len(meta_records),
                        "start_idx": cursor,
                        "n_frames": int(n_f),
                        "duration_sec": round(n_f * HOP / SR, 2),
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
                cursor += int(n_f)

            done = min(i0 + batch_cpu, len(tracks))
            if (i0 // batch_cpu) % 4 == 0 or done == len(tracks):
                dt = time.perf_counter() - t0
                hrs = cursor * HOP / SR / 3600.0
                print(
                    f"  [{split_name}] {done:3d}/{len(tracks)} tracks | {cursor:,d} frames ({hrs:.2f} hrs) | "
                    f"failed={n_failed} | {dt:.1f}s",
                    flush=True,
                )

    z_cat = np.concatenate(z_all, axis=0)  # (N_tot, 64) fp16
    rms_cat = np.concatenate(rms_all, axis=0)
    np.save(OUT_DIR / f"{split_name}_latents.npy", z_cat)
    np.save(OUT_DIR / f"{split_name}_rms_db.npy", rms_cat)
    (OUT_DIR / f"{split_name}_tracks.json").write_text(json.dumps(meta_records, indent=2))
    hrs = len(z_cat) * HOP / SR / 3600.0
    print(
        f"Saved {split_name}: {len(meta_records)} tracks, {len(z_cat):,d} frames ({hrs:.2f} hrs), "
        f"{z_cat.nbytes / 1e6:.1f} MB in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    return {"n_tracks": len(meta_records), "n_frames": int(len(z_cat)), "hours": round(hrs, 3), "tracks": meta_records}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST_PATH.read_text())
    device = torch.device("cuda")
    vae = AutoencoderOobleck.from_pretrained("ACE-Music/Ace-Step1.5", subfolder="vae").to(device, dtype=torch.float32).eval()
    print(f"Loaded ACE-Step 1.5 VAE ({sum(p.numel() for p in vae.parameters())/1e6:.1f}M params)", flush=True)

    val_info = encode_split(vae, manifest["val_tracks"], "val", device)
    train_info = encode_split(vae, manifest["train_tracks"], "train", device)

    z_tr = np.load(OUT_DIR / "train_latents.npy", mmap_mode="r")
    sample = z_tr[:: max(1, len(z_tr) // 300000)].astype(np.float32)  # ~300k frames
    z_mean_ch = sample.mean(axis=0)  # (64,)
    z_std_ch = np.maximum(sample.std(axis=0), 0.1)  # (64,)
    a_arr = np.array([t["acoustics_9d"] for t in train_info["tracks"]], dtype=np.float32)

    stats = {
        "sr": SR,
        "hop": HOP,
        "frame_sec": HOP / SR,
        "latent_dim": LATENT_DIM,
        "acoustic_keys": ACOUSTIC_KEYS,
        "genre_names": GENRE_NAMES,
        "z_mean_ch": z_mean_ch.tolist(),
        "z_std_ch": z_std_ch.tolist(),
        "z_ch_std_min": float(z_std_ch.min()),
        "z_ch_std_max": float(z_std_ch.max()),
        "a_mean": a_arr.mean(0).tolist(),
        "a_std": [max(float(s), 1e-4) for s in a_arr.std(0)],
        "train_tracks": train_info["n_tracks"],
        "train_frames": train_info["n_frames"],
        "train_hours": train_info["hours"],
        "val_tracks": val_info["n_tracks"],
        "val_frames": val_info["n_frames"],
        "val_hours": val_info["hours"],
    }
    (OUT_DIR / "cache_stats.json").write_text(json.dumps(stats, indent=2))
    print(
        f"\nACE-Step VAE cache stats: ch_mean=[{z_mean_ch.min():+.3f}, {z_mean_ch.max():+.3f}], "
        f"ch_std=[{z_std_ch.min():.3f}, {z_std_ch.max():.3f}], train={train_info['hours']}h, val={val_info['hours']}h",
        flush=True,
    )


if __name__ == "__main__":
    main()
