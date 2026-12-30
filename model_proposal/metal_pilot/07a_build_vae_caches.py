"""Step 7a: Encode the EXACT 495-train / 66-val expanded metal split (cache_v2) through:
  1. LeVo2-VAE  (48.0 kHz, 1920x Oobleck 1D VAE -> 25.000 Hz x 64D) -> runs/metal_pilot/cache_v2_levo2/
  2. SAME-L     (44.1 kHz, 4096x Transformer AE -> 10.767 Hz x 256D) -> runs/metal_pilot/cache_v2_samel/

Preserves exact track ordering, splits, val_stratum, artist labels, and acoustics_9d from
runs/metal_pilot/cache_v2/ so the 3-way VAE ablation (ACE-Step vs LeVo2-VAE vs SAME-L) is
100% apples-to-apples across identical tracks and identical held-out anchors.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import importlib.util
import json
import math
from pathlib import Path
import re
import subprocess
import time
from typing import Any

import numpy as np
import soundfile as sf
import torch

_sp_c = importlib.util.spec_from_file_location(
    "build_ace", Path("/home/daniel/Projects/codec_bench/model_proposal/acestep_pilot/01_build_acestep_cache.py")
)
_bc = importlib.util.module_from_spec(_sp_c)
_sp_c.loader.exec_module(_bc)
load_full_track_48k = _bc.load_full_track_48k
encode_tiled_oobleck = _bc.encode_tiled_oobleck

SRC_CACHE = Path("/home/daniel/Projects/codec_bench/runs/metal_pilot/cache_v2")
MN_DIR = Path("/home/daniel/Projects/codec_bench/music/metal_narrow")
OUT_LEVO2 = Path("/home/daniel/Projects/codec_bench/runs/metal_pilot/cache_v2_levo2")
OUT_SAMEL = Path("/home/daniel/Projects/codec_bench/runs/metal_pilot/cache_v2_samel")


def norm_key(filename: str) -> tuple[str, str]:
    stem = Path(filename).stem
    s = re.sub(r"^\d+\s*[-–]?\s*", "", stem).strip()
    parts = s.split(" - ", 1)
    if len(parts) == 2:
        art, title = parts[0].strip().lower(), parts[1].strip().lower()
    else:
        art, title = "unknown", s.lower()
    return re.sub(r"\s+", " ", art), re.sub(r"\s+", " ", title)


def resolve_track_paths(tracks: list[dict[str, Any]]) -> list[tuple[dict[str, Any], Path]]:
    mn_map = {norm_key(p.name): p for p in sorted(MN_DIR.glob("*")) if p.is_file()}
    out = []
    for tr in tracks:
        p = Path(tr["path"])
        if not p.exists():
            k = norm_key(p.name)
            assert k in mn_map, f"Missing track: {tr['rel']} ({tr['path']})"
            p = mn_map[k]
        out.append((tr, p))
    return out


def load_full_track_sr(path_str: str, target_sr: int, hop: int) -> tuple[np.ndarray, np.ndarray] | None:
    """Decode any audio file via ffmpeg to float32 stereo @ target_sr + per-frame RMS dB."""
    try:
        cmd = [
            "ffmpeg", "-v", "error", "-i", path_str,
            "-f", "f32le", "-acodec", "pcm_f32le", "-ac", "2", "-ar", str(target_sr), "pipe:1",
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
        raw = np.frombuffer(res.stdout, dtype=np.float32)
        if raw.size < 2 * hop * 32:
            return None
        wav = raw.reshape(-1, 2).T.copy()  # (2, T)
        wav = np.clip(wav, -1.0, 1.0)
        n_f = wav.shape[1] // hop
        if n_f < 32:
            return None
        wav_trim = wav[:, : n_f * hop]
        m = 0.5 * (wav_trim[0] + wav_trim[1])
        frames = m.reshape(n_f, hop)
        rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
        rms_db = (20.0 * np.log10(rms + 1e-12)).astype(np.float16)
        return wav_trim, rms_db
    except Exception as e:
        print(f"  [WARN] Failed to decode {path_str}: {e}", flush=True)
        return None


def _load_48k(path_str: str) -> tuple[np.ndarray, np.ndarray] | None:
    return load_full_track_sr(path_str, 48000, 1920)


def _load_44k(path_str: str) -> tuple[np.ndarray, np.ndarray] | None:
    return load_full_track_sr(path_str, 44100, 4096)


def compute_and_save_stats(
    out_dir: Path,
    tr_lat: np.ndarray,
    tr_meta: list[dict[str, Any]],
    va_meta: list[dict[str, Any]],
    sr: int,
    hop: int,
    latent_dim: int,
    vae_name: str,
) -> None:
    z_f = tr_lat.astype(np.float32)
    z_mean_ch = z_f.mean(axis=0)
    z_std_ch = np.maximum(z_f.std(axis=0), 1e-5)

    # Compute latent geometry diagnostics (adjacent-frame corr + SVD effective rank on 50k frames)
    rng = np.random.default_rng(42)
    n_sub = min(50000, len(z_f) - 1)
    idx = rng.choice(len(z_f) - 1, size=n_sub, replace=False)
    z_norm = (z_f[idx] - z_mean_ch[None, :]) / z_std_ch[None, :]
    z_next = (z_f[idx + 1] - z_mean_ch[None, :]) / z_std_ch[None, :]
    adj_corr = float(np.mean(z_norm * z_next))
    cov = np.cov(z_norm, rowvar=False)
    eig = np.maximum(np.linalg.eigvalsh(cov), 1e-12)
    p = eig / eig.sum()
    eff_rank = float(np.exp(-np.sum(p * np.log(p))))

    a_all = np.array([t["acoustics_9d"] for t in tr_meta], dtype=np.float32)
    a_mean = a_all.mean(axis=0)
    a_std = np.maximum(a_all.std(axis=0), 1e-5)

    train_hrs = sum(t["n_frames"] for t in tr_meta) * hop / sr / 3600.0
    val_hrs = sum(t["n_frames"] for t in va_meta) * hop / sr / 3600.0
    stats = {
        "vae_name": vae_name,
        "sr": sr,
        "hop": hop,
        "latent_dim": latent_dim,
        "frame_rate_hz": round(sr / hop, 4),
        "n_train_tracks": len(tr_meta),
        "n_val_tracks": len(va_meta),
        "train_frames": int(len(tr_lat)),
        "train_hours": round(train_hrs, 2),
        "val_hours": round(val_hrs, 2),
        "z_mean_ch": z_mean_ch.tolist(),
        "z_std_ch": z_std_ch.tolist(),
        "a_mean": a_mean.tolist(),
        "a_std": a_std.tolist(),
        "adj_corr": round(adj_corr, 4),
        "eff_rank": round(eff_rank, 2),
        "rank_ratio_pct": round(100.0 * eff_rank / latent_dim, 1),
        "ch_std_min": round(float(z_std_ch.min()), 4),
        "ch_std_max": round(float(z_std_ch.max()), 4),
    }
    (out_dir / "cache_stats.json").write_text(json.dumps(stats, indent=2))
    print(
        f"  [{vae_name}] SAVED -> {out_dir} | train={len(tr_meta)} ({train_hrs:.2f}h, {tr_lat.nbytes/1e6:.1f} MB) | "
        f"val={len(va_meta)} ({val_hrs:.2f}h) | ch_std=[{stats['ch_std_min']:.3f}, {stats['ch_std_max']:.3f}] | "
        f"adj_corr={adj_corr:+.4f} | eff_rank={eff_rank:.1f}/{latent_dim} ({stats['rank_ratio_pct']}%)",
        flush=True,
    )


def build_levo2_cache(
    tr_pairs: list[tuple[dict[str, Any], Path]],
    va_pairs: list[tuple[dict[str, Any], Path]],
    ex: ProcessPoolExecutor,
) -> None:
    from codec_bench.codecs.levo2_vendor.components import get_levo2_runtime_dir, load_levo2_oobleck_vae

    t0 = time.perf_counter()
    OUT_LEVO2.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    rt = get_levo2_runtime_dir()
    vae = load_levo2_oobleck_vae(rt / "ckpt/vae/autoencoder_music_1320k.ckpt", device=device)
    print(f"\n=== Encoding LeVo2-VAE (48 kHz, 25 Hz x 64D) ===", flush=True)

    meta_out = {}
    lat_out = {}
    for split, pairs in [("val", va_pairs), ("train", tr_pairs)]:
        ts = time.perf_counter()
        z_list, r_list, m_list = [], [], []
        cursor = 0
        for i0 in range(0, len(pairs), 16):
            sub = pairs[i0 : i0 + 16]
            loaded = list(ex.map(_load_48k, [str(p) for _, p in sub]))
            for (tr, p), res in zip(sub, loaded):
                assert res is not None, f"Decode failed: {p}"
                wav, rms_db = res
                z_np = encode_tiled_oobleck(vae, wav, device)  # (T, 64) float16
                assert z_np.ndim == 2 and z_np.shape[1] == 64 and np.isfinite(z_np).all(), f"Bad latent: {p}"
                n_f = min(len(z_np), len(rms_db))
                z_list.append(z_np[:n_f].astype(np.float16))
                r_list.append(rms_db[:n_f].astype(np.float16))
                rec = dict(tr)
                rec["track_idx"] = len(m_list)
                rec["start_idx"] = cursor
                rec["n_frames"] = int(n_f)
                rec["duration_sec"] = round(n_f * 1920 / 48000.0, 2)
                rec["path"] = str(p)
                m_list.append(rec)
                cursor += int(n_f)
            if (i0 + len(sub)) % 96 == 0 or (i0 + len(sub)) == len(pairs):
                print(f"  [levo2 {split}] {i0 + len(sub):3d}/{len(pairs)} ({time.perf_counter()-ts:.1f}s)", flush=True)
        z_cat = np.concatenate(z_list, axis=0)
        r_cat = np.concatenate(r_list, axis=0)
        np.save(OUT_LEVO2 / f"{split}_latents.npy", z_cat)
        np.save(OUT_LEVO2 / f"{split}_rms_db.npy", r_cat)
        (OUT_LEVO2 / f"{split}_tracks.json").write_text(json.dumps(m_list, indent=2))
        meta_out[split] = m_list
        lat_out[split] = z_cat

    compute_and_save_stats(OUT_LEVO2, lat_out["train"], meta_out["train"], meta_out["val"], 48000, 1920, 64, "levo2-vae")
    del vae
    torch.cuda.empty_cache()
    print(f"LeVo2-VAE cache finished in {(time.perf_counter()-t0)/60:.2f} min.", flush=True)


def build_samel_cache(
    tr_pairs: list[tuple[dict[str, Any], Path]],
    va_pairs: list[tuple[dict[str, Any], Path]],
    ex: ProcessPoolExecutor,
) -> None:
    from stable_audio_3 import AutoencoderModel

    t0 = time.perf_counter()
    OUT_SAMEL.mkdir(parents=True, exist_ok=True)
    ae = AutoencoderModel.from_pretrained("same-l", device="cuda")
    print(f"\n=== Encoding SAME-L (44.1 kHz, 10.77 Hz x 256D, chunked=256/32) ===", flush=True)

    meta_out = {}
    lat_out = {}
    for split, pairs in [("val", va_pairs), ("train", tr_pairs)]:
        ts = time.perf_counter()
        z_list, r_list, m_list = [], [], []
        cursor = 0
        for i0 in range(0, len(pairs), 16):
            sub = pairs[i0 : i0 + 16]
            loaded = list(ex.map(_load_44k, [str(p) for _, p in sub]))
            for (tr, p), res in zip(sub, loaded):
                assert res is not None, f"Decode failed: {p}"
                wav, rms_db = res
                # Pad short tracks up to 256 frames (23.78s) so EVERY chunk has fixed length 256 -> zero Triton recompiles!
                n_orig_f = wav.shape[1] // 4096
                min_smp = 256 * 4096
                if wav.shape[1] < min_smp:
                    wav_in = np.pad(wav, ((0, 0), (0, min_smp - wav.shape[1])), mode="constant")
                else:
                    wav_in = wav
                wt = torch.from_numpy(wav_in)
                with torch.inference_mode():
                    z_t = ae.encode(wt, 44100, chunked=True, chunk_size=256, overlap=32)  # (1, 256, T)
                z_np = z_t[0].float().cpu().numpy().T[:n_orig_f]  # (T, 256)
                assert z_np.ndim == 2 and z_np.shape[1] == 256 and np.isfinite(z_np).all(), f"Bad SAME-L latent: {p}"
                n_f = min(len(z_np), len(rms_db))
                z_list.append(z_np[:n_f].astype(np.float16))
                r_list.append(rms_db[:n_f].astype(np.float16))
                rec = dict(tr)
                rec["track_idx"] = len(m_list)
                rec["start_idx"] = cursor
                rec["n_frames"] = int(n_f)
                rec["duration_sec"] = round(n_f * 4096 / 44100.0, 2)
                rec["path"] = str(p)
                m_list.append(rec)
                cursor += int(n_f)
            if (i0 + len(sub)) % 64 == 0 or (i0 + len(sub)) == len(pairs):
                print(f"  [same-l {split}] {i0 + len(sub):3d}/{len(pairs)} ({time.perf_counter()-ts:.1f}s)", flush=True)
        z_cat = np.concatenate(z_list, axis=0)
        r_cat = np.concatenate(r_list, axis=0)
        np.save(OUT_SAMEL / f"{split}_latents.npy", z_cat)
        np.save(OUT_SAMEL / f"{split}_rms_db.npy", r_cat)
        (OUT_SAMEL / f"{split}_tracks.json").write_text(json.dumps(m_list, indent=2))
        meta_out[split] = m_list
        lat_out[split] = z_cat

    compute_and_save_stats(OUT_SAMEL, lat_out["train"], meta_out["train"], meta_out["val"], 44100, 4096, 256, "same-l")
    del ae
    torch.cuda.empty_cache()
    print(f"SAME-L cache finished in {(time.perf_counter()-t0)/60:.2f} min.", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["all", "levo2", "samel"], default="all")
    args = ap.parse_args()

    # Fork CPU ffmpeg decoder pool BEFORE any CUDA initialization
    ex = ProcessPoolExecutor(max_workers=12)
    list(ex.map(int, ["1"] * 12))

    tr_meta = json.loads((SRC_CACHE / "train_tracks.json").read_text())
    va_meta = json.loads((SRC_CACHE / "val_tracks.json").read_text())
    tr_pairs = resolve_track_paths(tr_meta)
    va_pairs = resolve_track_paths(va_meta)
    print(f"Resolved {len(tr_pairs)} train + {len(va_pairs)} val tracks (0 missing).", flush=True)

    try:
        if args.only in ("all", "levo2"):
            build_levo2_cache(tr_pairs, va_pairs, ex)
        if args.only in ("all", "samel"):
            build_samel_cache(tr_pairs, va_pairs, ex)
    finally:
        ex.shutdown(wait=True)


if __name__ == "__main__":
    main()
