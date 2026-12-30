"""Phase 2 — Step 1: Cache ALL ~30+ hours of real music (508 tracks, zero suno/) for CoDiCodec + MERT-v2 5 Hz.

Alignment guarantee:
  - CoDiCodec: exact n_chunks * 32,768 + 1,024 samples @ 48 kHz -> [n_chunks, 8, 64] (0 padded frames)
  - MERT-v2-FullSong: exact 24 kHz mono resampled on GPU, n_sem = ceil(n_chunks * 32768 / 9600),
    layers (14, 16, 18) LayerNorm-averaged and 5x mean-pooled from 25.0 Hz -> exact 5.000 Hz [n_sem, 1024].
  - Both start at sample 0 of every track/clip.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import glob
import json
import math
import os
from pathlib import Path
import random
import subprocess
import time

import numpy as np
import torch
import torch.nn.functional as F
import torchaudio.functional as TAF
from tqdm import tqdm
from transformers import AutoModel

from codec_bench.audio import _ffprobe_audio_info, load_audio
from codec_bench.codecs.codicodec_codec import CoDiCodecAdapter

SR = 48000
MERT_SR = 24000
CODI_HOP = 32768
CODI_OVERHANG = 1024
SEM_HOP_48K = 9600      # 200 ms @ 48 kHz = 5.000 Hz
SEM_HOP_24K = 4800      # 200 ms @ 24 kHz = 5.000 Hz
MAX_TRACK_SEC = 340.0   # comfortably inside MERT-v2-FullSong's 360 s RoPE context
MIN_CHUNKS = 46         # >= 31.4 s so every track yields >=1 45-chunk (30.72 s) crop

EVAL_CHUNKS = 45        # 30.720 s held-out eval clips (matches exact training crop length!)
EVAL_SAMPLES = EVAL_CHUNKS * CODI_HOP

AUDIO_EXTS = {".flac", ".m4a", ".wav", ".mp3", ".ogg", ".opus"}
MUSIC_ROOT = Path("/home/daniel/Projects/codec_bench/music")
OUT_DIR = Path("/home/daniel/Projects/codec_bench/runs/phase2_causality/cache")

EVAL_SPECS = [
    ("killswitch_intro", MUSIC_ROOT / "killswitch.flac", 0.0),
    ("ghost_chorus", MUSIC_ROOT / "ghost.flac", 70.0),
    ("violin_concerto", MUSIC_ROOT / "violin_concerto.flac", 50.0),
    (
        "amy_winehouse_rehab",
        MUSIC_ROOT / "V.A. - Remember... the 2000s (2026 Various) [Flac 16-44]/06. Amy Winehouse - Rehab.flac",
        10.0,
    ),
    (
        "alicia_keys_fallin",
        MUSIC_ROOT / "V.A. - Remember... the 2000s (2026 Various) [Flac 16-44]/11. Alicia Keys - Fallin'.flac",
        15.0,
    ),
    (
        "childish_gambino_redbone",
        MUSIC_ROOT / "2016! Songs of the Year [79dc3ab6-7287-4f98-bcb3-30095b463f20]/18 - Childish Gambino - Redbone(Explicit).m4a",
        30.0,
    ),
]


def load_mert2_local(device: str = "cuda") -> torch.nn.Module:
    snaps = sorted(glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--m-a-p--MERT-v2-FullSong/snapshots/*")))
    if not snaps:
        raise FileNotFoundError("Local MERT-v2-FullSong snapshot not found in ~/.cache/huggingface/hub")
    model = AutoModel.from_pretrained(snaps[0], trust_remote_code=True, local_files_only=True).to(device).eval()
    return model


def decode_full_ffmpeg(path: Path, max_sec: float = MAX_TRACK_SEC) -> np.ndarray | None:
    """Decode up to max_sec of stereo 48 kHz float32 audio via ffmpeg."""
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(path),
        "-vn",
        "-t",
        f"{max_sec:.3f}",
        "-ac",
        "2",
        "-ar",
        str(SR),
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "pipe:1",
    ]
    try:
        raw = subprocess.check_output(cmd, timeout=60)
    except Exception:
        return None
    pcm = np.frombuffer(raw, dtype=np.float32)
    frames = len(pcm) // 2
    min_samples = MIN_CHUNKS * CODI_HOP + CODI_OVERHANG
    if frames < min_samples:
        return None
    wav = pcm[: frames * 2].reshape(frames, 2).T.copy()
    if not np.isfinite(wav).all():
        return None
    return wav


def discover_split(seed: int = 42) -> tuple[list[tuple[str, Path]], list[tuple[str, Path]]]:
    excluded = {p.resolve() for _, p, _ in EVAL_SPECS}
    by_coll: dict[str, list[Path]] = {}
    for p in sorted(MUSIC_ROOT.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in AUDIO_EXTS:
            continue
        rel = p.relative_to(MUSIC_ROOT)
        if len(rel.parts) == 1:
            continue
        top = rel.parts[0]
        if top.lower() == "suno" or p.resolve() in excluded:
            continue
        by_coll.setdefault(top, []).append(p)

    rng = random.Random(seed)
    train_items: list[tuple[str, Path]] = []
    val_items: list[tuple[str, Path]] = []
    for coll, paths in sorted(by_coll.items()):
        rng.shuffle(paths)
        n_val = max(1, int(round(len(paths) * 0.10)))
        for idx, p in enumerate(paths):
            if idx < n_val:
                val_items.append((coll, p))
            else:
                train_items.append((coll, p))
        print(f"  {coll}: {len(paths) - n_val} train / {n_val} val")
    return train_items, val_items


@torch.inference_mode()
def encode_track(
    wav_48: np.ndarray,
    codi: CoDiCodecAdapter,
    mert: torch.nn.Module,
    device: str = "cuda",
    fixed_chunks: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode stereo 48 kHz waveform into aligned CoDiCodec [n_chunks, 512] f16 and MERT 5 Hz [n_sem, 1024] f16."""
    n_samples = wav_48.shape[-1]
    n_chunks = fixed_chunks if fixed_chunks is not None else (n_samples - CODI_OVERHANG) // CODI_HOP
    codi_len = n_chunks * CODI_HOP + CODI_OVERHANG
    wav_t = torch.from_numpy(wav_48[:, :codi_len]).to(device=device, dtype=torch.float32)

    # 1. CoDiCodec continuous latents: [n_chunks, 8, 64] -> [n_chunks, 512]
    z_codi = codi._encdec.encode(wav_t, discrete=False, preprocess_on_gpu=True)
    assert z_codi.shape == (n_chunks, 8, 64), f"Got {z_codi.shape} expected ({n_chunks}, 8, 64)"
    z_codi_np = z_codi.reshape(n_chunks, 512).detach().cpu().to(torch.float16).numpy()

    # 2. MERT-v2-FullSong 5.000 Hz semantic embeddings covering exact [0, n_chunks * 32768]
    n_sem = math.ceil((n_chunks * CODI_HOP) / SEM_HOP_48K)
    need_48k = n_sem * SEM_HOP_48K
    mono_48 = 0.5 * (wav_t[0] + wav_t[1])
    if mono_48.shape[0] < need_48k:
        mono_48 = F.pad(mono_48, (0, need_48k - mono_48.shape[0]))
    else:
        mono_48 = mono_48[:need_48k]

    mono_24 = TAF.resample(mono_48.unsqueeze(0), SR, MERT_SR)  # [1, n_sem * 4800]
    need_24k = n_sem * SEM_HOP_24K
    if mono_24.shape[1] < need_24k:
        mono_24 = F.pad(mono_24, (0, need_24k - mono_24.shape[1]))
    else:
        mono_24 = mono_24[:, :need_24k]

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = mert(mono_24, output_hidden_states=True)
        # Layers 14, 16, 18 (0-indexed 13, 15, 17): standard sweet spot for music harmony/melody/vocal semantics
        hs = [F.layer_norm(out.hidden_states[idx].float(), (1024,)) for idx in (13, 15, 17)]
        h25 = (hs[0] + hs[1] + hs[2]) / 3.0  # [1, n_sem*5, 1024]
        h5 = h25[0, : n_sem * 5].reshape(n_sem, 5, 1024).mean(dim=1)  # [n_sem, 1024]

    mert_np = h5.detach().cpu().to(torch.float16).numpy()
    return z_codi_np, mert_np


def process_split(
    items: list[tuple[str, Path]],
    codi: CoDiCodecAdapter,
    mert: torch.nn.Module,
    desc: str,
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    codi_parts, mert_parts, index = [], [], []
    c_off, m_off = 0, 0

    def _load(it: tuple[str, Path]) -> tuple[str, Path, np.ndarray | None]:
        return it[0], it[1], decode_full_ffmpeg(it[1])

    with ThreadPoolExecutor(max_workers=6) as ex:
        for coll, path, wav in tqdm(ex.map(_load, items), total=len(items), desc=desc):
            if wav is None:
                continue
            z_c, h_m = encode_track(wav, codi, mert)
            if not (np.isfinite(z_c).all() and np.isfinite(h_m).all()):
                continue
            n_c, n_m = len(z_c), len(h_m)
            codi_parts.append(z_c)
            mert_parts.append(h_m)
            index.append({
                "path": str(path),
                "collection": coll,
                "chunk_start": c_off,
                "n_chunks": n_c,
                "sem_start": m_off,
                "n_sem": n_m,
                "duration_sec": round(n_c * CODI_HOP / SR, 2),
            })
            c_off += n_c
            m_off += n_m

    return np.concatenate(codi_parts, axis=0), np.concatenate(mert_parts, axis=0), index


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Phase 2 Step 1 — Caching full real-music corpus on {device}")

    train_items, val_items = discover_split(seed=42)
    print(f"Loading CoDiCodec & MERT-v2-FullSong...")
    codi = CoDiCodecAdapter(discrete=False, mode="parallel", device=device)
    codi.load()
    mert = load_mert2_local(device)

    codi_tr, mert_tr, idx_tr = process_split(train_items, codi, mert, "Caching train")
    codi_va, mert_va, idx_va = process_split(val_items, codi, mert, "Caching val")

    np.save(OUT_DIR / "codi_train.npy", codi_tr)
    np.save(OUT_DIR / "mert_train.npy", mert_tr)
    np.save(OUT_DIR / "codi_val.npy", codi_va)
    np.save(OUT_DIR / "mert_val.npy", mert_va)

    # Encode 6 held-out 30.72 s listening anchors
    eval_data = {}
    eval_dur_read = (EVAL_SAMPLES + CODI_OVERHANG) / SR + 0.2
    print("Caching 6 held-out 30.72 s eval anchors...")
    for name, path, off in EVAL_SPECS:
        sig = load_audio(path, target_sr=SR, offset_sec=off, max_duration_sec=eval_dur_read, force_stereo=True)
        wav = sig.waveform[:, : EVAL_SAMPLES + CODI_OVERHANG]
        assert wav.shape == (2, EVAL_SAMPLES + CODI_OVERHANG), f"{name}: {wav.shape}"
        z_c, h_m = encode_track(wav, codi, mert, fixed_chunks=EVAL_CHUNKS)
        eval_data[name] = {
            "path": str(path),
            "offset_sec": off,
            "wav_core": wav[:, :EVAL_SAMPLES].astype(np.float32),
            "codi_512": z_c.astype(np.float32),
            "mert_5hz": h_m.astype(np.float32),
        }
        print(f"  {name}: codi={z_c.shape}, mert_5hz={h_m.shape}")

    torch.save(eval_data, OUT_DIR / "eval_clips.pt")

    tr_hrs = sum(x["duration_sec"] for x in idx_tr) / 3600.0
    va_hrs = sum(x["duration_sec"] for x in idx_va) / 3600.0
    manifest = {
        "train_tracks": len(idx_tr),
        "val_tracks": len(idx_va),
        "train_hours": round(tr_hrs, 2),
        "val_hours": round(va_hrs, 2),
        "train_chunks": int(len(codi_tr)),
        "val_chunks": int(len(codi_va)),
        "train_sem_frames": int(len(mert_tr)),
        "val_sem_frames": int(len(mert_va)),
        "mert_layers_averaged": [14, 16, 18],
        "elapsed_sec": round(time.time() - t0, 1),
        "train": idx_tr,
        "val": idx_va,
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(
        f"\nDone in {time.time() - t0:.1f}s! Cached {len(idx_tr)} train ({tr_hrs:.2f} hrs, {len(codi_tr)} chunks) "
        f"+ {len(idx_va)} val ({va_hrs:.2f} hrs, {len(codi_va)} chunks) + 6 eval clips."
    )


if __name__ == "__main__":
    main()
