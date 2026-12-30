"""Phase 1 — Step 1: Curate real music split and cache ACE-Step VAE + CoDiCodec latents & DSP targets.

Excludes music/suno/ and holds out 6 diverse listening anchors completely from train/val.
Uses exact 30.720 s crops (1,474,560 samples @ 48 kHz = exact 768 ACE-Step 25 Hz frames
and exact 45 unpadded CoDiCodec chunks when given +1024 right-overhang samples).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from codec_bench.audio import _ffprobe_audio_info, load_audio
from codec_bench.codecs.acestep_vae import ACEStepVAEAdapter
from codec_bench.codecs.codicodec_codec import CoDiCodecAdapter

SR = 48000
ACESTEP_HOP = 1920
CODI_HOP = 32768
CODI_OVERHANG = 1024  # CoDiCodec uses frame_length=2048, hop=1024, pad_end=False

TRAIN_CHUNKS = 45
TRAIN_SAMPLES = TRAIN_CHUNKS * CODI_HOP          # 1,474,560 = 30.720 s
TRAIN_ACESTEP_FRAMES = TRAIN_SAMPLES // ACESTEP_HOP  # 768

EVAL_CHUNKS = 30
EVAL_SAMPLES = EVAL_CHUNKS * CODI_HOP            # 983,040 = 20.480 s
EVAL_ACESTEP_FRAMES = EVAL_SAMPLES // ACESTEP_HOP    # 512

AUDIO_EXTS = {".flac", ".m4a", ".wav", ".mp3", ".ogg", ".opus"}

MUSIC_ROOT = Path("/home/daniel/Projects/codec_bench/music")
OUT_DIR = Path("/home/daniel/Projects/codec_bench/runs/phase1_bottleneck/cache")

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


def build_chroma_filterbank(n_fft: int = 2048, sr: int = SR, fmin: float = 65.41, fmax: float = 4186.01) -> torch.Tensor:
    """Build [n_bins, 12] pitch-class chroma projection matrix."""
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    fb = np.zeros((len(freqs), 12), dtype=np.float32)
    for i, f in enumerate(freqs):
        if f < fmin or f > fmax:
            continue
        midi = 69.0 + 12.0 * math.log2(f / 440.0)
        pc = midi % 12.0
        # Soft triangular weights to nearest two pitch classes
        lo = int(math.floor(pc)) % 12
        hi = (lo + 1) % 12
        frac = pc - math.floor(pc)
        fb[i, lo] += 1.0 - frac
        fb[i, hi] += frac
    # Normalize each chroma column so bands have balanced total weight
    col_sum = fb.sum(axis=0, keepdims=True)
    fb = fb / np.maximum(col_sum, 1e-8)
    return torch.from_numpy(fb)


class ChunkDSPExtractor(torch.nn.Module):
    """GPU-accelerated within-chunk DSP feature extractor aligned to CoDiCodec's exact STFT grid.

    Produces [n_chunks, 16, 20] -> flattened [n_chunks, 320] per track:
      - 6 log sub-band energies (20-120, 120-400, 400-1.2k, 1.2k-3.5k, 3.5k-8k, 8k-20k Hz)
      - 1 mid/side stereo ratio (200-12k Hz)
      - 1 positive log-magnitude spectral flux (onset strength)
      - 12 L2-normalized chroma pitch-class bins (65 Hz - 4.2 kHz)
    Each of the 16 temporal bins spans 2 STFT frames = 2048 samples = 42.67 ms.
    """

    BANDS = [
        (20.0, 120.0),
        (120.0, 400.0),
        (400.0, 1200.0),
        (1200.0, 3500.0),
        (3500.0, 8000.0),
        (8000.0, 20000.0),
    ]

    def __init__(self, device: str = "cuda") -> None:
        super().__init__()
        self.n_fft = 2048
        self.hop = 1024
        self.register_buffer("window", torch.hann_window(self.n_fft))
        freqs = torch.fft.rfftfreq(self.n_fft, d=1.0 / SR)
        band_masks = []
        for lo, hi in self.BANDS:
            m = ((freqs >= lo) & (freqs < hi)).float()
            m = m / m.sum().clamp_min(1.0)
            band_masks.append(m)
        self.register_buffer("band_mat", torch.stack(band_masks, dim=1))  # [F, 6]
        stereo_mask = ((freqs >= 200.0) & (freqs < 12000.0)).float()
        self.register_buffer("stereo_mask", stereo_mask / stereo_mask.sum().clamp_min(1.0))
        self.register_buffer("chroma_mat", build_chroma_filterbank(self.n_fft, SR))  # [F, 12]
        self.to(device)

    @torch.inference_mode()
    def forward(self, wav_stereo: torch.Tensor, n_chunks: int) -> np.ndarray:
        """wav_stereo: [2, n_chunks*32768 + 1024] float32 on device."""
        mid = 0.5 * (wav_stereo[0] + wav_stereo[1])
        side = 0.5 * (wav_stereo[0] - wav_stereo[1])

        stft_m = torch.stft(
            mid,
            n_fft=self.n_fft,
            hop_length=self.hop,
            win_length=self.n_fft,
            window=self.window,
            center=False,
            return_complex=True,
        )  # [F, T_frames]
        stft_s = torch.stft(
            side,
            n_fft=self.n_fft,
            hop_length=self.hop,
            win_length=self.n_fft,
            window=self.window,
            center=False,
            return_complex=True,
        )
        t_frames = n_chunks * 32
        stft_m = stft_m[:, :t_frames]
        stft_s = stft_s[:, :t_frames]

        mag_m = stft_m.abs()
        pow_m = mag_m.pow(2)
        pow_s = stft_s.abs().pow(2)

        # 1. Sub-band log energies: [T, 6]
        bands = torch.log10((pow_m.T @ self.band_mat).clamp_min(1e-10))

        # 2. Stereo S/M log ratio: [T, 1]
        em = (pow_m.T @ self.stereo_mask).clamp_min(1e-10)
        es = (pow_s.T @ self.stereo_mask).clamp_min(1e-10)
        ms_ratio = (torch.log10(es) - torch.log10(em)).unsqueeze(-1)

        # 3. Positive spectral flux (onset strength): [T, 1]
        log_mag = torch.log1p(mag_m * 100.0)  # [F, T]
        diff = torch.zeros_like(log_mag)
        diff[:, 1:] = F.relu(log_mag[:, 1:] - log_mag[:, :-1])
        flux = diff.mean(dim=0, keepdim=False).unsqueeze(-1)  # [T, 1]

        # 4. Chroma: [T, 12]
        chroma_raw = pow_m.T @ self.chroma_mat  # [T, 12]
        chroma_norm = chroma_raw / (chroma_raw.norm(dim=-1, keepdim=True) + 1e-6)
        # Gate chroma gently during near-silence so silent bins stay ~0
        active = (em > 1e-7).float().unsqueeze(-1)
        chroma = chroma_norm * active

        # Pool pairs of 2 STFT frames -> [n_chunks, 16, 20]
        bands_16 = bands.view(n_chunks, 16, 2, 6).mean(dim=2)
        ms_16 = ms_ratio.view(n_chunks, 16, 2, 1).mean(dim=2)
        flux_16 = flux.view(n_chunks, 16, 2, 1).max(dim=2).values
        chroma_16 = chroma.view(n_chunks, 16, 2, 12).mean(dim=2)

        feats = torch.cat([bands_16, ms_16, flux_16, chroma_16], dim=-1)  # [n_chunks, 16, 20]
        return feats.reshape(n_chunks, 320).cpu().float().numpy()


def decode_crop_ffmpeg(path: Path, offset_sec: float, n_samples: int) -> np.ndarray | None:
    """Fast stereo 48 kHz crop decode via ffmpeg."""
    dur_sec = (n_samples / SR) + 0.25  # slight margin, trimmed exactly after decode
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-ss",
        f"{offset_sec:.3f}",
        "-i",
        str(path),
        "-vn",
        "-t",
        f"{dur_sec:.3f}",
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
        raw = subprocess.check_output(cmd, timeout=30)
    except Exception:
        return None
    pcm = np.frombuffer(raw, dtype=np.float32)
    frames = len(pcm) // 2
    if frames < n_samples:
        return None
    wav = pcm[: n_samples * 2].reshape(n_samples, 2).T.copy()
    if not np.isfinite(wav).all():
        return None
    # Reject silent / broken crops
    rms = float(np.sqrt(np.mean(wav**2)))
    if rms < 1e-4:
        return None
    return wav


@dataclass
class TrackEntry:
    path: str
    collection: str
    split: str
    duration_sec: float
    offset_sec: float


def discover_tracks(seed: int = 42) -> tuple[list[TrackEntry], list[TrackEntry]]:
    """Discover real music tracks, excluding suno/ and eval anchors, and build 90/10 stratified split."""
    excluded_paths = {p.resolve() for _, p, _ in EVAL_SPECS}
    by_coll: dict[str, list[Path]] = {}
    for p in sorted(MUSIC_ROOT.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in AUDIO_EXTS:
            continue
        rel = p.relative_to(MUSIC_ROOT)
        if len(rel.parts) == 1:
            continue  # skip root eval anchors
        top = rel.parts[0]
        if top.lower() == "suno":
            continue
        if p.resolve() in excluded_paths:
            continue
        by_coll.setdefault(top, []).append(p)

    rng = random.Random(seed)
    # Probe durations in parallel
    all_paths = [(coll, p) for coll, ps in sorted(by_coll.items()) for p in ps]

    def _probe(item: tuple[str, Path]) -> tuple[str, Path, float]:
        coll, p = item
        try:
            _, _, dur = _ffprobe_audio_info(p)
            return coll, p, float(dur)
        except Exception:
            return coll, p, 0.0

    with ThreadPoolExecutor(max_workers=12) as ex:
        probed = list(ex.map(_probe, all_paths))

    min_dur = (TRAIN_SAMPLES + CODI_OVERHANG) / SR + 2.0
    valid_by_coll: dict[str, list[tuple[Path, float]]] = {}
    skipped_short = 0
    for coll, p, dur in probed:
        if dur < min_dur:
            skipped_short += 1
            continue
        valid_by_coll.setdefault(coll, []).append((p, dur))

    print(f"Discovered {sum(len(v) for v in valid_by_coll.values())} valid real tracks (skipped {skipped_short} short/unreadable).")

    train_entries: list[TrackEntry] = []
    val_entries: list[TrackEntry] = []
    crop_dur = (TRAIN_SAMPLES + CODI_OVERHANG) / SR
    for coll, items in sorted(valid_by_coll.items()):
        rng.shuffle(items)
        n_val = max(1, int(round(len(items) * 0.10)))
        for idx, (p, dur) in enumerate(items):
            # Sample reproducible offset across [15%, 65%] of track so we capture verses, dynamics, and choruses
            max_off = max(0.0, dur - crop_dur - 1.0)
            lo = min(max_off, dur * 0.15)
            hi = min(max_off, max(lo, dur * 0.65))
            off = rng.uniform(lo, hi) if hi > lo else lo
            split = "val" if idx < n_val else "train"
            entry = TrackEntry(
                path=str(p),
                collection=coll,
                split=split,
                duration_sec=round(dur, 2),
                offset_sec=round(off, 3),
            )
            if split == "val":
                val_entries.append(entry)
            else:
                train_entries.append(entry)
        print(f"  {coll}: {len(items) - n_val} train / {n_val} val")

    return train_entries, val_entries


@torch.inference_mode()
def encode_both(
    wav_full: np.ndarray,
    acestep: ACEStepVAEAdapter,
    codi: CoDiCodecAdapter,
    dsp: ChunkDSPExtractor,
    n_chunks: int,
    n_acestep_frames: int,
    device: str = "cuda",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Encode a stereo 48 kHz [2, n_chunks*32768 + 1024] crop through ACE-Step VAE, CoDiCodec, and DSP extractor."""
    n_samples_core = n_chunks * CODI_HOP
    wav_t = torch.from_numpy(wav_full).to(device=device, dtype=torch.float32)

    # 1. ACE-Step 25 Hz VAE on exact n_samples_core
    x_ace = wav_t[:, :n_samples_core].unsqueeze(0)  # [1, 2, T]
    dist = acestep._vae.encode(x_ace, return_dict=True).latent_dist
    z_ace = dist.mode()[0].T.detach().cpu().float().numpy()  # [T_lat, 64]
    assert z_ace.shape == (n_acestep_frames, 64), f"Unexpected ACE-Step shape {z_ace.shape}"

    # 2. CoDiCodec continuous on full n_samples_core + 1024 overhang -> exact n_chunks unpadded
    z_codi_t = codi._encdec.encode(wav_t, discrete=False, preprocess_on_gpu=True)
    z_codi = z_codi_t.detach().cpu().float().numpy()  # [n_chunks, 8, 64]
    assert z_codi.shape == (n_chunks, 8, 64), f"Unexpected CoDiCodec shape {z_codi.shape}"

    # 3. GPU DSP features aligned to exact CoDiCodec chunks
    y_dsp = dsp(wav_t, n_chunks=n_chunks)  # [n_chunks, 320]
    assert y_dsp.shape == (n_chunks, 320)

    return z_ace, z_codi, y_dsp


def process_split(
    entries: list[TrackEntry],
    acestep: ACEStepVAEAdapter,
    codi: CoDiCodecAdapter,
    dsp: ChunkDSPExtractor,
    desc: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[TrackEntry]]:
    total_samples = TRAIN_SAMPLES + CODI_OVERHANG
    ace_list, codi_list, dsp_list, kept = [], [], [], []

    def _load(e: TrackEntry) -> tuple[TrackEntry, np.ndarray | None]:
        return e, decode_crop_ffmpeg(Path(e.path), e.offset_sec, total_samples)

    with ThreadPoolExecutor(max_workers=8) as ex:
        for entry, wav in tqdm(ex.map(_load, entries), total=len(entries), desc=desc):
            if wav is None:
                continue
            z_ace, z_codi, y_dsp = encode_both(
                wav, acestep, codi, dsp, TRAIN_CHUNKS, TRAIN_ACESTEP_FRAMES
            )
            if not (np.isfinite(z_ace).all() and np.isfinite(z_codi).all() and np.isfinite(y_dsp).all()):
                continue
            ace_list.append(z_ace)
            codi_list.append(z_codi)
            dsp_list.append(y_dsp)
            kept.append(entry)

    return (
        np.stack(ace_list, axis=0).astype(np.float32),
        np.stack(codi_list, axis=0).astype(np.float32),
        np.stack(dsp_list, axis=0).astype(np.float32),
        kept,
    )


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Phase 1 Step 1 — Caching latents on {device}")

    train_entries, val_entries = discover_tracks(seed=42)

    print("Loading ACE-Step 1.5 VAE & CoDiCodec...")
    acestep = ACEStepVAEAdapter(device=device)
    acestep.load()
    codi = CoDiCodecAdapter(discrete=False, mode="parallel", device=device)
    codi.load()
    dsp = ChunkDSPExtractor(device=device)

    ace_tr, codi_tr, dsp_tr, kept_tr = process_split(train_entries, acestep, codi, dsp, "Encoding train")
    ace_va, codi_va, dsp_va, kept_va = process_split(val_entries, acestep, codi, dsp, "Encoding val")

    np.save(OUT_DIR / "acestep_train.npy", ace_tr)
    np.save(OUT_DIR / "acestep_val.npy", ace_va)
    np.save(OUT_DIR / "codicodec_train.npy", codi_tr)
    np.save(OUT_DIR / "codicodec_val.npy", codi_va)
    np.save(OUT_DIR / "dsp_train.npy", dsp_tr)
    np.save(OUT_DIR / "dsp_val.npy", dsp_va)

    # Encode the 6 held-out listening eval excerpts using high-precision load_audio
    eval_data = {}
    eval_dur_with_overhang = (EVAL_SAMPLES + CODI_OVERHANG) / SR + 0.1
    print("Encoding 6 held-out listening eval clips...")
    for name, path, off in EVAL_SPECS:
        sig = load_audio(path, target_sr=SR, offset_sec=off, max_duration_sec=eval_dur_with_overhang, force_stereo=True)
        wav = sig.waveform[:, : EVAL_SAMPLES + CODI_OVERHANG]
        assert wav.shape == (2, EVAL_SAMPLES + CODI_OVERHANG), f"{name}: got {wav.shape}"
        z_ace, z_codi, y_dsp = encode_both(wav, acestep, codi, dsp, EVAL_CHUNKS, EVAL_ACESTEP_FRAMES)
        eval_data[name] = {
            "path": str(path),
            "offset_sec": off,
            "wav_core": wav[:, :EVAL_SAMPLES].astype(np.float32),
            "acestep": z_ace,
            "codicodec": z_codi,
            "dsp": y_dsp,
        }
        print(f"  {name}: ace={z_ace.shape}, codi={z_codi.shape}, rms={20*np.log10(np.sqrt(np.mean(wav**2))+1e-12):.1f} dBFS")

    torch.save(eval_data, OUT_DIR / "eval_clips.pt")

    manifest = {
        "train_tracks": len(kept_tr),
        "val_tracks": len(kept_va),
        "train_crop_sec": TRAIN_SAMPLES / SR,
        "eval_crop_sec": EVAL_SAMPLES / SR,
        "acestep_train_shape": list(ace_tr.shape),
        "acestep_val_shape": list(ace_va.shape),
        "codicodec_train_shape": list(codi_tr.shape),
        "codicodec_val_shape": list(codi_va.shape),
        "dsp_train_shape": list(dsp_tr.shape),
        "dsp_feature_layout": {
            "sub_bins": 16,
            "sub_bin_ms": round(2048 / SR * 1000.0, 2),
            "per_bin_features": 20,
            "slices": {
                "log_bands_6": [0, 6],
                "ms_stereo_ratio": [6, 7],
                "onset_flux": [7, 8],
                "chroma_12": [8, 20],
            },
        },
        "eval_clips": [
            {"name": n, "path": str(p), "offset_sec": o} for n, p, o in EVAL_SPECS
        ],
        "train": [asdict(e) for e in kept_tr],
        "val": [asdict(e) for e in kept_va],
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Done in {time.time() - t0:.1f}s! Cached {len(kept_tr)} train + {len(kept_va)} val + 6 eval tracks to {OUT_DIR}")


if __name__ == "__main__":
    main()
