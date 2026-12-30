#!/usr/bin/env python3
"""Build & cache the locked 6-track Benchmark Eval Suite (`dit_bench/eval_suite.json`).

Decodes each track's cached NVMe VAE latent window through strict-fp32 `ScragVAE` into
`runs/bench/_gt_ref/` and computes the exact GT Mix DSP + HDEMUCS Vocal-Stem reference
metrics (the exact achievable ceiling of our VAE latent space!).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from dit_bench.probes import (
    aggregate_vocal_diversity,
    analyze_vocal_stem,
    measure_mix_dsp,
    separate_hdemucs_vocals,
)
from dit_v2.model import PATCH_FRAMES, VAE_DIM
from dit_v2.train_dit_v2 import (
    SR,
    CorpusCacheV2,
    _resolve_vae_decoder_path,
    decode_tiled_oobleck,
    peak_safe_wav,
)

# Locked 6-track benchmark suite (4 unseen VAL + 2 high-rep seen TRAIN), chosen for:
#   - Diverse vocal genders/timbres (Fiona female alt-pop, Led Zep classic rock, Hoobastank alt-rock,
#     Green Day punk male [215 train trks], Angra operatic power metal [68 train trks])
#   - Tight LRC alignment (0.06s - 0.24s MAE) & peak-lyric crop fractions (48% - 78% active vocals)
#   - 1 unseen instrumental groove track (Thievery Corporation)
LOCKED_SUITE_SPECS = [
    {"slug": "val0_zep",   "track_prefix": "2a31387b", "crop_frac": 0.45, "role": "val_male_classic_rock"},
    {"slug": "val1_fiona", "track_idx": 13368,         "crop_frac": 0.15, "role": "val_female_alt_pop"},
    {"slug": "val2_hoob",  "track_prefix": "58d71881", "crop_frac": 0.35, "role": "val_male_dense_rock"},
    {"slug": "val3_thiev", "track_prefix": "13d0a6b4", "crop_frac": 0.15, "role": "val_instrumental"},
    {"slug": "trn0_green", "track_prefix": "c8cde7de", "crop_frac": 0.25, "role": "trn_male_punk_215trks"},
    {"slug": "trn1_angra", "track_prefix": "b322ddc8", "crop_frac": 0.35, "role": "trn_male_operatic_68trks"},
]


def build_eval_suite(
    corpus_dir: Path,
    suite_path: Path,
    gt_ref_dir: Path,
    win_tokens: int = 512,
    vae_decoder: str = "scragvae",
    device_str: str = "cuda",
) -> dict:
    from diffusers import AutoencoderOobleck

    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    cache = CorpusCacheV2(corpus_dir / "vae_latents_acestep15", corpus_dir / "cond_cache_v2")
    manifest = {r["track_id"]: r for r in pq.read_table(corpus_dir / "dataset_manifest.parquet").to_pylist()}

    gt_ref_dir.mkdir(parents=True, exist_ok=True)
    win_frames = win_tokens * PATCH_FRAMES

    vae_src = _resolve_vae_decoder_path(vae_decoder)
    prev_mm = torch.backends.cuda.matmul.allow_tf32
    prev_cd = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    vae = AutoencoderOobleck.from_pretrained(vae_src).to(device, dtype=torch.float32).eval()

    tracks_out = []
    wavs_gt = []
    try:
        for spec in LOCKED_SUITE_SPECS:
            if "track_idx" in spec:
                idx = int(spec["track_idx"])
            else:
                idx = next(i for i, t in enumerate(cache.tracks) if t["track_id"].startswith(spec["track_prefix"]))
            tid = cache.tracks[idx]["track_id"]
            m = manifest[tid]
            s0 = int(cache.start_frames[idx])
            nf = int(cache.n_frames[idx])
            off = int(round(max(0, nf - win_frames) * float(spec["crop_frac"])))

            # Decode exact VAE latent window through strict fp32 ScragVAE (achievable latent ceiling!)
            z_raw = cache.latents_mm[s0 + off : s0 + off + win_frames].astype(np.float32)
            z_1ct = torch.from_numpy(z_raw.T[None, :, :]).to(device, dtype=torch.float32)
            wav = peak_safe_wav(decode_tiled_oobleck(vae, z_1ct))
            wavs_gt.append(wav)
            sf.write(str(gt_ref_dir / f"{spec['slug']}.wav"), wav.T, SR, subtype="PCM_16")

            gdsp = measure_mix_dsp(wav, sr=SR)
            tracks_out.append({
                "slug": spec["slug"],
                "role": spec["role"],
                "split": "train" if bool(cache.is_train[idx]) else "val",
                "track_idx": idx,
                "track_id": tid,
                "artist": str(m.get("artist") or ""),
                "title": str(m.get("title") or ""),
                "crop_frac": float(spec["crop_frac"]),
                "is_instrumental": bool(m.get("is_instrumental", False)),
                "gt_bpm": round(float(m.get("bpm_beat_this") or m.get("bpm_dsp") or 0.0), 2),
                "gt_key": str(m.get("key_name") or ""),
                "align_lrc_mae_s": round(float(m.get("align_lrc_mae_s") or -1.0), 3),
                "prompt_6slot": str(m.get("prompt_6slot") or ""),
                "gt_dsp": gdsp,
            })
    finally:
        del vae
        torch.backends.cuda.matmul.allow_tf32 = prev_mm
        torch.backends.cudnn.allow_tf32 = prev_cd
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Run HDEMUCS vocal-stem probes on the 5 vocal GT reference windows
    voc_idx = [i for i, t in enumerate(tracks_out) if not t["is_instrumental"]]
    stems = separate_hdemucs_vocals([wavs_gt[i] for i in voc_idx], device=device, sr=SR)
    voc_analyses = []
    for si, ti in enumerate(voc_idx):
        tr = tracks_out[ti]
        st_d = stems[si]
        va = analyze_vocal_stem(st_d["vocal_mono"], int(st_d["sr"]), tr["gt_key"])
        va["vocal_rms_ratio"] = round(float(st_d["vocal_rms_ratio"]), 4)
        va["drums_rms_ratio"] = round(float(st_d["drums_rms_ratio"]), 4)
        va["bass_rms_ratio"] = round(float(st_d["bass_rms_ratio"]), 4)
        va["other_rms_ratio"] = round(float(st_d["other_rms_ratio"]), 4)
        tr["gt_vocal"] = va
        voc_analyses.append(va)

    gt_vocal_summary = aggregate_vocal_diversity(voc_analyses)
    suite = {
        "version": 1,
        "ref_win_tokens": win_tokens,
        "ref_vae_decoder": vae_decoder,
        "gt_ref_dir": str(gt_ref_dir),
        "gt_vocal_summary": gt_vocal_summary,
        "tracks": tracks_out,
    }
    suite_path.parent.mkdir(parents=True, exist_ok=True)
    suite_path.write_text(json.dumps(suite, indent=2), encoding="utf-8")
    print(f"[eval_suite] Wrote {suite_path} ({len(tracks_out)} tracks) & GT WAVs -> {gt_ref_dir}")
    print(f"[eval_suite] GT Vocal Ceiling: {json.dumps(gt_vocal_summary)}")
    for tr in tracks_out:
        v = tr.get("gt_vocal", {})
        print(
            f"  {tr['slug']:11s} ({tr['split']:5s}) | {tr['artist'][:18]:18s} | key={tr['gt_key']:6s} "
            f"lufs={tr['gt_dsp']['lufs_i']:5.1f} | voc_rms={v.get('vocal_rms_ratio',0):.2f} "
            f"f0={v.get('f0_median_hz',0):5.1f}Hz key_lock={v.get('key_lock',0):.2f}"
        )
    return suite


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus-dir", type=Path, default=Path("/home/daniel/Projects/codec_bench/runs/corpus_17k"))
    ap.add_argument("--suite-path", type=Path, default=Path("/home/daniel/Projects/codec_bench/dit_bench/eval_suite.json"))
    ap.add_argument("--gt-ref-dir", type=Path, default=Path("/home/daniel/Projects/codec_bench/runs/bench/_gt_ref"))
    ap.add_argument("--win-tokens", type=int, default=512)
    args = ap.parse_args()
    build_eval_suite(args.corpus_dir, args.suite_path, args.gt_ref_dir, win_tokens=args.win_tokens)
