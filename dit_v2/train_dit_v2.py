#!/usr/bin/env python3
"""Clean, Leakage-Free Rectified-Flow Music DiT V2 Training Script.

Incorporates every empirical lesson from V1 & earlier pilots:
  - Leakage-free Union-Find artist split (`cond_cache_v2/is_train.bool.npy`) + train-only VAE stats
  - Exact LMMSE velocity skip + zero-init `out_proj` + 50/50 shifted flow schedule
    (`50% LogitNormal(-0.35, 1.1) + 50% Uniform` for dense fine-detail & uniform macro coverage)
  - Split `music_mlp` (BPM, key gated by conf, tuning_cents, instrumental — CFG-guided) vs
    `master_mlp` (LUFS, LRA, crest, width, sm_tail, atk, bw — fixed across CFG branches) with
    explicit `drop_semantic_only = 0.10` + `drop_uncond = 0.05` so the CFG null is 100% in-distribution
  - 12.5 Hz song-position cue (`song_frac`, `from_start`, `to_end`) + beat/downbeat phase (`~40%` dropout)
  - 50 Hz dense stretched lyrics + `+/-100 ms` timing jitter + `+/-2.52 s` `LyricFrameEncoder` from Step 0
  - Zero-truncation `flan-t5-base` (`max_len = 128`) + bottlenecked PCA style (`crop0/1` jitter + noise)
  - Persistent `rng_state` in `latest.pt` + unique `run_salt` per run dir so `--init-from ... --reset-optim`
    NEVER replays an earlier run's crop sequence
  - Fixed x0-hat-space CFG-rescaling (`cfg=3.0`, `rescale=0.35`, `t_shift=2.5`, `tuning_cents=0.0`)
    + strict fp32 `ScragVAE` decoding + `% gain below LMMSE` per timestep stratum!

Usage:
  uv run python -u dit_v2/train_dit_v2.py \\
      --corpus-dir /home/daniel/Projects/codec_bench/runs/corpus_17k \\
      --run-dir /home/daniel/Projects/codec_bench/runs/dit_v2_stage1
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import glob
import json
import math
import os
from pathlib import Path
import queue
import secrets
import sys
import threading
import time
import warnings
from typing import Any

os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
warnings.filterwarnings("ignore", message=".*weight_norm.*deprecated.*")

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from dit_v2.model import (
    BEAT_PHASE_DIM,
    DiTV2Config,
    LYRIC_NULL_ID,
    MODEL_PRESETS,
    PATCH_DIM,
    PATCH_FRAMES,
    POS_CUE_DIM,
    SECTION_NULL_ID,
    VAE_DIM,
    MusicDiTV2,
    build_optimizer_param_groups,
    lmmse_mse_floor,
    sample_rectified_flow,
)

SR = 48000
HOP = 1920
FRAME_SEC = HOP / SR  # 0.04 s


class CorpusCacheV2:
    """Zero-copy NVMe memmap latents + RAM/memmap leakage-free V2 conditioning."""

    def __init__(self, vae_dir: Path, cond_dir: Path, t5_variant: str = "default") -> None:
        self.cond_meta = json.loads((cond_dir / "cond_meta.json").read_text())
        self.vae_stats = json.loads((cond_dir / "vae_train_stats_v2.json").read_text())
        self.t5_variant = t5_variant

        pq_path = vae_dir / "tracks_index.parquet"
        self.tracks = pq.read_table(pq_path).to_pylist()
        self.n_tracks = len(self.tracks)
        self.total_frames = int(self.vae_stats["total_frames"])

        self.latents_mm = np.memmap(
            vae_dir / "latents.fp16.bin", dtype=np.float16, mode="r", shape=(self.total_frames, VAE_DIM)
        )
        self.rms_mm = np.memmap(
            vae_dir / "rms_db.fp16.bin", dtype=np.float16, mode="r", shape=(self.total_frames,)
        )

        self.z_mean = np.array(self.vae_stats["z_mean_ch"], dtype=np.float32)
        self.z_std = np.array(self.vae_stats["z_std_ch"], dtype=np.float32)

        self.start_frames = np.array([int(r["start_frame"]) for r in self.tracks], dtype=np.int64)
        self.n_frames = np.array([int(r["n_frames"]) for r in self.tracks], dtype=np.int64)
        self.is_train = np.load(cond_dir / "is_train.bool.npy")
        self.is_gold = np.load(cond_dir / "is_gold.bool.npy")

        # T5 hidden states (max_len=128, 0% truncation; supports alternate prompt variants like `voctags`)
        self.t5_dim = int(self.cond_meta["t5"]["hidden_dim"])
        self.t5_max_len = int(self.cond_meta["t5"]["max_len"])
        if t5_variant == "default":
            t5_off_p = cond_dir / "t5_offsets.int64.npy"
            t5_bin_p = cond_dir / "t5_hidden.fp16.bin"
        else:
            t5_off_p = cond_dir / f"t5_offsets_{t5_variant}.int64.npy"
            t5_bin_p = cond_dir / f"t5_hidden_{t5_variant}.fp16.bin"
        self.t5_offsets = np.load(t5_off_p)
        self.t5_null = np.load(cond_dir / "t5_null.fp16.npy")
        self.t5_mm = np.memmap(
            t5_bin_p, dtype=np.float16, mode="r", shape=(int(self.t5_offsets[-1]), self.t5_dim)
        )

        # Bottlenecked PCA style
        self.main_pca = np.load(cond_dir / "main_pca.fp16.npy")
        self.has_main = np.load(cond_dir / "has_main_emb.bool.npy")
        self.vocal_pca = np.load(cond_dir / "vocal_pca.fp16.npy")
        self.has_vocal = np.load(cond_dir / "has_vocal_emb.bool.npy")

        # Split musical anchors (7-D), mastering scalars (7-D), & optional continuous vocal DSP (11-D)
        self.music_feats = np.load(cond_dir / "music_feats.fp32.npy")
        self.music_valid = np.load(cond_dir / "music_valid.bool.npy")
        self.master_feats = np.load(cond_dir / "master_feats.fp32.npy")
        self.master_valid = np.load(cond_dir / "master_valid.bool.npy")
        vd_f_p = cond_dir / "vocal_dsp_feats.fp32.npy"
        vd_v_p = cond_dir / "vocal_dsp_valid.bool.npy"
        if vd_f_p.exists() and vd_v_p.exists():
            self.vocal_dsp_feats = np.load(vd_f_p).astype(np.float32)
            self.vocal_dsp_valid = np.load(vd_v_p).astype(bool)
        else:
            self.vocal_dsp_feats = np.zeros((self.n_tracks, 11), dtype=np.float32)
            self.vocal_dsp_valid = np.zeros((self.n_tracks,), dtype=bool)

        # Frame-aligned 25 Hz beat/bar phase, 12.5 Hz sections, 50 Hz dense lyrics
        self.beat_mm = np.memmap(
            cond_dir / self.cond_meta["beat_phase_file"],
            dtype=np.uint8,
            mode="r",
            shape=(self.total_frames, 2),
        )
        self.tok_offsets = np.load(cond_dir / "token_offsets.int64.npy")
        tok_tot = int(self.tok_offsets[-1])
        self.sec_mm = np.memmap(cond_dir / "sections_12hz.uint8.bin", dtype=np.uint8, mode="r", shape=(tok_tot,))
        self.lyric_subsample = int(self.cond_meta.get("lyric_subsample", 4))
        self.lyric_vocab_size = int(self.cond_meta.get("lyric_vocab_size", 192))
        self.lyric_null_id = int(self.cond_meta.get("lyric_null_id", LYRIC_NULL_ID))
        self.lyr_mm = np.memmap(
            cond_dir / self.cond_meta["lyrics_file"],
            dtype=np.uint8,
            mode="r",
            shape=(tok_tot * self.lyric_subsample,),
        )

    def eligible_indices(self, split: str, min_frames: int, gold_only: bool = False) -> np.ndarray:
        mask = (self.is_train if split == "train" else ~self.is_train) & (self.n_frames >= min_frames)
        if gold_only:
            mask &= self.is_gold
        return np.flatnonzero(mask)

    def sample_crop_start(self, track_idx: int, win_frames: int, rng: np.random.Generator) -> int:
        nf = int(self.n_frames[track_idx])
        max_off = nf - win_frames
        if max_off <= 0:
            return 0
        s0 = int(self.start_frames[track_idx])
        best_off = int(rng.integers(0, max_off + 1))
        for _ in range(4):
            cand = int(rng.integers(0, max_off + 1))
            if float(np.mean(self.rms_mm[s0 + cand : s0 + cand + win_frames : 8])) > -45.0:
                return cand
            best_off = cand
        return best_off

    @staticmethod
    def _decode_beat_phase(bp_u8: np.ndarray) -> np.ndarray:
        """Convert (L, 2) uint8 phase [0=invalid, 1..255=[0,1)] -> (L, 5) [sin_b, cos_b, sin_d, cos_d, valid]."""
        L = bp_u8.shape[0]
        out = np.zeros((L, BEAT_PHASE_DIM), dtype=np.float32)
        vb = bp_u8[:, 0] > 0
        vd = bp_u8[:, 1] > 0
        if vb.any():
            ang_b = (2.0 * math.pi / 255.0) * (bp_u8[vb, 0].astype(np.float32) - 1.0)
            out[vb, 0] = np.sin(ang_b)
            out[vb, 1] = np.cos(ang_b)
        if vd.any():
            ang_d = (2.0 * math.pi / 255.0) * (bp_u8[vd, 1].astype(np.float32) - 1.0)
            out[vd, 2] = np.sin(ang_d)
            out[vd, 3] = np.cos(ang_d)
        out[:, 4] = (vb | vd).astype(np.float32)
        return out

    def fetch_batch(
        self,
        track_indices: np.ndarray,
        win_tokens: int,
        rng: np.random.Generator,
        *,
        training: bool,
        style_noise: float,
        lyric_jitter_slots: int,
        drop_uncond: float,
        drop_semantic_only: float,
        drop_tag: float,
        drop_style: float,
        drop_music: float,
        drop_master: float,
        drop_pos: float,
        drop_beat: float,
        drop_sec: float,
        drop_lyr: float,
        drop_vocal_dsp: float = 0.25,
        fixed_crop_frac: float | None = None,
        lock_a440: bool = False,
    ) -> dict[str, torch.Tensor]:
        B = len(track_indices)
        win_frames = win_tokens * PATCH_FRAMES
        lyr_len = win_tokens * self.lyric_subsample

        x0 = np.empty((B, win_tokens, PATCH_DIM), dtype=np.float32)
        pos_c = np.empty((B, win_tokens, POS_CUE_DIM), dtype=np.float32)
        beat_p = np.zeros((B, win_tokens, BEAT_PHASE_DIM), dtype=np.float32)
        sec = np.empty((B, win_tokens), dtype=np.int64)
        lyr = np.empty((B, lyr_len), dtype=np.int64)

        mu_f = np.empty((B, self.music_feats.shape[1]), dtype=np.float32)
        mu_v = np.empty((B, self.music_valid.shape[1]), dtype=np.bool_)
        ma_f = np.empty((B, self.master_feats.shape[1]), dtype=np.float32)
        ma_v = np.empty((B, self.master_valid.shape[1]), dtype=np.bool_)
        vd_f = np.empty((B, self.vocal_dsp_feats.shape[1]), dtype=np.float32)
        vd_v = np.empty((B,), dtype=np.bool_)
        main_s = np.empty((B, self.main_pca.shape[2]), dtype=np.float32)
        voc_s = np.empty((B, self.vocal_pca.shape[1]), dtype=np.float32)

        t5_list: list[np.ndarray] = []

        # Joint + independent modality dropout:
        #   - `drop_uncond` (5%): everything dropped (pure unconditional)
        #   - `drop_semantic_only` (10%): semantic/musical modalities dropped, `master_mlp` KEPT
        #     -> makes the inference CFG null branch 100% in-distribution!
        if training:
            r_joint = rng.random(B)
            u_all = r_joint < drop_uncond
            u_sem = (r_joint >= drop_uncond) & (r_joint < (drop_uncond + drop_semantic_only))
            sem_off = u_all | u_sem

            tag_keep = (~sem_off) & (rng.random(B) >= drop_tag)
            style_keep = (~sem_off) & (rng.random(B) >= drop_style)
            music_keep = (~sem_off) & (rng.random(B) >= drop_music)
            pos_keep = (~sem_off) & (rng.random(B) >= drop_pos)
            beat_keep = (~sem_off) & (rng.random(B) >= drop_beat)
            sec_keep = (~sem_off) & (rng.random(B) >= drop_sec)
            lyr_keep = (~sem_off) & (rng.random(B) >= drop_lyr)
            vd_keep = (~sem_off) & (rng.random(B) >= drop_vocal_dsp)
            master_keep = (~u_all) & (u_sem | (rng.random(B) >= drop_master))
        else:
            tag_keep = np.ones(B, dtype=bool)
            style_keep = np.ones(B, dtype=bool)
            music_keep = np.ones(B, dtype=bool)
            master_keep = np.ones(B, dtype=bool)
            pos_keep = np.ones(B, dtype=bool)
            beat_keep = np.ones(B, dtype=bool)
            sec_keep = np.ones(B, dtype=bool)
            lyr_keep = np.ones(B, dtype=bool)
            vd_keep = np.ones(B, dtype=bool)

        main_keep = np.zeros(B, dtype=bool)
        voc_keep = np.zeros(B, dtype=bool)
        tok_rel_sec = (np.arange(win_tokens, dtype=np.float32) * PATCH_FRAMES + 0.5) * FRAME_SEC

        for b, idx in enumerate(track_indices):
            idx = int(idx)
            s0 = int(self.start_frames[idx])
            nf = int(self.n_frames[idx])
            if fixed_crop_frac is not None:
                off = int(round(max(0, nf - win_frames) * fixed_crop_frac))
            else:
                off = self.sample_crop_start(idx, win_frames, rng)

            # Standardized (win_frames, 64) -> patched (win_tokens, 128)
            z = self.latents_mm[s0 + off : s0 + off + win_frames].astype(np.float32)
            z = (z - self.z_mean[None, :]) / self.z_std[None, :]
            x0[b] = z.reshape(win_tokens, PATCH_DIM)

            # Per-token song position cue: [song_frac, min(t, 30s)/30s, min(dur-t, 30s)/30s]
            dur_s = max(nf * FRAME_SEC, 1.0)
            t_abs = off * FRAME_SEC + tok_rel_sec
            pos_c[b, :, 0] = np.clip(t_abs / dur_s, 0.0, 1.0)
            pos_c[b, :, 1] = np.clip(t_abs / 30.0, 0.0, 1.0)
            pos_c[b, :, 2] = np.clip((dur_s - t_abs) / 30.0, 0.0, 1.0)

            # Exact 0 ms sub-frame aligned 12.5 Hz beat/downbeat phase (strided from 25 Hz!)
            if beat_keep[b]:
                bp_u8 = self.beat_mm[s0 + off : s0 + off + win_frames : PATCH_FRAMES]
                beat_p[b] = self._decode_beat_phase(bp_u8)

            # Frame-aligned 12.5 Hz sections
            tok0 = int(self.tok_offsets[idx])
            n_tok_tr = int(self.tok_offsets[idx + 1] - tok0)
            toff = min(off // PATCH_FRAMES, max(0, n_tok_tr - win_tokens))
            tlen = min(win_tokens, max(0, n_tok_tr - toff))
            if sec_keep[b] and tlen > 0:
                sec[b, :tlen] = self.sec_mm[tok0 + toff : tok0 + toff + tlen]
                if tlen < win_tokens:
                    sec[b, tlen:] = 0
            else:
                sec[b].fill(SECTION_NULL_ID)

            # Exact 50 Hz dense lyrics + optional training-time timing jitter (+/-100 ms = +/-5 slots)
            lyr_base = tok0 * self.lyric_subsample
            n_lyr_tr = n_tok_tr * self.lyric_subsample
            jitter = int(rng.integers(-lyric_jitter_slots, lyric_jitter_slots + 1)) if (training and lyric_jitter_slots > 0) else 0
            loff_raw = off * 2 + jitter
            if lyr_keep[b] and n_lyr_tr > 0:
                # Handle negative or over-end jitter cleanly with <blank> padding
                src_lo = max(0, loff_raw)
                src_hi = min(n_lyr_tr, loff_raw + lyr_len)
                dst_lo = max(0, -loff_raw)
                lyr[b].fill(0)
                if src_hi > src_lo:
                    cnt = src_hi - src_lo
                    lyr[b, dst_lo : dst_lo + cnt] = self.lyr_mm[lyr_base + src_lo : lyr_base + src_hi]
            else:
                lyr[b].fill(self.lyric_null_id)

            # Musical anchors & mastering scalars
            mu_f[b] = self.music_feats[idx]
            mu_v[b] = self.music_valid[idx]
            if lock_a440:
                # Force tuning_cents (col 5) to exact 0.0 (A=440 Hz concert pitch!) at inference
                mu_f[b, 5] = 0.0
                mu_v[b, 5] = True
            ma_f[b] = self.master_feats[idx]
            ma_v[b] = self.master_valid[idx]
            vd_f[b] = self.vocal_dsp_feats[idx]
            vd_v[b] = self.vocal_dsp_valid[idx]

            # Continuous PCA style embeddings (crop0/crop1/mean jitter + Gaussian noise)
            if style_keep[b] and self.has_main[idx]:
                if training:
                    pick = int(rng.integers(0, 3))
                    if pick == 0:
                        mv = self.main_pca[idx, 0].astype(np.float32)
                    elif pick == 1:
                        mv = self.main_pca[idx, 1].astype(np.float32)
                    else:
                        mv = 0.5 * (self.main_pca[idx, 0].astype(np.float32) + self.main_pca[idx, 1].astype(np.float32))
                    if style_noise > 0.0:
                        mv = mv + rng.normal(0.0, style_noise, size=mv.shape).astype(np.float32)
                else:
                    mv = 0.5 * (self.main_pca[idx, 0].astype(np.float32) + self.main_pca[idx, 1].astype(np.float32))
                main_s[b] = mv
                main_keep[b] = True
            else:
                main_s[b].fill(0.0)
                main_keep[b] = False

            if style_keep[b] and self.has_vocal[idx]:
                vv = self.vocal_pca[idx].astype(np.float32)
                if training and style_noise > 0.0:
                    vv = vv + rng.normal(0.0, style_noise, size=vv.shape).astype(np.float32)
                voc_s[b] = vv
                voc_keep[b] = True
            else:
                voc_s[b].fill(0.0)
                voc_keep[b] = False

            if tag_keep[b]:
                a0, a1 = int(self.t5_offsets[idx]), int(self.t5_offsets[idx + 1])
                t5_list.append(np.array(self.t5_mm[a0:a1], dtype=np.float32))
            else:
                t5_list.append(self.t5_null.astype(np.float32))

        # Static T5 padding to self.t5_max_len (128) -> zero torch.compile recompiles!
        pad_len = self.t5_max_len
        t5_pad = np.zeros((B, pad_len, self.t5_dim), dtype=np.float32)
        t5_mask = np.zeros((B, pad_len), dtype=np.bool_)
        for b, arr in enumerate(t5_list):
            ln = min(len(arr), pad_len)
            t5_pad[b, :ln] = arr[:ln]
            t5_mask[b, :ln] = True

        return {
            "x0": torch.from_numpy(x0),
            "t5_hidden": torch.from_numpy(t5_pad),
            "t5_mask": torch.from_numpy(t5_mask),
            "music_feats": torch.from_numpy(mu_f),
            "music_valid": torch.from_numpy(mu_v),
            "music_keep": torch.from_numpy(music_keep),
            "master_feats": torch.from_numpy(ma_f),
            "master_valid": torch.from_numpy(ma_v),
            "master_keep": torch.from_numpy(master_keep),
            "main_style": torch.from_numpy(main_s),
            "main_style_keep": torch.from_numpy(main_keep),
            "vocal_style": torch.from_numpy(voc_s),
            "vocal_style_keep": torch.from_numpy(voc_keep),
            "vocal_dsp_feats": torch.from_numpy(vd_f),
            "vocal_dsp_valid": torch.from_numpy(vd_v),
            "vocal_dsp_keep": torch.from_numpy(vd_keep),
            "pos_cue": torch.from_numpy(pos_c),
            "pos_keep": torch.from_numpy(pos_keep),
            "beat_phase": torch.from_numpy(beat_p),
            "beat_keep": torch.from_numpy(beat_keep),
            "sec_ids": torch.from_numpy(sec),
            "lyr_ids": torch.from_numpy(lyr),
        }


def make_semantic_null_cond(
    batch: dict[str, torch.Tensor],
    t5_null: np.ndarray,
    t5_max_len: int,
    device: torch.device,
    lyric_null_id: int = LYRIC_NULL_ID,
    keep_master: bool = True,
) -> dict[str, torch.Tensor]:
    """Build in-distribution CFG null branch: drops all semantic/musical cues, optionally keeps mastering scalars."""
    B, L = batch["x0"].shape[:2]
    L_lyr = batch["lyr_ids"].shape[1]
    t5_u = torch.zeros((B, t5_max_len, t5_null.shape[-1]), dtype=torch.float32, device=device)
    t5_m = torch.zeros((B, t5_max_len), dtype=torch.bool, device=device)
    ln = min(len(t5_null), t5_max_len)
    t5_u[:, :ln] = torch.from_numpy(t5_null[:ln].astype(np.float32)).unsqueeze(0).to(device)
    t5_m[:, :ln] = True
    return {
        "t5_hidden": t5_u,
        "t5_mask": t5_m,
        "music_feats": torch.zeros_like(batch["music_feats"], device=device),
        "music_valid": torch.zeros_like(batch["music_valid"], device=device),
        "music_keep": torch.zeros(B, dtype=torch.bool, device=device),
        "master_feats": batch["master_feats"].to(device) if keep_master else torch.zeros_like(batch["master_feats"], device=device),
        "master_valid": batch["master_valid"].to(device) if keep_master else torch.zeros_like(batch["master_valid"], device=device),
        "master_keep": batch["master_keep"].to(device) if keep_master else torch.zeros(B, dtype=torch.bool, device=device),
        "main_style": torch.zeros_like(batch["main_style"], device=device),
        "main_style_keep": torch.zeros(B, dtype=torch.bool, device=device),
        "vocal_style": torch.zeros_like(batch["vocal_style"], device=device),
        "vocal_style_keep": torch.zeros(B, dtype=torch.bool, device=device),
        "vocal_dsp_feats": torch.zeros_like(batch["vocal_dsp_feats"], device=device),
        "vocal_dsp_valid": torch.zeros_like(batch["vocal_dsp_valid"], device=device),
        "vocal_dsp_keep": torch.zeros(B, dtype=torch.bool, device=device),
        "pos_cue": torch.zeros_like(batch["pos_cue"], device=device),
        "pos_keep": torch.zeros(B, dtype=torch.bool, device=device),
        "beat_phase": torch.zeros_like(batch["beat_phase"], device=device),
        "beat_keep": torch.zeros(B, dtype=torch.bool, device=device),
        "sec_ids": torch.full((B, L), SECTION_NULL_ID, dtype=torch.long, device=device),
        "lyr_ids": torch.full((B, L_lyr), lyric_null_id, dtype=torch.long, device=device),
    }


class BatchPrefetcher:
    """Single-thread pinned-memory prefetcher overlapping memmap slicing with GPU compute."""

    def __init__(self, fetch_fn, pin: bool = True, maxsize: int = 3) -> None:
        self._fetch_fn = fetch_fn
        self._pin = pin
        self._q: queue.Queue[dict[str, torch.Tensor] | None] = queue.Queue(maxsize=maxsize)
        self._stop = threading.Event()
        self._err: BaseException | None = None
        self._t = threading.Thread(target=self._loop, daemon=True)
        self._t.start()

    def _loop(self) -> None:
        try:
            while not self._stop.is_set():
                batch = self._fetch_fn()
                if self._pin:
                    batch = {k: v.pin_memory() for k, v in batch.items()}
                while not self._stop.is_set():
                    try:
                        self._q.put(batch, timeout=0.2)
                        break
                    except queue.Full:
                        continue
        except BaseException as exc:
            self._err = exc
            try:
                self._q.put(None, timeout=0.5)
            except queue.Full:
                pass

    def next_batch(self) -> dict[str, torch.Tensor]:
        item = self._q.get()
        if item is None:
            raise RuntimeError(f"BatchPrefetcher failed: {self._err}") from self._err
        return item

    def close(self) -> None:
        self._stop.set()
        try:
            while True:
                self._q.get_nowait()
        except queue.Empty:
            pass
        self._t.join(timeout=3.0)


def sample_timesteps_v2(
    batch_size: int,
    device: torch.device,
    t_mean: float = -0.35,
    t_std: float = 1.1,
    uniform_frac: float = 0.50,
) -> torch.Tensor:
    """Hard-won 50/50 shifted flow schedule for t=0 (clean), t=1 (noise).

    50% LogitNormal(-0.35, 1.1) puts dense gradient on fine pitch/micro-timing (t in [0.05, 0.40]),
    while 50% Uniform guarantees strong macro-structure & rhythm gradients at t > 0.70.
    """
    t_ln = torch.sigmoid(torch.randn(batch_size, device=device, dtype=torch.float32) * t_std + t_mean)
    t_uni = torch.rand(batch_size, device=device, dtype=torch.float32)
    t = torch.where(torch.rand(batch_size, device=device) < uniform_frac, t_uni, t_ln)
    return t.clamp(1e-3, 1.0 - 1e-3)


@torch.inference_mode()
def evaluate_stratified_val(
    model: MusicDiTV2,
    cache: CorpusCacheV2,
    val_indices: np.ndarray,
    win_tokens: int,
    batch_size: int,
    device: torch.device,
    use_bf16: bool,
    n_val_batches: int = 8,
) -> dict[str, float]:
    """Deterministic 4-timestep validation MSE + % gain below Bayes LMMSE on leakage-free val artists."""
    model.eval()
    strata = [0.15, 0.35, 0.65, 0.85]
    losses: dict[float, list[float]] = {s: [] for s in strata}
    amp_enabled = use_bf16 and device.type == "cuda"

    rng = np.random.default_rng(2026)
    gen = torch.Generator(device=device).manual_seed(2026)
    n_use = min(len(val_indices), n_val_batches * batch_size)
    if n_use == 0:
        return {"val_loss": float("nan")}
    picks = rng.choice(val_indices, size=n_use, replace=len(val_indices) < n_use)

    for i0 in range(0, n_use, batch_size):
        sub = picks[i0 : i0 + batch_size]
        batch = cache.fetch_batch(
            sub, win_tokens, rng,
            training=False, style_noise=0.0, lyric_jitter_slots=0,
            drop_uncond=0.0, drop_semantic_only=0.0, drop_tag=0.0, drop_style=0.0,
            drop_music=0.0, drop_master=0.0, drop_pos=0.0, drop_beat=0.0, drop_sec=0.0, drop_lyr=0.0,
            fixed_crop_frac=0.35, lock_a440=False,
        )
        x0 = batch["x0"].to(device)
        cond_kw = {k: v.to(device) for k, v in batch.items() if k != "x0"}
        eps = torch.randn(x0.shape, generator=gen, device=device, dtype=torch.float32)
        v_tgt = eps - x0

        for tv in strata:
            t_vec = torch.full((len(sub),), tv, device=device, dtype=torch.float32)
            x_t = (1.0 - tv) * x0 + tv * eps
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                v_pred = model(x_t, t_vec, **cond_kw)
            losses[tv].append(F.mse_loss(v_pred.float(), v_tgt).item())

    out: dict[str, float] = {}
    gains: list[float] = []
    for tv in strata:
        m = float(np.mean(losses[tv]))
        fl = lmmse_mse_floor(tv)
        g_pct = 100.0 * (fl - m) / fl
        out[f"val_t{int(tv*100):02d}"] = round(m, 5)
        out[f"gain_t{int(tv*100):02d}_pct"] = round(g_pct, 2)
        gains.append(g_pct)
    out["val_loss"] = round(float(np.mean([np.mean(v) for v in losses.values()])), 5)
    out["mean_lmmse_gain_pct"] = round(float(np.mean(gains)), 2)
    return out


def _resolve_vae_decoder_path(decoder: str = "scragvae") -> str:
    if decoder == "scragvae":
        snaps = sorted(glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--scragnog--Ace-Step-1.5-ScragVAE/snapshots/*")))
        return snaps[-1] if snaps else "scragnog/Ace-Step-1.5-ScragVAE"
    snaps = sorted(glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--ACE-Music--Ace-Step1.5/snapshots/*/vae")))
    return snaps[-1] if snaps else "ACE-Music/Ace-Step1.5"


def peak_safe_wav(wav: np.ndarray, target_peak: float = 0.89125) -> np.ndarray:
    """Attenuate ONLY if peak exceeds -1.0 dBFS (0.89125) so ScragVAE transients never hard-clip."""
    pk = float(np.max(np.abs(wav)))
    if pk > target_peak:
        return (wav * (target_peak / pk)).astype(np.float32, copy=False)
    return wav.astype(np.float32, copy=False)


@torch.inference_mode()
def decode_tiled_oobleck(vae: Any, z_1ct: torch.Tensor, tile_frames: int = 1500, ovl_frames: int = 25) -> np.ndarray:
    """Overlap-trimmed fp32 VAE decode so 2-3 minute Stage 2 eval renders never OOM."""
    n_frames = int(z_1ct.shape[-1])
    if n_frames <= tile_frames + 2 * ovl_frames:
        return vae.decode(z_1ct).sample[0].float().cpu().numpy()
    out = np.empty((2, n_frames * HOP), dtype=np.float32)
    pos = 0
    while pos < n_frames:
        core_end = min(n_frames, pos + tile_frames)
        f_lo = max(0, pos - ovl_frames)
        f_hi = min(n_frames, core_end + ovl_frames)
        seg = vae.decode(z_1ct[:, :, f_lo:f_hi]).sample[0].float().cpu().numpy()
        trim_l = (pos - f_lo) * HOP
        trim_r = trim_l + (core_end - pos) * HOP
        out[:, pos * HOP : core_end * HOP] = seg[:, trim_l:trim_r]
        pos = core_end
    return out


@torch.inference_mode()
def render_eval_samples(
    ema_model: MusicDiTV2,
    cache: CorpusCacheV2,
    run_dir: Path,
    step: int,
    win_tokens: int,
    device: torch.device,
    use_bf16: bool,
    cfg_scale: float = 3.2,
    cfg_detail: float = 1.6,
    cfg_rescale: float = 0.35,
    t_shift: float = 2.5,
    churn_sigma: float = 0.6,
    n_steps: int = 50,
    vae_decoder: str = "scragvae",
) -> list[dict[str, Any]]:
    eval_tracks = cache.cond_meta.get("eval_tracks") or []
    if not eval_tracks:
        return []

    from diffusers import AutoencoderOobleck
    from data_prep.dsp_forensics import (
        ANALYSIS_SR,
        measure_loudness_clipping_and_activity,
        measure_musicality_and_structure,
        measure_stereo_and_acoustics,
    )

    sample_dir = run_dir / "samples" / f"step_{step:07d}"
    sample_dir.mkdir(parents=True, exist_ok=True)

    idx_arr = np.array([e["track_idx"] for e in eval_tracks], dtype=np.int64)
    rng = np.random.default_rng(777)
    # Lock tuning_cents=0.0 (exact A=440 concert pitch) at inference!
    batch = cache.fetch_batch(
        idx_arr, win_tokens, rng,
        training=False, style_noise=0.0, lyric_jitter_slots=0,
        drop_uncond=0.0, drop_semantic_only=0.0, drop_tag=0.0, drop_style=0.0,
        drop_music=0.0, drop_master=0.0, drop_pos=0.0, drop_beat=0.0, drop_sec=0.0, drop_lyr=0.0,
        fixed_crop_frac=0.35, lock_a440=True,
    )
    cond_full = {k: v.to(device) for k, v in batch.items() if k != "x0"}
    # Keep vocal_pca32 dropped in eval renders (avoids stem-detached vocal coloration)
    cond_full["vocal_style"] = torch.zeros_like(cond_full["vocal_style"])
    cond_full["vocal_style_keep"] = torch.zeros_like(cond_full["vocal_style_keep"])

    cond_tags_only = dict(cond_full)
    cond_tags_only["main_style"] = torch.zeros_like(cond_full["main_style"])
    cond_tags_only["main_style_keep"] = torch.zeros_like(cond_full["main_style_keep"])

    def _make_band_only(c_in: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        cb = dict(c_in)
        cb["beat_phase"] = torch.zeros_like(c_in["beat_phase"])
        cb["beat_keep"] = torch.zeros_like(c_in["beat_keep"])
        cb["sec_ids"] = torch.full_like(c_in["sec_ids"], SECTION_NULL_ID)
        cb["lyr_ids"] = torch.full_like(c_in["lyr_ids"], cache.lyric_null_id)
        return cb

    # In-distribution semantic-only null (keeps master_mlp fixed, CFG-guides tags+style+music+pos at cfg_scale,
    # and lyrics+beat+sections at cfg_detail)
    null_kw = make_semantic_null_cond(
        batch, cache.t5_null, cache.t5_max_len, device,
        lyric_null_id=cache.lyric_null_id, keep_master=True,
    )

    B = len(eval_tracks)
    shape = (B, win_tokens, PATCH_DIM)
    ema_model.eval()
    modes = [("tags_only", cond_tags_only, _make_band_only(cond_tags_only))]
    if ema_model.cfg.use_style_emb:
        modes.append(("tags_plus_style", cond_full, _make_band_only(cond_full)))

    vae_src = _resolve_vae_decoder_path(vae_decoder)
    prev_mm = torch.backends.cuda.matmul.allow_tf32
    prev_cd = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if vae_src == "ACE-Music/Ace-Step1.5":
        vae = AutoencoderOobleck.from_pretrained(vae_src, subfolder="vae").to(device, dtype=torch.float32).eval()
    else:
        vae = AutoencoderOobleck.from_pretrained(vae_src).to(device, dtype=torch.float32).eval()

    z_mean_t = torch.from_numpy(cache.z_mean).to(device).view(1, 1, VAE_DIM)
    z_std_t = torch.from_numpy(cache.z_std).to(device).view(1, 1, VAE_DIM)
    summary: list[dict[str, Any]] = []

    try:
        for mode_name, c_kw, band_kw in modes:
            z_norm = sample_rectified_flow(
                ema_model, shape, c_kw, null_kw,
                band_kwargs=band_kw,
                n_steps=n_steps, cfg_scale=cfg_scale, cfg_detail=cfg_detail,
                cfg_rescale=cfg_rescale, t_shift=t_shift, churn_sigma=churn_sigma,
                solver="heun", seed=1234, device=device, use_bf16=use_bf16,
            )
            z_raw = z_norm.reshape(B, win_tokens * PATCH_FRAMES, VAE_DIM) * z_std_t + z_mean_t
            z_vae = z_raw.transpose(1, 2).contiguous()

            for b, meta in enumerate(eval_tracks):
                wav_raw = decode_tiled_oobleck(vae, z_vae[b : b + 1])
                wav = peak_safe_wav(wav_raw)
                slug = f"val{b}_{meta['track_id'][:8]}_{mode_name}.wav"
                sf.write(str(sample_dir / slug), wav.T, SR, subtype="PCM_16")
                ld = measure_loudness_clipping_and_activity(wav, sr=ANALYSIS_SR)
                st = measure_stereo_and_acoustics(wav, sr=ANALYSIS_SR)
                mu = measure_musicality_and_structure(wav, sr=ANALYSIS_SR)
                summary.append({
                    "file": slug,
                    "mode": mode_name,
                    "artist": meta["artist"],
                    "title": meta.get("title", ""),
                    "gt_dsp": meta["gt_dsp"],
                    "gt_bpm": meta.get("bpm", 0.0),
                    "gt_key": meta.get("key_name", ""),
                    "gen_dsp": {
                        "lufs_i": round(float(ld.get("lufs_i", 0.0)), 2),
                        "crest_db": round(float(ld.get("crest_db", 0.0)), 2),
                        "side_mid_db": round(float(st.get("side_mid_db", 0.0)), 2),
                        "sm_tail": round(float(st.get("sm_tail", 0.0)), 2),
                        "atk_sharpness": round(float(mu.get("atk_sharpness", 0.0)), 2),
                        "bpm": round(float(mu.get("bpm", 0.0)), 1),
                        "key_name": mu.get("key_name", ""),
                        "tuning_cents": round(float(mu.get("tuning_cents", 0.0)), 1),
                        "pulse_ac": round(float(mu.get("pulse_ac", 0.0)), 3),
                    },
                })
    finally:
        del vae
        torch.backends.cuda.matmul.allow_tf32 = prev_mm
        torch.backends.cudnn.allow_tf32 = prev_cd
        if device.type == "cuda":
            torch.cuda.empty_cache()

    (sample_dir / "probes.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def update_ema(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    with torch.no_grad():
        for p_ema, p in zip(ema_model.parameters(), model.parameters()):
            p_ema.lerp_(p.detach(), 1.0 - decay)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Train Music DiT V2 (leakage-free, LMMSE skip, split AdaLN, beat/pos, 50Hz lyrics).")
    ap.add_argument("--corpus-dir", type=Path, required=True)
    ap.add_argument("--vae-dir", type=Path, default=None)
    ap.add_argument("--cond-dir", type=Path, default=None)
    ap.add_argument("--run-dir", type=Path, required=True)

    # Architecture & ablations
    ap.add_argument("--size", choices=list(MODEL_PRESETS.keys()), default="base")
    ap.add_argument("--win-tokens", type=int, default=512, help="Tokens @ 12.5 Hz (512=40.96s, 1536=122.88s)")
    ap.add_argument("--rope-base", type=float, default=10000.0)
    ap.add_argument("--no-lmmse-skip", action="store_true")
    ap.add_argument("--no-style-emb", action="store_true")
    ap.add_argument("--no-sections", action="store_true")
    ap.add_argument("--no-lyrics", action="store_true", help="Disable 50 Hz lyrics (ON by default in V2!)")
    ap.add_argument("--no-pos-cue", action="store_true")
    ap.add_argument("--no-beat-phase", action="store_true")
    ap.add_argument("--dropout", type=float, default=0.0)

    # Data & modality dropout
    ap.add_argument("--gold-only", action="store_true", help="Restrict train set strictly to GOLD tracks (Stage 3)")
    ap.add_argument("--track-weighting", choices=["uniform", "sqrt_dur", "dur"], default="sqrt_dur")
    ap.add_argument("--style-noise", type=float, default=0.20)
    ap.add_argument("--lyric-jitter-ms", type=float, default=100.0, help="Uniform +/-ms lyric timing jitter during training")
    ap.add_argument("--drop-uncond", type=float, default=0.05, help="Pure full-null dropout (all modalities off)")
    ap.add_argument("--drop-semantic-only", type=float, default=0.10, help="Semantic-only null dropout (keeps master_mlp)")
    ap.add_argument("--drop-tag", type=float, default=0.25)
    ap.add_argument("--drop-style", type=float, default=0.50)
    ap.add_argument("--drop-music", type=float, default=0.25)
    ap.add_argument("--drop-master", type=float, default=0.25)
    ap.add_argument("--drop-pos", type=float, default=0.20)
    ap.add_argument("--drop-beat", type=float, default=0.40)
    ap.add_argument("--drop-sec", type=float, default=0.25)
    ap.add_argument("--drop-lyr", type=float, default=0.25)

    # Optimization & shifted flow schedule
    ap.add_argument("--steps", type=int, default=100000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--min-lr", type=float, default=1e-5)
    ap.add_argument("--warmup-steps", type=int, default=1000)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--no-ema-warmup", action="store_true", help="Keep flat ema-decay from step 1 (for short Stage 3 cooldown)")
    ap.add_argument("--t-mean", type=float, default=-0.35, help="Logit-normal mean (negative favors fine detail near t=0)")
    ap.add_argument("--t-std", type=float, default=1.1)
    ap.add_argument("--t-uniform-frac", type=float, default=0.50, help="Fraction of uniform t mixed with shifted logit-normal")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=42)

    # Checkpointing & eval
    ap.add_argument("--init-from", type=Path, default=None)
    ap.add_argument("--reset-optim", action="store_true")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--sample-every", type=int, default=10000)
    ap.add_argument("--save-every", type=int, default=10000)
    ap.add_argument("--sample-steps", type=int, default=50)
    ap.add_argument("--sample-cfg", type=float, default=3.2)
    ap.add_argument("--sample-cfg-detail", type=float, default=1.6)
    ap.add_argument("--sample-cfg-rescale", type=float, default=0.35)
    ap.add_argument("--sample-t-shift", type=float, default=2.5)
    ap.add_argument("--sample-churn", type=float, default=0.6)
    ap.add_argument("--vae-decoder", choices=["scragvae", "orig"], default="scragvae")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    use_bf16 = device.type == "cuda"
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    corpus_dir = args.corpus_dir.resolve()
    vae_dir = (args.vae_dir or (corpus_dir / "vae_latents_acestep15")).resolve()
    cond_dir = (args.cond_dir or (corpus_dir / "cond_cache_v2")).resolve()
    run_dir = args.run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)

    # Unique per-run salt so continuation runs (`--init-from --reset-optim`) NEVER replay an earlier seed!
    cfg_path = run_dir / "config.json"
    if cfg_path.exists():
        run_salt = int(json.loads(cfg_path.read_text()).get("run_salt", secrets.randbits(32)))
    else:
        run_salt = secrets.randbits(32)

    ss = np.random.SeedSequence([args.seed, run_salt])
    torch_seed = int(ss.generate_state(1, dtype=np.uint32)[0])
    torch.manual_seed(torch_seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(torch_seed)

    cache = CorpusCacheV2(vae_dir, cond_dir)
    win_frames = args.win_tokens * PATCH_FRAMES
    train_idx = cache.eligible_indices("train", min_frames=win_frames, gold_only=args.gold_only)
    val_idx = cache.eligible_indices("val", min_frames=win_frames, gold_only=False)
    if len(train_idx) == 0:
        raise SystemExit(f"ERROR: 0 eligible training tracks with >= {win_frames} frames!")

    durs = cache.n_frames[train_idx].astype(np.float64)
    if args.track_weighting == "uniform":
        probs = np.ones_like(durs)
    elif args.track_weighting == "sqrt_dur":
        probs = np.sqrt(durs)
    else:
        probs = durs
    probs = probs / probs.sum()

    preset = MODEL_PRESETS[args.size]
    cfg = DiTV2Config(
        d_model=preset["d_model"],
        n_layers=preset["n_layers"],
        n_heads=preset["n_heads"],
        ffn_dim=preset["ffn_dim"],
        t5_dim=cache.t5_dim,
        main_pca_dim=int(cache.cond_meta["pca"]["main_dim"]),
        vocal_pca_dim=int(cache.cond_meta["pca"]["vocal_dim"]),
        lyric_vocab_size=cache.lyric_vocab_size,
        lyric_subsample=cache.lyric_subsample,
        use_lmmse_skip=not args.no_lmmse_skip,
        use_style_emb=not args.no_style_emb,
        use_sections=not args.no_sections,
        use_lyrics=not args.no_lyrics,
        use_pos_cue=not args.no_pos_cue,
        use_beat_phase=not args.no_beat_phase,
        rope_base=args.rope_base,
        dropout=args.dropout,
    )

    raw_model = MusicDiTV2(cfg).to(device)
    ema_model = deepcopy(raw_model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    param_groups, n_dec, n_nodec = build_optimizer_param_groups(raw_model, args.weight_decay)
    opt = torch.optim.AdamW(param_groups, lr=args.lr, betas=(0.9, 0.95), fused=(device.type == "cuda"))

    rng = np.random.default_rng(ss.spawn(1)[0])
    start_step = 0
    latest_ckpt = run_dir / "latest.pt"
    load_path = latest_ckpt if latest_ckpt.exists() else args.init_from
    if load_path is not None and load_path.exists():
        ck = torch.load(load_path, map_location="cpu", weights_only=False)
        use_ema_init = (load_path != latest_ckpt) and args.reset_optim and ("ema" in ck)
        src_sd = ck["ema"] if use_ema_init else ck["model"]
        missing, unexpected = raw_model.load_state_dict(src_sd, strict=False)
        if "ema" in ck:
            ema_model.load_state_dict(ck["ema"], strict=False)
        else:
            ema_model.load_state_dict(raw_model.state_dict())
        if load_path == latest_ckpt or not args.reset_optim:
            if "opt" in ck:
                opt.load_state_dict(ck["opt"])
            start_step = int(ck.get("step", 0))
            if "rng_state" in ck:
                rng.bit_generator.state = ck["rng_state"]
        print(
            f"[ckpt] Loaded {load_path} ({'ema->model' if use_ema_init else 'model'}, "
            f"start_step={start_step}, missing={len(missing)}, unexpected={len(unexpected)})",
            flush=True,
        )

    tot_params = (n_dec + n_nodec) / 1e6
    lyric_jitter_slots = int(round(args.lyric_jitter_ms / 20.0))  # 20 ms/slot @ 50 Hz
    print(
        f"[init] MusicDiTV2-{args.size} ({tot_params:.1f}M params: {n_dec/1e6:.1f}M decayed, {n_nodec/1e6:.1f}M no-decay) | "
        f"win={args.win_tokens} tok ({args.win_tokens*0.08:.2f}s) | run_salt={run_salt} | "
        f"train={len(train_idx):,d} ({'GOLD-only' if args.gold_only else 'GOLD+SILVER'}) | val={len(val_idx):,d} | "
        f"lmmse={cfg.use_lmmse_skip} style={cfg.use_style_emb} pos={cfg.use_pos_cue} beat={cfg.use_beat_phase} "
        f"sec={cfg.use_sections} lyr={cfg.use_lyrics} (jitter=+/-{lyric_jitter_slots*20}ms)",
        flush=True,
    )
    cfg_path.write_text(
        json.dumps(
            {
                "run_salt": run_salt,
                "model": cfg.to_dict(),
                "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            },
            indent=2,
        )
    )

    model: nn.Module = raw_model
    if not args.no_compile and device.type == "cuda":
        model = torch.compile(raw_model)

    def get_lr(step: int) -> float:
        if step < args.warmup_steps:
            return args.lr * float(step + 1) / float(max(1, args.warmup_steps))
        prog = min(1.0, float(step - args.warmup_steps) / float(max(1, args.steps - args.warmup_steps)))
        return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))

    def save_ckpt(step: int, tag: str = "latest") -> None:
        payload = {
            "step": step,
            "run_salt": run_salt,
            "rng_state": rng.bit_generator.state,
            "cfg": cfg.to_dict(),
            "model": raw_model.state_dict(),
            "ema": ema_model.state_dict(),
            "opt": opt.state_dict(),
        }
        out_p = run_dir / f"{tag}.pt"
        tmp_p = run_dir / f".{tag}.pt.tmp"
        torch.save(payload, tmp_p)
        os.replace(tmp_p, out_p)

    metrics_path = run_dir / "metrics.jsonl"
    loss_acc = 0.0
    t_log = time.perf_counter()
    steps_since_log = 0

    def _next_train_batch() -> dict[str, torch.Tensor]:
        idx_b = rng.choice(train_idx, size=args.batch_size, replace=True, p=probs)
        return cache.fetch_batch(
            idx_b, args.win_tokens, rng,
            training=True,
            style_noise=args.style_noise,
            lyric_jitter_slots=lyric_jitter_slots,
            drop_uncond=args.drop_uncond,
            drop_semantic_only=args.drop_semantic_only,
            drop_tag=args.drop_tag,
            drop_style=args.drop_style,
            drop_music=args.drop_music,
            drop_master=args.drop_master,
            drop_pos=args.drop_pos,
            drop_beat=args.drop_beat,
            drop_sec=args.drop_sec,
            drop_lyr=args.drop_lyr,
        )

    prefetcher = BatchPrefetcher(_next_train_batch, pin=(device.type == "cuda"), maxsize=3)
    try:
        for step in range(start_step + 1, args.steps + 1):
            model.train()
            lr = get_lr(step - 1)
            for pg in opt.param_groups:
                pg["lr"] = lr

            opt.zero_grad(set_to_none=True)
            step_loss = 0.0
            for _ in range(args.grad_accum):
                batch = prefetcher.next_batch()
                x0 = batch["x0"].to(device, non_blocking=True)
                cond_kw = {k: v.to(device, non_blocking=True) for k, v in batch.items() if k != "x0"}
                t = sample_timesteps_v2(
                    x0.shape[0], device,
                    t_mean=args.t_mean, t_std=args.t_std, uniform_frac=args.t_uniform_frac,
                )
                eps = torch.randn_like(x0)
                t_col = t.view(-1, 1, 1)
                x_t = (1.0 - t_col) * x0 + t_col * eps
                v_tgt = eps - x0

                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    v_pred = model(x_t, t, **cond_kw)
                loss = F.mse_loss(v_pred.float(), v_tgt) / args.grad_accum
                loss.backward()
                step_loss += float(loss.item())

            gnorm = float(torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.grad_clip).item())
            opt.step()
            eff_ema = args.ema_decay if args.no_ema_warmup else min(args.ema_decay, (1.0 + step) / (10.0 + step))
            update_ema(ema_model, raw_model, eff_ema)

            loss_acc += step_loss
            steps_since_log += 1

            if step % args.log_every == 0 or step == args.steps:
                dt = max(time.perf_counter() - t_log, 1e-6)
                avg_loss = loss_acc / steps_since_log
                sps = steps_since_log / dt
                audio_min_s = (sps * args.batch_size * args.grad_accum * args.win_tokens * 0.08) / 60.0
                vram_gb = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0
                print(
                    f"[step {step:6d}/{args.steps}] loss={avg_loss:.4f} | gnorm={gnorm:.2f} | lr={lr:.2e} | "
                    f"{sps:5.2f} it/s ({audio_min_s:5.1f} min/s) | VRAM={vram_gb:4.1f}G",
                    flush=True,
                )
                with metrics_path.open("a", encoding="utf-8") as mf:
                    mf.write(json.dumps({"step": step, "train_loss": round(avg_loss, 5), "gnorm": round(gnorm, 3), "lr": lr, "it_s": round(sps, 3)}) + "\n")
                loss_acc = 0.0
                steps_since_log = 0
                t_log = time.perf_counter()

            if args.eval_every > 0 and (step % args.eval_every == 0 or step == args.steps):
                val_res = evaluate_stratified_val(
                    ema_model, cache, val_idx, args.win_tokens, min(args.batch_size, 16), device, use_bf16
                )
                print(
                    f"  [val  {step:6d}] val_loss={val_res['val_loss']:.5f} (LMMSE gain {val_res['mean_lmmse_gain_pct']:+.2f}%) | "
                    f"t15={val_res['val_t15']:.4f} ({val_res['gain_t15_pct']:+.1f}%) "
                    f"t35={val_res['val_t35']:.4f} ({val_res['gain_t35_pct']:+.1f}%) "
                    f"t65={val_res['val_t65']:.4f} ({val_res['gain_t65_pct']:+.1f}%) "
                    f"t85={val_res['val_t85']:.4f} ({val_res['gain_t85_pct']:+.1f}%)",
                    flush=True,
                )
                with metrics_path.open("a", encoding="utf-8") as mf:
                    mf.write(json.dumps({"step": step, **val_res}) + "\n")
                t_log = time.perf_counter()

            if args.save_every > 0 and (step % args.save_every == 0 or step == args.steps):
                save_ckpt(step, "latest")
                if step % (args.save_every * 2) == 0 or step == args.steps:
                    save_ckpt(step, f"step_{step:07d}")
                t_log = time.perf_counter()

            if args.sample_every > 0 and (step % args.sample_every == 0 or step == args.steps):
                probes = render_eval_samples(
                    ema_model, cache, run_dir, step, args.win_tokens, device, use_bf16,
                    cfg_scale=args.sample_cfg, cfg_detail=args.sample_cfg_detail,
                    cfg_rescale=args.sample_cfg_rescale, t_shift=args.sample_t_shift,
                    churn_sigma=args.sample_churn, n_steps=args.sample_steps,
                    vae_decoder=args.vae_decoder,
                )
                if probes:
                    print(f"  [samples {step:6d}] Rendered {len(probes)} wavs ({args.vae_decoder}) -> {run_dir / 'samples' / f'step_{step:07d}'}", flush=True)
                    for p in probes[:4]:
                        g, r = p["gen_dsp"], p["gt_dsp"]
                        print(
                            f"    {p['file']:36s} | lufs {g['lufs_i']:+5.1f}({r['lufs_i']:+5.1f}) | "
                            f"sm_tail {g['sm_tail']:+5.1f}({r['sm_tail']:+5.1f}) | wid {g['side_mid_db']:+5.1f}({r['side_mid_db']:+5.1f}) | "
                            f"bpm {g['bpm']:5.1f}({p['gt_bpm']:5.1f}) | key {g['key_name']:6s}({p['gt_key']:6s}) tc {g['tuning_cents']:+4.0f}c",
                            flush=True,
                        )
                t_log = time.perf_counter()
    finally:
        prefetcher.close()

    print(f"\n[done] Training finished at step {args.steps}. Checkpoints in {run_dir}", flush=True)


if __name__ == "__main__":
    main()
