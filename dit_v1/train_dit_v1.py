#!/usr/bin/env python3
"""Minimal, Fast, Ablatable Rectified-Flow Music DiT V1 Training Script.

Designed for fast experimental turnaround on a single RTX 5090 (PyTorch 2.17 cu135 +
FA2/SDPA + torch.compile) over our pre-encoded ACE-Step 1.5 VAE memmap cache +
offline conditioning cache (`dit_v1/build_cond_cache.py`).

Supports all planned stages & ablations via clean CLI flags:
  - Run 1 (default): 40.96 s (512 tokens @ 12.5 Hz), GOLD+SILVER, tags + PCA style + DSP + sections, lyrics OFF
  - Ablation flags:  `--no-style-emb`, `--no-sections`, `--use-lyrics`, `--size small|base|medium`
  - Stage 2 (long):  `--init-from <stage1.pt> --win-tokens 1536 --rope-base 100000 --batch-size 8 --grad-accum 4`
  - Stage 3 (GOLD):  `--init-from <stage2.pt> --gold-only --reset-optim --lr 5e-5 --steps 15000`

Usage:
  uv run python -u dit_v1/train_dit_v1.py \\
      --corpus-dir /home/daniel/Projects/codec_bench/runs/corpus_17k \\
      --run-dir /home/daniel/Projects/codec_bench/runs/dit_v1_run1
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

from dit_v1.model import (
    DiTConfig,
    LYRIC_NULL_ID,
    LYRIC_SUBSAMPLE,
    MODEL_PRESETS,
    PATCH_DIM,
    PATCH_FRAMES,
    SECTION_NULL_ID,
    VAE_DIM,
    MusicDiTV1,
    build_optimizer_param_groups,
    sample_rectified_flow,
)

SR = 48000
HOP = 1920


class CorpusCache:
    """Zero-copy memmap latent store + RAM-resident offline conditioning store."""

    def __init__(self, corpus_dir: Path, vae_dir: Path, cond_dir: Path) -> None:
        self.vae_stats = json.loads((vae_dir / "cache_stats.json").read_text())
        self.cond_meta = json.loads((cond_dir / "cond_meta.json").read_text())

        pq_path = vae_dir / "tracks_index.parquet"
        if pq_path.exists():
            self.tracks = pq.read_table(pq_path).to_pylist()
        else:
            self.tracks = [
                json.loads(line)
                for line in (vae_dir / "tracks_index.jsonl").read_text().splitlines()
                if line.strip()
            ]
        self.n_tracks = len(self.tracks)
        self.total_frames = int(self.vae_stats["total_frames"])

        # Zero-copy memmaps over NVMe binaries
        self.latents_mm = np.memmap(
            vae_dir / "latents.fp16.bin",
            dtype=np.float16,
            mode="r",
            shape=(self.total_frames, VAE_DIM),
        )
        self.rms_mm = np.memmap(
            vae_dir / "rms_db.fp16.bin",
            dtype=np.float16,
            mode="r",
            shape=(self.total_frames,),
        )

        # Channel standardization (computed strictly on train split!)
        self.z_mean = np.array(self.vae_stats["z_mean_ch"], dtype=np.float32)  # (64,)
        self.z_std = np.array(self.vae_stats["z_std_ch"], dtype=np.float32)    # (64,)

        # Track arrays for fast numpy indexing
        self.start_frames = np.array([int(r["start_frame"]) for r in self.tracks], dtype=np.int64)
        self.n_frames = np.array([int(r["n_frames"]) for r in self.tracks], dtype=np.int64)
        self.is_train = np.array([r["split"] == "train" for r in self.tracks], dtype=bool)
        self.is_gold = np.load(cond_dir / "is_gold.bool.npy")

        # Conditioning tensors (compact enough to stay resident in RAM / memmap!)
        self.t5_dim = int(self.cond_meta["t5"]["hidden_dim"])
        self.t5_max_len = int(self.cond_meta["t5"]["max_len"])
        self.t5_offsets = np.load(cond_dir / "t5_offsets.int64.npy")
        self.t5_null = np.load(cond_dir / "t5_null.fp16.npy")  # (L_null, 768)
        t5_tot = int(self.t5_offsets[-1])
        self.t5_mm = np.memmap(
            cond_dir / "t5_hidden.fp16.bin",
            dtype=np.float16,
            mode="r",
            shape=(t5_tot, self.t5_dim),
        )

        self.main_pca = np.load(cond_dir / "main_pca.fp16.npy")         # (N, 2, K_m)
        self.has_main = np.load(cond_dir / "has_main_emb.bool.npy")     # (N,)
        self.vocal_pca = np.load(cond_dir / "vocal_pca.fp16.npy")       # (N, K_v)
        self.has_vocal = np.load(cond_dir / "has_vocal_emb.bool.npy")   # (N,)

        self.dsp_feats = np.load(cond_dir / "dsp_feats.fp32.npy")       # (N, 12)
        self.dsp_valid = np.load(cond_dir / "dsp_valid.bool.npy")       # (N, 12)

        self.tok_offsets = np.load(cond_dir / "token_offsets.int64.npy")
        tok_tot = int(self.tok_offsets[-1])
        self.sec_mm = np.memmap(cond_dir / "sections_12hz.uint8.bin", dtype=np.uint8, mode="r", shape=(tok_tot,))
        self.lyric_subsample = int(self.cond_meta.get("lyric_subsample", 1))
        self.lyric_vocab_size = int(self.cond_meta.get("lyric_vocab_size", 98))
        self.lyric_null_id = int(self.cond_meta.get("lyric_null_id", LYRIC_NULL_ID if self.lyric_subsample == 4 else 97))
        lyr_fname = self.cond_meta.get("lyrics_file", "lyrics_12hz.uint8.bin")
        self.lyr_mm = np.memmap(
            cond_dir / lyr_fname,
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
        """Pick random start offset in [0, n_frames - win_frames], avoiding dead-silent intros/outros."""
        nf = int(self.n_frames[track_idx])
        max_off = nf - win_frames
        if max_off <= 0:
            return 0
        s0 = int(self.start_frames[track_idx])
        best_off = int(rng.integers(0, max_off + 1))
        for _ in range(4):
            cand = int(rng.integers(0, max_off + 1))
            rms_mean = float(np.mean(self.rms_mm[s0 + cand : s0 + cand + win_frames : 8]))
            if rms_mean > -45.0:
                return cand
            best_off = cand
        return best_off

    def fetch_batch(
        self,
        track_indices: np.ndarray,
        win_tokens: int,
        rng: np.random.Generator,
        *,
        training: bool,
        style_noise: float,
        drop_uncond: float,
        drop_tag: float,
        drop_style: float,
        drop_dsp: float,
        drop_sec: float,
        drop_lyr: float,
        fixed_crop_frac: float | None = None,
    ) -> dict[str, torch.Tensor]:
        B = len(track_indices)
        win_frames = win_tokens * PATCH_FRAMES
        lyr_len = win_tokens * self.lyric_subsample
        x0 = np.empty((B, win_tokens, PATCH_DIM), dtype=np.float32)
        sec = np.empty((B, win_tokens), dtype=np.int64)
        lyr = np.empty((B, lyr_len), dtype=np.int64)
        dsp_f = np.empty((B, self.dsp_feats.shape[1]), dtype=np.float32)
        dsp_v = np.empty((B, self.dsp_valid.shape[1]), dtype=np.bool_)
        main_s = np.empty((B, self.main_pca.shape[2]), dtype=np.float32)
        voc_s = np.empty((B, self.vocal_pca.shape[1]), dtype=np.float32)

        t5_list: list[np.ndarray] = []
        max_t5 = 1

        # Independent modality dropout masks (all True during deterministic eval unless explicitly overridden)
        if training:
            u_drop = rng.random(B) < drop_uncond
            tag_keep = (~u_drop) & (rng.random(B) >= drop_tag)
            style_keep = (~u_drop) & (rng.random(B) >= drop_style)
            dsp_keep = (~u_drop) & (rng.random(B) >= drop_dsp)
            sec_keep = (~u_drop) & (rng.random(B) >= drop_sec)
            lyr_keep = (~u_drop) & (rng.random(B) >= drop_lyr)
        else:
            tag_keep = np.ones(B, dtype=bool)
            style_keep = np.ones(B, dtype=bool)
            dsp_keep = np.ones(B, dtype=bool)
            sec_keep = np.ones(B, dtype=bool)
            lyr_keep = np.ones(B, dtype=bool)

        main_keep = np.zeros(B, dtype=bool)
        voc_keep = np.zeros(B, dtype=bool)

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

            # Frame-aligned sections (12.5 Hz) & lyrics (50 Hz exact 20 ms sub-frame aligned to raw 25 Hz `off`!)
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

            # Exact sub-frame offset: 1 raw 25 Hz VAE frame (40 ms) == 2 slots at 50 Hz (20 ms)!
            lyr_base = tok0 * self.lyric_subsample
            n_lyr_tr = n_tok_tr * self.lyric_subsample
            if self.lyric_subsample == 4:
                loff = min(off * 2, max(0, n_lyr_tr - lyr_len))
            else:
                loff = toff * self.lyric_subsample
            llen = min(lyr_len, max(0, n_lyr_tr - loff))

            if lyr_keep[b] and llen > 0:
                lyr[b, :llen] = self.lyr_mm[lyr_base + loff : lyr_base + loff + llen]
                if llen < lyr_len:
                    lyr[b, llen:] = 0
            else:
                lyr[b].fill(self.lyric_null_id)

            # DSP scalars
            dsp_f[b] = self.dsp_feats[idx]
            dsp_v[b] = self.dsp_valid[idx]

            # Continuous PCA style embeddings (with random crop0/crop1/mean jitter + Gaussian noise!)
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

            # Ragged T5 tag hidden states
            if tag_keep[b]:
                a0, a1 = int(self.t5_offsets[idx]), int(self.t5_offsets[idx + 1])
                arr = np.array(self.t5_mm[a0:a1], dtype=np.float32)
            else:
                arr = self.t5_null.astype(np.float32)
            t5_list.append(arr)
            if len(arr) > max_t5:
                max_t5 = len(arr)

        # Pad to fixed static `self.t5_max_len` so torch.compile never recompiles across batches!
        pad_len = max(self.t5_max_len, max_t5)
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
            "dsp_feats": torch.from_numpy(dsp_f),
            "dsp_valid": torch.from_numpy(dsp_v),
            "dsp_keep": torch.from_numpy(dsp_keep),
            "main_style": torch.from_numpy(main_s),
            "main_style_keep": torch.from_numpy(main_keep),
            "vocal_style": torch.from_numpy(voc_s),
            "vocal_style_keep": torch.from_numpy(voc_keep),
            "sec_ids": torch.from_numpy(sec),
            "lyr_ids": torch.from_numpy(lyr),
        }


def make_null_cond(
    batch: dict[str, torch.Tensor],
    t5_null: np.ndarray,
    t5_max_len: int,
    device: torch.device,
    lyric_null_id: int = LYRIC_NULL_ID,
) -> dict[str, torch.Tensor]:
    """Build matched unconditional null conditioning dict for CFG (same static T5 length)."""
    B = batch["x0"].shape[0]
    L = batch["x0"].shape[1]
    L_lyr = batch["lyr_ids"].shape[1]
    pad_len = max(t5_max_len, int(batch["t5_hidden"].shape[1]))
    t5_u = torch.zeros((B, pad_len, t5_null.shape[-1]), dtype=torch.float32, device=device)
    t5_m = torch.zeros((B, pad_len), dtype=torch.bool, device=device)
    ln = min(len(t5_null), pad_len)
    t5_u[:, :ln] = torch.from_numpy(t5_null[:ln].astype(np.float32)).unsqueeze(0).to(device)
    t5_m[:, :ln] = True
    return {
        "t5_hidden": t5_u,
        "t5_mask": t5_m,
        "dsp_feats": torch.zeros_like(batch["dsp_feats"], device=device),
        "dsp_valid": torch.zeros_like(batch["dsp_valid"], device=device),
        "dsp_keep": torch.zeros(B, dtype=torch.bool, device=device),
        "main_style": torch.zeros_like(batch["main_style"], device=device),
        "main_style_keep": torch.zeros(B, dtype=torch.bool, device=device),
        "vocal_style": torch.zeros_like(batch["vocal_style"], device=device),
        "vocal_style_keep": torch.zeros(B, dtype=torch.bool, device=device),
        "sec_ids": torch.full((B, L), SECTION_NULL_ID, dtype=torch.long, device=device),
        "lyr_ids": torch.full((B, L_lyr), lyric_null_id, dtype=torch.long, device=device),
    }


class BatchPrefetcher:
    """Zero-pickle single-thread pinned-memory batch prefetcher to overlap memmap slicing with GPU compute."""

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


def sample_timesteps(
    batch_size: int,
    device: torch.device,
    t_mean: float = 0.0,
    t_std: float = 1.0,
    t_shift: float = 1.0,
) -> torch.Tensor:
    """Logit-normal rectified-flow timestep sampler in (0, 1) with optional shift."""
    u = torch.randn(batch_size, device=device, dtype=torch.float32) * t_std + t_mean
    t = torch.sigmoid(u).clamp(1e-4, 1.0 - 1e-4)
    if abs(t_shift - 1.0) > 1e-4:
        t = (t_shift * t) / (1.0 + (t_shift - 1.0) * t)
    return t


@torch.inference_mode()
def evaluate_stratified_val(
    model: MusicDiTV1,
    cache: CorpusCache,
    val_indices: np.ndarray,
    win_tokens: int,
    batch_size: int,
    device: torch.device,
    use_bf16: bool,
    n_val_batches: int = 8,
) -> dict[str, float]:
    """Deterministic stratified 4-timestep validation loss on unseen validation artists."""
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
            training=False, style_noise=0.0,
            drop_uncond=0.0, drop_tag=0.0, drop_style=0.0, drop_dsp=0.0, drop_sec=0.0, drop_lyr=0.0,
            fixed_crop_frac=0.35,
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
            loss = F.mse_loss(v_pred.float(), v_tgt).item()
            losses[tv].append(loss)

    out = {f"val_t{int(tv*100):02d}": round(float(np.mean(v)), 5) for tv, v in losses.items()}
    out["val_loss"] = round(float(np.mean([np.mean(v) for v in losses.values()])), 5)
    return out


def _resolve_vae_decoder_path(decoder: str = "scragvae") -> str:
    if decoder == "scragvae":
        snaps = sorted(glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--scragnog--Ace-Step-1.5-ScragVAE/snapshots/*")))
        if snaps:
            return snaps[-1]
        return "scragnog/Ace-Step-1.5-ScragVAE"
    snaps = sorted(glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--ACE-Music--Ace-Step1.5/snapshots/*/vae")))
    return snaps[-1] if snaps else "ACE-Music/Ace-Step1.5"


@torch.inference_mode()
def render_eval_samples(
    ema_model: MusicDiTV1,
    cache: CorpusCache,
    run_dir: Path,
    step: int,
    win_tokens: int,
    device: torch.device,
    use_bf16: bool,
    cfg_scale: float = 3.0,
    cfg_rescale: float = 0.35,
    t_shift: float = 2.5,
    n_steps: int = 50,
    vae_decoder: str = "scragvae",
) -> list[dict[str, Any]]:
    """Render fixed unseen-artist validation prompts (pure tags-only AND tags+style) + DSP acoustic probes."""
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

    # Fetch conditioning for the fixed eval tracks
    idx_arr = np.array([e["track_idx"] for e in eval_tracks], dtype=np.int64)
    rng = np.random.default_rng(777)
    batch = cache.fetch_batch(
        idx_arr, win_tokens, rng,
        training=False, style_noise=0.0,
        drop_uncond=0.0, drop_tag=0.0, drop_style=0.0, drop_dsp=0.0, drop_sec=0.0, drop_lyr=0.0,
        fixed_crop_frac=0.35,
    )
    cond_full = {k: v.to(device) for k, v in batch.items() if k != "x0"}
    cond_tags_only = dict(cond_full)
    cond_tags_only["main_style_keep"] = torch.zeros_like(cond_full["main_style_keep"])
    cond_tags_only["vocal_style_keep"] = torch.zeros_like(cond_full["vocal_style_keep"])
    null_kw = make_null_cond(batch, cache.t5_null, cache.t5_max_len, device, lyric_null_id=cache.lyric_null_id)

    B = len(eval_tracks)
    shape = (B, win_tokens, PATCH_DIM)
    ema_model.eval()

    modes = [("tags_only", cond_tags_only)]
    if ema_model.cfg.use_style_emb:
        modes.append(("tags_plus_style", cond_full))

    # Load strict fp32 VAE decoder temporarily on GPU, decode, then free VRAM
    vae_src = _resolve_vae_decoder_path(vae_decoder)
    prev_tf32_mm = torch.backends.cuda.matmul.allow_tf32
    prev_tf32_cd = torch.backends.cudnn.allow_tf32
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
        for mode_name, c_kw in modes:
            z_norm = sample_rectified_flow(
                ema_model, shape, c_kw, null_kw,
                n_steps=n_steps, cfg_scale=cfg_scale, cfg_rescale=cfg_rescale, t_shift=t_shift,
                solver="heun", seed=1234, device=device, use_bf16=use_bf16,
            )
            # Unpatch (B, L, 128) -> (B, L*2, 64) and un-standardize
            z_raw = z_norm.reshape(B, win_tokens * PATCH_FRAMES, VAE_DIM) * z_std_t + z_mean_t
            z_vae = z_raw.transpose(1, 2).contiguous()  # (B, 64, T)

            for b, meta in enumerate(eval_tracks):
                wav = vae.decode(z_vae[b : b + 1]).sample[0].float().cpu().numpy()  # (2, T_smp)
                wav_clip = np.clip(wav, -1.0, 1.0)
                slug = f"val{b}_{meta['track_id'][:8]}_{mode_name}.wav"
                sf.write(str(sample_dir / slug), wav_clip.T, SR, subtype="PCM_16")

                # Quick deterministic acoustic probe matching corpus_17k forensics
                ld = measure_loudness_clipping_and_activity(wav, sr=ANALYSIS_SR)
                st = measure_stereo_and_acoustics(wav, sr=ANALYSIS_SR)
                mu = measure_musicality_and_structure(wav, sr=ANALYSIS_SR)
                row = {
                    "file": slug,
                    "mode": mode_name,
                    "artist": meta["artist"],
                    "gt_dsp": meta["gt_dsp"],
                    "gen_dsp": {
                        "lufs_i": round(float(ld.get("lufs_i", 0.0)), 2),
                        "crest_db": round(float(ld.get("crest_db", 0.0)), 2),
                        "side_mid_db": round(float(st.get("side_mid_db", 0.0)), 2),
                        "sm_tail": round(float(st.get("sm_tail", 0.0)), 2),
                        "atk_sharpness": round(float(mu.get("atk_sharpness", 0.0)), 2),
                    },
                }
                summary.append(row)
    finally:
        del vae
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32_mm
        torch.backends.cudnn.allow_tf32 = prev_tf32_cd
        if device.type == "cuda":
            torch.cuda.empty_cache()

    (sample_dir / "probes.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def update_ema(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    with torch.no_grad():
        for p_ema, p in zip(ema_model.parameters(), model.parameters()):
            p_ema.lerp_(p.detach(), 1.0 - decay)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Train minimal, ablatable Rectified-Flow Music DiT V1.")
    ap.add_argument("--corpus-dir", type=Path, required=True)
    ap.add_argument("--vae-dir", type=Path, default=None)
    ap.add_argument("--cond-dir", type=Path, default=None)
    ap.add_argument("--run-dir", type=Path, required=True)

    # Architecture & ablation toggles
    ap.add_argument("--size", choices=list(MODEL_PRESETS.keys()), default="base")
    ap.add_argument("--win-tokens", type=int, default=512, help="Tokens @ 12.5 Hz (512 = 40.96s, 1536 = 122.88s)")
    ap.add_argument("--rope-base", type=float, default=10000.0)
    ap.add_argument("--no-style-emb", action="store_true", help="Ablation: disable continuous PCA style tokens")
    ap.add_argument("--no-sections", action="store_true", help="Ablation: disable frame-level section IDs")
    ap.add_argument("--use-lyrics", action="store_true", help="Enable frame-aligned lyrics (OFF by default for Run 1)")
    ap.add_argument("--dropout", type=float, default=0.0, help="Attention/FFN dropout")

    # Data & modality dropout
    ap.add_argument("--gold-only", action="store_true", help="Restrict train set strictly to GOLD tracks (Stage 3)")
    ap.add_argument("--track-weighting", choices=["uniform", "sqrt_dur", "dur"], default="sqrt_dur")
    ap.add_argument("--style-noise", type=float, default=0.20, help="Gaussian noise std on PCA style embeddings")
    ap.add_argument("--drop-uncond", type=float, default=0.10, help="Joint full-null dropout for CFG")
    ap.add_argument("--drop-tag", type=float, default=0.25)
    ap.add_argument("--drop-style", type=float, default=0.50)
    ap.add_argument("--drop-dsp", type=float, default=0.30)
    ap.add_argument("--drop-sec", type=float, default=0.25)
    ap.add_argument("--drop-lyr", type=float, default=0.30)

    # Optimization
    ap.add_argument("--steps", type=int, default=50000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--min-lr", type=float, default=1e-5)
    ap.add_argument("--warmup-steps", type=int, default=1000)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--t-mean", type=float, default=0.0)
    ap.add_argument("--t-std", type=float, default=1.0)
    ap.add_argument("--t-shift", type=float, default=1.0)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=42)

    # Checkpointing & eval
    ap.add_argument("--init-from", type=Path, default=None, help="Load model weights from checkpoint (Stage 2/3)")
    ap.add_argument("--reset-optim", action="store_true", help="Reset optimizer & step counter when using --init-from")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--sample-every", type=int, default=5000)
    ap.add_argument("--save-every", type=int, default=5000)
    ap.add_argument("--sample-steps", type=int, default=50)
    ap.add_argument("--sample-cfg", type=float, default=3.0)
    ap.add_argument("--sample-cfg-rescale", type=float, default=0.35)
    ap.add_argument("--sample-t-shift", type=float, default=2.5)
    ap.add_argument("--vae-decoder", choices=["scragvae", "orig"], default="scragvae")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device(args.device)
    use_bf16 = device.type == "cuda"
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    corpus_dir = args.corpus_dir.resolve()
    vae_dir = (args.vae_dir or (corpus_dir / "vae_latents_acestep15")).resolve()
    cond_dir = (args.cond_dir or (corpus_dir / "cond_cache_v1")).resolve()
    run_dir = args.run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)

    cache = CorpusCache(corpus_dir, vae_dir, cond_dir)
    win_frames = args.win_tokens * PATCH_FRAMES
    train_idx = cache.eligible_indices("train", min_frames=win_frames, gold_only=args.gold_only)
    val_idx = cache.eligible_indices("val", min_frames=win_frames, gold_only=False)
    if len(train_idx) == 0:
        raise SystemExit(f"ERROR: 0 eligible training tracks with >= {win_frames} frames!")

    # Track sampling weights
    durs = cache.n_frames[train_idx].astype(np.float64)
    if args.track_weighting == "uniform":
        probs = np.ones_like(durs)
    elif args.track_weighting == "sqrt_dur":
        probs = np.sqrt(durs)
    else:
        probs = durs
    probs = probs / probs.sum()

    preset = MODEL_PRESETS[args.size]
    cfg = DiTConfig(
        d_model=preset["d_model"],
        n_layers=preset["n_layers"],
        n_heads=preset["n_heads"],
        ffn_dim=preset["ffn_dim"],
        t5_dim=cache.t5_dim,
        main_pca_dim=int(cache.cond_meta["pca"]["main_dim"]),
        vocal_pca_dim=int(cache.cond_meta["pca"]["vocal_dim"]),
        lyric_vocab_size=cache.lyric_vocab_size,
        lyric_subsample=cache.lyric_subsample,
        use_style_emb=not args.no_style_emb,
        use_sections=not args.no_sections,
        use_lyrics=args.use_lyrics,
        rope_base=args.rope_base,
        dropout=args.dropout,
    )

    raw_model = MusicDiTV1(cfg).to(device)
    ema_model = deepcopy(raw_model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    param_groups, n_dec, n_nodec = build_optimizer_param_groups(raw_model, args.weight_decay)
    opt = torch.optim.AdamW(param_groups, lr=args.lr, betas=(0.9, 0.95), fused=(device.type == "cuda"))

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
        print(
            f"[ckpt] Loaded {load_path} ({'ema->model' if use_ema_init else 'model'}, "
            f"start_step={start_step}, missing={len(missing)}, unexpected={len(unexpected)})",
            flush=True,
        )

    tot_params = (n_dec + n_nodec) / 1e6
    print(
        f"[init] MusicDiTV1-{args.size} ({tot_params:.1f}M params: {n_dec/1e6:.1f}M decayed, {n_nodec/1e6:.1f}M no-decay) | "
        f"win={args.win_tokens} tok ({args.win_tokens*0.08:.2f}s) | "
        f"train={len(train_idx):,d} ({'GOLD-only' if args.gold_only else 'GOLD+SILVER'}) | val={len(val_idx):,d} | "
        f"style={cfg.use_style_emb} sec={cfg.use_sections} lyr={cfg.use_lyrics}",
        flush=True,
    )
    (run_dir / "config.json").write_text(
        json.dumps({"model": cfg.to_dict(), "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}}, indent=2)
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
            "cfg": cfg.to_dict(),
            "model": raw_model.state_dict(),
            "ema": ema_model.state_dict(),
            "opt": opt.state_dict(),
        }
        out_p = run_dir / f"{tag}.pt"
        tmp_p = run_dir / f".{tag}.pt.tmp"
        torch.save(payload, tmp_p)
        os.replace(tmp_p, out_p)

    rng = np.random.default_rng(args.seed + start_step)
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
            drop_uncond=args.drop_uncond,
            drop_tag=args.drop_tag,
            drop_style=args.drop_style,
            drop_dsp=args.drop_dsp,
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
                t = sample_timesteps(x0.shape[0], device, t_mean=args.t_mean, t_std=args.t_std, t_shift=args.t_shift)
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
            # Ramp EMA decay cleanly during warmup so early EMA doesn't lag behind random init
            eff_ema = min(args.ema_decay, (1.0 + step) / (10.0 + step))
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
                print(f"  [val  {step:6d}] " + " | ".join(f"{k}={v:.4f}" for k, v in val_res.items()), flush=True)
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
                    cfg_scale=args.sample_cfg, cfg_rescale=args.sample_cfg_rescale,
                    t_shift=args.sample_t_shift, n_steps=args.sample_steps,
                    vae_decoder=args.vae_decoder,
                )
                if probes:
                    print(f"  [samples {step:6d}] Rendered {len(probes)} wavs -> {run_dir / 'samples' / f'step_{step:07d}'}", flush=True)
                    for p in probes[:4]:
                        g, r = p["gen_dsp"], p["gt_dsp"]
                        print(
                            f"    {p['file']:36s} | sm_tail {g['sm_tail']:+5.1f} (gt {r['sm_tail']:+5.1f}) | "
                            f"width {g['side_mid_db']:+5.1f} ({r['side_mid_db']:+5.1f}) | "
                            f"crest {g['crest_db']:4.1f} ({r['crest_db']:4.1f}) | atk {g['atk_sharpness']:4.2f} ({r['atk_sharpness']:4.2f})",
                            flush=True,
                        )
                t_log = time.perf_counter()
    finally:
        prefetcher.close()

    print(f"\n[done] Training finished at step {args.steps}. Checkpoints in {run_dir}", flush=True)


if __name__ == "__main__":
    main()
