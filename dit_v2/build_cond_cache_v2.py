#!/usr/bin/env python3
"""Offline Conditioning Cache Builder for Music DiT V2 (`runs/corpus_17k/cond_cache_v2/`).

Fixes every data & conditioning audit finding from V1 while reusing the existing
12.22 GB strict-fp32 `vae_latents_acestep15/latents.fp16.bin` with ZERO re-encoding:

  1. Leakage-Free Artist Split (`split_v2.json` + `is_train.bool.npy`):
       Union-Find connected components across `mb_artist_id`, split `artist` collab atoms,
       and `album_artist` (excluding compilation buckets like `Various Artists` / `V.A.`),
       asserting 0 overlap across MBID, normalized artist, album_artist, collab atoms, and ISRC.
  2. Train-Only VAE Channel Stats (`vae_train_stats_v2.json`):
       Recomputes `z_mean_ch` / `z_std_ch` strictly on the clean `split_v2` train frames!
  3. Zero-Truncation T5 (`t5_hidden.fp16.bin`, `max_len = 128`):
       Re-encodes `prompt_6slot` with `google/flan-t5-base` (`0.00%` truncated across 15,098 tracks!).
  4. Train-Only PCA Style Bottleneck (`main_pca.fp16.npy` [N,2,64], `vocal_pca.fp16.npy` [N,32]):
       Fitted strictly on `split_v2` train split, natural eigenvalue scaling + global RMS.
  5. Split Musical Anchors vs Mastering Scalars (`music_feats.fp32.npy` [N,7], `master_feats.fp32.npy` [N,7]):
       - Musical anchors (CFG-guided): `log_bpm`, `key_sin`, `key_cos`, `key_is_minor`
         (gated on `key_conf >= 0.05`), `key_conf`, `tuning_cents` (locked to 0.0 @ inference!),
         `is_instrumental`.
       - Mastering/acoustics (held fixed in CFG with matched `drop_semantic_only`):
         `lufs_i`, `lra_db`, `crest_db`, `side_mid_db`, `sm_tail`, `atk_sharpness`, `eff_bw_khz`.
  6. Exact-Aligned Frame Conditioning:
       - `beat_phase_25hz.uint8.bin` (`[total_frames, 2]`, ~191 MB): exact 25 Hz beat & bar phase
         (`0=invalid, 1..255=[0,1)`) for 0 ms alignment even on odd 40 ms VAE crop shifts!
       - `sections_12hz.uint8.bin` (`[total_tokens]`, ~48 MB): 12.5 Hz bar-snapped sections.
       - `lyrics_50hz.uint8.bin` (`[total_tokens*4]`, ~191 MB): 50 Hz dense stretched ASCII + `WORD_START`.

Usage:
  uv run python -u dit_v2/build_cond_cache_v2.py \\
      --corpus-dir /home/daniel/Projects/codec_bench/runs/corpus_17k
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import random
import re
import time
import unicodedata
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoTokenizer, T5EncoderModel

SR = 48000
HOP = 1920           # 25.000 Hz = 40.000 ms per VAE frame
FRAME_HZ = 25.0
PATCH_FRAMES = 2     # 12.500 Hz = 80.000 ms per DiT token
TOKEN_SEC = 0.08
VAE_DIM = 64

LYRIC_SUBSAMPLE = 4  # 50.000 Hz = 20.000 ms per lyric slot (exact MMS_FA native rate)
LYRIC_HZ = 50.0
LYRIC_VOCAB_SIZE = 192
LYRIC_BLANK_ID = 0
LYRIC_WORD_START_OFFSET = 95
LYRIC_NULL_ID = 191

T5_MODEL_ID = "google/flan-t5-base"
T5_MAX_LEN = 128     # Max prompt across 15,098 tracks is 127 -> 0.00% truncation!

MAIN_PCA_DIM = 64
VOCAL_PCA_DIM = 32
KEY_CONF_MIN = 0.05

SECTION_VOCAB = {
    "none": 0,
    "intro": 1,
    "verse": 2,
    "pre-chorus": 3,
    "chorus": 4,
    "post-chorus": 5,
    "bridge": 6,
    "instrumental": 7,
    "outro": 8,
    "null": 9,
}

_COF_INDEX = {
    "C": 0, "G": 1, "D": 2, "A": 3, "E": 4, "B": 5,
    "F#": 6, "Gb": 6, "C#": 7, "Db": 7, "Ab": 8, "G#": 8,
    "Eb": 9, "D#": 9, "Bb": 10, "A#": 10, "F": 11,
}

MUSIC_FEATURE_NAMES = [
    "log_bpm",
    "key_sin",
    "key_cos",
    "key_is_minor",
    "key_conf",
    "tuning_cents",
    "is_instrumental",
]
# Indices within MUSIC_FEATURE_NAMES to z-score standardize on train (note: tuning_cents scaled by /50.0 so 0.0 stays EXACT A=440!)
_MUSIC_ZSCORE_IDX = [0, 4]

MASTER_FEATURE_NAMES = [
    "lufs_i",
    "lra_db",
    "crest_db",
    "side_mid_db",
    "sm_tail",
    "atk_sharpness",
    "eff_bw_khz",
]
_MASTER_ZSCORE_IDX = [0, 1, 2, 3, 4, 5, 6]

_COMPILATION_BUCKETS = {
    "", "va", "v a", "various", "various artists", "blandede kunstnere",
    "soundtrack", "original soundtrack", "ost", "unknown", "none", "compilation",
}
_RE_COLLAB_SPLIT = re.compile(
    r"\s*(?:,|;|&|\bfeat\.?|\bft\.?|\bfeaturing\b|\bwith\b|\bvs\.?|\+|\band\b)\s*",
    re.IGNORECASE,
)
_RE_NONALNUM = re.compile(r"[^a-z0-9]+")


def norm_artist_str(s: str) -> str:
    s = unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode("ascii").lower().strip()
    if s.startswith("the ") and len(s) > 4:
        s = s[4:].strip()
    return _RE_NONALNUM.sub(" ", s).strip()


def extract_artist_atoms(s: str) -> set[str]:
    raw_norm = norm_artist_str(s)
    if raw_norm in _COMPILATION_BUCKETS:
        return set()
    atoms: set[str] = set()
    if len(raw_norm) >= 2:
        atoms.add(raw_norm)
    for part in _RE_COLLAB_SPLIT.split(s or ""):
        pn = norm_artist_str(part)
        if len(pn) >= 2 and pn not in _COMPILATION_BUCKETS:
            atoms.add(pn)
    return atoms


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def build_leakage_free_split(
    vae_tracks: list[dict[str, Any]],
    manifest_by_id: dict[str, dict[str, Any]],
    val_frac: float = 0.05,
    seed: int = 2026,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Build strictly artist/collab/MBID-disjoint train/val split via Union-Find connected components."""
    n = len(vae_tracks)
    uf = _UnionFind(n)
    key_owner: dict[str, int] = {}

    def link(key: str, idx: int) -> None:
        prev = key_owner.get(key)
        if prev is None:
            key_owner[key] = idx
        else:
            uf.union(prev, idx)

    for i, tr in enumerate(vae_tracks):
        m = manifest_by_id.get(tr["track_id"], {})
        mbid = (m.get("mb_artist_id") or "").strip().lower()
        if mbid:
            link(f"mbid:{mbid}", i)
        for atom in extract_artist_atoms(tr.get("artist") or ""):
            link(f"atom:{atom}", i)
        for atom in extract_artist_atoms(m.get("album_artist") or ""):
            link(f"atom:{atom}", i)
        isrc = (m.get("isrc") or "").strip().upper()
        if isrc:
            link(f"isrc:{isrc}", i)

    comps: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        comps[uf.find(i)].append(i)

    # Sort deterministically by min track_id in each component, then shuffle
    comp_items = sorted(comps.values(), key=lambda idxs: vae_tracks[idxs[0]]["track_id"])
    rng = random.Random(seed)
    rng.shuffle(comp_items)

    target_val = max(1, int(round(n * val_frac))) if n >= 20 else (1 if n >= 2 else 0)
    # Keep giant multi-artist connected components (or mega-catalogs >1.8% of corpus) in train so val has ~35-50 distinct artists
    max_comp_val = max(3, int(round(n * min(val_frac * 0.36, 0.020))))

    is_train = np.ones(n, dtype=bool)
    val_count = 0
    val_comps = 0
    for idxs in comp_items:
        if val_count < target_val and (len(idxs) <= max_comp_val or val_count == 0):
            for i in idxs:
                is_train[i] = False
            val_count += len(idxs)
            val_comps += 1

    # Strict post-split zero-leakage verification across ALL 5 identity axes!
    tr_i = np.flatnonzero(is_train)
    va_i = np.flatnonzero(~is_train)

    def _collect(indices: np.ndarray):
        mbids, raw_a, alb_a, atoms, isrcs = set(), set(), set(), set(), set()
        for i in indices:
            tr = vae_tracks[int(i)]
            m = manifest_by_id.get(tr["track_id"], {})
            if (m.get("mb_artist_id") or "").strip():
                mbids.add(m["mb_artist_id"].strip().lower())
            na = norm_artist_str(tr.get("artist") or "")
            if na and na not in _COMPILATION_BUCKETS:
                raw_a.add(na)
            aa = norm_artist_str(m.get("album_artist") or "")
            if aa and aa not in _COMPILATION_BUCKETS:
                alb_a.add(aa)
            atoms |= extract_artist_atoms(tr.get("artist") or "")
            atoms |= extract_artist_atoms(m.get("album_artist") or "")
            if (m.get("isrc") or "").strip():
                isrcs.add(m["isrc"].strip().upper())
        return mbids, raw_a, alb_a, atoms, isrcs

    t_mb, t_ra, t_aa, t_at, t_is = _collect(tr_i)
    v_mb, v_ra, v_aa, v_at, v_is = _collect(va_i)
    leaks = {
        "mb_artist_id": len(t_mb & v_mb),
        "norm_artist": len(t_ra & v_ra),
        "album_artist": len(t_aa & v_aa),
        "collab_atoms": len(t_at & v_at),
        "isrc": len(t_is & v_is),
    }
    if any(v > 0 for v in leaks.values()):
        raise RuntimeError(f"Split leakage check failed! {leaks}")

    info = {
        "seed": seed,
        "val_frac_target": val_frac,
        "total_components": len(comp_items),
        "train_components": len(comp_items) - val_comps,
        "val_components": val_comps,
        "train_tracks": int(len(tr_i)),
        "val_tracks": int(len(va_i)),
        "val_frac_actual": round(len(va_i) / max(n, 1), 5),
        "leakage_checks": leaks,
        "val_track_ids": [vae_tracks[int(i)]["track_id"] for i in va_i],
    }
    return is_train, info


def compute_train_vae_stats(
    vae_dir: Path,
    vae_tracks: list[dict[str, Any]],
    is_train: np.ndarray,
    total_frames: int,
    sample_target: int = 500_000,
) -> dict[str, Any]:
    """Recompute z_mean_ch & z_std_ch strictly over split_v2 train frames."""
    mm = np.memmap(vae_dir / "latents.fp16.bin", dtype=np.float16, mode="r", shape=(total_frames, VAE_DIM))
    train_indices = np.flatnonzero(is_train)
    train_frames = int(sum(int(vae_tracks[int(i)]["n_frames"]) for i in train_indices))
    stride = max(1, train_frames // sample_target)
    chunks: list[np.ndarray] = []
    for i in train_indices:
        tr = vae_tracks[int(i)]
        s, nf = int(tr["start_frame"]), int(tr["n_frames"])
        seg = mm[s : s + nf : stride].astype(np.float32)
        if len(seg) > 0:
            chunks.append(seg)
    sample = np.concatenate(chunks, axis=0)
    z_mean_ch = sample.mean(axis=0)
    z_std_ch = np.maximum(sample.std(axis=0), 0.1)
    return {
        "total_frames": int(total_frames),
        "train_frames": train_frames,
        "train_hours": round(train_frames * HOP / SR / 3600.0, 3),
        "val_frames": int(total_frames - train_frames),
        "val_hours": round((total_frames - train_frames) * HOP / SR / 3600.0, 3),
        "sample_frames": int(len(sample)),
        "z_mean_ch": [round(float(x), 6) for x in z_mean_ch],
        "z_std_ch": [round(float(x), 6) for x in z_std_ch],
    }


def parse_key_features(key_name: str, key_conf: float) -> tuple[float, float, float, bool]:
    s = (key_name or "").strip()
    if not s or key_conf < KEY_CONF_MIN:
        return 0.0, 0.0, 0.0, False
    parts = s.split()
    if len(parts) != 2 or parts[0] not in _COF_INDEX:
        return 0.0, 0.0, 0.0, False
    ang = 2.0 * math.pi * (_COF_INDEX[parts[0]] / 12.0)
    is_min = 1.0 if parts[1].lower().startswith("min") else -1.0
    return math.sin(ang), math.cos(ang), is_min, True


def ascii_clean(text: str) -> str:
    s = unicodedata.normalize("NFKD", text or "").encode("ascii", "ignore").decode("ascii").lower()
    return "".join(ch for ch in s if 32 <= ord(ch) <= 126)


def _events_to_phase_u8(events_s: list[float], n_frames: int, max_gap_s: float) -> np.ndarray:
    """Convert sorted beat or downbeat timestamps (sec) into exact 25 Hz uint8 phase (0=invalid, 1..255=[0,1))."""
    out = np.zeros(n_frames, dtype=np.uint8)
    if not events_s or len(events_s) < 2 or n_frames == 0:
        return out
    ev = np.array(events_s, dtype=np.float64)
    ev = ev[np.isfinite(ev)]
    ev = np.unique(ev)
    if len(ev) < 2:
        return out
    diffs = np.diff(ev)
    valid_d = diffs[(diffs > 0.05) & (diffs <= max_gap_s)]
    if len(valid_d) == 0:
        return out
    med_dt = float(np.median(valid_d))

    t_grid = np.arange(n_frames, dtype=np.float64) / FRAME_HZ
    idx = np.searchsorted(ev, t_grid, side="right") - 1  # index of preceding event
    phase = np.empty(n_frames, dtype=np.float64)
    valid = np.ones(n_frames, dtype=bool)

    # Leading edge before ev[0]: extrapolate backwards with med_dt up to 2 periods
    m_lead = idx < 0
    if m_lead.any():
        dt_lead = ev[0] - t_grid[m_lead]
        phase[m_lead] = (-dt_lead / med_dt) % 1.0
        valid[m_lead] = dt_lead <= (2.5 * med_dt)

    # Trailing edge after ev[-1]: extrapolate forwards with med_dt up to 2 periods
    m_trail = idx >= (len(ev) - 1)
    if m_trail.any():
        dt_trail = t_grid[m_trail] - ev[-1]
        phase[m_trail] = (dt_trail / med_dt) % 1.0
        valid[m_trail] = dt_trail <= (2.5 * med_dt)

    # Interior frames between ev[k] and ev[k+1]
    m_mid = (~m_lead) & (~m_trail)
    if m_mid.any():
        k = idx[m_mid]
        dt = ev[k + 1] - ev[k]
        ok_gap = (dt > 0.05) & (dt <= max_gap_s)
        phase[m_mid] = np.where(ok_gap, (t_grid[m_mid] - ev[k]) / np.maximum(dt, 1e-6), 0.0)
        valid[m_mid] = ok_gap

    q = np.clip(np.floor(phase * 255.0).astype(np.int32), 0, 254) + 1  # 1..255
    out[valid] = q[valid].astype(np.uint8)
    return out


def pack_track_frame_cond(
    sidecar_path: Path,
    n_frames: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool, bool, bool]:
    """Pack 25 Hz beat/bar phase, 12.5 Hz sections, and 50 Hz dense stretched lyrics."""
    n_tokens = n_frames // PATCH_FRAMES
    n_lyr = n_tokens * LYRIC_SUBSAMPLE
    beat_phase = np.zeros((n_frames, 2), dtype=np.uint8)
    sec = np.zeros(n_tokens, dtype=np.uint8)
    lyr = np.zeros(n_lyr, dtype=np.uint8)

    if not sidecar_path.exists() or n_frames == 0:
        return beat_phase, sec, lyr, False, False, False

    try:
        sc = json.loads(sidecar_path.read_text(encoding="utf-8"))
    except Exception:
        return beat_phase, sec, lyr, False, False, False

    beats_s = sc.get("beats_s") or []
    downbeats_s = sc.get("downbeats_s") or []
    bp = _events_to_phase_u8(beats_s, n_frames, max_gap_s=2.5)
    dp = _events_to_phase_u8(downbeats_s, n_frames, max_gap_s=8.0)
    beat_phase[:, 0] = bp
    beat_phase[:, 1] = dp
    has_beats = bool((bp > 0).sum() >= max(10, n_frames // 4))

    has_sec = False
    for s in sc.get("sections") or []:
        lab = (s.get("label") or "").strip().lower()
        sid = SECTION_VOCAB.get(lab, 0)
        if sid == 0:
            continue
        t0 = max(0, int(round(float(s.get("t_start", 0.0)) / TOKEN_SEC)))
        t1 = min(n_tokens, int(round(float(s.get("t_end", 0.0)) / TOKEN_SEC)))
        if t1 > t0:
            sec[t0:t1] = sid
            has_sec = True

    def _fill_word(txt: str, t_start: float, t_end: float) -> bool:
        if not txt:
            return False
        s0 = max(0, int(round(t_start * LYRIC_HZ)))
        s1 = min(n_lyr, max(s0 + 1, int(round(t_end * LYRIC_HZ))))
        span = s1 - s0
        if span <= 0 or s0 >= n_lyr:
            return False
        L = len(txt)
        filled = False
        for off in range(span):
            ch_idx = min(L - 1, (off * L) // span)
            cid = ord(txt[ch_idx]) - 32 + 1  # 1..95
            if 1 <= cid <= 95:
                lyr[s0 + off] = cid + (LYRIC_WORD_START_OFFSET if off == 0 else 0)
                filled = True
        return filled

    has_lyr = False
    for line in sc.get("aligned_lines") or []:
        words = line.get("words") or []
        if words:
            for w in words:
                txt = ascii_clean(w.get("word") or "").strip()
                if _fill_word(txt, float(w.get("t_start", 0.0)), float(w.get("t_end", 0.0))):
                    has_lyr = True
        else:
            raw_line = ascii_clean(line.get("text") or "").strip()
            line_words = [w for w in raw_line.split() if w]
            if not line_words:
                continue
            lt0 = float(line.get("t_start", 0.0))
            lt1 = max(lt0 + 0.05, float(line.get("t_end", lt0 + 0.05)))
            tot_ch = sum(len(w) for w in line_words)
            cur_t = lt0
            for w in line_words:
                wt = (lt1 - lt0) * (len(w) / max(tot_ch, 1))
                if _fill_word(w, cur_t, cur_t + wt):
                    has_lyr = True
                cur_t += wt

    return beat_phase, sec, lyr, has_beats, has_sec, has_lyr


def fit_train_pca(X_train: np.ndarray, n_components: int) -> tuple[np.ndarray, np.ndarray, float, float]:
    mean = X_train.mean(axis=0, keepdims=True)
    Xc = X_train - mean
    _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    comps = Vt[:n_components].astype(np.float32)
    var_explained = float(np.sum(S[:n_components] ** 2) / max(float(np.sum(S ** 2)), 1e-12))
    proj = Xc @ comps.T
    global_rms = float(np.sqrt(np.mean(proj ** 2) + 1e-12))
    return mean[0].astype(np.float32), comps, global_rms, var_explained


def encode_t5_prompts(
    prompts: list[str],
    out_dir: Path,
    model_id: str,
    max_len: int,
    batch_size: int,
    device_str: str,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    device = torch.device(device_str)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    print(f"[t5] Loading {model_id} on {device} ({dtype}), max_len={max_len}...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    enc = T5EncoderModel.from_pretrained(model_id, torch_dtype=dtype).to(device).eval()
    hidden_dim = int(enc.config.d_model)

    with torch.inference_mode():
        null_in = tok([""], return_tensors="pt", truncation=True, max_length=max_len).to(device)
        null_h = enc(**null_in).last_hidden_state[0].float().to(torch.float16).cpu().numpy()
    np.save(out_dir / "t5_null.fp16.npy", null_h)

    bin_path = out_dir / "t5_hidden.fp16.bin"
    offsets = np.zeros(len(prompts) + 1, dtype=np.int64)
    cursor = 0
    trunc_count = 0

    with bin_path.open("wb", buffering=8 << 20) as f_bin, torch.inference_mode():
        for i0 in range(0, len(prompts), batch_size):
            batch = [p if p.strip() else "" for p in prompts[i0 : i0 + batch_size]]
            raw_lens = [len(ids) for ids in tok(batch, truncation=False, add_special_tokens=True)["input_ids"]]
            trunc_count += sum(1 for ln in raw_lens if ln > max_len)
            inp = tok(batch, padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(device)
            hs = enc(**inp).last_hidden_state
            lens = inp["attention_mask"].sum(dim=1).cpu().tolist()
            hs_cpu = hs.to(torch.float16).cpu().numpy()
            for j, ln in enumerate(lens):
                ln = int(max(1, ln))
                f_bin.write(np.ascontiguousarray(hs_cpu[j, :ln], dtype=np.float16).tobytes())
                cursor += ln
                offsets[i0 + j + 1] = cursor
            if (i0 // batch_size) % 25 == 0 or i0 + batch_size >= len(prompts):
                done = min(i0 + batch_size, len(prompts))
                print(
                    f"  [t5] {done:5d}/{len(prompts)} | {cursor:,d} tokens ({cursor*hidden_dim*2/1e9:.2f} GB) | "
                    f"truncated={trunc_count} | {time.perf_counter()-t0:.1f}s",
                    flush=True,
                )

    np.save(out_dir / "t5_offsets.int64.npy", offsets)
    return {
        "model_id": model_id,
        "hidden_dim": hidden_dim,
        "max_len": max_len,
        "total_tokens": int(cursor),
        "mean_tokens": round(cursor / max(len(prompts), 1), 2),
        "truncated_prompts": trunc_count,
        "null_tokens": int(null_h.shape[0]),
        "file_gb": round(bin_path.stat().st_size / 1e9, 3),
    }


def load_tracks_index(vae_dir: Path) -> list[dict[str, Any]]:
    pq_path = vae_dir / "tracks_index.parquet"
    if pq_path.exists():
        return pq.read_table(pq_path).to_pylist()
    jl_path = vae_dir / "tracks_index.jsonl"
    if jl_path.exists():
        return [json.loads(line) for line in jl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    raise SystemExit(f"ERROR: No tracks_index found in {vae_dir}")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Build leakage-free conditioning cache V2 for Music DiT V2.")
    ap.add_argument("--corpus-dir", type=Path, required=True)
    ap.add_argument("--vae-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--split-seed", type=int, default=2026)
    ap.add_argument("--t5-model", type=str, default=T5_MODEL_ID)
    ap.add_argument("--t5-max-len", type=int, default=T5_MAX_LEN)
    ap.add_argument("--t5-batch", type=int, default=128)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--main-pca-dim", type=int, default=MAIN_PCA_DIM)
    ap.add_argument("--vocal-pca-dim", type=int, default=VOCAL_PCA_DIM)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    t_all = time.perf_counter()
    corpus_dir = args.corpus_dir.resolve()
    vae_dir = (args.vae_dir or (corpus_dir / "vae_latents_acestep15")).resolve()
    out_dir = (args.out_dir or (corpus_dir / "cond_cache_v2")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    vae_tracks = load_tracks_index(vae_dir)
    n_tracks = len(vae_tracks)
    vae_stats_orig = json.loads((vae_dir / "cache_stats.json").read_text())
    total_frames = int(vae_stats_orig["total_frames"])
    manifest_rows = pq.read_table(corpus_dir / "dataset_manifest.parquet").to_pylist()
    manifest_by_id = {r["track_id"]: r for r in manifest_rows}
    print(f"[init] Loaded {n_tracks:,d} encoded tracks ({total_frames:,d} frames) from {vae_dir}", flush=True)

    # 1. Union-Find leakage-free artist/collab/MBID split + train-only VAE channel stats
    is_train, split_info = build_leakage_free_split(
        vae_tracks, manifest_by_id, val_frac=args.val_frac, seed=args.split_seed
    )
    np.save(out_dir / "is_train.bool.npy", is_train)
    (out_dir / "split_v2.json").write_text(json.dumps(split_info, indent=2), encoding="utf-8")
    print(
        f"[split] Union-Find leakage-free split: train={split_info['train_tracks']:,d} ({split_info['train_components']} comps) | "
        f"val={split_info['val_tracks']:,d} ({split_info['val_components']} comps, {100*split_info['val_frac_actual']:.2f}%) | "
        f"leaks={split_info['leakage_checks']}",
        flush=True,
    )

    vae_stats_v2 = compute_train_vae_stats(vae_dir, vae_tracks, is_train, total_frames)
    (out_dir / "vae_train_stats_v2.json").write_text(json.dumps(vae_stats_v2, indent=2), encoding="utf-8")
    print(
        f"[vae-stats] Recomputed strictly on split_v2 train ({vae_stats_v2['train_hours']}h train, {vae_stats_v2['val_hours']}h val)",
        flush=True,
    )

    # 2. Split Musical Anchors (7-D, CFG-guided) vs Mastering/Acoustics (7-D, held fixed in CFG)
    prompts: list[str] = []
    music_raw = np.zeros((n_tracks, len(MUSIC_FEATURE_NAMES)), dtype=np.float32)
    music_valid = np.zeros((n_tracks, len(MUSIC_FEATURE_NAMES)), dtype=bool)
    master_raw = np.zeros((n_tracks, len(MASTER_FEATURE_NAMES)), dtype=np.float32)
    master_valid = np.zeros((n_tracks, len(MASTER_FEATURE_NAMES)), dtype=bool)
    is_gold = np.zeros(n_tracks, dtype=bool)

    for i, tr in enumerate(vae_tracks):
        tid = tr["track_id"]
        m = manifest_by_id.get(tid, {})
        prompts.append((m.get("prompt_6slot") or "").strip())
        is_gold[i] = (tr.get("tier") or m.get("tier") or "") == "GOLD"

        # Musical anchors
        bpm = float(m.get("bpm_beat_this") or 0.0)
        if bpm <= 20.0:
            bpm = float(m.get("bpm_dsp") or 0.0)
        if 20.0 < bpm < 350.0:
            music_raw[i, 0] = math.log2(bpm / 120.0)
            music_valid[i, 0] = True

        kconf = float(m.get("key_conf") or 0.0)
        ksin, kcos, kmin, kval = parse_key_features(m.get("key_name") or "", kconf)
        music_raw[i, 1], music_raw[i, 2], music_raw[i, 3] = ksin, kcos, kmin
        music_valid[i, 1] = music_valid[i, 2] = music_valid[i, 3] = kval
        if np.isfinite(kconf) and kconf > 0.0:
            music_raw[i, 4] = float(np.clip(kconf, 0.0, 1.0))
            music_valid[i, 4] = True

        tc = m.get("tuning_cents")
        if tc is not None and np.isfinite(float(tc)):
            # Fixed physical scale: cents / 50.0 -> [-1, +1], with 0.0 = EXACT A=440 concert pitch!
            music_raw[i, 5] = float(np.clip(float(tc), -50.0, 50.0) / 50.0)
            music_valid[i, 5] = True

        is_inst = bool(m.get("is_instrumental", False))
        music_raw[i, 6] = 1.0 if is_inst else -1.0
        music_valid[i, 6] = True

        # Mastering / acoustic scalars
        for col_idx, col_name, lo, hi, scale in [
            (0, "lufs_i", -50.0, 0.0, 1.0),
            (1, "lra_db", 0.0, 40.0, 1.0),
            (2, "crest_db", 1.0, 40.0, 1.0),
            (3, "side_mid_db", -50.0, 10.0, 1.0),
            (4, "sm_tail", -50.0, 10.0, 1.0),
            (5, "atk_sharpness", 0.0, 20.0, 1.0),
            (6, "eff_bw_40db_hz", 1000.0, 24000.0, 1e-3),
        ]:
            val = m.get(col_name)
            if val is not None and np.isfinite(float(val)):
                fv = float(val)
                if lo <= fv <= hi:
                    master_raw[i, col_idx] = fv * scale
                    master_valid[i, col_idx] = True

    def _std_cols(raw: np.ndarray, val_m: np.ndarray, cols: list[int]):
        mu_a = np.zeros(raw.shape[1], dtype=np.float32)
        sd_a = np.ones(raw.shape[1], dtype=np.float32)
        out = raw.copy()
        for c in cols:
            vm = is_train & val_m[:, c]
            if vm.any():
                mu = float(raw[vm, c].mean())
                sd = max(float(raw[vm, c].std()), 1e-4)
                mu_a[c], sd_a[c] = mu, sd
                out[:, c] = np.where(val_m[:, c], np.clip((raw[:, c] - mu) / sd, -6.0, 6.0), 0.0)
        return out, mu_a, sd_a

    music_norm, music_mu, music_sd = _std_cols(music_raw, music_valid, _MUSIC_ZSCORE_IDX)
    master_norm, master_mu, master_sd = _std_cols(master_raw, master_valid, _MASTER_ZSCORE_IDX)

    np.save(out_dir / "music_feats.fp32.npy", music_norm)
    np.save(out_dir / "music_valid.bool.npy", music_valid)
    np.save(out_dir / "master_feats.fp32.npy", master_norm)
    np.save(out_dir / "master_valid.bool.npy", master_valid)
    np.save(out_dir / "is_gold.bool.npy", is_gold)
    print(
        f"[scalars] Split music (7-D, key_valid={int(music_valid[:,1].sum()):,d}/{n_tracks:,d} @ conf>={KEY_CONF_MIN}) "
        f"+ master (7-D) | GOLD={int(is_gold.sum()):,d}",
        flush=True,
    )

    # 3. Train-only PCA bottleneck on gemini_embeddings_1536.npz (strictly on split_v2 train!)
    emb_path = corpus_dir / "gemini_embeddings_1536.npz"
    print(f"[pca] Loading {emb_path.name} and fitting split_v2 train-only PCA...", flush=True)
    npz = np.load(emb_path)
    npz_keys = set(npz.keys())

    tr_main_vecs, tr_voc_vecs = [], []
    for i, tr in enumerate(vae_tracks):
        if not is_train[i]:
            continue
        tid = tr["track_id"]
        for suf in ("crop0", "crop1"):
            k = f"{tid}::{suf}"
            if k in npz_keys:
                v = npz[k].astype(np.float32)
                nrm = float(np.linalg.norm(v))
                if np.isfinite(v).all() and nrm > 1e-6:
                    tr_main_vecs.append(v / nrm)
        kv = f"{tid}::vocal"
        if kv in npz_keys:
            v = npz[kv].astype(np.float32)
            nrm = float(np.linalg.norm(v))
            if np.isfinite(v).all() and nrm > 1e-6:
                tr_voc_vecs.append(v / nrm)

    main_mean, main_comps, main_scale, main_var = fit_train_pca(np.stack(tr_main_vecs), args.main_pca_dim)
    if len(tr_voc_vecs) >= args.vocal_pca_dim:
        voc_mean, voc_comps, voc_scale, voc_var = fit_train_pca(np.stack(tr_voc_vecs), args.vocal_pca_dim)
    else:
        voc_mean = np.zeros(1536, dtype=np.float32)
        voc_comps = np.zeros((args.vocal_pca_dim, 1536), dtype=np.float32)
        voc_scale, voc_var = 1.0, 0.0
    print(
        f"  [pca] main ({len(tr_main_vecs):,d} crops -> {args.main_pca_dim}-D): var={100*main_var:.2f}% | "
        f"vocal ({len(tr_voc_vecs):,d} clips -> {args.vocal_pca_dim}-D): var={100*voc_var:.2f}%",
        flush=True,
    )

    main_pca = np.zeros((n_tracks, 2, args.main_pca_dim), dtype=np.float16)
    has_main = np.zeros(n_tracks, dtype=bool)
    voc_pca = np.zeros((n_tracks, args.vocal_pca_dim), dtype=np.float16)
    has_voc = np.zeros(n_tracks, dtype=bool)

    for i, tr in enumerate(vae_tracks):
        tid = tr["track_id"]
        c_vecs: list[np.ndarray | None] = [None, None]
        for ci, suf in enumerate(("crop0", "crop1")):
            k = f"{tid}::{suf}"
            if k in npz_keys:
                v = npz[k].astype(np.float32)
                nrm = float(np.linalg.norm(v))
                if np.isfinite(v).all() and nrm > 1e-6:
                    c_vecs[ci] = ((v / nrm - main_mean) @ main_comps.T) / main_scale
        if c_vecs[0] is not None or c_vecs[1] is not None:
            has_main[i] = True
            v0 = c_vecs[0] if c_vecs[0] is not None else c_vecs[1]
            v1 = c_vecs[1] if c_vecs[1] is not None else c_vecs[0]
            main_pca[i, 0] = np.clip(v0, -10.0, 10.0).astype(np.float16)
            main_pca[i, 1] = np.clip(v1, -10.0, 10.0).astype(np.float16)

        kv = f"{tid}::vocal"
        if kv in npz_keys:
            v = npz[kv].astype(np.float32)
            nrm = float(np.linalg.norm(v))
            if np.isfinite(v).all() and nrm > 1e-6:
                pv = ((v / nrm - voc_mean) @ voc_comps.T) / voc_scale
                voc_pca[i] = np.clip(pv, -10.0, 10.0).astype(np.float16)
                has_voc[i] = True

    np.save(out_dir / "main_pca.fp16.npy", main_pca)
    np.save(out_dir / "has_main_emb.bool.npy", has_main)
    np.save(out_dir / "vocal_pca.fp16.npy", voc_pca)
    np.save(out_dir / "has_vocal_emb.bool.npy", has_voc)
    np.savez(
        out_dir / "pca_params.npz",
        main_mean=main_mean, main_components=main_comps, main_scale=np.float32(main_scale),
        vocal_mean=voc_mean, vocal_components=voc_comps, vocal_scale=np.float32(voc_scale),
    )

    # 4. Pack 25 Hz beat/bar phase + 12.5 Hz sections + 50 Hz dense lyrics
    t_fc = time.perf_counter()
    sidecars_dir = corpus_dir / "sidecars"
    beat_path = out_dir / "beat_phase_25hz.uint8.bin"
    sec_path = out_dir / "sections_12hz.uint8.bin"
    lyr_path = out_dir / "lyrics_50hz.uint8.bin"
    tok_offsets = np.zeros(n_tracks + 1, dtype=np.int64)
    tok_cursor = 0
    frame_cursor = 0
    n_has_beats = n_has_sec = n_has_lyr = 0

    with beat_path.open("wb", buffering=8 << 20) as fb, \
         sec_path.open("wb", buffering=4 << 20) as fs, \
         lyr_path.open("wb", buffering=8 << 20) as fl:
        for i, tr in enumerate(vae_tracks):
            nf = int(tr["n_frames"])
            nt = nf // PATCH_FRAMES
            bp, s_arr, l_arr, hb, hs, hl = pack_track_frame_cond(sidecars_dir / f"{tr['track_id']}.json", nf)
            fb.write(bp.tobytes())
            fs.write(s_arr.tobytes())
            fl.write(l_arr.tobytes())
            frame_cursor += nf
            tok_cursor += nt
            tok_offsets[i + 1] = tok_cursor
            n_has_beats += int(hb)
            n_has_sec += int(hs)
            n_has_lyr += int(hl)

    assert frame_cursor == total_frames, f"Frame mismatch: {frame_cursor} vs {total_frames}"
    np.save(out_dir / "token_offsets.int64.npy", tok_offsets)
    print(
        f"[frame-cond] Packed {frame_cursor:,d} frames ({beat_path.stat().st_size/1e6:.1f} MB 25Hz beats, "
        f"{sec_path.stat().st_size/1e6:.1f} MB 12.5Hz sec, {lyr_path.stat().st_size/1e6:.1f} MB 50Hz lyr) in "
        f"{time.perf_counter()-t_fc:.1f}s | beats={n_has_beats:,d}, sec={n_has_sec:,d}, lyr={n_has_lyr:,d}",
        flush=True,
    )

    # 5. Pre-encode prompt_6slot with T5 max_len=128 (0.00% truncation!)
    t5_info = encode_t5_prompts(
        prompts, out_dir=out_dir, model_id=args.t5_model,
        max_len=args.t5_max_len, batch_size=args.t5_batch, device_str=args.device,
    )

    # 6. Pick 4 diverse, strictly unseen-artist GOLD validation eval tracks (3 tight-LRC vocal + 1 true instrumental)
    val_indices = [i for i in range(n_tracks) if (not is_train[i]) and int(vae_tracks[i]["n_frames"]) >= 1500]
    val_gold_voc = [
        i for i in val_indices
        if is_gold[i] and music_raw[i, 6] < 0 and prompts[i]
        and 0.0 <= float(manifest_by_id.get(vae_tracks[i]["track_id"], {}).get("align_lrc_mae_s") or -1.0) <= 0.45
        and int(manifest_by_id.get(vae_tracks[i]["track_id"], {}).get("lyrics_n_words") or 0) >= 80
    ]
    if len(val_gold_voc) < 3:
        val_gold_voc = [i for i in val_indices if is_gold[i] and music_raw[i, 6] < 0 and prompts[i]]
    val_gold_ins = [
        i for i in val_indices
        if is_gold[i] and music_raw[i, 6] > 0 and prompts[i]
        and int(manifest_by_id.get(vae_tracks[i]["track_id"], {}).get("lyrics_n_words") or 0) == 0
    ]

    eval_picks: list[int] = []
    seen_art: set[str] = set()
    # Sort vocal candidates by LUFS so the 3 picks naturally span dynamic -> modern/heavy genres!
    val_gold_voc.sort(key=lambda i: master_raw[i, 0])
    if val_gold_voc:
        quant_idxs = [int(round(q * (len(val_gold_voc) - 1))) for q in (0.15, 0.50, 0.88)]
        for qi in quant_idxs + list(range(len(val_gold_voc))):
            if len(eval_picks) >= 3:
                break
            idx = val_gold_voc[qi]
            ak = norm_artist_str(vae_tracks[idx]["artist"])
            if ak not in seen_art:
                eval_picks.append(idx)
                seen_art.add(ak)
    for idx in val_gold_ins:
        ak = norm_artist_str(vae_tracks[idx]["artist"])
        if ak not in seen_art:
            eval_picks.append(idx)
            seen_art.add(ak)
            break
    for idx in val_indices:
        if len(eval_picks) >= min(4, len(val_indices)):
            break
        if idx not in eval_picks:
            eval_picks.append(idx)

    eval_meta = []
    for i in eval_picks:
        m = manifest_by_id.get(vae_tracks[i]["track_id"], {})
        eval_meta.append({
            "track_idx": int(i),
            "track_id": vae_tracks[i]["track_id"],
            "artist": vae_tracks[i]["artist"],
            "title": m.get("title", ""),
            "tier": vae_tracks[i]["tier"],
            "duration_s": float(vae_tracks[i]["duration_s"]),
            "bpm": float(m.get("bpm_beat_this") or m.get("bpm_dsp") or 0.0),
            "key_name": m.get("key_name", ""),
            "tuning_cents": round(float(m.get("tuning_cents") or 0.0), 1),
            "align_lrc_mae_s": round(float(m.get("align_lrc_mae_s") or -1.0), 2),
            "is_instrumental": bool(music_raw[i, 6] > 0),
            "prompt_6slot": prompts[i],
            "gt_dsp": {
                "lufs_i": round(float(master_raw[i, 0]), 2),
                "crest_db": round(float(master_raw[i, 2]), 2),
                "side_mid_db": round(float(master_raw[i, 3]), 2),
                "sm_tail": round(float(master_raw[i, 4]), 2),
                "atk_sharpness": round(float(master_raw[i, 5]), 2),
            },
        })

    meta = {
        "version": 2,
        "n_tracks": n_tracks,
        "n_train": int(is_train.sum()),
        "n_val": int((~is_train).sum()),
        "n_gold": int(is_gold.sum()),
        "total_frames": int(total_frames),
        "total_tokens": int(tok_cursor),
        "patch_frames": PATCH_FRAMES,
        "token_sec": TOKEN_SEC,
        "t5": t5_info,
        "pca": {
            "main_dim": args.main_pca_dim,
            "main_var_explained": round(main_var, 5),
            "main_global_rms": round(main_scale, 6),
            "vocal_dim": args.vocal_pca_dim,
            "vocal_var_explained": round(voc_var, 5),
            "vocal_global_rms": round(voc_scale, 6),
        },
        "music": {
            "feature_names": MUSIC_FEATURE_NAMES,
            "zscore_indices": _MUSIC_ZSCORE_IDX,
            "key_conf_min": KEY_CONF_MIN,
            "tuning_scale_cents": 50.0,
            "mean": [round(float(x), 6) for x in music_mu],
            "std": [round(float(x), 6) for x in music_sd],
        },
        "master": {
            "feature_names": MASTER_FEATURE_NAMES,
            "zscore_indices": _MASTER_ZSCORE_IDX,
            "mean": [round(float(x), 6) for x in master_mu],
            "std": [round(float(x), 6) for x in master_sd],
        },
        "section_vocab": SECTION_VOCAB,
        "lyrics_file": "lyrics_50hz.uint8.bin",
        "lyric_hz": LYRIC_HZ,
        "lyric_subsample": LYRIC_SUBSAMPLE,
        "lyric_vocab_size": LYRIC_VOCAB_SIZE,
        "lyric_null_id": LYRIC_NULL_ID,
        "beat_phase_file": "beat_phase_25hz.uint8.bin",
        "tracks_with_beats": n_has_beats,
        "tracks_with_sections": n_has_sec,
        "tracks_with_lyrics": n_has_lyr,
        "leakage_checks": split_info["leakage_checks"],
        "eval_tracks": eval_meta,
    }
    (out_dir / "cond_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"\n[done] Built cond_cache_v2 in {out_dir} in {time.perf_counter()-t_all:.1f}s\n"
        f"  eval tracks: {[(e['artist'], e['title'][:22], e['gt_dsp']['lufs_i'], e['align_lrc_mae_s']) for e in eval_meta]}",
        flush=True,
    )


if __name__ == "__main__":
    main()
