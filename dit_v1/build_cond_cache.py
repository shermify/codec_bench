#!/usr/bin/env python3
"""Offline Conditioning Cache Builder for Music DiT V1 (`runs/corpus_17k/cond_cache_v1/`).

Builds compact, zero-copy-ready conditioning tensors aligned 1-to-1 with
`vae_latents_acestep15/tracks_index.parquet` so training touches ZERO SQLite/JSON files
and uses ZERO text-encoder VRAM:

  1. `t5_hidden.fp16.bin` + `t5_offsets.int64.npy` + `t5_null.fp16.npy`:
       Bidirectional `google/flan-t5-base` encoder states (768-D) for `prompt_6slot`
       (ragged fp16 ~1.0 GB for 15k tracks — fits effortlessly in RAM).
  2. `main_pca64.fp16.npy` ([N, 2, 64]) + `vocal_pca32.fp16.npy` ([N, 32]) +
     `has_main_emb.bool.npy` + `has_vocal_emb.bool.npy` + `pca_params.npz`:
       Train-only PCA bottleneck on `gemini_embeddings_1536.npz` preserving natural
       eigenvalue decay (scaled by single global RMS so isotropic noise naturally
       perturbs tail PCs more strongly than coarse genre/timbre PCs).
       Stores BOTH `crop0` and `crop1` per track for free crop-jitter augmentation!
  3. `dsp_feats.fp32.npy` ([N, 12]) + `dsp_valid.bool.npy` ([N, 12]):
       Train-standardized continuous musical/acoustic scalars (log_bpm, circle-of-fifths
       key sin/cos + mode, LUFS, LRA, crest, side_mid_db, sm_tail, atk_sharpness,
       eff_bw_khz, is_instrumental).
  4. `sections_12hz.uint8.bin` + `lyrics_12hz.uint8.bin` + `token_offsets.int64.npy`:
       Packed 12.5 Hz (80 ms/token, patch=2 x 40 ms VAE frames) bar-snapped section IDs
       and DiffRhythm-style frame-aligned ASCII lyric char IDs (~47 MB each for 1,050 hrs).
  5. `cond_meta.json`:
       Exact standardization stats, vocab maps, split counts, and 4 fixed unseen-artist
       validation eval tracks (spanning diverse genres + vocal/instrumental).

Usage:
  uv run python -u dit_v1/build_cond_cache.py \\
      --corpus-dir /home/daniel/Projects/codec_bench/runs/corpus_17k
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import time
import unicodedata
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoTokenizer, T5EncoderModel

# 12.5 Hz patched token grid (patch = 2 x 40 ms ACE-Step VAE frames)
PATCH_FRAMES = 2
TOKEN_SEC = 0.08  # 80 ms per token

# 50.0 Hz dense lyric sub-grid (4 sub-slots per 80 ms DiT token = exact 20 ms MMS_FA rate!)
LYRIC_SUBSAMPLE = 4
LYRIC_HZ = 50.0
LYRIC_SLOT_SEC = 1.0 / LYRIC_HZ  # 0.02 s = 20 ms

T5_MODEL_ID = "google/flan-t5-base"
T5_MAX_LEN = 96

MAIN_PCA_DIM = 64
VOCAL_PCA_DIM = 32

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
    "null": 9,  # dropout token
}

# Circle-of-fifths pitch class order (harmonically adjacent keys sit near each other!)
_COF_INDEX = {
    "C": 0, "G": 1, "D": 2, "A": 3, "E": 4, "B": 5,
    "F#": 6, "Gb": 6, "C#": 7, "Db": 7, "Ab": 8, "G#": 8,
    "Eb": 9, "D#": 9, "Bb": 10, "A#": 10, "F": 11,
}

DSP_FEATURE_NAMES = [
    "log_bpm",
    "key_sin",
    "key_cos",
    "key_is_minor",
    "lufs_i",
    "lra_db",
    "crest_db",
    "side_mid_db",
    "sm_tail",
    "atk_sharpness",
    "eff_bw_khz",
    "is_instrumental",
]
# Indices of continuous features to z-score standardize on train split
_DSP_ZSCORE_IDX = [0, 4, 5, 6, 7, 8, 9, 10]

# 50 Hz dense uint8 lyric encoding (zero dropped chars, zero silence holes in held words):
#   0        = <blank> (pause / instrumental)
#   1..95    = printable ASCII 32..126 (continuation inside word)
#   96..190  = printable ASCII 32..126 + 95 (first 20 ms slot of a new word -> explicit word boundary!)
#   191      = <null> (modality dropout)
LYRIC_VOCAB_SIZE = 192
LYRIC_BLANK_ID = 0
LYRIC_WORD_START_OFFSET = 95
LYRIC_NULL_ID = 191


def parse_key_features(key_name: str) -> tuple[float, float, float, bool]:
    """Convert e.g. 'F# min' -> (cof_sin, cof_cos, is_minor [+1/-1], valid)."""
    s = (key_name or "").strip()
    if not s:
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


def pack_track_frame_cond(
    sidecar_path: Path,
    n_tokens: int,
) -> tuple[np.ndarray, np.ndarray, bool, bool]:
    """Pack 12.5 Hz section IDs and 50.0 Hz dense stretched lyric IDs (`4 * n_tokens`).

    Every 20 ms slot inside `[t_start, t_end)` of a sung word holds a stretched character
    from that word (zero silence holes in sustained vowels), and the first slot of each
    word carries `+95` (`WORD_START`) so consecutive touching words remain unambiguous.
    """
    n_lyr = n_tokens * LYRIC_SUBSAMPLE
    sec = np.zeros(n_tokens, dtype=np.uint8)
    lyr = np.zeros(n_lyr, dtype=np.uint8)
    if not sidecar_path.exists() or n_tokens == 0:
        return sec, lyr, False, False

    try:
        sc = json.loads(sidecar_path.read_text(encoding="utf-8"))
    except Exception:
        return sec, lyr, False, False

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
            # Fallback when only line-level timing exists: split line into words proportionally by char length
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

    return sec, lyr, has_sec, has_lyr


def fit_train_pca(
    X_train: np.ndarray,
    n_components: int,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Fit centered PCA on L2-normalized train embeddings with global RMS scaling.

    Preserves natural eigenvalue decay from PC #1 -> PC #K so isotropic Gaussian noise
    added during training perturbs fine-grained tail PCs more strongly than coarse
    genre/timbre PCs.
    """
    mean = X_train.mean(axis=0, keepdims=True)
    Xc = X_train - mean
    _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    comps = Vt[:n_components].astype(np.float32)  # (K, D)
    var_explained = float(np.sum(S[:n_components] ** 2) / max(float(np.sum(S ** 2)), 1e-12))
    proj = Xc @ comps.T  # (N_tr, K)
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
    """Pre-encode all prompt_6slot strings once with bidirectional flan-t5-base encoder."""
    t0 = time.perf_counter()
    device = torch.device(device_str)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    print(f"[t5] Loading {model_id} on {device} ({dtype})...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    enc = T5EncoderModel.from_pretrained(model_id, torch_dtype=dtype).to(device).eval()
    hidden_dim = int(enc.config.d_model)

    # Encode null/empty prompt once
    with torch.inference_mode():
        null_in = tok([""], return_tensors="pt", truncation=True, max_length=max_len).to(device)
        null_h = enc(**null_in).last_hidden_state[0].float().to(torch.float16).cpu().numpy()  # (L_null, D)
    np.save(out_dir / "t5_null.fp16.npy", null_h)

    bin_path = out_dir / "t5_hidden.fp16.bin"
    offsets = np.zeros(len(prompts) + 1, dtype=np.int64)
    cursor = 0
    trunc_count = 0

    with bin_path.open("wb", buffering=8 << 20) as f_bin, torch.inference_mode():
        for i0 in range(0, len(prompts), batch_size):
            batch = [p if p.strip() else "" for p in prompts[i0 : i0 + batch_size]]
            inp = tok(
                batch,
                padding=True,
                truncation=True,
                max_length=max_len,
                return_tensors="pt",
            ).to(device)
            hs = enc(**inp).last_hidden_state  # (B, L_pad, D)
            lens = inp["attention_mask"].sum(dim=1).cpu().tolist()
            hs_cpu = hs.to(torch.float16).cpu().numpy()
            for j, ln in enumerate(lens):
                ln = int(max(1, ln))
                if ln >= max_len:
                    trunc_count += 1
                arr = np.ascontiguousarray(hs_cpu[j, :ln], dtype=np.float16)
                f_bin.write(arr.tobytes())
                cursor += ln
                offsets[i0 + j + 1] = cursor
            if (i0 // batch_size) % 20 == 0 or i0 + batch_size >= len(prompts):
                done = min(i0 + batch_size, len(prompts))
                print(
                    f"  [t5] {done:5d}/{len(prompts)} | {cursor:,d} tokens ({cursor * hidden_dim * 2 / 1e9:.2f} GB) | "
                    f"{time.perf_counter() - t0:.1f}s",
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
    raise SystemExit(f"ERROR: Neither tracks_index.parquet nor tracks_index.jsonl found in {vae_dir}")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Build offline conditioning cache for Music DiT V1.")
    ap.add_argument("--corpus-dir", type=Path, required=True, help="Corpus directory (e.g. runs/corpus_17k)")
    ap.add_argument("--vae-dir", type=Path, default=None, help="VAE cache dir (default: <corpus-dir>/vae_latents_acestep15)")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output dir (default: <corpus-dir>/cond_cache_v1)")
    ap.add_argument("--t5-model", type=str, default=T5_MODEL_ID)
    ap.add_argument("--t5-max-len", type=int, default=T5_MAX_LEN)
    ap.add_argument("--t5-batch", type=int, default=128)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--main-pca-dim", type=int, default=MAIN_PCA_DIM)
    ap.add_argument("--vocal-pca-dim", type=int, default=VOCAL_PCA_DIM)
    ap.add_argument(
        "--lyrics-only",
        action="store_true",
        help="Rebuild only sections_12hz.uint8.bin + lyrics_50hz.uint8.bin and update cond_meta.json",
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    t_all = time.perf_counter()
    corpus_dir = args.corpus_dir.resolve()
    vae_dir = (args.vae_dir or (corpus_dir / "vae_latents_acestep15")).resolve()
    out_dir = (args.out_dir or (corpus_dir / "cond_cache_v1")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load exact ordered track list from VAE cache + join with dataset_manifest.parquet
    vae_tracks = load_tracks_index(vae_dir)
    n_tracks = len(vae_tracks)
    print(f"[init] Loaded {n_tracks:,d} encoded tracks from {vae_dir}", flush=True)

    # Fast path: rebuild only 12.5 Hz sections + 50 Hz dense lyrics without re-running T5 or PCA
    if args.lyrics_only:
        t_sec = time.perf_counter()
        sidecars_dir = corpus_dir / "sidecars"
        sec_path = out_dir / "sections_12hz.uint8.bin"
        lyr_path = out_dir / "lyrics_50hz.uint8.bin"
        tok_offsets = np.zeros(n_tracks + 1, dtype=np.int64)
        tok_cursor = 0
        n_has_sec = 0
        n_has_lyr = 0
        with sec_path.open("wb", buffering=4 << 20) as fs, lyr_path.open("wb", buffering=8 << 20) as fl:
            for i, tr in enumerate(vae_tracks):
                n_tok = int(tr["n_frames"]) // PATCH_FRAMES
                s_arr, l_arr, hs, hl = pack_track_frame_cond(sidecars_dir / f"{tr['track_id']}.json", n_tok)
                fs.write(s_arr.tobytes())
                fl.write(l_arr.tobytes())
                tok_cursor += n_tok
                tok_offsets[i + 1] = tok_cursor
                if hs:
                    n_has_sec += 1
                if hl:
                    n_has_lyr += 1
        np.save(out_dir / "token_offsets.int64.npy", tok_offsets)
        meta_p = out_dir / "cond_meta.json"
        meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}
        meta["total_tokens"] = int(tok_cursor)
        meta["lyrics_file"] = "lyrics_50hz.uint8.bin"
        meta["lyric_hz"] = LYRIC_HZ
        meta["lyric_subsample"] = LYRIC_SUBSAMPLE
        meta["lyric_vocab_size"] = LYRIC_VOCAB_SIZE
        meta["lyric_null_id"] = LYRIC_NULL_ID
        meta["tracks_with_sections"] = n_has_sec
        meta["tracks_with_lyrics"] = n_has_lyr
        meta_p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(
            f"[lyrics-only] Packed {tok_cursor:,d} tokens ({sec_path.stat().st_size/1e6:.1f} MB sec, "
            f"{lyr_path.stat().st_size/1e6:.1f} MB 50Hz lyrics) in {time.perf_counter()-t_sec:.1f}s | "
            f"sections={n_has_sec:,d}/{n_tracks:,d}, lyrics={n_has_lyr:,d}/{n_tracks:,d}",
            flush=True,
        )
        return

    manifest_rows = pq.read_table(corpus_dir / "dataset_manifest.parquet").to_pylist()
    manifest_by_id = {r["track_id"]: r for r in manifest_rows}
    is_train = np.array([r["split"] == "train" for r in vae_tracks], dtype=bool)
    print(f"[init] Split: train={int(is_train.sum()):,d}, val={int((~is_train).sum()):,d}", flush=True)

    # 2. Extract prompts + continuous DSP features (train-standardized!)
    prompts: list[str] = []
    dsp_raw = np.zeros((n_tracks, len(DSP_FEATURE_NAMES)), dtype=np.float32)
    dsp_valid = np.zeros((n_tracks, len(DSP_FEATURE_NAMES)), dtype=bool)
    is_gold = np.zeros(n_tracks, dtype=bool)

    for i, tr in enumerate(vae_tracks):
        tid = tr["track_id"]
        m = manifest_by_id.get(tid, {})
        prompts.append((m.get("prompt_6slot") or "").strip())
        is_gold[i] = (tr.get("tier") or m.get("tier") or "") == "GOLD"

        bpm = float(m.get("bpm_beat_this") or 0.0)
        if bpm <= 20.0:
            bpm = float(m.get("bpm_dsp") or 0.0)
        if 20.0 < bpm < 350.0:
            dsp_raw[i, 0] = math.log2(bpm / 120.0)
            dsp_valid[i, 0] = True

        ksin, kcos, kmin, kval = parse_key_features(m.get("key_name") or "")
        dsp_raw[i, 1], dsp_raw[i, 2], dsp_raw[i, 3] = ksin, kcos, kmin
        dsp_valid[i, 1] = dsp_valid[i, 2] = dsp_valid[i, 3] = kval

        for col_idx, col_name, lo, hi, scale in [
            (4, "lufs_i", -50.0, 0.0, 1.0),
            (5, "lra_db", 0.0, 40.0, 1.0),
            (6, "crest_db", 1.0, 40.0, 1.0),
            (7, "side_mid_db", -50.0, 10.0, 1.0),
            (8, "sm_tail", -50.0, 10.0, 1.0),
            (9, "atk_sharpness", 0.0, 20.0, 1.0),
            (10, "eff_bw_40db_hz", 1000.0, 24000.0, 1e-3),
        ]:
            val = m.get(col_name)
            if val is not None and np.isfinite(float(val)):
                fv = float(val)
                if lo <= fv <= hi:
                    dsp_raw[i, col_idx] = fv * scale
                    dsp_valid[i, col_idx] = True

        is_inst = bool(m.get("is_instrumental", False))
        dsp_raw[i, 11] = 1.0 if is_inst else -1.0
        dsp_valid[i, 11] = True

    # Standardize continuous DSP columns strictly on valid train entries
    dsp_mean = np.zeros(len(DSP_FEATURE_NAMES), dtype=np.float32)
    dsp_std = np.ones(len(DSP_FEATURE_NAMES), dtype=np.float32)
    dsp_norm = dsp_raw.copy()
    for c in _DSP_ZSCORE_IDX:
        vm = is_train & dsp_valid[:, c]
        if vm.any():
            mu = float(dsp_raw[vm, c].mean())
            sd = max(float(dsp_raw[vm, c].std()), 1e-4)
            dsp_mean[c] = mu
            dsp_std[c] = sd
            dsp_norm[:, c] = np.where(dsp_valid[:, c], np.clip((dsp_raw[:, c] - mu) / sd, -6.0, 6.0), 0.0)

    np.save(out_dir / "dsp_feats.fp32.npy", dsp_norm)
    np.save(out_dir / "dsp_valid.bool.npy", dsp_valid)
    np.save(out_dir / "is_gold.bool.npy", is_gold)
    print(f"[dsp] Saved standardized 12-D DSP features ({int(is_gold.sum()):,d} GOLD tracks)", flush=True)

    # 3. Train-only PCA bottleneck on gemini_embeddings_1536.npz (both crop0 & crop1 + vocal!)
    emb_path = corpus_dir / "gemini_embeddings_1536.npz"
    print(f"[pca] Loading {emb_path.name} and fitting train-only PCA...", flush=True)
    npz = np.load(emb_path)
    npz_keys = set(npz.keys())

    # Collect normalized train vectors for PCA fitting
    train_main_vecs: list[np.ndarray] = []
    train_voc_vecs: list[np.ndarray] = []
    for i, tr in enumerate(vae_tracks):
        if not is_train[i]:
            continue
        tid = tr["track_id"]
        for suffix in ("crop0", "crop1"):
            k = f"{tid}::{suffix}"
            if k in npz_keys:
                v = npz[k].astype(np.float32)
                n = float(np.linalg.norm(v))
                if np.isfinite(v).all() and n > 1e-6:
                    train_main_vecs.append(v / n)
        kv = f"{tid}::vocal"
        if kv in npz_keys:
            v = npz[kv].astype(np.float32)
            n = float(np.linalg.norm(v))
            if np.isfinite(v).all() and n > 1e-6:
                train_voc_vecs.append(v / n)

    X_tr_main = np.stack(train_main_vecs, axis=0)
    main_mean, main_comps, main_scale, main_var = fit_train_pca(X_tr_main, args.main_pca_dim)
    print(
        f"  [pca] main ({X_tr_main.shape[0]:,d} train crops -> {args.main_pca_dim}-D): "
        f"var={100*main_var:.2f}%, global_rms={main_scale:.5f}",
        flush=True,
    )

    if len(train_voc_vecs) >= args.vocal_pca_dim:
        X_tr_voc = np.stack(train_voc_vecs, axis=0)
        voc_mean, voc_comps, voc_scale, voc_var = fit_train_pca(X_tr_voc, args.vocal_pca_dim)
    else:
        voc_mean = np.zeros(1536, dtype=np.float32)
        voc_comps = np.zeros((args.vocal_pca_dim, 1536), dtype=np.float32)
        voc_scale, voc_var = 1.0, 0.0
    print(
        f"  [pca] vocal ({len(train_voc_vecs):,d} train clips -> {args.vocal_pca_dim}-D): "
        f"var={100*voc_var:.2f}%, global_rms={voc_scale:.5f}",
        flush=True,
    )

    main_pca = np.zeros((n_tracks, 2, args.main_pca_dim), dtype=np.float16)
    has_main = np.zeros(n_tracks, dtype=bool)
    voc_pca = np.zeros((n_tracks, args.vocal_pca_dim), dtype=np.float16)
    has_voc = np.zeros(n_tracks, dtype=bool)

    for i, tr in enumerate(vae_tracks):
        tid = tr["track_id"]
        c_vecs: list[np.ndarray | None] = [None, None]
        for ci, suffix in enumerate(("crop0", "crop1")):
            k = f"{tid}::{suffix}"
            if k in npz_keys:
                v = npz[k].astype(np.float32)
                n = float(np.linalg.norm(v))
                if np.isfinite(v).all() and n > 1e-6:
                    c_vecs[ci] = ((v / n - main_mean) @ main_comps.T) / main_scale
        if c_vecs[0] is not None or c_vecs[1] is not None:
            has_main[i] = True
            v0 = c_vecs[0] if c_vecs[0] is not None else c_vecs[1]
            v1 = c_vecs[1] if c_vecs[1] is not None else c_vecs[0]
            main_pca[i, 0] = np.clip(v0, -10.0, 10.0).astype(np.float16)
            main_pca[i, 1] = np.clip(v1, -10.0, 10.0).astype(np.float16)

        kv = f"{tid}::vocal"
        if kv in npz_keys:
            v = npz[kv].astype(np.float32)
            n = float(np.linalg.norm(v))
            if np.isfinite(v).all() and n > 1e-6:
                pv = ((v / n - voc_mean) @ voc_comps.T) / voc_scale
                voc_pca[i] = np.clip(pv, -10.0, 10.0).astype(np.float16)
                has_voc[i] = True

    np.save(out_dir / "main_pca.fp16.npy", main_pca)
    np.save(out_dir / "has_main_emb.bool.npy", has_main)
    np.save(out_dir / "vocal_pca.fp16.npy", voc_pca)
    np.save(out_dir / "has_vocal_emb.bool.npy", has_voc)
    np.savez(
        out_dir / "pca_params.npz",
        main_mean=main_mean,
        main_components=main_comps,
        main_scale=np.float32(main_scale),
        vocal_mean=voc_mean,
        vocal_components=voc_comps,
        vocal_scale=np.float32(voc_scale),
    )
    print(
        f"[pca] Coverage: main={int(has_main.sum()):,d}/{n_tracks:,d}, vocal={int(has_voc.sum()):,d}/{n_tracks:,d}",
        flush=True,
    )

    # 4. Pack 12.5 Hz bar-snapped sections & 50.0 Hz dense stretched lyrics
    t_sec = time.perf_counter()
    sidecars_dir = corpus_dir / "sidecars"
    sec_path = out_dir / "sections_12hz.uint8.bin"
    lyr_path = out_dir / "lyrics_50hz.uint8.bin"
    tok_offsets = np.zeros(n_tracks + 1, dtype=np.int64)
    tok_cursor = 0
    n_has_sec = 0
    n_has_lyr = 0

    with sec_path.open("wb", buffering=4 << 20) as fs, lyr_path.open("wb", buffering=8 << 20) as fl:
        for i, tr in enumerate(vae_tracks):
            n_tok = int(tr["n_frames"]) // PATCH_FRAMES
            s_arr, l_arr, hs, hl = pack_track_frame_cond(sidecars_dir / f"{tr['track_id']}.json", n_tok)
            fs.write(s_arr.tobytes())
            fl.write(l_arr.tobytes())
            tok_cursor += n_tok
            tok_offsets[i + 1] = tok_cursor
            if hs:
                n_has_sec += 1
            if hl:
                n_has_lyr += 1

    np.save(out_dir / "token_offsets.int64.npy", tok_offsets)
    print(
        f"[frame-cond] Packed {tok_cursor:,d} tokens ({sec_path.stat().st_size/1e6:.1f} MB sec, "
        f"{lyr_path.stat().st_size/1e6:.1f} MB 50Hz lyr) in "
        f"{time.perf_counter() - t_sec:.1f}s | sections={n_has_sec:,d}/{n_tracks:,d}, lyrics={n_has_lyr:,d}/{n_tracks:,d}",
        flush=True,
    )

    # 5. Pre-encode prompt_6slot strings once with bidirectional flan-t5-base
    t5_info = encode_t5_prompts(
        prompts,
        out_dir=out_dir,
        model_id=args.t5_model,
        max_len=args.t5_max_len,
        batch_size=args.t5_batch,
        device_str=args.device,
    )

    # 6. Pick 4 fixed, diverse unseen-artist GOLD validation eval tracks (3 vocal + 1 instrumental)
    val_indices = [i for i, tr in enumerate(vae_tracks) if tr["split"] == "val" and int(tr["n_frames"]) >= 1200]
    val_gold_voc = [
        i for i in val_indices
        if is_gold[i] and dsp_raw[i, 11] < 0 and prompts[i]
    ]
    val_gold_ins = [
        i for i in val_indices
        if is_gold[i] and dsp_raw[i, 11] > 0 and prompts[i]
    ]
    # Spread across distinct artists & genres deterministically
    eval_picks: list[int] = []
    seen_artists: set[str] = set()
    for pool, target_k in [(val_gold_voc, 3), (val_gold_ins, 1)]:
        if not pool:
            continue
        stride = max(1, len(pool) // max(target_k * 3, 1))
        for idx in pool[::stride] + pool:
            if len([p for p in eval_picks if (dsp_raw[p, 11] > 0) == (dsp_raw[idx, 11] > 0)]) >= target_k:
                break
            ak = vae_tracks[idx]["artist_key"]
            if ak not in seen_artists:
                eval_picks.append(idx)
                seen_artists.add(ak)
    # Fallback if mini test set has fewer tracks
    for idx in val_indices:
        if len(eval_picks) >= min(4, len(val_indices)):
            break
        if idx not in eval_picks:
            eval_picks.append(idx)

    eval_meta = [
        {
            "track_idx": int(i),
            "track_id": vae_tracks[i]["track_id"],
            "artist": vae_tracks[i]["artist"],
            "tier": vae_tracks[i]["tier"],
            "duration_s": float(vae_tracks[i]["duration_s"]),
            "is_instrumental": bool(dsp_raw[i, 11] > 0),
            "prompt_6slot": prompts[i],
            "gt_dsp": {
                "lufs_i": round(float(dsp_raw[i, 4]), 2),
                "crest_db": round(float(dsp_raw[i, 6]), 2),
                "side_mid_db": round(float(dsp_raw[i, 7]), 2),
                "sm_tail": round(float(dsp_raw[i, 8]), 2),
                "atk_sharpness": round(float(dsp_raw[i, 9]), 2),
            },
        }
        for i in eval_picks
    ]

    meta = {
        "n_tracks": n_tracks,
        "n_train": int(is_train.sum()),
        "n_val": int((~is_train).sum()),
        "n_gold": int(is_gold.sum()),
        "patch_frames": PATCH_FRAMES,
        "token_sec": TOKEN_SEC,
        "total_tokens": int(tok_cursor),
        "t5": t5_info,
        "pca": {
            "main_dim": args.main_pca_dim,
            "main_var_explained": round(main_var, 5),
            "main_global_rms": round(main_scale, 6),
            "vocal_dim": args.vocal_pca_dim,
            "vocal_var_explained": round(voc_var, 5),
            "vocal_global_rms": round(voc_scale, 6),
        },
        "dsp": {
            "feature_names": DSP_FEATURE_NAMES,
            "zscore_indices": _DSP_ZSCORE_IDX,
            "mean": [round(float(x), 6) for x in dsp_mean],
            "std": [round(float(x), 6) for x in dsp_std],
        },
        "section_vocab": SECTION_VOCAB,
        "lyrics_file": "lyrics_50hz.uint8.bin",
        "lyric_hz": LYRIC_HZ,
        "lyric_subsample": LYRIC_SUBSAMPLE,
        "lyric_vocab_size": LYRIC_VOCAB_SIZE,
        "lyric_null_id": LYRIC_NULL_ID,
        "tracks_with_sections": n_has_sec,
        "tracks_with_lyrics": n_has_lyr,
        "eval_tracks": eval_meta,
    }
    (out_dir / "cond_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"\n[done] Built conditioning cache in {out_dir} in {time.perf_counter() - t_all:.1f}s "
        f"(eval tracks: {[e['artist'] for e in eval_meta]}).",
        flush=True,
    )


if __name__ == "__main__":
    main()
