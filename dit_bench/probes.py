"""Automated quantitative scorecard & vocal-timbre/mix probes for Music DiT benchmarks.

Measures every axis we care about on a locked 6-track benchmark suite:
  1. Stratified Flow-MSE (VAL & TRAIN across t=0.15, 0.35, 0.65, 0.85 + % LMMSE gain + train-val gap)
  2. Mix density & acoustics vs GT (LUFS err, crest err, stereo width err, key match, |tuning cents|, pulse)
  3. HDEMUCS vocal-stem probes across the 5 distinct vocal tracks:
       - `vocal_rms_ratio` vs GT (catches detached/buried vocal balance)
       - `vocal_timbre_div` (mean pairwise cosine distance of vocal-stem MFCC-20 envelopes -> detects singer collapse!)
       - `vocal_f0_spread_st` (semitone std of vocal median F0 across singers -> detects pitch-register collapse!)
       - `vocal_key_lock` (diatonic pitch-class energy ratio of the vocal stem in the target key -> detects off-key singing!)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio

from data_prep.dsp_forensics import (
    ANALYSIS_SR,
    measure_loudness_clipping_and_activity,
    measure_musicality_and_structure,
    measure_stereo_and_acoustics,
)
from dit_v2.model import (
    PATCH_DIM,
    PATCH_FRAMES,
    SECTION_NULL_ID,
    VAE_DIM,
    MusicDiTV2,
    lmmse_mse_floor,
    sample_rectified_flow,
)
from dit_v2.semiar import prepare_semiar_teacher_batch, sample_semiar_flow
from dit_v2.train_dit_v2 import (
    SR,
    CorpusCacheV2,
    _resolve_vae_decoder_path,
    decode_tiled_oobleck,
    make_semantic_null_cond,
    peak_safe_wav,
)

# Pitch-class mapping for vocal diatonic key-lock scoring
_NOTE_TO_PC = {
    "C": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3,
    "E": 4, "F": 5, "F#": 6, "Gb": 6, "G": 7, "G#": 8,
    "Ab": 8, "A": 9, "A#": 10, "Bb": 10, "B": 11,
}
_MAJ_SCALE = (0, 2, 4, 5, 7, 9, 11)
_MIN_SCALE = (0, 2, 3, 5, 7, 8, 10)


def parse_key_pc_mask(key_name: str) -> np.ndarray | None:
    """Return 12-D boolean mask of diatonic pitch classes for e.g. 'Eb min' or 'D maj'."""
    parts = (key_name or "").strip().split()
    if len(parts) < 2 or parts[0] not in _NOTE_TO_PC:
        return None
    root = _NOTE_TO_PC[parts[0]]
    intervals = _MIN_SCALE if parts[1].lower().startswith("min") else _MAJ_SCALE
    mask = np.zeros(12, dtype=bool)
    for iv in intervals:
        mask[(root + iv) % 12] = True
    return mask


def key_match_level(gen_key: str, gt_key: str) -> tuple[bool, bool]:
    """Return (exact_match, related_match) where related includes exact, relative maj/min, or +/-5th."""
    g = (gen_key or "").strip()
    r = (gt_key or "").strip()
    if not g or not r:
        return False, False
    if g == r:
        return True, True
    gp, rp = g.split(), r.split()
    if len(gp) < 2 or len(rp) < 2 or gp[0] not in _NOTE_TO_PC or rp[0] not in _NOTE_TO_PC:
        return False, False
    gpc, rpc = _NOTE_TO_PC[gp[0]], _NOTE_TO_PC[rp[0]]
    gmin = gp[1].lower().startswith("min")
    rmin = rp[1].lower().startswith("min")
    # Relative major/minor
    if (not rmin and gmin and (gpc - rpc) % 12 == 9) or (rmin and not gmin and (gpc - rpc) % 12 == 3):
        return False, True
    # Same mode, dominant/subdominant (+/- 5th)
    if gmin == rmin and ((gpc - rpc) % 12 in (5, 7)):
        return False, True
    return False, False


def measure_mix_dsp(wav_2n: np.ndarray, sr: int = SR) -> dict[str, Any]:
    """Measure standard mix DSP probes on a (2, N) float32 48 kHz waveform."""
    ld = measure_loudness_clipping_and_activity(wav_2n, sr=ANALYSIS_SR)
    st = measure_stereo_and_acoustics(wav_2n, sr=ANALYSIS_SR)
    mu = measure_musicality_and_structure(wav_2n, sr=ANALYSIS_SR)
    return {
        "lufs_i": round(float(ld.get("lufs_i", 0.0)), 2),
        "crest_db": round(float(ld.get("crest_db", 0.0)), 2),
        "side_mid_db": round(float(st.get("side_mid_db", 0.0)), 2),
        "sm_tail": round(float(st.get("sm_tail", 0.0)), 2),
        "atk_sharpness": round(float(mu.get("atk_sharpness", 0.0)), 2),
        "bpm": round(float(mu.get("bpm", 0.0)), 1),
        "key_name": str(mu.get("key_name", "")),
        "tuning_cents": round(float(mu.get("tuning_cents", 0.0)), 1),
        "pulse_ac": round(float(mu.get("pulse_ac", 0.0)), 3),
    }


@torch.inference_mode()
def separate_hdemucs_vocals(
    wavs_2n: list[np.ndarray],
    device: torch.device,
    sr: int = SR,
    seg_sec: float = 10.0,
    overlap: float = 0.15,
) -> list[dict[str, np.ndarray]]:
    """Run torchaudio HDEMUCS_HIGH_MUSDB_PLUS to extract vocal stems (44.1 kHz) fast on GPU."""
    bundle = torchaudio.pipelines.HDEMUCS_HIGH_MUSDB_PLUS
    demucs = bundle.get_model().to(device).eval()
    target_sr = int(bundle.sample_rate)  # 44100
    sources = list(demucs.sources)  # ['drums', 'bass', 'other', 'vocals']
    voc_idx = sources.index("vocals")

    seg_len = int(seg_sec * target_sr)
    ovl_len = int(seg_len * overlap)
    stride = seg_len - ovl_len
    fade = torch.linspace(0.0, 1.0, ovl_len, device=device)

    results: list[dict[str, np.ndarray]] = []
    try:
        for wav in wavs_2n:
            x = torch.from_numpy(wav.astype(np.float32, copy=False)).to(device)
            if sr != target_sr:
                x = torchaudio.functional.resample(x, sr, target_sr)
            mean = x.mean()
            std = x.std().clamp_min(1e-5)
            xn = (x - mean) / std
            L = xn.shape[-1]

            out = torch.zeros((4, 2, L), device=device, dtype=torch.float32)
            wsum = torch.zeros((1, 1, L), device=device, dtype=torch.float32)
            pos = 0
            while pos < L:
                end = min(L, pos + seg_len)
                chunk = xn[:, pos:end]
                pad = seg_len - chunk.shape[-1]
                if pad > 0:
                    chunk = F.pad(chunk, (0, pad))
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    stems = demucs(chunk.unsqueeze(0))[0].float()
                stems = stems[:, :, : end - pos]
                w = torch.ones((1, 1, end - pos), device=device)
                if pos > 0 and (end - pos) >= ovl_len:
                    w[:, :, :ovl_len] *= fade
                if end < L and (end - pos) >= ovl_len:
                    w[:, :, -ovl_len:] *= (1.0 - fade)
                out[:, :, pos:end] += stems * w
                wsum[:, :, pos:end] += w
                if end == L:
                    break
                pos += stride
            stems_full = (out / wsum.clamp_min(1e-6)) * std + mean

            mix_rms = float(torch.sqrt(torch.mean(x * x)).item()) + 1e-8
            voc = stems_full[voc_idx]
            inst = stems_full[0] + stems_full[1] + stems_full[2]
            voc_rms = float(torch.sqrt(torch.mean(voc * voc)).item())
            drums_rms = float(torch.sqrt(torch.mean(stems_full[0] ** 2)).item())
            bass_rms = float(torch.sqrt(torch.mean(stems_full[1] ** 2)).item())
            other_rms = float(torch.sqrt(torch.mean(stems_full[2] ** 2)).item())
            results.append({
                "vocal_mono": voc.mean(dim=0).cpu().numpy().astype(np.float32),
                "inst_mono": inst.mean(dim=0).cpu().numpy().astype(np.float32),
                "sr": target_sr,
                "vocal_rms_ratio": voc_rms / mix_rms,
                "drums_rms_ratio": drums_rms / mix_rms,
                "bass_rms_ratio": bass_rms / mix_rms,
                "other_rms_ratio": other_rms / mix_rms,
            })
    finally:
        del demucs
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return results


def analyze_vocal_stem(
    voc_mono: np.ndarray,
    sr: int,
    target_key: str,
    inst_mono: np.ndarray | None = None,
) -> dict[str, Any]:
    """Extract timbre (20-D MFCC on active vocal frames), median F0, melodic IQR, key-lock, and chord-hit."""
    from scipy.ndimage import uniform_filter1d

    y = librosa.resample(voc_mono.astype(np.float32), orig_sr=sr, target_sr=16000) if sr != 16000 else voc_mono
    sr_a = 16000
    hop = 256

    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=hop)[0]
    thr = max(float(np.percentile(rms, 65)) * 0.45, 0.008)
    active = rms >= thr
    active_frac = float(np.mean(active))

    if active.sum() < 10:
        return {
            "active_frac": round(active_frac, 3),
            "f0_median_hz": 0.0,
            "f0_iqr_st": 0.0,
            "key_lock": 0.0,
            "chord_hit_pct": 0.0,
            "mfcc20": [0.0] * 20,
        }

    # Timbre envelope: MFCC 1..20 (exclude c0 loudness so it measures pure formant/timbre!)
    mfcc = librosa.feature.mfcc(y=y, sr=sr_a, n_mfcc=21, n_fft=1024, hop_length=hop)[1:21]
    mfcc_act = mfcc[:, active[: mfcc.shape[1]]]
    mfcc_vec = np.mean(mfcc_act, axis=1).astype(np.float64)

    # Pitch F0 via YIN on active frames (fast: ~0.08s per 40s clip!)
    f0 = librosa.yin(y, fmin=75.0, fmax=800.0, sr=sr_a, frame_length=1024, hop_length=hop)
    n_t = min(len(active), len(f0))
    voiced = active[:n_t] & (f0[:n_t] > 80.0) & (f0[:n_t] < 760.0)
    if voiced.sum() >= 10:
        f0_v = f0[:n_t][voiced]
        f0_med = float(np.median(f0_v))
        f0_st = 12.0 * np.log2(f0_v / 440.0)
        f0_iqr_st = float(np.percentile(f0_st, 75) - np.percentile(f0_st, 25))
    else:
        f0_med = 0.0
        f0_iqr_st = 0.0

    # Vocal-to-accompaniment chord-tone hit rate (% voiced frames matching backing top-3 chord tones)
    chord_hit_pct = 0.0
    if inst_mono is not None and voiced.sum() >= 10:
        yi = librosa.resample(inst_mono.astype(np.float32), orig_sr=sr, target_sr=16000) if sr != 16000 else inst_mono
        inst_tc = float(librosa.estimate_tuning(y=yi, sr=sr_a)) * 100.0
        ci = librosa.feature.chroma_cqt(y=yi, sr=sr_a, hop_length=hop, fmin=librosa.note_to_hz("C2"), n_octaves=5)
        ci_sm = uniform_filter1d(ci, size=15, axis=1)
        v_idx = np.flatnonzero(voiced)
        midi_rel = 69.0 + 12.0 * np.log2(f0[:n_t][voiced] / 440.0) - inst_tc / 100.0
        hits = [
            (int(np.round(midi_rel[k])) % 12) in np.argsort(ci_sm[:, ti])[-3:]
            for k, ti in enumerate(v_idx) if ti < ci_sm.shape[1]
        ]
        if hits:
            chord_hit_pct = 100.0 * float(np.mean(hits))

    # Vocal diatonic key-lock: fraction of active-frame vocal chroma energy inside target key scale
    key_mask = parse_key_pc_mask(target_key)
    if key_mask is not None:
        chroma = librosa.feature.chroma_cqt(
            y=y, sr=sr_a, hop_length=hop, fmin=librosa.note_to_hz("C2"), n_octaves=5
        )
        ch_act = chroma[:, active[: chroma.shape[1]]]
        tot_e = float(np.sum(ch_act)) + 1e-8
        in_key_e = float(np.sum(ch_act[key_mask]))
        key_lock = in_key_e / tot_e
    else:
        key_lock = 0.0

    return {
        "active_frac": round(active_frac, 3),
        "f0_median_hz": round(f0_med, 1),
        "f0_iqr_st": round(f0_iqr_st, 2),
        "key_lock": round(float(key_lock), 4),
        "chord_hit_pct": round(float(chord_hit_pct), 1),
        "mfcc20": [round(float(v), 4) for v in mfcc_vec],
    }


def aggregate_vocal_diversity(per_track_voc: list[dict[str, Any]]) -> dict[str, float]:
    """Compute cross-singer vocal timbre cosine distance, F0 register spread, melodic IQR, and chord-hit."""
    vecs, f0s, locks, iqrs, chits = [], [], [], [], []
    for v in per_track_voc:
        mv = np.asarray(v.get("mfcc20", []), dtype=np.float64)
        nrm = float(np.linalg.norm(mv))
        if nrm > 1e-6 and float(v.get("active_frac", 0.0)) >= 0.05:
            vecs.append(mv / nrm)
        if float(v.get("f0_median_hz", 0.0)) > 0.0:
            f0s.append(float(v["f0_median_hz"]))
        if float(v.get("key_lock", 0.0)) > 0.0:
            locks.append(float(v["key_lock"]))
        if float(v.get("f0_iqr_st", 0.0)) > 0.0:
            iqrs.append(float(v["f0_iqr_st"]))
        if float(v.get("chord_hit_pct", 0.0)) > 0.0:
            chits.append(float(v["chord_hit_pct"]))

    dists = []
    for i in range(len(vecs)):
        for j in range(i + 1, len(vecs)):
            dists.append(1.0 - float(np.dot(vecs[i], vecs[j])))
    timbre_div = float(np.mean(dists)) if dists else 0.0

    if len(f0s) >= 2:
        st = 12.0 * np.log2(np.asarray(f0s) / 440.0)
        f0_spread_st = float(np.std(st))
    else:
        f0_spread_st = 0.0

    return {
        "n_active_vocal_tracks": len(vecs),
        "vocal_timbre_div": round(timbre_div, 4),
        "vocal_f0_spread_st": round(f0_spread_st, 2),
        "vocal_f0_iqr_mean": round(float(np.mean(iqrs)) if iqrs else 0.0, 2),
        "vocal_key_lock_mean": round(float(np.mean(locks)) if locks else 0.0, 4),
        "vocal_chord_hit_pct": round(float(np.mean(chits)) if chits else 0.0, 1),
    }


@torch.inference_mode()
def evaluate_split_flow_mse(
    model: MusicDiTV2,
    cache: CorpusCacheV2,
    indices: np.ndarray,
    win_tokens: int,
    batch_size: int,
    device: torch.device,
    use_bf16: bool,
    n_tracks: int = 128,
    seed: int = 2026,
    batch_postprocess=None,
) -> dict[str, float]:
    """Deterministic 4-stratum Flow-MSE + % gain below LMMSE on a fixed subset of tracks."""
    model.eval()
    strata = [0.15, 0.35, 0.65, 0.85]
    losses: dict[float, list[float]] = {s: [] for s in strata}
    amp_enabled = use_bf16 and device.type == "cuda"

    rng = np.random.default_rng(seed)
    gen = torch.Generator(device=device).manual_seed(seed)
    n_use = min(len(indices), n_tracks)
    if n_use == 0:
        return {"mean": float("nan")}
    picks = rng.choice(indices, size=n_use, replace=False)

    for i0 in range(0, n_use, batch_size):
        sub = picks[i0 : i0 + batch_size]
        batch = cache.fetch_batch(
            sub, win_tokens, rng,
            training=False, style_noise=0.0, lyric_jitter_slots=0,
            drop_uncond=0.0, drop_semantic_only=0.0, drop_tag=0.0, drop_style=0.0,
            drop_music=0.0, drop_master=0.0, drop_pos=0.0, drop_beat=0.0, drop_sec=0.0, drop_lyr=0.0,
            fixed_crop_frac=0.35, lock_a440=False,
        )
        if batch_postprocess is not None:
            batch = batch_postprocess(batch, sub)
        x0 = batch["x0"].to(device)
        cond_kw = {k: v.to(device) for k, v in batch.items() if k != "x0"}
        eps = torch.randn(x0.shape, generator=gen, device=device, dtype=torch.float32)
        v_tgt = eps - x0

        for tv in strata:
            if model.cfg.causal_block:
                tb = prepare_semiar_teacher_batch(
                    x0, model.cfg.tok_per_blk, None, t_fixed=tv, eps_override=eps,
                )
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                    v_pred = model(
                        tb["x_both"], tb["t_both"],
                        self_attn_mask=tb["self_attn_mask"],
                        rope_pos=tb["rope_pos"],
                        frame_repeat=2,
                        **cond_kw,
                    )
            else:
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
        out[f"t{int(tv*100):02d}"] = round(m, 5)
        out[f"gain_t{int(tv*100):02d}_pct"] = round(g_pct, 2)
        gains.append(g_pct)
    out["mean"] = round(float(np.mean([np.mean(v) for v in losses.values()])), 5)
    out["lmmse_gain_pct"] = round(float(np.mean(gains)), 2)
    return out


@torch.inference_mode()
def run_full_scorecard(
    model: MusicDiTV2,
    cache: CorpusCacheV2,
    suite: dict[str, Any],
    out_dir: Path,
    *,
    win_tokens: int,
    device: torch.device,
    use_bf16: bool = True,
    train_idx: np.ndarray | None = None,
    val_idx: np.ndarray | None = None,
    cfg_scale: float = 3.2,
    cfg_detail: float = 1.6,
    cfg_rescale: float = 0.35,
    t_shift: float = 2.5,
    churn_sigma: float = 0.6,
    n_steps: int = 50,
    collar: int = 4,
    keep_vocal_style: bool = False,
    vae_decoder: str = "scragvae",
    run_hdemucs: bool = True,
    batch_postprocess=None,
    meta_extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Render all 6 suite tracks, run Flow-MSE + Mix DSP + HDEMUCS vocal probes, write scorecard.json."""
    from diffusers import AutoencoderOobleck

    sample_dir = out_dir / "samples"
    sample_dir.mkdir(parents=True, exist_ok=True)
    tracks = suite["tracks"]
    win_frames = win_tokens * PATCH_FRAMES

    # 1. Stratified VAL & TRAIN Flow-MSE (128 tracks each, fixed seed 2026)
    if val_idx is None:
        val_idx = cache.eligible_indices("val", min_frames=win_frames, gold_only=False)
    if train_idx is None:
        train_idx = cache.eligible_indices("train", min_frames=win_frames, gold_only=False)

    val_mse = evaluate_split_flow_mse(
        model, cache, val_idx, win_tokens, batch_size=16, device=device,
        use_bf16=use_bf16, n_tracks=128, seed=2026, batch_postprocess=batch_postprocess,
    )
    def _drop_style_pp(b_in: dict[str, torch.Tensor], sub_in: np.ndarray) -> dict[str, torch.Tensor]:
        b2 = batch_postprocess(b_in, sub_in) if batch_postprocess is not None else dict(b_in)
        b2["main_style"] = torch.zeros_like(b2["main_style"])
        b2["main_style_keep"] = torch.zeros_like(b2["main_style_keep"])
        b2["vocal_style"] = torch.zeros_like(b2["vocal_style"])
        b2["vocal_style_keep"] = torch.zeros_like(b2["vocal_style_keep"])
        return b2
    val_txt_mse = evaluate_split_flow_mse(
        model, cache, val_idx, win_tokens, batch_size=16, device=device,
        use_bf16=use_bf16, n_tracks=128, seed=2026, batch_postprocess=_drop_style_pp,
    )
    trn_mse = evaluate_split_flow_mse(
        model, cache, train_idx, win_tokens, batch_size=16, device=device,
        use_bf16=use_bf16, n_tracks=128, seed=2027, batch_postprocess=batch_postprocess,
    )
    mse_gap = {
        k: round(float(trn_mse[k] - val_mse[k]), 5)
        for k in ("t15", "t35", "t65", "t85", "mean")
        if k in trn_mse and k in val_mse
    }

    # 2. Fetch the 6 locked suite tracks at each track's exact peak-lyric crop_frac
    rng = np.random.default_rng(777)
    batches = []
    for tr in tracks:
        idx_arr = np.array([int(tr["track_idx"])], dtype=np.int64)
        b1 = cache.fetch_batch(
            idx_arr, win_tokens, rng,
            training=False, style_noise=0.0, lyric_jitter_slots=0,
            drop_uncond=0.0, drop_semantic_only=0.0, drop_tag=0.0, drop_style=0.0,
            drop_music=0.0, drop_master=0.0, drop_pos=0.0, drop_beat=0.0, drop_sec=0.0, drop_lyr=0.0,
            fixed_crop_frac=float(tr["crop_frac"]), lock_a440=True,
        )
        if batch_postprocess is not None:
            b1 = batch_postprocess(b1, idx_arr)
        batches.append(b1)
    batch = {k: torch.cat([b[k] for b in batches], dim=0) for k in batches[0]}

    cond_full = {k: v.to(device) for k, v in batch.items() if k != "x0"}
    if not keep_vocal_style:
        cond_full["vocal_style"] = torch.zeros_like(cond_full["vocal_style"])
        cond_full["vocal_style_keep"] = torch.zeros_like(cond_full["vocal_style_keep"])

    band_kw = dict(cond_full)
    band_kw["beat_phase"] = torch.zeros_like(cond_full["beat_phase"])
    band_kw["beat_keep"] = torch.zeros_like(cond_full["beat_keep"])
    band_kw["sec_ids"] = torch.full_like(cond_full["sec_ids"], SECTION_NULL_ID)
    band_kw["lyr_ids"] = torch.full_like(cond_full["lyr_ids"], cache.lyric_null_id)

    null_kw = make_semantic_null_cond(
        batch, cache.t5_null, cache.t5_max_len, device,
        lyric_null_id=cache.lyric_null_id, keep_master=True,
    )

    B = len(tracks)
    model.eval()
    if model.cfg.causal_block:
        z_norm = sample_semiar_flow(
            model, (B, win_tokens, PATCH_DIM), cond_full, null_kw,
            band_kwargs=band_kw,
            tok_per_blk=model.cfg.tok_per_blk, collar=collar, max_ctx_tokens=win_tokens,
            n_steps=n_steps, cfg_scale=cfg_scale, cfg_detail=cfg_detail,
            cfg_rescale=cfg_rescale, t_shift=t_shift, churn_sigma=churn_sigma,
            solver="heun", seed=1234, device=device, use_bf16=use_bf16,
        )
    else:
        z_norm = sample_rectified_flow(
            model, (B, win_tokens, PATCH_DIM), cond_full, null_kw,
            band_kwargs=band_kw,
            n_steps=n_steps, cfg_scale=cfg_scale, cfg_detail=cfg_detail,
            cfg_rescale=cfg_rescale, t_shift=t_shift, churn_sigma=churn_sigma,
            solver="heun", seed=1234, device=device, use_bf16=use_bf16,
        )

    z_mean_t = torch.from_numpy(cache.z_mean).to(device).view(1, 1, VAE_DIM)
    z_std_t = torch.from_numpy(cache.z_std).to(device).view(1, 1, VAE_DIM)
    z_raw = z_norm.reshape(B, win_tokens * PATCH_FRAMES, VAE_DIM) * z_std_t + z_mean_t
    z_vae = z_raw.transpose(1, 2).contiguous()

    # Decode strict fp32 ScragVAE
    vae_src = _resolve_vae_decoder_path(vae_decoder)
    prev_mm = torch.backends.cuda.matmul.allow_tf32
    prev_cd = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    vae = (
        AutoencoderOobleck.from_pretrained(vae_src, subfolder="vae")
        if vae_src == "ACE-Music/Ace-Step1.5"
        else AutoencoderOobleck.from_pretrained(vae_src)
    ).to(device, dtype=torch.float32).eval()

    wavs: list[np.ndarray] = []
    try:
        for b, tr in enumerate(tracks):
            wav = peak_safe_wav(decode_tiled_oobleck(vae, z_vae[b : b + 1]))
            wavs.append(wav)
            sf.write(str(sample_dir / f"{tr['slug']}.wav"), wav.T, SR, subtype="PCM_16")
    finally:
        del vae
        torch.backends.cuda.matmul.allow_tf32 = prev_mm
        torch.backends.cudnn.allow_tf32 = prev_cd
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # 3. Mix DSP probes
    per_track: list[dict[str, Any]] = []
    for b, tr in enumerate(tracks):
        gdsp = measure_mix_dsp(wavs[b], sr=SR)
        ex_k, rel_k = key_match_level(gdsp["key_name"], tr["gt_key"])
        per_track.append({
            "slug": tr["slug"],
            "split": tr["split"],
            "artist": tr["artist"],
            "title": tr["title"],
            "is_instrumental": bool(tr["is_instrumental"]),
            "gt_key": tr["gt_key"],
            "gt_bpm": tr["gt_bpm"],
            "gt_dsp": tr["gt_dsp"],
            "gen_dsp": gdsp,
            "key_exact": ex_k,
            "key_related": rel_k,
        })

    # 4. HDEMUCS vocal-stem probes on the 5 vocal tracks
    vocal_summary: dict[str, Any] = {}
    if run_hdemucs:
        voc_indices = [i for i, tr in enumerate(tracks) if not tr["is_instrumental"]]
        stems = separate_hdemucs_vocals([wavs[i] for i in voc_indices], device=device, sr=SR)
        voc_analyses = []
        voc_rms_errs = []
        for si, ti in enumerate(voc_indices):
            tr = tracks[ti]
            st_d = stems[si]
            va = analyze_vocal_stem(st_d["vocal_mono"], int(st_d["sr"]), tr["gt_key"], inst_mono=st_d.get("inst_mono"))
            va["vocal_rms_ratio"] = round(float(st_d["vocal_rms_ratio"]), 4)
            va["drums_rms_ratio"] = round(float(st_d["drums_rms_ratio"]), 4)
            va["bass_rms_ratio"] = round(float(st_d["bass_rms_ratio"]), 4)
            va["other_rms_ratio"] = round(float(st_d["other_rms_ratio"]), 4)
            per_track[ti]["gen_vocal"] = va
            voc_analyses.append(va)
            gt_vrms = float(tr.get("gt_vocal", {}).get("vocal_rms_ratio", 0.0))
            if gt_vrms > 0.0:
                voc_rms_errs.append(va["vocal_rms_ratio"] - gt_vrms)
        vocal_summary = aggregate_vocal_diversity(voc_analyses)
        vocal_summary["vocal_rms_err"] = round(float(np.mean(voc_rms_errs)) if voc_rms_errs else 0.0, 4)

    # 5. Aggregate headline summary
    lufs_errs = [p["gen_dsp"]["lufs_i"] - p["gt_dsp"]["lufs_i"] for p in per_track]
    crest_errs = [p["gen_dsp"]["crest_db"] - p["gt_dsp"]["crest_db"] for p in per_track]
    wid_abs_errs = [abs(p["gen_dsp"]["side_mid_db"] - p["gt_dsp"]["side_mid_db"]) for p in per_track]
    tune_abs = [abs(p["gen_dsp"]["tuning_cents"]) for p in per_track]
    pulses = [p["gen_dsp"]["pulse_ac"] for p in per_track]

    summary = {
        "val_mse": val_mse["mean"],
        "val_t15": val_mse["t15"],
        "val_t35": val_mse["t35"],
        "val_t65": val_mse["t65"],
        "val_t85": val_mse["t85"],
        "txt_mse": val_txt_mse["mean"],
        "txt_t85": val_txt_mse["t85"],
        "val_lmmse_gain_pct": val_mse["lmmse_gain_pct"],
        "trn_mse": trn_mse["mean"],
        "gap_mean": mse_gap.get("mean", 0.0),
        "gap_t15": mse_gap.get("t15", 0.0),
        "gap_t85": mse_gap.get("t85", 0.0),
        "lufs_err_db": round(float(np.mean(lufs_errs)), 2),
        "crest_err_db": round(float(np.mean(crest_errs)), 2),
        "wid_abs_err_db": round(float(np.mean(wid_abs_errs)), 2),
        "key_exact_pct": round(100.0 * sum(p["key_exact"] for p in per_track) / len(per_track), 1),
        "key_related_pct": round(100.0 * sum(p["key_related"] for p in per_track) / len(per_track), 1),
        "tuning_abs_cents": round(float(np.mean(tune_abs)), 1),
        "pulse_mean": round(float(np.mean(pulses)), 3),
        **vocal_summary,
    }

    scorecard = {
        "summary": summary,
        "val_mse": val_mse,
        "val_text_only_mse": val_txt_mse,
        "train_mse": trn_mse,
        "train_minus_val_mse": mse_gap,
        "sampler": {
            "win_tokens": win_tokens,
            "win_sec": round(win_tokens * 0.08, 2),
            "cfg_scale": cfg_scale,
            "cfg_detail": cfg_detail,
            "cfg_rescale": cfg_rescale,
            "t_shift": t_shift,
            "churn_sigma": churn_sigma,
            "n_steps": n_steps,
            "causal_block": bool(model.cfg.causal_block),
            "tok_per_blk": int(model.cfg.tok_per_blk) if model.cfg.causal_block else 0,
            "collar": int(collar) if model.cfg.causal_block else 0,
            "keep_vocal_style": keep_vocal_style,
            "vae_decoder": vae_decoder,
        },
        "meta": meta_extra or {},
        "per_track": per_track,
    }
    (out_dir / "scorecard.json").write_text(json.dumps(scorecard, indent=2), encoding="utf-8")
    return scorecard
