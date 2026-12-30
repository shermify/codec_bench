#!/usr/bin/env python3
"""Limited-Interval CFG Sweep (Kynkaanniemi et al., NeurIPS 2024) from Pure Noise (t0 = 1.00).

Tests turning CFG OFF (`cfg=1.0`) at the top of the noise schedule (`t > cfg_t_hi`) and optionally
at the bottom (`t < cfg_t_lo`) so global singer-timbre & groove symmetry-breaking happens naturally
before CFG locks in fidelity/genre/lyrics.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from dit_bench.noise_horizon import cos_sim
from dit_bench.probes import (
    aggregate_vocal_diversity,
    analyze_vocal_stem,
    measure_mix_dsp,
    separate_hdemucs_vocals,
)
from dit_v2.model import (
    DiTV2Config,
    MusicDiTV2,
    PATCH_DIM,
    PATCH_FRAMES,
    SECTION_NULL_ID,
    VAE_DIM,
    sample_rectified_flow,
)
from dit_v2.train_dit_v2 import (
    SR,
    CorpusCacheV2,
    _resolve_vae_decoder_path,
    decode_tiled_oobleck,
    make_semantic_null_cond,
    peak_safe_wav,
)


def main() -> None:
    ap = argparse.ArgumentParser(description="Limited-Interval CFG sweep on 5 sharply contrasting singers.")
    ap.add_argument("--ckpt", type=Path, default=Path("/home/daniel/Projects/codec_bench/runs/dit_v2_stage2_122s/step_0030000.pt"))
    ap.add_argument("--corpus-dir", type=Path, default=Path("/home/daniel/Projects/codec_bench/runs/corpus_17k"))
    ap.add_argument("--out-dir", type=Path, default=Path("/home/daniel/Projects/codec_bench/runs/dit_v2_stage2_122s/samples/limited_cfg_diag"))
    ap.add_argument("--win-tokens", type=int, default=1536)
    ap.add_argument("--clip-sec", type=float, default=32.0)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    t_wall0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    corpus_dir = args.corpus_dir.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    cache = CorpusCacheV2(corpus_dir / "vae_latents_acestep15", corpus_dir / "cond_cache_v2")
    by_id = {r["track_id"]: r for r in pq.read_table(corpus_dir / "dataset_manifest.parquet").to_pylist()}

    # 5 sharply contrasting singers (3 unseen VAL + 2 seen TRAIN -> 10 singer pairs!)
    picks = [
        ("cash",     14922, "val (baritone country)"),
        ("fiona",    13368, "val (female alt-pop)"),
        ("zep",      12863, "val (classic rock)"),
        ("greenday", 13360, "trn (punk male)"),
        ("angra",     6237, "trn (operatic metal)"),
    ]
    win_tokens = args.win_tokens
    win_frames = win_tokens * PATCH_FRAMES
    clip_frames = int(round(args.clip_sec * 25.0))
    B = len(picks)

    idx_arr = np.array([p[1] for p in picks], dtype=np.int64)
    rng = np.random.default_rng(777)
    batch = cache.fetch_batch(
        idx_arr, win_tokens, rng,
        training=False, style_noise=0.0, lyric_jitter_slots=0,
        drop_uncond=0.0, drop_semantic_only=0.0, drop_tag=0.0, drop_style=0.0,
        drop_music=0.0, drop_master=0.0, drop_pos=0.0, drop_beat=0.0, drop_sec=0.0, drop_lyr=0.0,
        fixed_crop_frac=0.35, lock_a440=True,
    )

    clip_starts = []
    meta_picks = []
    for b, (slug, idx, desc) in enumerate(picks):
        lyr_25hz = (batch["lyr_ids"][b].numpy().reshape(win_frames, 2) > 0).any(axis=1).astype(np.float32)
        csum = np.concatenate([[0.0], np.cumsum(lyr_25hz)])
        best_f = int(np.argmax((csum[clip_frames:] - csum[:-clip_frames]) / clip_frames))
        clip_starts.append(best_f)
        m = by_id[cache.tracks[idx]["track_id"]]
        meta_picks.append({
            "slug": slug, "idx": idx, "desc": desc,
            "artist": m["artist"], "title": m["title"],
            "gt_key": str(m.get("key_name") or ""),
            "clip_start_s": round(best_f * 0.04, 1),
        })

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = DiTV2Config.from_dict(ck["cfg"])
    model = MusicDiTV2(cfg).to(device).eval()
    model.load_state_dict(ck.get("ema") or ck["model"])

    x0 = batch["x0"].to(device)
    cond_base = {k: v.to(device) for k, v in batch.items() if k != "x0"}
    cond_c = dict(cond_base)
    cond_c["vocal_style"] = torch.zeros_like(cond_base["vocal_style"])
    cond_c["vocal_style_keep"] = torch.zeros_like(cond_base["vocal_style_keep"])

    band_c = dict(cond_c)
    band_c["beat_phase"] = torch.zeros_like(cond_c["beat_phase"])
    band_c["beat_keep"] = torch.zeros_like(cond_c["beat_keep"])
    band_c["sec_ids"] = torch.full_like(cond_c["sec_ids"], SECTION_NULL_ID)
    band_c["lyr_ids"] = torch.full_like(cond_c["lyr_ids"], cache.lyric_null_id)

    null_kw = make_semantic_null_cond(
        batch, cache.t5_null, cache.t5_max_len, device,
        lyric_null_id=cache.lyric_null_id, keep_master=True,
    )

    # Limited-Interval CFG variants (identical C sampler, ONLY cfg_t_lo / cfg_t_hi changed!)
    variants = [
        # (name, cfg_s, cfg_d, cfg_r, t_lo, t_hi, churn)
        ("A_full_00_100", 3.2, 1.6, 0.35, 0.00, 1.00, 0.6),
        ("B_lim_00_90",   3.2, 1.6, 0.35, 0.00, 0.90, 0.6),
        ("C_lim_00_82",   3.2, 1.6, 0.35, 0.00, 0.82, 0.6),
        ("D_lim_10_82",   3.2, 1.6, 0.35, 0.10, 0.82, 0.6),
        ("E_lim_10_75",   3.2, 1.6, 0.35, 0.10, 0.75, 0.6),
        ("F_pure_cfg1",   1.0, 1.0, 0.00, 0.00, 1.00, 0.0),
    ]

    from diffusers import AutoencoderOobleck
    vae_src = _resolve_vae_decoder_path("scragvae")
    prev_mm = torch.backends.cuda.matmul.allow_tf32
    prev_cd = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    vae = AutoencoderOobleck.from_pretrained(vae_src).to(device, dtype=torch.float32).eval()

    z_mean_t = torch.from_numpy(cache.z_mean).to(device).view(1, 1, VAE_DIM)
    z_std_t = torch.from_numpy(cache.z_std).to(device).view(1, 1, VAE_DIM)

    def decode_clips(z_norm: torch.Tensor) -> list[np.ndarray]:
        z_raw = z_norm.reshape(B, win_frames, VAE_DIM) * z_std_t + z_mean_t
        z_vae = z_raw.transpose(1, 2).contiguous()
        wavs = []
        ovl = 25
        for b in range(B):
            f0 = clip_starts[b]
            f1 = f0 + clip_frames
            lo, hi = max(0, f0 - ovl), min(win_frames, f1 + ovl)
            seg = decode_tiled_oobleck(vae, z_vae[b : b + 1, :, lo:hi])
            tl = (f0 - lo) * 1920
            wavs.append(peak_safe_wav(seg[:, tl : tl + clip_frames * 1920]))
        return wavs

    gt_wavs = decode_clips(x0)
    rendered: dict[str, list[np.ndarray]] = {"GT": gt_wavs}
    try:
        for vname, cfg_s, cfg_d, cfg_r, t_lo, t_hi, churn in variants:
            vdir = out_dir / vname
            vdir.mkdir(parents=True, exist_ok=True)
            z_out = sample_rectified_flow(
                model, (B, win_tokens, PATCH_DIM), cond_c, null_kw,
                band_kwargs=(band_c if abs(cfg_s - cfg_d) >= 1e-4 else None),
                n_steps=50, cfg_scale=cfg_s, cfg_detail=cfg_d,
                cfg_rescale=cfg_r, cfg_t_lo=t_lo, cfg_t_hi=t_hi,
                t_shift=2.5, churn_sigma=churn, solver="heun",
                seed=args.seed, device=device, use_bf16=True,
            )
            wavs = decode_clips(z_out)
            for b, mp in enumerate(meta_picks):
                sf.write(str(vdir / f"{mp['slug']}.wav"), wavs[b].T, SR, subtype="PCM_16")
            rendered[vname] = wavs
            print(f"  Rendered {vname:15s} (cfg={cfg_s}/{cfg_d} on [{t_lo:.2f}, {t_hi:.2f}])", flush=True)
    finally:
        del vae, model
        torch.backends.cuda.matmul.allow_tf32 = prev_mm
        torch.backends.cudnn.allow_tf32 = prev_cd
        if device.type == "cuda":
            torch.cuda.empty_cache()

    keys_ord = ["GT"] + [v[0] for v in variants]
    flat_wavs = [w for k in keys_ord for w in rendered[k]]
    print(f"\nRunning HDEMUCS vocal separation on {len(flat_wavs)} clips ({args.clip_sec:.0f}s each)...", flush=True)
    flat_stems = separate_hdemucs_vocals(flat_wavs, device=device, sr=SR)

    gt_dsp = [measure_mix_dsp(gt_wavs[b], sr=SR) for b in range(B)]
    gt_voc = []
    for b in range(B):
        st = flat_stems[b]
        va = analyze_vocal_stem(st["vocal_mono"], int(st["sr"]), meta_picks[b]["gt_key"])
        va["vocal_rms_ratio"] = round(float(st["vocal_rms_ratio"]), 4)
        gt_voc.append(va)
    gt_div = aggregate_vocal_diversity(gt_voc)

    print("\n================ LIMITED-INTERVAL CFG SWEEP (5 SINGERS, PURE NOISE t0=1.00) ================")
    hdr = (
        f"{'Variant':15s} | {'Interval':11s} | {'VocDiv':>6s} | {'F0std':>5s} | {'MeanSim':>7s} | "
        f"{'VLock':>5s} | {'LUFS_e':>6s} | {'Wid_e':>5s} | {'Pulse':>5s} | {'VRMS_e':>6s}"
    )
    print(hdr)
    print("-" * len(hdr))
    print(
        f"{'GT_Latent':15s} | {'ceiling':11s} | {gt_div['vocal_timbre_div']:6.4f} | "
        f"{gt_div['vocal_f0_spread_st']:5.2f} | {1.000:7.4f} | {gt_div['vocal_key_lock_mean']:5.3f} | "
        f"{0.0:+6.1f} | {0.0:5.1f} | {float(np.mean([d['pulse_ac'] for d in gt_dsp])):5.3f} | {0.000:+6.3f}"
    )

    rows_out = []
    for vi, (vname, cfg_s, cfg_d, cfg_r, t_lo, t_hi, churn) in enumerate(variants):
        wavs = rendered[vname]
        stems_b = flat_stems[(vi + 1) * B : (vi + 2) * B]
        dsps = [measure_mix_dsp(wavs[b], sr=SR) for b in range(B)]
        vocs = []
        sims = []
        for b in range(B):
            st = stems_b[b]
            va = analyze_vocal_stem(st["vocal_mono"], int(st["sr"]), meta_picks[b]["gt_key"])
            va["vocal_rms_ratio"] = round(float(st["vocal_rms_ratio"]), 4)
            vocs.append(va)
            sims.append(cos_sim(va["mfcc20"], gt_voc[b]["mfcc20"]))
        div = aggregate_vocal_diversity(vocs)
        lufs_e = float(np.mean([dsps[b]["lufs_i"] - gt_dsp[b]["lufs_i"] for b in range(B)]))
        wid_e = float(np.mean([abs(dsps[b]["side_mid_db"] - gt_dsp[b]["side_mid_db"]) for b in range(B)]))
        pulse = float(np.mean([dsps[b]["pulse_ac"] for b in range(B)]))
        vrms_e = float(np.mean([vocs[b]["vocal_rms_ratio"] - gt_voc[b]["vocal_rms_ratio"] for b in range(B)]))
        msim = float(np.mean(sims))
        iv_s = f"[{t_lo:.2f},{t_hi:.2f}]" if cfg_s > 1.0 else "cfg=1.0"
        print(
            f"{vname:15s} | {iv_s:11s} | {div['vocal_timbre_div']:6.4f} | {div['vocal_f0_spread_st']:5.2f} | "
            f"{msim:7.4f} | {div['vocal_key_lock_mean']:5.3f} | {lufs_e:+6.1f} | {wid_e:5.1f} | {pulse:5.3f} | {vrms_e:+6.3f}"
        )
        rows_out.append({
            "variant": vname, "interval": iv_s, "voc_div": div["vocal_timbre_div"],
            "f0_spread_st": div["vocal_f0_spread_st"], "sim_to_gt_mean": round(msim, 4),
            "vlock": div["vocal_key_lock_mean"], "lufs_err_db": round(lufs_e, 2),
            "wid_abs_err_db": round(wid_e, 2), "pulse": round(pulse, 3), "vrms_err": round(vrms_e, 4),
            "f0_hz": [v["f0_median_hz"] for v in vocs],
        })

    (out_dir / "limited_cfg_report.json").write_text(json.dumps({"tracks": meta_picks, "gt_div": gt_div, "results": rows_out}, indent=2), encoding="utf-8")
    print(f"\nDone in {time.perf_counter() - t_wall0:.1f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
