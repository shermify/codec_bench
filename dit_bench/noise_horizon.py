#!/usr/bin/env python3
"""Noise-Horizon / SDEdit Vocal-Collapse Probe (`dit_bench/noise_horizon.py`).

Takes real tracks' cached VAE latents `x0`, adds exact Rectified-Flow training noise
    x_{t0} = (1 - t0) * x0 + t0 * eps
across a grid of starting noise levels `t0 in [0.00, 0.15, 0.30, 0.45, 0.60, 0.75, 0.90, 1.00]`,
and denoises back to clean audio with the track's original conditioning under TWO modes:
  1. `c_sampler` : Production C sampler (cfg=3.2 / detail=1.6, churn=0.6 on [0.40,0.92], vocal_pca=OFF)
  2. `pure_cfg1` : Pure model denoiser (cfg=1.0, churn=0.0, full original training cond incl. vocal_pca=ON)

Measures at every noise level `t0`:
  - `z_rmse`           : Latent RMSE back to GT x0
  - `sim_to_gt_singer` : Vocal-stem MFCC-20 cosine similarity to THAT track's GT singer (1.0 = identical)
  - `voc_div`          : Mean pairwise vocal-stem cosine distance across the 3 distinct singers
  - `f0_hz` / `vlock`  : Median vocal F0 (Hz) & diatonic key-lock per singer
  - `lufs_err`         : Mix loudness gap vs GT (shows exact t0 where mix sparseness enters!)
"""

from __future__ import annotations

import argparse
import json
import math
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
    make_time_schedule,
)
from dit_v2.train_dit_v2 import (
    SR,
    CorpusCacheV2,
    _resolve_vae_decoder_path,
    decode_tiled_oobleck,
    make_semantic_null_cond,
    peak_safe_wav,
)


@torch.inference_mode()
def sample_from_t0(
    model: MusicDiTV2,
    x0: torch.Tensor,
    eps: torch.Tensor,
    t0_start: float,
    cond_kwargs: dict[str, Any],
    null_kwargs: dict[str, Any],
    *,
    band_kwargs: dict[str, Any] | None = None,
    n_steps_full: int = 50,
    cfg_scale: float = 3.2,
    cfg_detail: float = 1.6,
    cfg_rescale: float = 0.35,
    t_shift: float = 2.5,
    churn_sigma: float = 0.6,
    churn_t_min: float = 0.40,
    churn_t_max: float = 0.92,
    seed: int = 1234,
    device: torch.device,
    use_bf16: bool = True,
) -> torch.Tensor:
    """Integrate from x_{t0_start} = (1 - t0_start)*x0 + t0_start*eps down to t=0 along the exact shifted grid."""
    if t0_start <= 1e-5:
        return x0.clone()

    x = (1.0 - t0_start) * x0 + t0_start * eps
    ts_full = make_time_schedule(n_steps_full, t_shift=t_shift, device=device)
    tail = ts_full[ts_full < (t0_start - 1e-4)]
    ts = torch.cat([torch.tensor([t0_start], device=device, dtype=torch.float32), tail])

    B = x0.shape[0]
    gen = torch.Generator(device=device).manual_seed(seed + int(round(t0_start * 1000)))
    amp_enabled = use_bf16 and device.type == "cuda"
    use_split_cfg = (band_kwargs is not None) and (abs(cfg_scale - cfg_detail) >= 1e-4)

    def eval_v(x_cur: torch.Tensor, t_val: float) -> torch.Tensor:
        t_vec = torch.full((B,), t_val, device=device, dtype=torch.float32)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
            v_c = model(x_cur, t_vec, **cond_kwargs).float()
            if abs(cfg_scale - 1.0) < 1e-4 and (not use_split_cfg):
                return v_c
            v_u = model(x_cur, t_vec, **null_kwargs).float()
            if use_split_cfg:
                v_b = model(x_cur, t_vec, **band_kwargs).float()
                v_cfg = v_u + cfg_scale * (v_b - v_u) + cfg_detail * (v_c - v_b)
            else:
                v_cfg = v_u + cfg_scale * (v_c - v_u)
        if cfg_rescale > 0.0 and t_val > 1e-3:
            x0_c = x_cur - t_val * v_c
            x0_cfg = x_cur - t_val * v_cfg
            std_c = x0_c.std(dim=(1, 2), keepdim=True)
            std_cfg = x0_cfg.std(dim=(1, 2), keepdim=True).clamp_min(1e-6)
            x0_rescaled = x0_cfg * (std_c / std_cfg)
            x0_out = cfg_rescale * x0_rescaled + (1.0 - cfg_rescale) * x0_cfg
            v_cfg = (x_cur - x0_out) / t_val
        return v_cfg

    for i in range(len(ts) - 1):
        t_a = float(ts[i].item())
        t_b = float(ts[i + 1].item())
        # Keep churn strictly <= t0_start so partial-noise probes never jump above their starting noise level
        if churn_sigma > 0.0 and i > 0 and churn_t_min <= t_a <= min(churn_t_max, t0_start):
            t_hat = min(t0_start, 0.98, t_a + churn_sigma * abs(t_b - t_a))
            alpha = (1.0 - t_hat) / max(1.0 - t_a, 1e-4)
            noise_std = math.sqrt(max(t_hat * t_hat - (alpha * t_a) ** 2, 0.0))
            x = alpha * x + noise_std * torch.randn(x.shape, generator=gen, device=device, dtype=torch.float32)
            t_eff = t_hat
        else:
            t_eff = t_a

        dt = t_b - t_eff
        v1 = eval_v(x, t_eff)
        x_euler = x + dt * v1
        if t_b > 1e-5:
            v2 = eval_v(x_euler, t_b)
            x = x + 0.5 * dt * (v1 + v2)
        else:
            x = x_euler
    return x


def cos_sim(a: list[float], b: list[float]) -> float:
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    na, nb = float(np.linalg.norm(va)), float(np.linalg.norm(vb))
    if na < 1e-6 or nb < 1e-6:
        return 0.0
    return float(np.dot(va, vb) / (na * nb))


def main() -> None:
    ap = argparse.ArgumentParser(description="Noise-horizon / SDEdit vocal-collapse diagnostic.")
    ap.add_argument("--ckpt", type=Path, default=Path("/home/daniel/Projects/codec_bench/runs/dit_v2_stage2_122s/step_0030000.pt"))
    ap.add_argument("--corpus-dir", type=Path, default=Path("/home/daniel/Projects/codec_bench/runs/corpus_17k"))
    ap.add_argument("--out-dir", type=Path, default=Path("/home/daniel/Projects/codec_bench/runs/dit_v2_stage2_122s/samples/noise_horizon"))
    ap.add_argument("--win-tokens", type=int, default=1536, help="Native model context length (1536=122.88s for stage2)")
    ap.add_argument("--clip-sec", type=float, default=32.0, help="Vocal-dense clip length (s) decoded & saved per level")
    ap.add_argument("--levels", type=str, default="0.00,0.15,0.30,0.45,0.60,0.75,0.90,1.00")
    ap.add_argument("--preset", choices=["mixed", "val"], default="mixed", help="Track preset: mixed (GD/Angra/Fiona) or val (Cash/Zep/Lorna)")
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    t_wall0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    corpus_dir = args.corpus_dir.resolve()
    out_dir = args.out_dir.resolve()
    (out_dir / "c_sampler").mkdir(parents=True, exist_ok=True)
    (out_dir / "pure_cfg1").mkdir(parents=True, exist_ok=True)

    levels = [float(x.strip()) for x in args.levels.split(",") if x.strip()]
    cache = CorpusCacheV2(corpus_dir / "vae_latents_acestep15", corpus_dir / "cond_cache_v2")
    by_id = {r["track_id"]: r for r in pq.read_table(corpus_dir / "dataset_manifest.parquet").to_pylist()}

    if args.preset == "val":
        picks = [
            ("cash",  14922, "unseen val (deep baritone country)"),
            ("zep",   12863, "unseen val (classic rock male)"),
            ("lorna",  9088, "unseen val (deathcore harsh vocals)"),
        ]
    else:
        picks = [
            ("greenday", 13360, "train (215 trks, punk male)"),
            ("angra",    6237,  "train (68 trks, operatic male)"),
            ("fiona",    13368, "unseen val (female alt-pop)"),
        ]
    win_tokens = args.win_tokens
    win_frames = win_tokens * PATCH_FRAMES
    clip_frames = int(round(args.clip_sec * 25.0))

    idx_arr = np.array([p[1] for p in picks], dtype=np.int64)
    rng = np.random.default_rng(777)
    batch = cache.fetch_batch(
        idx_arr, win_tokens, rng,
        training=False, style_noise=0.0, lyric_jitter_slots=0,
        drop_uncond=0.0, drop_semantic_only=0.0, drop_tag=0.0, drop_style=0.0,
        drop_music=0.0, drop_master=0.0, drop_pos=0.0, drop_beat=0.0, drop_sec=0.0, drop_lyr=0.0,
        fixed_crop_frac=0.35, lock_a440=True,
    )

    # Pick each track's peak-lyric 32s sub-slice inside the 122.88s window so singing starts immediately!
    clip_frame_starts: list[int] = []
    meta_picks: list[dict[str, Any]] = []
    for b, (slug, idx, desc) in enumerate(picks):
        lyr_b = batch["lyr_ids"][b].numpy()  # 50 Hz = 2 slots per VAE frame
        lyr_25hz = (lyr_b.reshape(win_frames, 2) > 0).any(axis=1).astype(np.float32)
        # Sliding sum over clip_frames
        csum = np.concatenate([[0.0], np.cumsum(lyr_25hz)])
        dens = (csum[clip_frames:] - csum[:-clip_frames]) / clip_frames
        best_f = int(np.argmax(dens))
        clip_frame_starts.append(best_f)
        m = by_id[cache.tracks[idx]["track_id"]]
        meta_picks.append({
            "slug": slug, "idx": idx, "desc": desc,
            "artist": m["artist"], "title": m["title"],
            "gt_key": str(m.get("key_name") or ""),
            "clip_start_s": round(best_f * 0.04, 1),
            "clip_lyr_active_pct": round(float(dens[best_f]) * 100.0, 1),
        })
        print(
            f"  Track {b}: {slug:8s} ({m['artist']} - {m['title']}, {desc}) | "
            f"key={m.get('key_name')} | vocal slice [{best_f*0.04:.1f}s .. {(best_f+clip_frames)*0.04:.1f}s] "
            f"({dens[best_f]*100:.0f}% lyric active)",
            flush=True,
        )

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = DiTV2Config.from_dict(ck["cfg"])
    model = MusicDiTV2(cfg).to(device).eval()
    model.load_state_dict(ck.get("ema") or ck["model"])

    x0 = batch["x0"].to(device)
    cond_pure = {k: v.to(device) for k, v in batch.items() if k != "x0"}
    cond_c = dict(cond_pure)
    cond_c["vocal_style"] = torch.zeros_like(cond_pure["vocal_style"])
    cond_c["vocal_style_keep"] = torch.zeros_like(cond_pure["vocal_style_keep"])

    band_c = dict(cond_c)
    band_c["beat_phase"] = torch.zeros_like(cond_c["beat_phase"])
    band_c["beat_keep"] = torch.zeros_like(cond_c["beat_keep"])
    band_c["sec_ids"] = torch.full_like(cond_c["sec_ids"], SECTION_NULL_ID)
    band_c["lyr_ids"] = torch.full_like(cond_c["lyr_ids"], cache.lyric_null_id)

    null_kw = make_semantic_null_cond(
        batch, cache.t5_null, cache.t5_max_len, device,
        lyric_null_id=cache.lyric_null_id, keep_master=True,
    )

    # Shared fixed noise eps across ALL t0 levels for smooth, monotonic comparison!
    gen_eps = torch.Generator(device=device).manual_seed(args.seed)
    eps = torch.randn(x0.shape, generator=gen_eps, device=device, dtype=torch.float32)

    # Load strict-fp32 ScragVAE once
    from diffusers import AutoencoderOobleck
    vae_src = _resolve_vae_decoder_path("scragvae")
    prev_mm = torch.backends.cuda.matmul.allow_tf32
    prev_cd = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    vae = AutoencoderOobleck.from_pretrained(vae_src).to(device, dtype=torch.float32).eval()

    z_mean_t = torch.from_numpy(cache.z_mean).to(device).view(1, 1, VAE_DIM)
    z_std_t = torch.from_numpy(cache.z_std).to(device).view(1, 1, VAE_DIM)
    B = len(picks)

    def decode_clips(z_norm: torch.Tensor) -> list[np.ndarray]:
        z_raw = z_norm.reshape(B, win_frames, VAE_DIM) * z_std_t + z_mean_t
        z_vae = z_raw.transpose(1, 2).contiguous()
        wavs = []
        ovl = 25  # 1.0s context pad around the 32s clip for clean Conv1d edges
        for b in range(B):
            f0 = clip_frame_starts[b]
            f1 = f0 + clip_frames
            lo = max(0, f0 - ovl)
            hi = min(win_frames, f1 + ovl)
            seg = decode_tiled_oobleck(vae, z_vae[b : b + 1, :, lo:hi])
            tl = (f0 - lo) * 1920
            tr = tl + clip_frames * 1920
            wavs.append(peak_safe_wav(seg[:, tl:tr]))
        return wavs

    # First decode exact GT clips (t0=0.00) and get GT reference vocal stems & DSP
    gt_wavs = decode_clips(x0)
    for b, mp in enumerate(meta_picks):
        sf.write(str(out_dir / f"{mp['slug']}_t000_GT.wav"), gt_wavs[b].T, SR, subtype="PCM_16")

    modes = [
        ("c_sampler", cond_c, band_c, 3.2, 1.6, 0.35, 0.6),
        ("pure_cfg1", cond_pure, None, 1.0, 1.0, 0.0, 0.0),
    ]

    # Sample & decode all (mode, t0) pairs first so VAE can be freed before HDEMUCS
    rendered: dict[str, dict[str, Any]] = {"gt": {"wavs": gt_wavs, "z_rmse": [0.0] * B}}
    try:
        for mname, c_kw, b_kw, cfg_s, cfg_d, cfg_r, churn in modes:
            for t0 in levels:
                if t0 <= 1e-5:
                    continue
                t_tag = f"t{int(round(t0 * 100)):03d}"
                key = f"{mname}/{t_tag}"
                z_out = sample_from_t0(
                    model, x0, eps, t0, c_kw, null_kw,
                    band_kwargs=b_kw, n_steps_full=50,
                    cfg_scale=cfg_s, cfg_detail=cfg_d, cfg_rescale=cfg_r,
                    t_shift=2.5, churn_sigma=churn, seed=args.seed, device=device, use_bf16=True,
                )
                z_rmse = [
                    round(float(torch.sqrt(torch.mean((z_out[b] - x0[b]).pow(2))).item()), 4)
                    for b in range(B)
                ]
                wavs = decode_clips(z_out)
                for b, mp in enumerate(meta_picks):
                    sf.write(str(out_dir / mname / f"{mp['slug']}_{t_tag}.wav"), wavs[b].T, SR, subtype="PCM_16")
                rendered[key] = {"mode": mname, "t0": t0, "t_tag": t_tag, "wavs": wavs, "z_rmse": z_rmse}
                print(f"  Rendered {key:20s} | z_rmse={z_rmse}", flush=True)
    finally:
        del vae, model
        torch.backends.cuda.matmul.allow_tf32 = prev_mm
        torch.backends.cudnn.allow_tf32 = prev_cd
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Batch-run HDEMUCS once across all clips for fast vocal-stem extraction
    all_keys = ["gt"] + [k for k in rendered if k != "gt"]
    flat_wavs = [w for k in all_keys for w in rendered[k]["wavs"]]
    print(f"\nRunning HDEMUCS vocal separation on {len(flat_wavs)} clips ({args.clip_sec:.0f}s each)...", flush=True)
    flat_stems = separate_hdemucs_vocals(flat_wavs, device=device, sr=SR)

    # Analyze GT reference first
    gt_dsp = [measure_mix_dsp(gt_wavs[b], sr=SR) for b in range(B)]
    gt_voc = []
    for b in range(B):
        st = flat_stems[b]
        va = analyze_vocal_stem(st["vocal_mono"], int(st["sr"]), meta_picks[b]["gt_key"])
        va["vocal_rms_ratio"] = round(float(st["vocal_rms_ratio"]), 4)
        gt_voc.append(va)
    gt_div = aggregate_vocal_diversity(gt_voc)

    report: dict[str, Any] = {
        "ckpt": str(args.ckpt),
        "win_tokens": win_tokens,
        "clip_sec": args.clip_sec,
        "tracks": meta_picks,
        "gt": {
            "dsp": gt_dsp,
            "voc_div": gt_div["vocal_timbre_div"],
            "f0_hz": [v["f0_median_hz"] for v in gt_voc],
            "key_lock": [v["key_lock"] for v in gt_voc],
            "voc_rms": [v["vocal_rms_ratio"] for v in gt_voc],
        },
        "results": {},
    }

    offset = B
    for mname, *_ in modes:
        print(f"\n================ {mname.upper()} ================")
        hdr = (
            f"{'t0':>5s} | {'zRMSE':>5s} | {'LUFS_e':>6s} | {'VocDiv':>6s} | "
            f"{'SimGT(GD/AN/FI)':>19s} | {'MeanSim':>7s} | {'F0_Hz(GD/AN/FI)':>17s} | {'VLock':>5s} | {'VRMS_e':>6s}"
        )
        print(hdr)
        print("-" * len(hdr))
        print(
            f"{0.00:5.2f} | {0.000:5.3f} | {0.0:+6.1f} | {gt_div['vocal_timbre_div']:6.4f} | "
            f"{'1.000/1.000/1.000':>19s} | {1.000:7.4f} | "
            f"{gt_voc[0]['f0_median_hz']:5.0f}/{gt_voc[1]['f0_median_hz']:5.0f}/{gt_voc[2]['f0_median_hz']:5.0f} | "
            f"{gt_div['vocal_key_lock_mean']:5.3f} | {0.000:+6.3f}  <- GT"
        )
        mode_rows = []
        for t0 in levels:
            if t0 <= 1e-5:
                continue
            t_tag = f"t{int(round(t0 * 100)):03d}"
            key = f"{mname}/{t_tag}"
            item = rendered[key]
            wavs = item["wavs"]
            stems_b = flat_stems[offset : offset + B]
            offset += B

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
            vrms_e = float(np.mean([vocs[b]["vocal_rms_ratio"] - gt_voc[b]["vocal_rms_ratio"] for b in range(B)]))
            z_rm = float(np.mean(item["z_rmse"]))
            msim = float(np.mean(sims))
            print(
                f"{t0:5.2f} | {z_rm:5.3f} | {lufs_e:+6.1f} | {div['vocal_timbre_div']:6.4f} | "
                f"{sims[0]:5.3f}/{sims[1]:5.3f}/{sims[2]:5.3f} | {msim:7.4f} | "
                f"{vocs[0]['f0_median_hz']:5.0f}/{vocs[1]['f0_median_hz']:5.0f}/{vocs[2]['f0_median_hz']:5.0f} | "
                f"{div['vocal_key_lock_mean']:5.3f} | {vrms_e:+6.3f}"
            )
            mode_rows.append({
                "t0": t0,
                "z_rmse_mean": round(z_rm, 4),
                "lufs_err_db": round(lufs_e, 2),
                "voc_div": div["vocal_timbre_div"],
                "sim_to_gt": [round(s, 4) for s in sims],
                "sim_to_gt_mean": round(msim, 4),
                "f0_hz": [v["f0_median_hz"] for v in vocs],
                "vlock": div["vocal_key_lock_mean"],
                "vrms_err": round(vrms_e, 4),
            })
        report["results"][mname] = mode_rows

    (out_dir / "noise_horizon_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nDone in {time.perf_counter() - t_wall0:.1f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
