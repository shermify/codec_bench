#!/usr/bin/env python3
"""Evaluate ANY MusicDiTV2 checkpoint (existing runs or sampler sweeps) on the locked 6-track scorecard."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from dit_bench.probes import run_full_scorecard
from dit_v2.model import DiTV2Config, MusicDiTV2
from dit_v2.train_dit_v2 import CorpusCacheV2


def main() -> None:
    ap = argparse.ArgumentParser(description="Score any MusicDiTV2 checkpoint on the locked 6-track benchmark suite.")
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--name", type=str, required=True, help="Output folder name under runs/bench/<name>/")
    ap.add_argument("--win-tokens", type=int, default=256, help="256 (20.48s, fast bench) or 512 (40.96s, std bench)")
    ap.add_argument("--corpus-dir", type=Path, default=Path("/home/daniel/Projects/codec_bench/runs/corpus_17k"))
    ap.add_argument("--bench-root", type=Path, default=Path("/home/daniel/Projects/codec_bench/runs/bench"))
    ap.add_argument("--suite-path", type=Path, default=Path("/home/daniel/Projects/codec_bench/dit_bench/eval_suite.json"))
    ap.add_argument("--cfg-scale", type=float, default=3.2)
    ap.add_argument("--cfg-detail", type=float, default=1.6)
    ap.add_argument("--cfg-rescale", type=float, default=0.35)
    ap.add_argument("--t-shift", type=float, default=2.5)
    ap.add_argument("--churn-sigma", type=float, default=0.6)
    ap.add_argument("--n-steps", type=int, default=50)
    ap.add_argument("--collar", type=int, default=4, help="Collar overlap tokens for causal-block checkpoints")
    ap.add_argument("--keep-vocal-style", action="store_true")
    ap.add_argument("--t5-variant", type=str, default="default", help="Prompt T5 cache variant (`default` or `voctags`)")
    ap.add_argument("--vae-decoder", choices=["scragvae", "orig"], default="scragvae")
    ap.add_argument("--skip-hdemucs", action="store_true")
    ap.add_argument("--notes", type=str, default="")
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    corpus_dir = args.corpus_dir.resolve()
    out_dir = (args.bench_root / args.name).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    suite = json.loads(args.suite_path.read_text(encoding="utf-8"))
    cache = CorpusCacheV2(corpus_dir / "vae_latents_acestep15", corpus_dir / "cond_cache_v2", t5_variant=args.t5_variant)

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = DiTV2Config.from_dict(ck["cfg"])
    model = MusicDiTV2(cfg).to(device).eval()
    sd = ck.get("ema") or ck.get("ema_model") or ck["model"]
    model.load_state_dict(sd)
    n_p = sum(p.numel() for p in model.parameters()) / 1e6

    sc = run_full_scorecard(
        model, cache, suite, out_dir,
        win_tokens=args.win_tokens, device=device, use_bf16=(device.type == "cuda"),
        cfg_scale=args.cfg_scale, cfg_detail=args.cfg_detail,
        cfg_rescale=args.cfg_rescale, t_shift=args.t_shift,
        churn_sigma=args.churn_sigma, n_steps=args.n_steps, collar=args.collar,
        keep_vocal_style=args.keep_vocal_style, vae_decoder=args.vae_decoder,
        run_hdemucs=not args.skip_hdemucs,
        meta_extra={
            "name": args.name,
            "ckpt": str(args.ckpt.resolve()),
            "step": int(ck.get("step", 0)),
            "params_m": round(n_p, 2),
            "notes": args.notes,
        },
    )
    s = sc["summary"]
    print(
        f"[eval_ckpt:{args.name}] ({time.perf_counter()-t0:.1f}s) | val_mse={s['val_mse']:.5f} (t15={s['val_t15']:.4f}, t85={s['val_t85']:.4f}, gap={s['gap_mean']:+.4f}) | "
        f"LUFS_err={s['lufs_err_db']:+.1f}dB Key={s['key_exact_pct']:.0f}%({s['key_related_pct']:.0f}%) | "
        f"VocDiv={s.get('vocal_timbre_div',0):.4f} F0_std={s.get('vocal_f0_spread_st',0):.2f}st VocKeyLock={s.get('vocal_key_lock_mean',0):.3f} VocRMS_err={s.get('vocal_rms_err',0):+.3f}"
    )


if __name__ == "__main__":
    main()
