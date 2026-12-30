#!/usr/bin/env python3
"""Repeatable Small-Scale Experiment Runner for Music DiT (`dit_bench`).

Designed for rapid, apples-to-apples hypothesis testing on a single RTX 5090:
  - Fixed deterministic data & timestep ordering (`--seed 42`, zero random salt)
  - Built-in budgets:
      * `micro` : small (127M), win=256 (20.48s), bs=32,  3k steps (~2.5 min)
      * `fast`  : small (127M), win=256 (20.48s), bs=32, 20k steps (~15 min)  [default]
      * `std`   : small (127M), win=512 (40.96s), bs=32, 30k steps (~45 min)
  - Built-in experiment hooks:
      * `--data-frac`          : artist-stratified dataset subsampling (e.g. 0.25 / 0.50 / 1.0)
      * `--loss-type`          : `mse` | `huber` | `x0_huber` | `min_snr`
      * `--dispersive-weight`  : Dispersive Loss on mid-layer hidden states (fights timbre collapse)
      * `--vocal-frame-weight` : upweight loss on active-lyric frames (e.g. 2.0 / 3.0)
      * `--drop-vocal-style`   : decoupled dropout for `vocal_pca32` (e.g. 1.0 = off, 0.85 = rare)
      * `--init-from`          : warm-start ablation from a shared baseline checkpoint
  - Automatically runs the locked 6-track scorecard (`scorecard.json` + 6 WAVs + HDEMUCS vocal probes).

Example:
  uv run python -u dit_bench/run_exp.py --name baseline --budget fast
  uv run python -u dit_bench/run_exp.py --name disp_02 --budget fast --dispersive-weight 0.2
  uv run python -u dit_bench/run_exp.py --name vocw_25 --budget fast --vocal-frame-weight 2.5
  uv run python -u dit_bench/compare.py --baseline baseline
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import sys
import time
import warnings
from typing import Any

os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
warnings.filterwarnings("ignore", message=".*weight_norm.*deprecated.*")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from dit_bench.probes import evaluate_split_flow_mse, run_full_scorecard
from dit_v2.model import (
    DiTV2Config,
    MODEL_PRESETS,
    PATCH_FRAMES,
    MusicDiTV2,
    build_optimizer_param_groups,
)
from dit_v2.semiar import prepare_semiar_teacher_batch
from dit_v2.train_dit_v2 import (
    BatchPrefetcher,
    CorpusCacheV2,
    sample_timesteps_v2,
    update_ema,
)

BUDGET_PRESETS: dict[str, dict[str, Any]] = {
    "micro": {"size": "small", "win_tokens": 256, "batch_size": 32, "grad_accum": 1, "steps": 3000,  "warmup_steps": 300,  "eval_every": 1000, "log_every": 100, "lr": 3e-4,   "ema_decay": 0.999, "no_ema_warmup": False, "init_from": None},
    "fast":  {"size": "small", "win_tokens": 256, "batch_size": 32, "grad_accum": 1, "steps": 20000, "warmup_steps": 500,  "eval_every": 2000, "log_every": 200, "lr": 3e-4,   "ema_decay": 0.999, "no_ema_warmup": False, "init_from": None},
    "std":   {"size": "small", "win_tokens": 512, "batch_size": 32, "grad_accum": 1, "steps": 30000, "warmup_steps": 1000, "eval_every": 2500, "log_every": 200, "lr": 3e-4,   "ema_decay": 0.999, "no_ema_warmup": False, "init_from": None},
    "warm":  {
        "size": "base", "win_tokens": 512, "batch_size": 32, "grad_accum": 1,
        "steps": 8000, "warmup_steps": 300, "eval_every": 2000, "log_every": 200,
        "lr": 1.2e-4, "ema_decay": 0.997, "no_ema_warmup": True,
        "init_from": "/home/daniel/Projects/codec_bench/runs/dit_v2_stage1/step_0100000.pt",
    },
}


def subsample_train_by_artist(
    cache: CorpusCacheV2,
    cond_dir: Path,
    train_idx: np.ndarray,
    data_frac: float,
    seed: int = 42,
) -> np.ndarray:
    """Deterministically keep `data_frac` of training artist clusters (not random tracks)."""
    if data_frac >= 0.999:
        return train_idx
    # Group eligible train indices by normalized artist string for artist-stratified subsampling
    groups: dict[str, list[int]] = {}
    for i in train_idx:
        art = (cache.tracks[int(i)].get("artist") or "unknown").strip().lower()
        groups.setdefault(art, []).append(int(i))
    keys = sorted(groups.keys())
    rng = np.random.default_rng(seed)
    rng.shuffle(keys)
    target = max(64, int(round(len(train_idx) * data_frac)))
    picked: list[int] = []
    for k in keys:
        picked.extend(groups[k])
        if len(picked) >= target:
            break
    return np.array(sorted(picked), dtype=np.int64)


def compute_flow_loss(
    v_pred: torch.Tensor,
    v_tgt: torch.Tensor,
    x0: torch.Tensor,
    x_t: torch.Tensor,
    t: torch.Tensor,
    *,
    loss_type: str = "mse",
    huber_beta: float = 0.5,
    snr_gamma: float = 5.0,
    lyr_ids: torch.Tensor | None = None,
    lyric_null_id: int = 191,
    lyric_subsample: int = 4,
    vocal_frame_weight: float = 1.0,
) -> torch.Tensor:
    """Compute per-token flow loss with optional robust/SNR weighting and vocal-frame upweighting."""
    vp = v_pred.float()
    vt = v_tgt.float()
    B, L, _ = vp.shape

    if loss_type == "mse":
        per_tok = (vp - vt).pow(2).mean(dim=-1)
    elif loss_type == "huber":
        per_tok = F.smooth_l1_loss(vp, vt, reduction="none", beta=huber_beta).mean(dim=-1)
    elif loss_type == "x0_huber":
        # Pseudo-Huber in clean x0_hat space: x0_hat = x_t - t * v_pred, supports scalar (B,) or per-token (B, L) t
        t_2d = t.float() if t.ndim == 2 else t.float().view(B, 1).expand(B, L)
        x0_hat = x_t.float() - t_2d.unsqueeze(-1) * vp
        w_t = (1.0 / (t_2d + 0.25)).clamp(max=2.5)
        per_tok = F.smooth_l1_loss(x0_hat, x0.float(), reduction="none", beta=huber_beta).mean(dim=-1) * w_t
    elif loss_type == "min_snr":
        # Rectified flow SNR = ((1 - t) / t)^2; cap weight with min_snr_gamma (scalar or per-token t)
        t_2d = (t.float() if t.ndim == 2 else t.float().view(B, 1).expand(B, L)).clamp(1e-3, 1.0 - 1e-3)
        snr = ((1.0 - t_2d) / t_2d).pow(2)
        w = (torch.minimum(snr, torch.full_like(snr, snr_gamma)) / snr.clamp_min(1e-4)).clamp(0.25, 2.0)
        w = w / w.mean().clamp_min(1e-4)
        per_tok = (vp - vt).pow(2).mean(dim=-1) * w
    else:
        raise ValueError(f"Unknown loss_type={loss_type}")

    if vocal_frame_weight != 1.0 and lyr_ids is not None:
        # Token is vocal-active if any of its 4 sub-slots has an actual char (not 0=blank, not null_id)
        l_tok = lyr_ids.view(B, L, lyric_subsample)
        is_voc = ((l_tok > 0) & (l_tok != lyric_null_id)).any(dim=-1).float()
        w_tok = 1.0 + (vocal_frame_weight - 1.0) * is_voc
        return (per_tok * w_tok).sum() / w_tok.sum().clamp_min(1.0)

    return per_tok.mean()


def compute_dispersive_loss(h_mid: torch.Tensor, tau: float = 0.5) -> torch.Tensor:
    """Dispersive Loss (Wang & He, 2025) on batch-pooled mid-layer hidden states.

    Repels representations of distinct tracks in the minibatch without needing negative pairs
    or any external pretrained model: L_disp = log(mean_{i != j} exp(-||z_i - z_j||^2 / tau)).
    """
    B = h_mid.shape[0]
    if B < 2:
        return h_mid.new_zeros((), dtype=torch.float32)
    # Pool across time & L2-normalize so distances live on the unit hypersphere in [0, 4]
    z = F.normalize(h_mid.float().mean(dim=1), dim=-1)
    sq_dist = torch.cdist(z, z, p=2).pow(2)
    mask = ~torch.eye(B, dtype=torch.bool, device=z.device)
    logits = -sq_dist[mask] / max(tau, 1e-3)
    return torch.logsumexp(logits, dim=0) - math.log(float(B * (B - 1)))


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Repeatable small-scale Music DiT benchmark runner.")
    ap.add_argument("--name", type=str, required=True, help="Experiment name -> runs/bench/<name>/")
    ap.add_argument("--budget", choices=list(BUDGET_PRESETS.keys()), default="fast")
    ap.add_argument("--corpus-dir", type=Path, default=Path("/home/daniel/Projects/codec_bench/runs/corpus_17k"))
    ap.add_argument("--bench-root", type=Path, default=Path("/home/daniel/Projects/codec_bench/runs/bench"))
    ap.add_argument("--suite-path", type=Path, default=Path("/home/daniel/Projects/codec_bench/dit_bench/eval_suite.json"))

    # Overrides (None = inherit from --budget)
    ap.add_argument("--size", choices=list(MODEL_PRESETS.keys()), default=None)
    ap.add_argument("--win-tokens", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--grad-accum", type=int, default=None)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--warmup-steps", type=int, default=None)
    ap.add_argument("--eval-every", type=int, default=None)
    ap.add_argument("--log-every", type=int, default=None)

    # Experiment knobs
    ap.add_argument("--data-frac", type=float, default=1.0, help="Artist-stratified fraction of train set (0 < f <= 1)")
    ap.add_argument("--gold-only", action="store_true")
    ap.add_argument("--loss-type", choices=["mse", "huber", "x0_huber", "min_snr"], default="mse")
    ap.add_argument("--huber-beta", type=float, default=0.5)
    ap.add_argument("--snr-gamma", type=float, default=5.0)
    ap.add_argument("--dispersive-weight", type=float, default=0.0, help="Weight for Dispersive Loss (>0 enables)")
    ap.add_argument("--dispersive-layer", type=int, default=0, help="1-indexed DiT layer for dispersive loss (0=n_layers//2)")
    ap.add_argument("--dispersive-tau", type=float, default=0.5)
    ap.add_argument("--vocal-frame-weight", type=float, default=1.0, help="Loss multiplier on active lyric tokens")
    ap.add_argument("--drop-vocal-style", type=float, default=-1.0, help="Decoupled dropout for vocal_pca32 (-1=coupled to drop-style, 1.0=always off)")
    ap.add_argument("--use-vocal-dsp", action="store_true", help="Inject 11-D continuous vocal pitch/gender/timbre DSP into AdaLN (CFG-guided)")
    ap.add_argument("--drop-vocal-dsp", type=float, default=0.25, help="Independent dropout for vocal_dsp AdaLN head")
    ap.add_argument("--t5-variant", type=str, default="default", help="Prompt T5 cache variant (`default` or `voctags`)")

    # Architecture & schedule knobs
    ap.add_argument("--causal-block", action="store_true", help="Enable Two-Stream Semi-AR Causal Macro-Block Flow-DiT mode")
    ap.add_argument("--tok-per-blk", type=int, default=64, help="Tokens per causal macro-block @ 12.5 Hz (64=5.12s, 32=2.56s)")
    ap.add_argument("--collar", type=int, default=4, help="Overlap-blend collar tokens at inference (4=320ms, 0=none)")
    ap.add_argument("--hist-noise-max", type=float, default=0.08, help="Max anti-drift noise jitter on clean history blocks")
    ap.add_argument("--hist-noise-prob", type=float, default=0.50, help="Probability each history block receives mild noise jitter")
    ap.add_argument("--drop-hist", type=float, default=0.08, help="Fraction of batch items dropping audio history in causal mode")
    ap.add_argument("--rope-base", type=float, default=10000.0)
    ap.add_argument("--cross-attn-every", type=int, default=2)
    ap.add_argument("--no-lmmse-skip", action="store_true")
    ap.add_argument("--no-style-emb", action="store_true")
    ap.add_argument("--no-sections", action="store_true")
    ap.add_argument("--no-lyrics", action="store_true")
    ap.add_argument("--no-pos-cue", action="store_true")
    ap.add_argument("--no-beat-phase", action="store_true")
    ap.add_argument("--lr", type=float, default=None, help="Peak LR (default inherits from --budget: 3e-4 scratch / 1.2e-4 warm)")
    ap.add_argument("--min-lr", type=float, default=1e-5)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--ema-decay", type=float, default=None, help="EMA decay (default inherits from --budget: 0.999 scratch / 0.997 warm)")
    ap.add_argument("--no-ema-warmup", action="store_true")
    ap.add_argument("--t-mean", type=float, default=-0.35)
    ap.add_argument("--t-std", type=float, default=1.1)
    ap.add_argument("--t-uniform-frac", type=float, default=0.50)
    ap.add_argument("--drop-style", type=float, default=0.50)
    ap.add_argument("--seed", type=int, default=42)

    # Warm-start / eval options
    ap.add_argument("--init-from", type=Path, default=None, help="Optional warm-start checkpoint (loads EMA weights)")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--skip-hdemucs", action="store_true")
    ap.add_argument("--sample-cfg", type=float, default=3.2)
    ap.add_argument("--sample-cfg-detail", type=float, default=1.6)
    ap.add_argument("--sample-cfg-rescale", type=float, default=0.35)
    ap.add_argument("--sample-t-shift", type=float, default=2.5)
    ap.add_argument("--sample-churn", type=float, default=None, help="SDE churn sigma (default: 0.0 for --causal-block, 0.6 for bidirectional)")
    ap.add_argument("--sample-steps", type=int, default=50)
    ap.add_argument("--save-every", type=int, default=10000, help="Atomic latest.pt checkpoint interval during training")
    ap.add_argument("--keep-vocal-style-eval", action="store_true")
    ap.add_argument("--notes", type=str, default="", help="Free-text note recorded in scorecard.json")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    bp = BUDGET_PRESETS[args.budget]
    size = args.size or bp["size"]
    win_tokens = args.win_tokens or bp["win_tokens"]
    batch_size = args.batch_size or bp["batch_size"]
    grad_accum = args.grad_accum or bp["grad_accum"]
    # Auto-guard VRAM for Two-Stream (2*L tokens) on base/medium at win>=512 while keeping exact effective batch size!
    if args.causal_block and size in ("base", "medium") and win_tokens >= 512 and args.batch_size is None and args.grad_accum is None:
        batch_size = max(1, batch_size // 2)
        grad_accum = grad_accum * 2
    steps = args.steps or bp["steps"]
    warmup_steps = args.warmup_steps if args.warmup_steps is not None else bp["warmup_steps"]
    eval_every = args.eval_every if args.eval_every is not None else bp["eval_every"]
    log_every = args.log_every if args.log_every is not None else bp["log_every"]
    lr_peak = args.lr if args.lr is not None else bp["lr"]
    ema_decay = args.ema_decay if args.ema_decay is not None else bp["ema_decay"]
    no_ema_warmup = bool(args.no_ema_warmup or bp.get("no_ema_warmup", False))
    sample_churn = args.sample_churn if args.sample_churn is not None else (0.0 if args.causal_block else 0.6)
    init_from = args.init_from if args.init_from is not None else (Path(bp["init_from"]) if bp.get("init_from") else None)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda"
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    # Strict deterministic seeding (ZERO random run_salt!) so Experiment A vs B see identical crops!
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    rng = np.random.default_rng(args.seed)

    corpus_dir = args.corpus_dir.resolve()
    vae_dir = corpus_dir / "vae_latents_acestep15"
    cond_dir = corpus_dir / "cond_cache_v2"
    run_dir = (args.bench_root / args.name).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    suite = json.loads(args.suite_path.read_text(encoding="utf-8"))

    cache = CorpusCacheV2(vae_dir, cond_dir, t5_variant=args.t5_variant)
    win_frames = win_tokens * PATCH_FRAMES
    train_idx_full = cache.eligible_indices("train", min_frames=win_frames, gold_only=args.gold_only)
    train_idx = subsample_train_by_artist(cache, cond_dir, train_idx_full, args.data_frac, seed=args.seed)
    val_idx = cache.eligible_indices("val", min_frames=win_frames, gold_only=False)

    durs = np.sqrt(cache.n_frames[train_idx].astype(np.float64))
    probs = durs / durs.sum()

    preset = MODEL_PRESETS[size]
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
        use_vocal_dsp=args.use_vocal_dsp,
        rope_base=args.rope_base,
        cross_attn_every=args.cross_attn_every,
        causal_block=args.causal_block,
        tok_per_blk=args.tok_per_blk,
    )

    disp_layer = (args.dispersive_layer or (cfg.n_layers // 2)) if args.dispersive_weight > 0.0 else None

    raw_model = MusicDiTV2(cfg).to(device)
    ema_model = deepcopy(raw_model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    if init_from is not None and init_from.exists():
        ck = torch.load(init_from, map_location="cpu", weights_only=False)
        src_sd = ck.get("ema") or ck["model"]
        missing, unexpected = raw_model.load_state_dict(src_sd, strict=False)
        ema_model.load_state_dict(raw_model.state_dict())
        print(f"[bench] Warm-started from {init_from} (missing={len(missing)}, unexpected={len(unexpected)}, no_ema_warmup={no_ema_warmup}, ema={ema_decay}, lr={lr_peak:.1e})", flush=True)

    param_groups, n_dec, n_nodec = build_optimizer_param_groups(raw_model, args.weight_decay)
    opt = torch.optim.AdamW(param_groups, lr=lr_peak, betas=(0.9, 0.95), fused=(device.type == "cuda"))

    tot_m = (n_dec + n_nodec) / 1e6
    cb_str = f" | CAUSAL blk={args.tok_per_blk} ({args.tok_per_blk*0.08:.2f}s) collar={args.collar}" if args.causal_block else ""
    print(
        f"[bench:{args.name}] budget={args.budget} | {size} ({tot_m:.1f}M) | win={win_tokens} ({win_tokens*0.08:.2f}s){cb_str} | "
        f"steps={steps} bs={batch_size}x{grad_accum} | train={len(train_idx):,d}/{len(train_idx_full):,d} ({args.data_frac*100:.0f}%) | "
        f"loss={args.loss_type} disp={args.dispersive_weight}@{disp_layer} voc_w={args.vocal_frame_weight} drop_voc={args.drop_vocal_style} voc_dsp={args.use_vocal_dsp} t5={args.t5_variant}",
        flush=True,
    )

    exp_config = {
        "name": args.name,
        "budget": args.budget,
        "notes": args.notes,
        "size": size,
        "params_m": round(tot_m, 2),
        "win_tokens": win_tokens,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "steps": steps,
        "data_frac": args.data_frac,
        "n_train": int(len(train_idx)),
        "loss_type": args.loss_type,
        "dispersive_weight": args.dispersive_weight,
        "dispersive_layer": disp_layer,
        "dispersive_tau": args.dispersive_tau,
        "vocal_frame_weight": args.vocal_frame_weight,
        "drop_vocal_style": args.drop_vocal_style,
        "t5_variant": args.t5_variant,
        "model": cfg.to_dict(),
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
    }
    (run_dir / "config.json").write_text(json.dumps(exp_config, indent=2), encoding="utf-8")

    model: nn.Module = raw_model
    if not args.no_compile and device.type == "cuda":
        model = torch.compile(raw_model)

    def get_lr(step: int) -> float:
        if step < warmup_steps:
            return lr_peak * float(step + 1) / float(max(1, warmup_steps))
        prog = min(1.0, float(step - warmup_steps) / float(max(1, steps - warmup_steps)))
        return args.min_lr + 0.5 * (lr_peak - args.min_lr) * (1.0 + math.cos(math.pi * prog))

    def _next_train_batch() -> dict[str, torch.Tensor]:
        idx_b = rng.choice(train_idx, size=batch_size, replace=True, p=probs)
        batch = cache.fetch_batch(
            idx_b, win_tokens, rng,
            training=True, style_noise=0.20, lyric_jitter_slots=5,
            drop_uncond=0.05, drop_semantic_only=0.10, drop_tag=0.25,
            drop_style=args.drop_style, drop_music=0.25, drop_master=0.25,
            drop_pos=0.20, drop_beat=0.40, drop_sec=0.25, drop_lyr=0.25,
            drop_vocal_dsp=args.drop_vocal_dsp,
        )
        if args.drop_vocal_style >= 0.0:
            # Independently drop vocal_pca32 regardless of main_style_keep
            keep_v = torch.from_numpy(rng.random(batch_size) >= args.drop_vocal_style)
            new_vk = batch["vocal_style_keep"] & keep_v
            batch["vocal_style_keep"] = new_vk
            batch["vocal_style"] = batch["vocal_style"] * new_vk.unsqueeze(-1).float()
        return batch

    metrics_path = run_dir / "metrics.jsonl"
    metrics_path.write_text("", encoding="utf-8")
    t_wall0 = time.perf_counter()
    t_log = t_wall0
    loss_acc = 0.0
    disp_acc = 0.0
    steps_since = 0

    prefetcher = BatchPrefetcher(_next_train_batch, pin=(device.type == "cuda"), maxsize=3)
    try:
        for step in range(1, steps + 1):
            model.train()
            lr = get_lr(step - 1)
            for pg in opt.param_groups:
                pg["lr"] = lr

            opt.zero_grad(set_to_none=True)
            step_loss = 0.0
            step_disp = 0.0
            for _ in range(grad_accum):
                batch = prefetcher.next_batch()
                x0 = batch["x0"].to(device, non_blocking=True)
                cond_kw = {k: v.to(device, non_blocking=True) for k, v in batch.items() if k != "x0"}
                if args.causal_block:
                    tb = prepare_semiar_teacher_batch(
                        x0, args.tok_per_blk,
                        lambda n, dev: sample_timesteps_v2(
                            n, dev, t_mean=args.t_mean, t_std=args.t_std, uniform_frac=args.t_uniform_frac
                        ),
                        hist_noise_max=args.hist_noise_max,
                        hist_noise_prob=args.hist_noise_prob,
                        drop_hist_prob=args.drop_hist,
                    )
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        if disp_layer is not None:
                            v_pred, h_mid = model(
                                tb["x_both"], tb["t_both"],
                                return_hidden_layer=disp_layer,
                                self_attn_mask=tb["self_attn_mask"],
                                rope_pos=tb["rope_pos"],
                                frame_repeat=2,
                                **cond_kw,
                            )
                        else:
                            v_pred = model(
                                tb["x_both"], tb["t_both"],
                                self_attn_mask=tb["self_attn_mask"],
                                rope_pos=tb["rope_pos"],
                                frame_repeat=2,
                                **cond_kw,
                            )
                            h_mid = None
                    x_t_loss, t_loss, v_tgt = tb["x_noisy"], tb["t_noisy_tok"], tb["v_tgt"]
                else:
                    t = sample_timesteps_v2(
                        x0.shape[0], device,
                        t_mean=args.t_mean, t_std=args.t_std, uniform_frac=args.t_uniform_frac,
                    )
                    eps = torch.randn_like(x0)
                    t_col = t.view(-1, 1, 1)
                    x_t = (1.0 - t_col) * x0 + t_col * eps
                    v_tgt = eps - x0

                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        if disp_layer is not None:
                            v_pred, h_mid = model(x_t, t, return_hidden_layer=disp_layer, **cond_kw)
                        else:
                            v_pred = model(x_t, t, **cond_kw)
                            h_mid = None
                    x_t_loss, t_loss = x_t, t

                loss_flow = compute_flow_loss(
                    v_pred, v_tgt, x0, x_t_loss, t_loss,
                    loss_type=args.loss_type,
                    huber_beta=args.huber_beta,
                    snr_gamma=args.snr_gamma,
                    lyr_ids=cond_kw.get("lyr_ids"),
                    lyric_null_id=cache.lyric_null_id,
                    lyric_subsample=cache.lyric_subsample,
                    vocal_frame_weight=args.vocal_frame_weight,
                )
                loss = loss_flow
                if h_mid is not None and args.dispersive_weight > 0.0:
                    l_disp = compute_dispersive_loss(h_mid, tau=args.dispersive_tau)
                    loss = loss + args.dispersive_weight * l_disp
                    step_disp += float(l_disp.item()) / grad_accum
                (loss / grad_accum).backward()
                step_loss += float(loss_flow.item()) / grad_accum

            gnorm = float(torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0).item())
            opt.step()
            eff_ema = ema_decay if no_ema_warmup else min(ema_decay, (1.0 + step) / (10.0 + step))
            update_ema(ema_model, raw_model, eff_ema)

            loss_acc += step_loss
            disp_acc += step_disp
            steps_since += 1

            if step % log_every == 0 or step == steps:
                dt = max(time.perf_counter() - t_log, 1e-6)
                sps = steps_since / dt
                avg_l = loss_acc / steps_since
                avg_d = disp_acc / steps_since
                vram = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0
                disp_str = f" disp={avg_d:+.3f}" if disp_layer is not None else ""
                print(
                    f"[{args.name} {step:5d}/{steps}] loss={avg_l:.4f}{disp_str} | gnorm={gnorm:.2f} | "
                    f"lr={lr:.2e} | {sps:5.2f} it/s | VRAM={vram:4.1f}G",
                    flush=True,
                )
                with metrics_path.open("a", encoding="utf-8") as mf:
                    mf.write(json.dumps({"step": step, "train_loss": round(avg_l, 5), "disp_loss": round(avg_d, 4), "it_s": round(sps, 2)}) + "\n")
                loss_acc = 0.0
                disp_acc = 0.0
                steps_since = 0
                t_log = time.perf_counter()

            if eval_every > 0 and step < steps and (step % eval_every == 0):
                vr = evaluate_split_flow_mse(
                    ema_model, cache, val_idx, win_tokens, batch_size=16, device=device, use_bf16=use_bf16, n_tracks=128
                )
                print(
                    f"  [val {step:5d}] val_mse={vr['mean']:.5f} (LMMSE {vr['lmmse_gain_pct']:+.2f}%) | "
                    f"t15={vr['t15']:.4f} t35={vr['t35']:.4f} t65={vr['t65']:.4f} t85={vr['t85']:.4f}",
                    flush=True,
                )
                with metrics_path.open("a", encoding="utf-8") as mf:
                    mf.write(json.dumps({"step": step, "val_mse": vr["mean"], "val_t15": vr["t15"], "val_t85": vr["t85"], "val_lmmse_gain_pct": vr["lmmse_gain_pct"]}) + "\n")
                t_log = time.perf_counter()
            if args.save_every > 0 and step < steps and (step % args.save_every == 0):
                tmp_ck = run_dir / ".latest.pt.tmp"
                torch.save({"step": step, "cfg": cfg.to_dict(), "model": raw_model.state_dict(), "ema": ema_model.state_dict()}, tmp_ck)
                os.replace(tmp_ck, run_dir / "latest.pt")
                t_log = time.perf_counter()
    finally:
        prefetcher.close()

    train_wall_s = time.perf_counter() - t_wall0
    # Save compact final checkpoint (model + ema + cfg, no bloated optimizer state needed unless resuming)
    tmp_ck = run_dir / ".latest.pt.tmp"
    torch.save({"step": steps, "cfg": cfg.to_dict(), "model": raw_model.state_dict(), "ema": ema_model.state_dict()}, tmp_ck)
    os.replace(tmp_ck, run_dir / "latest.pt")

    # Free compiled training graph + AdamW states before scorecard rendering / HDEMUCS to prevent VRAM/cuDNN faults
    del model, raw_model, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print(f"\n[bench:{args.name}] Training done in {train_wall_s/60:.1f} min. Running 6-track scorecard (churn={sample_churn})...", flush=True)
    scorecard = run_full_scorecard(
        ema_model, cache, suite, run_dir,
        win_tokens=win_tokens, device=device, use_bf16=use_bf16,
        train_idx=train_idx, val_idx=val_idx,
        cfg_scale=args.sample_cfg, cfg_detail=args.sample_cfg_detail,
        cfg_rescale=args.sample_cfg_rescale, t_shift=args.sample_t_shift,
        churn_sigma=sample_churn, n_steps=args.sample_steps,
        collar=args.collar,
        keep_vocal_style=args.keep_vocal_style_eval,
        run_hdemucs=not args.skip_hdemucs,
        meta_extra={
            "name": args.name,
            "budget": args.budget,
            "size": size,
            "params_m": round(tot_m, 2),
            "steps": steps,
            "data_frac": args.data_frac,
            "loss_type": args.loss_type,
            "dispersive_weight": args.dispersive_weight,
            "vocal_frame_weight": args.vocal_frame_weight,
            "drop_vocal_style": args.drop_vocal_style,
            "use_vocal_dsp": args.use_vocal_dsp,
            "t5_variant": args.t5_variant,
            "sample_churn": sample_churn,
            "train_min": round(train_wall_s / 60.0, 2),
            "notes": args.notes,
        },
    )
    s = scorecard["summary"]
    print(
        f"[SCORECARD {args.name}] val_mse={s['val_mse']:.5f} (t15={s['val_t15']:.4f}, t85={s['val_t85']:.4f}, gap={s['gap_mean']:+.4f}) | "
        f"LUFS_err={s['lufs_err_db']:+.1f}dB Key={s['key_exact_pct']:.0f}%({s['key_related_pct']:.0f}%) | "
        f"VocDiv={s.get('vocal_timbre_div',0):.4f} F0_std={s.get('vocal_f0_spread_st',0):.2f}st VocKeyLock={s.get('vocal_key_lock_mean',0):.3f} VocRMS_err={s.get('vocal_rms_err',0):+.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
