"""Experiment #1: Multi-Seed Variance Benchmark + Hybrid Samplers + Zero-Retrain
Half-Stride Lookahead (5.12s -> 2.56s) & 0.32s Overlap Collar on Semi-AR Metal Models.

Zero retraining — evaluates the exact trained checkpoints:
  - b064 (semiar_064s/best.pt, S=8,  0.64s Causal)
  - b256 (semiar_256s/best.pt, S=32, 2.56s 1-2 bar)
  - b512 (semiar_512s/best.pt, S=64, 5.12s 4-bar hypermeasure)

Part A — 4-Seed Variance Benchmark (8 anchors x 4 seeds = 32 rollouts per config):
  - b064 / b256 / b512 x {hcfg150_sde25, hcfg150_ode}

Part B — Sampler Schedules & Zero-Retrain Boundary/Lookahead Tricks (8 anchors x 4 seeds):
  - b512_heun_ode         : 2nd-order Heun ODE (24 steps)
  - b512_ode_to_sde       : ODE [0, 0.60] -> SDE25 [0.60, 0.88] -> ODE (structure locked, HF air)
  - b512_sde_to_ode       : SDE25 [0.05, 0.45] -> ODE [0.45, 1.0] (punchy early, crisp late transients)
  - b512_stride256_ode    : 5.12s lookahead, commit crisp first 2.56s, slide by 2.56s (ODE)
  - b512_stride256_sde25  : 5.12s lookahead, commit crisp first 2.56s, slide by 2.56s (SDE25)
  - b512_stride256_sde2ode: 5.12s lookahead, commit crisp first 2.56s, slide by 2.56s (SDE->ODE)
  - b256_collar4_ode      : 2.56s block + 0.32s (4-tok) RePaint-release overlap collar (ODE)
  - b256_collar4_sde25    : 2.56s block + 0.32s (4-tok) RePaint-release overlap collar (SDE25)
  - b512_collar4_ode      : 5.12s block + 0.32s (4-tok) RePaint-release overlap collar (ODE)

Adds a time-resolved 1-8 kHz Transient / Pick-Attack Retention probe (early/mid/late
flux P95/P50 ratio + decay) to directly quantify pick-attack stability across 25.6 s.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import importlib.util
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

from diffusers import AutoencoderOobleck
import librosa
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metal_common import HOP, PATCH_DIM, PATCH_FRAMES, SR, VAE_DIM, build_token_rope, lmmse_velocity_skip

_sp_t = importlib.util.spec_from_file_location("train_semiar", Path(__file__).resolve().parent / "04_train_semiar_metal.py")
_ts = importlib.util.module_from_spec(_sp_t)
_sp_t.loader.exec_module(_ts)
SemiARMetalFlowDiT = _ts.SemiARMetalFlowDiT
MetalPool30s = _ts.MetalPool30s
CACHE_V2_DIR = _ts.CACHE_V2_DIR
RUNS_ROOT = _ts.RUNS_ROOT
WIN_TOKENS = _ts.WIN_TOKENS
WIN_FRAMES = _ts.WIN_FRAMES
PREFIX_EVAL_TOKENS = _ts.PREFIX_EVAL_TOKENS
REF_FRAMES = _ts.REF_FRAMES

_sp_ev3 = importlib.util.spec_from_file_location("eval_semiar", Path(__file__).resolve().parent / "05_eval_semiar_3way.py")
_ev3 = importlib.util.module_from_spec(_sp_ev3)
_sp_ev3.loader.exec_module(_ev3)
decode_ace = _ev3.decode_ace
measure_audio_metrics = _ev3.measure_audio_metrics
measure_blk_seam = _ev3.measure_blk_seam
measure_musicality_and_sustain = _ev3.measure_musicality_and_sustain
select_8_metal_anchors = _ev3.select_8_metal_anchors
PREFIX_SAMPLES = _ev3.PREFIX_SAMPLES

OUT_DIR = RUNS_ROOT / "eval_multiseed_samplers"
SEEDS = [42, 101, 202, 303]
HERO_SLUGS = {
    "01_alb_metallica_72seasons",
    "03_alb_megadeth_well_be_back",
    "04_alb_trivium_in_waves",
    "06_bnd_ghost",
}


def make_right_aligned_causal_mask(L_hist: int, S: int, device: torch.device, drop_hist: bool = False) -> torch.Tensor:
    """Block-causal mask for arbitrary clean history length L_hist + 1 target block of length S.

    Clean history is partitioned into S-token causal blocks aligned to the RIGHT edge (closest
    to the target block), so when L_hist % S == 0 this is bit-for-bit identical to make_infer_blk_mask.
    """
    L = L_hist + S
    if L_hist == 0:
        return torch.ones((1, 1, S, S), device=device, dtype=torch.bool)
    if drop_hist:
        m = torch.zeros((L, L), device=device, dtype=torch.bool)
        # Clean blocks still attend causally (unused output), target block attends only to itself
        idx_h = torch.arange(L_hist, device=device)
        blk_h = -((L_hist - 1 - idx_h) // S)
        m[:L_hist, :L_hist] = blk_h.unsqueeze(0) <= blk_h.unsqueeze(1)
        m[L_hist:, L_hist:] = True
        return m.unsqueeze(0).unsqueeze(0)
    idx_h = torch.arange(L_hist, device=device)
    blk_h = -((L_hist - 1 - idx_h) // S)
    blk_t = torch.full((S,), 1, device=device, dtype=blk_h.dtype)
    blk_all = torch.cat([blk_h, blk_t], dim=0)
    m = blk_all.unsqueeze(0) <= blk_all.unsqueeze(1)
    return m.unsqueeze(0).unsqueeze(0)


def forward_infer_arb_hist(
    model: SemiARMetalFlowDiT,
    x_hist_tok: torch.Tensor,  # (B, L_hist, D)
    x_cur_blk: torch.Tensor,   # (B, S, D)
    t_cur: torch.Tensor,       # (B,)
    z_ref: torch.Tensor,
    ref_mask: torch.Tensor,
    a_target: torch.Tensor,
    a_mask: torch.Tensor,
    pos_cue: torch.Tensor,
    pos_mask: torch.Tensor,
    drop_hist: bool = False,
    ref_ctx: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact SemiARMetalFlowDiT inference supporting arbitrary clean history length L_hist."""
    B, L_hist, D = x_hist_tok.shape
    S = x_cur_blk.shape[1]
    assert S == model.tok_per_blk
    device = x_cur_blk.device
    if ref_ctx is None:
        ref_ctx = model.encode_ref(z_ref, ref_mask)

    if drop_hist or L_hist == 0:
        # Fast path: identical to dropping history in forward_infer (only S target tokens!)
        x_in = x_cur_blk
        L = S
        t_tok = t_cur.view(B, 1).expand(B, S)
        attn_mask = torch.ones((1, 1, S, S), device=device, dtype=torch.bool)
        pos = torch.arange(S, device=device)
    else:
        x_in = torch.cat([x_hist_tok, x_cur_blk], dim=1)
        L = L_hist + S
        t_tok = torch.cat(
            [torch.ones((B, L_hist), device=device, dtype=t_cur.dtype), t_cur.view(B, 1).expand(B, S)],
            dim=1,
        )
        attn_mask = make_right_aligned_causal_mask(L_hist, S, device, drop_hist=False)
        pos = torch.arange(L, device=device)

    h = model.in_proj(x_in)
    t_e = model.t_embed(t_tok)  # (B, L, d_model)

    a_e = model.a_embed(a_target)
    am = a_mask.view(B, 1).to(a_e.dtype)
    a_c = am * a_e + (1.0 - am) * model.null_a.to(a_e.dtype)

    p_e = model.pos_embed(pos_cue)
    pm = pos_mask.view(B, 1).to(p_e.dtype)
    p_c = pm * p_e + (1.0 - pm) * model.null_pos.to(p_e.dtype)

    cond = t_e + (a_c + p_c).unsqueeze(1)
    cos, sin = build_token_rope(pos, model.head_dim)
    for blk in model.blocks:
        h = blk(h, cond, cos, sin, attn_mask, ref_ctx=ref_ctx)

    h_cur = h[:, -S:]
    cond_cur = cond[:, -S:]
    shift, scale = model.final_ada(cond_cur).chunk(2, dim=-1)
    h_cur = model.final_norm(h_cur) * (1.0 + scale) + shift
    delta = model.out_proj(h_cur)  # (B, S, D)
    if model.use_lmmse_skip:
        skip = lmmse_velocity_skip(x_cur_blk.unsqueeze(1), t_cur.view(B, 1)).squeeze(1).to(delta.dtype)
        return skip + delta
    return delta


@torch.no_grad()
def verify_arb_hist_exactness(model: SemiARMetalFlowDiT, device: torch.device) -> None:
    """Verify forward_infer_arb_hist matches model.forward_infer to 0.00e+00 when L_hist % S == 0."""
    B, S = 2, model.tok_per_blk
    H = 2
    x_seq = torch.randn((B, H + 1, S, PATCH_DIM), device=device)
    t_blk = torch.tensor([[1.0, 1.0, 0.43], [1.0, 1.0, 0.77]], device=device)
    z_ref = torch.randn((B, 6, 8, PATCH_DIM), device=device)
    ones = torch.ones(B, device=device)
    a_t = torch.randn((B, 9), device=device)
    p_c = torch.tensor([[0.5, 1.0], [0.3, 0.8]], device=device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        v1 = model.forward_infer(x_seq, t_blk, z_ref, ones, a_t, ones, p_c, ones, drop_hist=False)[:, -1].float()
        v2 = forward_infer_arb_hist(
            model,
            x_seq[:, :H].reshape(B, H * S, PATCH_DIM),
            x_seq[:, H],
            t_blk[:, -1],
            z_ref, ones, a_t, ones, p_c, ones, drop_hist=False,
        ).float()
        v1_u = model.forward_infer(x_seq[:, -1:], t_blk[:, -1:], z_ref, torch.zeros_like(ones), a_t, torch.zeros_like(ones), p_c, torch.zeros_like(ones), drop_hist=True)[:, -1].float()
        v2_u = forward_infer_arb_hist(
            model,
            x_seq[:, :H].reshape(B, H * S, PATCH_DIM),
            x_seq[:, H],
            t_blk[:, -1],
            z_ref, torch.zeros_like(ones), a_t, torch.zeros_like(ones), p_c, torch.zeros_like(ones), drop_hist=True,
        ).float()
    diff_c = (v1 - v2).abs().max().item()
    diff_u = (v1_u - v2_u).abs().max().item()
    assert diff_c < 1e-4 and diff_u < 1e-4, f"Exactness mismatch: diff_c={diff_c}, diff_u={diff_u}"
    print(f"  [unit-test] S={S} forward_infer_arb_hist exactness: cond={diff_c:.2e}, drop={diff_u:.2e} OK")


@torch.no_grad()
def sample_semiar_flex(
    model: SemiARMetalFlowDiT,
    z_prefix_tok: torch.Tensor,   # (B, L_pref, D)
    n_total_toks: int,
    z_ref: torch.Tensor,
    ref_mask: torch.Tensor,
    a_target: torch.Tensor,
    a_mask: torch.Tensor,
    pos_cue: torch.Tensor,
    pos_mask: torch.Tensor,
    *,
    steps: int = 32,
    cfg_scale: float = 1.50,
    cfg_drop_hist: bool = True,
    sde_eta: float = 0.0,
    sde_t_min: float = 0.05,
    sde_t_max: float = 0.88,
    solver: str = "euler",         # "euler" | "heun"
    commit_toks: int | None = None,  # None -> S (full block); e.g. 32 for half-stride b512
    collar_toks: int = 0,          # 0 -> hard cut; e.g. 4 (0.32s) RePaint-release overlap collar
    collar_release_t: float = 0.65,
    seed: int = 42,
) -> torch.Tensor:
    """Flexible Semi-AR sampler supporting hybrid ODE/SDE, Heun 2nd-order, half-stride lookahead, and overlap collars."""
    device = z_ref.device
    dev_type = device.type
    B = z_ref.shape[0]
    S = model.tok_per_blk
    stride = S if commit_toks is None else commit_toks
    assert 0 < stride <= S
    assert 0 <= collar_toks < stride
    gen = torch.Generator(device=device).manual_seed(seed)

    with torch.amp.autocast(dev_type, enabled=(dev_type == "cuda"), dtype=torch.bfloat16):
        ref_ctx_c = model.encode_ref(z_ref, ref_mask)
        ref_ctx_u = model.encode_ref(z_ref, torch.zeros_like(ref_mask))

    z_gen = z_prefix_tok.clone().float()  # (B, L_cur, D)
    ts = torch.linspace(0.0, 1.0, steps + 1, device=device)
    zeros = torch.zeros_like(ref_mask)
    max_hist_toks = WIN_TOKENS - S

    if collar_toks > 0:
        # Linear ramp across collar: strongest on oldest overlap token, tapering to edge
        w_collar = torch.linspace(1.0, 0.25, collar_toks, device=device, dtype=torch.float32).view(1, collar_toks, 1)
    else:
        w_collar = None

    def eval_v(hist_tok: torch.Tensor, x_cur: torch.Tensor, t_val: float) -> torch.Tensor:
        t_cur = torch.full((B,), t_val, device=device, dtype=torch.float32)
        with torch.amp.autocast(dev_type, enabled=(dev_type == "cuda"), dtype=torch.bfloat16):
            v_c = forward_infer_arb_hist(
                model, hist_tok, x_cur, t_cur, z_ref, ref_mask, a_target, a_mask, pos_cue, pos_mask,
                drop_hist=False, ref_ctx=ref_ctx_c,
            ).float()
            if cfg_scale > 1.0 + 1e-5:
                v_u = forward_infer_arb_hist(
                    model, hist_tok, x_cur, t_cur, z_ref, zeros, a_target, zeros, pos_cue, zeros,
                    drop_hist=cfg_drop_hist, ref_ctx=ref_ctx_u,
                ).float()
                return v_u + cfg_scale * (v_c - v_u)
            return v_c

    while z_gen.shape[1] < n_total_toks:
        if collar_toks > 0 and z_gen.shape[1] >= collar_toks:
            z_collar = z_gen[:, -collar_toks:].clone()
            hist_src = z_gen[:, :-collar_toks]
        else:
            z_collar = None
            hist_src = z_gen

        hist_tok = hist_src[:, -max_hist_toks:] if hist_src.shape[1] > max_hist_toks else hist_src
        x = torch.randn((B, S, PATCH_DIM), generator=gen, device=device, dtype=torch.float32)
        eps_collar = x[:, :collar_toks].clone() if z_collar is not None else None

        for si in range(steps):
            t0, t1 = float(ts[si]), float(ts[si + 1])
            dt = t1 - t0
            v0 = eval_v(hist_tok, x, t0)

            use_sde = (sde_eta > 0.0) and (sde_t_min <= t0 <= sde_t_max)
            if use_sde:
                eps_hat = x - t0 * v0
                drift = v0 - (sde_eta ** 2) * eps_hat
                noise = torch.randn(x.shape, generator=gen, device=device, dtype=torch.float32)
                x = x + drift * dt + sde_eta * math.sqrt(2.0 * max(1.0 - t0, 1e-4) * dt) * noise
            elif solver == "heun" and si < steps - 1:
                x_pred = x + v0 * dt
                v1 = eval_v(hist_tok, x_pred, t1)
                x = x + 0.5 * (v0 + v1) * dt
            else:
                x = x + v0 * dt

            if z_collar is not None and t1 < collar_release_t:
                x_known = (1.0 - t1) * eps_collar + t1 * z_collar
                x[:, :collar_toks] = w_collar * x_known + (1.0 - w_collar) * x[:, :collar_toks]

        if z_collar is not None:
            # Replace the collar tail with refined seam tokens, then append new non-overlap tokens
            take = min(stride, collar_toks + (n_total_toks - z_gen.shape[1]))
            z_gen = torch.cat([z_gen[:, :-collar_toks], x[:, :take]], dim=1)
        else:
            need = min(stride, n_total_toks - z_gen.shape[1])
            z_gen = torch.cat([z_gen, x[:, :need]], dim=1)

    return z_gen[:, :n_total_toks]


def measure_transient_retention(wav_cont_2xT: np.ndarray, sr: int = SR) -> dict[str, float]:
    """Time-resolved 1-8 kHz pick-attack / drum-snap sharpness across early/mid/late continuation.

    Measures P95/P50 positive spectral flux in 1-8 kHz (sharp transient peaks above distortion bed)
    across 3 temporal thirds of the 25.6 s continuation:
      - early: 0.0 - 6.4 s  (5.12 - 11.52 s song time — covers pick-attack retention right after cutover!)
      - mid:   6.4 - 14.4 s (11.52 - 19.52 s)
      - late: 14.4 - 25.6 s (19.52 - 30.72 s)
    """
    m = 0.5 * (wav_cont_2xT[0].astype(np.float64) + wav_cont_2xT[1].astype(np.float64))
    n_fft, hop = 1024, 256  # 21.3 ms window, 5.3 ms hop -> sharp transient resolution
    S = np.abs(librosa.stft(m, n_fft=n_fft, hop_length=hop))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    band = (freqs >= 1000.0) & (freqs <= 8000.0)
    Sb = np.log1p(10.0 * S[band])
    flux = np.maximum(0.0, np.diff(Sb, axis=1)).mean(axis=0)
    fps = sr / float(hop)

    def sharp(t0_s: float, t1_s: float) -> float:
        i0 = max(0, int(t0_s * fps))
        i1 = min(len(flux), int(t1_s * fps))
        seg = flux[i0:i1]
        if len(seg) < 10:
            return 1.0
        p50 = float(np.percentile(seg, 50)) + 1e-6
        p95 = float(np.percentile(seg, 95))
        return float(p95 / p50)

    e = sharp(0.0, 6.4)
    md = sharp(6.4, 14.4)
    lt = sharp(14.4, 25.6)
    return {
        "atk_early": e,
        "atk_mid": md,
        "atk_late": lt,
        "atk_mean": float(np.mean([e, md, lt])),
        "atk_decay": float(lt - e),
    }


def _eval_one_audio(args: tuple[np.ndarray, str, str, int, str | None, str, int]) -> dict[str, Any]:
    wav, slug, stratum, seam_blk_samples, save_dir_str, save_prefix, seed = args
    if save_dir_str is not None and slug in HERO_SLUGS:
        save_dir = Path(save_dir_str)
        save_dir.mkdir(parents=True, exist_ok=True)
        sf.write(save_dir / f"{slug}__{save_prefix}_s{seed}.wav", wav.T, SR, subtype="PCM_16")
    cont = wav[:, PREFIX_SAMPLES:]
    m = measure_audio_metrics(cont, sr=SR)
    m["chnk_j"] = measure_blk_seam(cont, seam_blk_samples, sr=SR)
    m["seam_256"] = measure_blk_seam(cont, int(2.56 * SR), sr=SR)
    m["seam_512"] = measure_blk_seam(cont, int(5.12 * SR), sr=SR)
    m.update(measure_musicality_and_sustain(cont, sr=SR))
    m.update(measure_transient_retention(cont, sr=SR))
    m["slug"] = slug
    m["stratum"] = stratum
    m["seed"] = seed
    return m


def eval_batch_audio(
    wavs_2xT: list[np.ndarray],
    slugs: list[str],
    strata: list[str],
    seam_blk_samples: int,
    save_dir: Path | None = None,
    save_prefix: str = "",
    seed: int = 42,
    pool: ProcessPoolExecutor | None = None,
) -> list[dict[str, Any]]:
    save_dir_str = str(save_dir) if save_dir is not None else None
    jobs = [(w, sl, st, seam_blk_samples, save_dir_str, save_prefix, seed) for w, sl, st in zip(wavs_2xT, slugs, strata)]
    if pool is not None:
        return list(pool.map(_eval_one_audio, jobs))
    return [_eval_one_audio(j) for j in jobs]


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    keys = [
        "sm_tail", "bloom", "mod_air", "c_pres", "val_wid", "sm_noise", "anti_pct",
        "chnk_j", "seam_256", "seam_512", "tonality", "pulse_ac", "end_drop_db",
        "atk_early", "atk_mid", "atk_late", "atk_mean", "atk_decay",
    ]
    med = {k: float(np.median([r[k] for r in rows])) for k in keys}
    # Also compute IQR / std across seeds for key stability metrics
    iqr = {
        k: float(np.percentile([r[k] for r in rows], 75) - np.percentile([r[k] for r in rows], 25))
        for k in ["chnk_j", "tonality", "pulse_ac", "end_drop_db", "atk_early", "atk_late", "seam_256"]
    }
    p90_seam = float(np.percentile([r["chnk_j"] for r in rows], 90))
    # Per-track median across seeds
    per_track = {}
    for slug in sorted({r["slug"] for r in rows}):
        sub = [r for r in rows if r["slug"] == slug]
        per_track[slug] = {
            "tonality_med": float(np.median([r["tonality"] for r in sub])),
            "pulse_med": float(np.median([r["pulse_ac"] for r in sub])),
            "seam_med": float(np.median([r["chnk_j"] for r in sub])),
            "seam_max": float(np.max([r["chnk_j"] for r in sub])),
            "seam256_med": float(np.median([r["seam_256"] for r in sub])),
            "end_med": float(np.median([r["end_drop_db"] for r in sub])),
            "end_min": float(np.min([r["end_drop_db"] for r in sub])),
            "atk_early_med": float(np.median([r["atk_early"] for r in sub])),
            "atk_mid_med": float(np.median([r["atk_mid"] for r in sub])),
            "atk_late_med": float(np.median([r["atk_late"] for r in sub])),
            "atk_decay_med": float(np.median([r["atk_decay"] for r in sub])),
        }
    return {"median": med, "iqr": iqr, "p90_seam": p90_seam, "per_track": per_track, "n_samples": len(rows)}


def plot_summary(results: dict[str, Any], out_png: Path) -> None:
    plt.rcParams.update({
        "font.size": 9.5, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.grid": True, "grid.alpha": 0.28, "axes.spines.top": False, "axes.spines.right": False,
    })
    fig, axes = plt.subplots(2, 2, figsize=(17.5, 11.0), dpi=160)
    gt = results["oracle_gt"]["median"]

    # Panel 1: 4-Seed Core Comparison (b064 vs b256 vs b512, SDE vs ODE) — Seam P90, Pulse, AtkMean, EndΔ
    ax = axes[0, 0]
    core_keys = [
        ("b064_sde25", "0.64s SDE", "#d95f02"),
        ("b064_ode", "0.64s ODE", "#fdae6b"),
        ("b256_sde25", "2.56s SDE", "#1b9e77"),
        ("b256_ode", "2.56s ODE", "#66c2a5"),
        ("b512_sde25", "5.12s SDE", "#1f77b4"),
        ("b512_ode", "5.12s ODE", "#6baed6"),
    ]
    x = np.arange(len(core_keys))
    atk_e = [results["configs"][k]["median"]["atk_early"] for k, _, _ in core_keys]
    atk_l = [results["configs"][k]["median"]["atk_late"] for k, _, _ in core_keys]
    w = 0.34
    ax.bar(x - w / 2, atk_e, width=w, color=[c for _, _, c in core_keys], edgecolor="#222", lw=0.6, label="Early Attack (5–11.5s)")
    ax.bar(x + w / 2, atk_l, width=w, color=[c for _, _, c in core_keys], alpha=0.52, hatch="//", edgecolor="#222", lw=0.6, label="Late Attack (19.5–30.7s)")
    ax.axhline(gt["atk_early"], color="#222", ls="--", lw=1.3, label=f"GT Early ({gt['atk_early']:.2f})")
    ax.axhline(gt["atk_late"], color="#777", ls=":", lw=1.3, label=f"GT Late ({gt['atk_late']:.2f})")
    ax.set_xticks(x); ax.set_xticklabels([lbl for _, lbl, _ in core_keys], rotation=18, ha="right")
    ax.set_ylabel("1–8 kHz Flux P95/P50 Sharpness")
    ax.set_title("1. 4-Seed Pick-Attack / Transient Retention (32 Rollouts Each)")
    ax.legend(fontsize=8.0, ncol=2, loc="lower right")

    # Panel 2: Megadeth Solo Time-Resolved Attack Trajectory (Early -> Mid -> Late, 4-seed median)
    ax = axes[0, 1]
    mega_cfgs = [
        ("b064_sde25", "0.64s SDE", "#d95f02", "s--"),
        ("b256_sde25", "2.56s SDE", "#1b9e77", "o-"),
        ("b512_sde25", "5.12s SDE", "#1f77b4", "^--"),
        ("b512_ode", "5.12s ODE", "#6baed6", "^-"),
        ("b512_stride256_ode", "5.12s→2.56s Stride ODE", "#984ea3", "D-"),
        ("b512_stride256_sde2ode", "5.12s→2.56s SDE→ODE", "#e7298a", "P-"),
        ("b256_collar4_ode", "2.56s + 0.32s Collar ODE", "#66a61e", "v-"),
    ]
    xs = [0, 1, 2]
    gt_m = results["oracle_gt"]["per_track"]["03_alb_megadeth_well_be_back"]
    ax.plot(xs, [gt_m["atk_early_med"], gt_m["atk_mid_med"], gt_m["atk_late_med"]], "k-o", lw=2.5, ms=7, label="Megadeth GT")
    for k, lbl, col, sty in mega_cfgs:
        if k in results["configs"]:
            pt = results["configs"][k]["per_track"]["03_alb_megadeth_well_be_back"]
            ax.plot(xs, [pt["atk_early_med"], pt["atk_mid_med"], pt["atk_late_med"]], sty, color=col, lw=2.0, ms=6, label=lbl)
    ax.set_xticks(xs); ax.set_xticklabels(["Early (5.1–11.5s)", "Mid (11.5–19.5s)", "Late (19.5–30.7s)"])
    ax.set_ylabel("1–8 kHz Flux P95/P50 Sharpness")
    ax.set_title("2. Megadeth Solo Pick-Attack Retention Across 25.6 s (4-Seed Median)")
    ax.legend(fontsize=7.8, loc="best", ncol=2)

    # Panel 3: All Part B Sampler & Boundary Tricks — Seam (Median + P90) & Ghost Max Seam
    ax = axes[1, 0]
    trick_keys = [
        ("b256_sde25", "b256\nSDE25"),
        ("b256_ode", "b256\nODE"),
        ("b256_collar4_sde25", "b256\nCollar4 SDE"),
        ("b256_collar4_ode", "b256\nCollar4 ODE"),
        ("b512_sde25", "b512\nSDE25"),
        ("b512_ode", "b512\nODE"),
        ("b512_heun_ode", "b512\nHeun"),
        ("b512_ode_to_sde", "b512\nODE→SDE"),
        ("b512_sde_to_ode", "b512\nSDE→ODE"),
        ("b512_stride256_ode", "b512→256\nODE"),
        ("b512_stride256_sde25", "b512→256\nSDE25"),
        ("b512_stride256_sde2ode", "b512→256\nSDE→ODE"),
        ("b512_collar4_ode", "b512\nCollar4 ODE"),
    ]
    xt = np.arange(len(trick_keys))
    med_s = [results["configs"][k]["median"]["chnk_j"] for k, _ in trick_keys]
    p90_s = [results["configs"][k]["p90_seam"] for k, _ in trick_keys]
    ax.bar(xt - 0.19, med_s, width=0.36, color="#1f77b4", edgecolor="#222", lw=0.5, label="Median Own-Boundary Seam")
    ax.bar(xt + 0.19, p90_s, width=0.36, color="#ff7f0e", alpha=0.82, edgecolor="#222", lw=0.5, label="P90 Tail Cliff (worst 10%)")
    ax.axhline(1.0, color="#222", ls="--", lw=1.1, label="Ideal Seam = 1.0")
    ax.set_xticks(xt); ax.set_xticklabels([l for _, l in trick_keys], rotation=28, ha="right", fontsize=8.0)
    ax.set_ylabel("Boundary Jump Ratio (closer to 1.0 = cleaner)")
    ax.set_title("3. Boundary Cliffs Across Samplers, Collars & Half-Stride (32 Rollouts)")
    ax.legend(fontsize=8.2, loc="upper right")

    # Panel 4: Speed vs Quality Frontier (AtkMean vs Seam P90, colored by Tonal, sized by Speed)
    ax = axes[1, 1]
    all_keys = [k for k in results["configs"].keys()]
    for k in all_keys:
        c = results["configs"][k]
        x_val = c["p90_seam"]
        y_val = c["median"]["atk_mean"]
        col = "#d95f02" if k.startswith("b064") else ("#1b9e77" if k.startswith("b256") else ("#984ea3" if "stride256" in k else "#1f77b4"))
        mk = "D" if "stride256" in k else ("v" if "collar4" in k else ("o" if "ode" in k and "sde" not in k else "s"))
        ax.scatter(x_val, y_val, s=95, color=col, marker=mk, edgecolor="#111", lw=0.8, zorder=4)
        ax.annotate(k.replace("b512_", "512_").replace("b256_", "256_").replace("b064_", "064_"),
                    (x_val, y_val), textcoords="offset points", xytext=(5, 4), fontsize=7.6)
    ax.axhline(gt["atk_mean"], color="#333", ls="--", lw=1.2, label=f"GT AtkMean ({gt['atk_mean']:.2f})")
    ax.axvline(1.5, color="#999", ls=":", lw=1.0, label="Clean P90 Seam (<1.5)")
    ax.set_xlabel("P90 Boundary Seam Cliff (lower = fewer cliffs)")
    ax.set_ylabel("Median 1–8 kHz Transient Sharpness (closer to GT = crisper)")
    ax.set_title("4. Overall Trade-Off Map: Transient Crispness vs. Tail Boundary Cliffs")
    ax.legend(fontsize=8.2, loc="lower right")

    fig.suptitle(
        "Experiment #1: 4-Seed Variance, Hybrid Samplers, Half-Stride Lookahead (5.12s→2.56s) & 0.32s Overlap Collars\n"
        "8 Metal Anchors × 4 Seeds = 32 Rollouts per Configuration (Zero Retraining, Exact Trained Checkpoints)",
        fontsize=12.5, fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def main() -> None:
    t_all = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Create and warm up CPU worker pool BEFORE any CUDA initialization so forked workers have zero CUDA state
    cpu_pool = ProcessPoolExecutor(max_workers=8)
    list(cpu_pool.map(int, ["1"] * 8))
    device = torch.device("cuda")

    stats = json.loads((CACHE_V2_DIR / "cache_stats.json").read_text())
    z_mean = np.array(stats["z_mean_ch"], dtype=np.float32)
    z_std = np.array(stats["z_std_ch"], dtype=np.float32)
    a_mean = np.array(stats["a_mean"], dtype=np.float32)
    a_std = np.array(stats["a_std"], dtype=np.float32)

    val_pool = MetalPool30s(CACHE_V2_DIR, "val", z_mean, z_std, a_mean, a_std, tok_per_blk=8, device=None)
    anchors = select_8_metal_anchors(val_pool.tracks)
    slugs = [s for s, _ in anchors]
    strata = [tr.get("val_stratum", "val_album") for _, tr in anchors]
    print(f"Selected {len(anchors)} anchors across {len(SEEDS)} seeds ({len(anchors)*len(SEEDS)} rollouts/config).", flush=True)

    # Exact same 0.35 window offset & conditioning masks as 05_eval_semiar_3way.py!
    z_gt_toks_l, z_ref_l, a_t_l, pos_l = [], [], [], []
    for _, tr in anchors:
        ti = tr["track_idx"]
        s0, nf = tr["start_idx"], tr["n_frames"]
        w_rel = max(0, int((nf - WIN_FRAMES) * 0.35))
        cands = val_pool.active_ref_starts[ti]
        far = cands[(cands + REF_FRAMES + 160 <= w_rel) | (cands >= w_rel + WIN_FRAMES + 160)]
        r_rel = int(far[len(far) // 2]) if len(far) > 0 else int(cands[-1])
        raw_w = val_pool.latents[s0 + w_rel : s0 + w_rel + WIN_FRAMES].astype(np.float32)
        zw = ((raw_w - z_mean[None, :]) / z_std[None, :]).reshape(WIN_TOKENS, PATCH_DIM)
        raw_r = val_pool.latents[s0 + r_rel : s0 + r_rel + REF_FRAMES].astype(np.float32)
        zr = ((raw_r - z_mean[None, :]) / z_std[None, :]).reshape(6, 8, PATCH_DIM)
        z_gt_toks_l.append(zw)
        z_ref_l.append(zr)
        a_t_l.append(val_pool.a_norm[ti])
        pos_l.append(np.array(MetalPool30s.compute_pos_cue(w_rel, nf), dtype=np.float32))

    z_gt_toks = torch.from_numpy(np.stack(z_gt_toks_l)).to(device)  # (8, 384, 128)
    z_pref_tok = z_gt_toks[:, :PREFIX_EVAL_TOKENS]                  # (8, 64, 128) = 5.12s
    z_ref = torch.from_numpy(np.stack(z_ref_l)).to(device)
    a_t = torch.from_numpy(np.stack(a_t_l)).to(device)
    pos_c = torch.from_numpy(np.stack(pos_l)).to(device)
    ones = torch.ones(len(anchors), device=device)
    zeros = torch.zeros(len(anchors), device=device)

    print("Loading ACE-Step 1.5 Oobleck VAE...", flush=True)
    vae = AutoencoderOobleck.from_pretrained("ACE-Music/Ace-Step1.5", subfolder="vae").to(device, dtype=torch.float32).eval()

    @torch.inference_mode()
    def decode_batch(z_toks_b: torch.Tensor) -> list[np.ndarray]:
        B_n = z_toks_b.shape[0]
        z_f = z_toks_b.float().cpu().reshape(B_n, -1, VAE_DIM).numpy()
        z_raw = z_f * z_std[None, None, :] + z_mean[None, None, :]
        out_wavs = []
        for i0 in range(0, B_n, 4):
            z_t = torch.from_numpy(z_raw[i0 : i0 + 4].transpose(0, 2, 1)).to(device, dtype=torch.float32)
            w = vae.decode(z_t, return_dict=True).sample.detach().cpu().float().numpy()
            for j in range(w.shape[0]):
                out_wavs.append(np.clip(w[j], -1.0, 1.0))
        return out_wavs

    # Decode GT oracle once
    gt_wavs = decode_batch(z_gt_toks)
    gt_rows = eval_batch_audio(gt_wavs, slugs, strata, int(2.56 * SR), save_dir=None, seed=0, pool=cpu_pool)
    results: dict[str, Any] = {
        "seeds": SEEDS,
        "anchors": slugs,
        "oracle_gt": summarize_rows(gt_rows),
        "configs": {},
    }
    print(f"GT Oracle median: AtkEarly={results['oracle_gt']['median']['atk_early']:.2f}, "
          f"AtkLate={results['oracle_gt']['median']['atk_late']:.2f}, "
          f"Tonal={results['oracle_gt']['median']['tonality']:.3f}, "
          f"Pulse={results['oracle_gt']['median']['pulse_ac']:.3f}")

    # Model specs & experiment plan
    plan: list[tuple[str, str, int, list[tuple[str, dict[str, Any], int]]]] = [
        ("b064", "semiar_064s", 8, [
            ("b064_sde25", dict(steps=32, cfg_scale=1.50, cfg_drop_hist=True, sde_eta=0.25, sde_t_min=0.05, sde_t_max=0.88, solver="euler"), int(0.64 * SR)),
            ("b064_ode",   dict(steps=32, cfg_scale=1.50, cfg_drop_hist=True, sde_eta=0.0,  solver="euler"), int(0.64 * SR)),
        ]),
        ("b256", "semiar_256s", 32, [
            ("b256_sde25",         dict(steps=32, cfg_scale=1.50, cfg_drop_hist=True, sde_eta=0.25, sde_t_min=0.05, sde_t_max=0.88, solver="euler"), int(2.56 * SR)),
            ("b256_ode",           dict(steps=32, cfg_scale=1.50, cfg_drop_hist=True, sde_eta=0.0,  solver="euler"), int(2.56 * SR)),
            ("b256_collar4_sde25", dict(steps=32, cfg_scale=1.50, cfg_drop_hist=True, sde_eta=0.25, sde_t_min=0.05, sde_t_max=0.88, solver="euler", collar_toks=4, collar_release_t=0.65), int(2.24 * SR)),
            ("b256_collar4_ode",   dict(steps=32, cfg_scale=1.50, cfg_drop_hist=True, sde_eta=0.0,  solver="euler", collar_toks=4, collar_release_t=0.65), int(2.24 * SR)),
        ]),
        ("b512", "semiar_512s", 64, [
            ("b512_sde25",             dict(steps=32, cfg_scale=1.50, cfg_drop_hist=True, sde_eta=0.25, sde_t_min=0.05, sde_t_max=0.88, solver="euler"), int(5.12 * SR)),
            ("b512_ode",               dict(steps=32, cfg_scale=1.50, cfg_drop_hist=True, sde_eta=0.0,  solver="euler"), int(5.12 * SR)),
            ("b512_heun_ode",          dict(steps=24, cfg_scale=1.50, cfg_drop_hist=True, sde_eta=0.0,  solver="heun"),  int(5.12 * SR)),
            ("b512_ode_to_sde",        dict(steps=32, cfg_scale=1.50, cfg_drop_hist=True, sde_eta=0.25, sde_t_min=0.60, sde_t_max=0.88, solver="euler"), int(5.12 * SR)),
            ("b512_sde_to_ode",        dict(steps=32, cfg_scale=1.50, cfg_drop_hist=True, sde_eta=0.25, sde_t_min=0.05, sde_t_max=0.45, solver="euler"), int(5.12 * SR)),
            ("b512_stride256_ode",     dict(steps=32, cfg_scale=1.50, cfg_drop_hist=True, sde_eta=0.0,  solver="euler", commit_toks=32), int(2.56 * SR)),
            ("b512_stride256_sde25",   dict(steps=32, cfg_scale=1.50, cfg_drop_hist=True, sde_eta=0.25, sde_t_min=0.05, sde_t_max=0.88, solver="euler", commit_toks=32), int(2.56 * SR)),
            ("b512_stride256_sde2ode", dict(steps=32, cfg_scale=1.50, cfg_drop_hist=True, sde_eta=0.25, sde_t_min=0.05, sde_t_max=0.45, solver="euler", commit_toks=32), int(2.56 * SR)),
            ("b512_collar4_ode",       dict(steps=32, cfg_scale=1.50, cfg_drop_hist=True, sde_eta=0.0,  solver="euler", collar_toks=4, collar_release_t=0.65), int(4.80 * SR)),
        ]),
    ]

    wav_root = OUT_DIR / "wavs"
    for mkey, rdir, S, cfgs in plan:
        print(f"\n=== Loading {mkey} ({rdir}, S={S}) ===", flush=True)
        ckpt = torch.load(RUNS_ROOT / rdir / "best.pt", map_location="cpu", weights_only=False)
        model = SemiARMetalFlowDiT(**ckpt["model_cfg"]).to(device).eval()
        model.load_state_dict(ckpt["ema_state_dict"], strict=True)
        verify_arb_hist_exactness(model, device)

        for cname, kwargs, seam_blk_s in cfgs:
            t0 = time.time()
            all_rows = []
            gen_times = []
            for seed in SEEDS:
                torch.cuda.synchronize()
                tg0 = time.time()
                z_out = sample_semiar_flex(
                    model, z_pref_tok, WIN_TOKENS, z_ref, zeros, a_t, ones, pos_c, ones,
                    seed=seed, **kwargs,
                )
                torch.cuda.synchronize()
                gen_times.append(time.time() - tg0)

                wavs = decode_batch(z_out)
                # Save WAVs for all 4 hero tracks across all 4 seeds!
                rows = eval_batch_audio(
                    wavs, slugs, strata, seam_blk_s,
                    save_dir=(wav_root / cname), save_prefix=cname, seed=seed, pool=cpu_pool,
                )
                all_rows.extend(rows)

            summ = summarize_rows(all_rows)
            summ["gen_time_s_mean"] = float(np.mean(gen_times))
            summ["seam_blk_s"] = round(seam_blk_s / float(SR), 2)
            results["configs"][cname] = summ
            md = summ["median"]
            pt_mega = summ["per_track"]["03_alb_megadeth_well_be_back"]
            pt_ghost = summ["per_track"]["06_bnd_ghost"]
            print(
                f"  {cname:24s} ({summ['gen_time_s_mean']:4.2f}s/8) | "
                f"Seam={md['chnk_j']:.2f} (P90={summ['p90_seam']:.2f}, GhMax={pt_ghost['seam_max']:.2f}) | "
                f"Atk E/L={md['atk_early']:.2f}/{md['atk_late']:.2f} (Mega E/M/L={pt_mega['atk_early_med']:.2f}/{pt_mega['atk_mid_med']:.2f}/{pt_mega['atk_late_med']:.2f}) | "
                f"Ton={md['tonality']:.3f} Pls={md['pulse_ac']:.3f} End={md['end_drop_db']:+.2f} "
                f"SMtl={md['sm_tail']:.1f} ValW={md['val_wid']:+.1f} Anti={md['anti_pct']:.1f}%"
            )

        del model
        torch.cuda.empty_cache()

    cpu_pool.shutdown(wait=True)
    (OUT_DIR / "multiseed_samplers_metrics.json").write_text(json.dumps(results, indent=2))
    plot_summary(results, OUT_DIR / "multiseed_samplers_comparison.png")
    print(f"\nDONE in {time.time() - t_all:.1f}s! Outputs -> {OUT_DIR}")


if __name__ == "__main__":
    main()
