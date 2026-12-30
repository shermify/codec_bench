"""Step 7c: Controlled 3-Way VAE Head-to-Head Evaluation (ACE-Step 1.5 VAE vs LeVo2-VAE vs SAME-L)
on the exact same 8 metal anchors, 2 seeds (42, 101), and top samplers (Heun 24-step ODE + Euler SDE25).

Exports:
  - Per-timestep dimensionless % Gain Below LMMSE (apples-to-apples across 128D vs 256D!)
  - Oracle GT reconstructions through all 3 VAEs (codec ceiling on the exact 8 metal anchors)
  - Full acoustic/stereo/seam/musicality/pick-attack metrics (JSON)
  - 4-panel head-to-head figure (vae_3way_comparison.png)
  - Matched WAV sets for direct A/B/C human & agent listening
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
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metal_common import A_DIM

_sp_t4 = importlib.util.spec_from_file_location("train_semiar", Path(__file__).resolve().parent / "04_train_semiar_metal.py")
_t4 = importlib.util.module_from_spec(_sp_t4); _sp_t4.loader.exec_module(_t4)
SemiARMetalFlowDiT = _t4.SemiARMetalFlowDiT
RUNS_ROOT = _t4.RUNS_ROOT

_sp_t7 = importlib.util.spec_from_file_location("train_vae", Path(__file__).resolve().parent / "07b_train_semiar_vae.py")
_t7 = importlib.util.module_from_spec(_sp_t7); _sp_t7.loader.exec_module(_t7)
GenericMetalPool = _t7.GenericMetalPool
VAE_SPECS = _t7.VAE_SPECS

_sp_ev3 = importlib.util.spec_from_file_location("eval_semiar", Path(__file__).resolve().parent / "05_eval_semiar_3way.py")
_ev3 = importlib.util.module_from_spec(_sp_ev3); _sp_ev3.loader.exec_module(_ev3)
measure_audio_metrics = _ev3.measure_audio_metrics
measure_blk_seam = _ev3.measure_blk_seam
measure_musicality_and_sustain = _ev3.measure_musicality_and_sustain
select_8_metal_anchors = _ev3.select_8_metal_anchors

_sp_ev6 = importlib.util.spec_from_file_location("eval_ms", Path(__file__).resolve().parent / "06_eval_multiseed_and_samplers.py")
_ev6 = importlib.util.module_from_spec(_sp_ev6); _sp_ev6.loader.exec_module(_ev6)
measure_transient_retention = _ev6.measure_transient_retention

OUT_DIR = RUNS_ROOT / "eval_vae_3way"
SEEDS = [42, 101]

ALL_SPECS: dict[str, dict[str, Any]] = {
    "ace": dict(
        label="ACE-Step 1.5 VAE (25Hz×64D)",
        short="ACE-Step",
        cache_dir=RUNS_ROOT / "cache_v2",
        run_name="semiar_512s",
        sr=48000,
        hop=1920,
        vae_dim=64,
        patch_frames=2,
        patch_dim=128,
        tok_per_blk=64,
        win_blks=6,
        ref_blks=6,
        ref_tok_per_blk=8,
        far_gap_frames=160,
    ),
    "levo2": dict(
        label="LeVo2-VAE (25Hz×64D)",
        short="LeVo2-VAE",
        **VAE_SPECS["levo2"],
    ),
    "samel": dict(
        label="SAME-L (10.8Hz×256D)",
        short="SAME-L",
        **VAE_SPECS["samel"],
    ),
}


@torch.no_grad()
def sample_semiar_blocks(
    model: SemiARMetalFlowDiT,
    z_prefix: torch.Tensor,  # (B, 1, S, D)
    win_blks: int,
    z_ref: torch.Tensor,
    ref_mask: torch.Tensor,
    a_target: torch.Tensor,
    a_mask: torch.Tensor,
    pos_cue: torch.Tensor,
    pos_mask: torch.Tensor,
    *,
    steps: int = 24,
    cfg_scale: float = 1.50,
    cfg_drop_hist: bool = True,
    sde_eta: float = 0.0,
    solver: str = "heun",
    seed: int = 42,
) -> torch.Tensor:
    device = z_prefix.device
    B, P_blk, S, D = z_prefix.shape
    gen = torch.Generator(device=device).manual_seed(seed)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        ref_ctx_c = model.encode_ref(z_ref, ref_mask)
        ref_ctx_u = model.encode_ref(z_ref, torch.zeros_like(ref_mask))

    z_gen = z_prefix.clone().float()
    ts = torch.linspace(0.0, 1.0, steps + 1, device=device)
    zeros = torch.zeros_like(ref_mask)

    def eval_v(hist: torch.Tensor, x_cur: torch.Tensor, t_val: float) -> torch.Tensor:
        H = hist.shape[1]
        t_cur = torch.full((B, 1), t_val, device=device, dtype=torch.float32)
        t_all = torch.cat([torch.ones((B, H), device=device), t_cur], dim=1) if H > 0 else t_cur
        x_all = torch.cat([hist, x_cur], dim=1) if H > 0 else x_cur
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            v_c = model.forward_infer(
                x_all, t_all, z_ref, ref_mask, a_target, a_mask, pos_cue, pos_mask,
                drop_hist=False, ref_ctx=ref_ctx_c,
            )[:, -1:].float()
            if cfg_scale > 1.0 + 1e-5:
                if cfg_drop_hist:
                    v_u = model.forward_infer(
                        x_cur, t_cur, z_ref, zeros, a_target, zeros, pos_cue, zeros,
                        drop_hist=True, ref_ctx=ref_ctx_u,
                    )[:, -1:].float()
                else:
                    v_u = model.forward_infer(
                        x_all, t_all, z_ref, zeros, a_target, zeros, pos_cue, zeros,
                        drop_hist=False, ref_ctx=ref_ctx_u,
                    )[:, -1:].float()
                return v_u + cfg_scale * (v_c - v_u)
            return v_c

    for _ in range(P_blk, win_blks):
        hist = z_gen
        x = torch.randn((B, 1, S, D), generator=gen, device=device, dtype=torch.float32)
        for si in range(steps):
            t0, t1 = float(ts[si]), float(ts[si + 1])
            dt = t1 - t0
            v0 = eval_v(hist, x, t0)
            if sde_eta > 0.0 and 0.05 <= t0 <= 0.88:
                eps_hat = x - t0 * v0
                drift = v0 - (sde_eta ** 2) * eps_hat
                noise = torch.randn(x.shape, generator=gen, device=device, dtype=torch.float32)
                x = x + drift * dt + sde_eta * math.sqrt(2.0 * max(1.0 - t0, 1e-4) * dt) * noise
            elif solver == "heun" and si < steps - 1:
                v1 = eval_v(hist, x + v0 * dt, t1)
                x = x + 0.5 * (v0 + v1) * dt
            else:
                x = x + v0 * dt
        z_gen = torch.cat([z_gen, x], dim=1)
    return z_gen


@torch.no_grad()
def per_t_audit_generic(
    model: SemiARMetalFlowDiT,
    val_zw: torch.Tensor,
    val_zr: torch.Tensor,
    val_a: torch.Tensor,
    val_p: torch.Tensor,
    val_is_band: torch.Tensor,
    device: torch.device,
) -> dict[str, Any]:
    bnd_idx = torch.where(val_is_band)[0]
    alb_idx = torch.where(~val_is_band)[0][: max(0, 64 - len(bnd_idx))]
    sel = torch.cat([alb_idx, bnd_idx], dim=0)
    zw = val_zw[sel].to(device); zr = val_zr[sel].to(device); aa = val_a[sel].to(device); pp = val_p[sel].to(device)
    is_b = val_is_band[sel].to(device)
    B, W_blk = zw.shape[:2]
    ones = torch.ones(B, device=device); zeros = torch.zeros(B, device=device)
    tc = torch.ones((B, W_blk), device=device); df = torch.zeros(B, device=device, dtype=torch.bool)
    gen = torch.Generator(device=device).manual_seed(99)
    eps = torch.randn(zw.shape, generator=gen, device=device)
    vs = zw - eps

    out = {}
    for tv in [0.05, 0.20, 0.40, 0.60, 0.80, 0.90, 0.95]:
        tn = torch.full((B, W_blk), tv, device=device)
        xn = (1.0 - tv) * eps + tv * zw
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            vp = model.forward_teacher(zw, tc, xn, tn, zr, zeros, aa, zeros, pp, ones, drop_hist=df).float()
        per_b = ((vp[:, 1:] - vs[:, 1:]) ** 2).mean(dim=(1, 2, 3))
        lmmse = 1.0 / (tv * tv + (1.0 - tv) ** 2)
        m_alb = float(per_b[~is_b].mean().item())
        m_bnd = float(per_b[is_b].mean().item())
        out[f"{tv:.2f}"] = {
            "val_album": m_alb,
            "val_band": m_bnd,
            "lmmse": lmmse,
            "gain_alb_pct": 100.0 * (lmmse - m_alb) / lmmse,
            "gain_bnd_pct": 100.0 * (lmmse - m_bnd) / lmmse,
        }
    return out


def _score_one(args: tuple[np.ndarray, str, str, int, int, int, str | None, str]) -> dict[str, Any]:
    wav, slug, stratum, sr, pref_samples, blk_samples, save_dir_s, fname = args
    if save_dir_s is not None:
        sd = Path(save_dir_s)
        sd.mkdir(parents=True, exist_ok=True)
        sf.write(sd / fname, wav.T, sr, subtype="PCM_16")
    cont = wav[:, pref_samples:]
    m = measure_audio_metrics(cont, sr=sr)
    m["chnk_j"] = measure_blk_seam(cont, blk_samples, sr=sr)
    m.update(measure_musicality_and_sustain(cont, sr=sr))
    m.update(measure_transient_retention(cont, sr=sr))
    m["slug"] = slug
    m["stratum"] = stratum
    return m


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    keys = [
        "sm_tail", "bloom", "mod_air", "c_pres", "val_wid", "sm_noise", "anti_pct",
        "chnk_j", "tonality", "pulse_ac", "end_drop_db",
        "atk_early", "atk_mid", "atk_late", "atk_mean", "atk_decay",
    ]
    med = {k: float(np.median([r[k] for r in rows])) for k in keys}
    p90_seam = float(np.percentile([r["chnk_j"] for r in rows], 90))
    per_track = {}
    for slug in sorted({r["slug"] for r in rows}):
        sub = [r for r in rows if r["slug"] == slug]
        per_track[slug] = {
            "tonality": float(np.median([r["tonality"] for r in sub])),
            "pulse_ac": float(np.median([r["pulse_ac"] for r in sub])),
            "seam": float(np.median([r["chnk_j"] for r in sub])),
            "seam_max": float(np.max([r["chnk_j"] for r in sub])),
            "end_drop_db": float(np.median([r["end_drop_db"] for r in sub])),
            "atk_early": float(np.median([r["atk_early"] for r in sub])),
            "atk_mid": float(np.median([r["atk_mid"] for r in sub])),
            "atk_late": float(np.median([r["atk_late"] for r in sub])),
            "sm_tail": float(np.median([r["sm_tail"] for r in sub])),
            "val_wid": float(np.median([r["val_wid"] for r in sub])),
        }
    return {"median": med, "p90_seam": p90_seam, "per_track": per_track, "n": len(rows)}


def decode_batch_for_vae(
    vae_key: str,
    decoder_obj: Any,
    z_blks: torch.Tensor,  # (B, W_blk, S, patch_dim)
    z_mean: np.ndarray,
    z_std: np.ndarray,
    vae_dim: int,
    device: torch.device,
) -> list[np.ndarray]:
    B = z_blks.shape[0]
    z_f = z_blks.float().cpu().reshape(B, -1, vae_dim).numpy()
    z_raw = z_f * z_std[None, None, :] + z_mean[None, None, :]
    wavs = []
    with torch.inference_mode():
        if vae_key in ("ace", "levo2"):
            for i0 in range(0, B, 4):
                zt = torch.from_numpy(z_raw[i0 : i0 + 4].transpose(0, 2, 1)).to(device, dtype=torch.float32)
                w = decoder_obj.decode(zt, return_dict=True).sample.detach().cpu().float().numpy()
                for j in range(w.shape[0]):
                    wavs.append(np.clip(w[j], -1.0, 1.0))
        else:
            # SAME-L: (B, 256, T_lat) -> decode with chunked=True (chunk_size=256, overlap=32) for clean VRAM & speed
            for i in range(B):
                zt = torch.from_numpy(z_raw[i : i + 1].transpose(0, 2, 1)).to(device, dtype=torch.float32)
                w = decoder_obj.decode(zt, chunked=True, chunk_size=256, overlap=32)[0].detach().cpu().float().numpy()
                # Soft peak protection if SAME-L overshoots > 1.0 on slammed metal
                pk = float(np.max(np.abs(w)))
                if pk > 1.0:
                    w = w / pk * 0.99
                wavs.append(np.clip(w, -1.0, 1.0))
    return wavs


def plot_vae_3way(results: dict[str, Any], out_png: Path) -> None:
    plt.rcParams.update({
        "font.size": 9.8, "axes.titlesize": 11.2, "axes.titleweight": "bold",
        "axes.grid": True, "grid.alpha": 0.28, "axes.spines.top": False, "axes.spines.right": False,
    })
    fig, axes = plt.subplots(2, 2, figsize=(17.0, 10.8), dpi=160)
    cols = {"ace": "#1f77b4", "levo2": "#1b9e77", "samel": "#d95f02"}
    mk = {"ace": "^", "levo2": "o", "samel": "s"}
    order = ["ace", "levo2", "samel"]

    # Panel 1: Val MSE trajectories (Unseen Album solid, Unseen Band dashed)
    ax = axes[0, 0]
    for k in order:
        h = json.loads((RUNS_ROOT / ALL_SPECS[k]["run_name"] / "train_history.json").read_text())
        lbl = ALL_SPECS[k]["short"]
        ax.plot([r["step"] for r in h], [r["val_album"] for r in h], f"-{mk[k]}", color=cols[k], lw=2.3, ms=5,
                label=f"{lbl} Alb ({min(r['val_album'] for r in h):.3f})")
        ax.plot([r["step"] for r in h], [r["val_band"] for r in h], f"--{mk[k]}", color=cols[k], lw=1.4, ms=3.5, alpha=0.72,
                label=f"{lbl} Band ({min(r['val_band'] for r in h):.3f})")
    ax.axhline(1.681, color="#555", ls=":", lw=1.0, label="LMMSE floor (~1.681)")
    ax.set_title("1. Matched 10k-Step 4-Bar Semi-AR Val MSE Across 3 VAEs")
    ax.set_xlabel("Training Step (batch=32 × ~31s, 102M DiT)")
    ax.set_ylabel("Stratified Velocity MSE (lower = better)")
    ax.legend(fontsize=7.9, ncol=2, loc="upper right")

    # Panel 2: Per-timestep % Gain Below LMMSE (dimensionless across 128D vs 256D!)
    ax = axes[0, 1]
    t_keys = ["0.05", "0.20", "0.40", "0.60", "0.80", "0.90", "0.95"]
    ts = [float(x) for x in t_keys]
    ax.axhline(0.0, color="#444", lw=1.0, ls=":")
    ax.axvspan(0.75, 0.98, color="#fff3cd", alpha=0.55)
    for k in order:
        aud = results[k]["per_t_audit"]
        gs = [aud[t]["gain_alb_pct"] for t in t_keys]
        lbl = ALL_SPECS[k]["short"]
        ax.plot(ts, gs, f"-{mk[k]}", color=cols[k], lw=2.4, ms=6,
                label=f"{lbl} (t40={gs[2]:+.1f}%, t80={gs[4]:+.1f}%, t90={gs[5]:+.1f}%)")
    ax.set_title("2. Diffusion Learnability: Per-t % Gain Below LMMSE (Unseen Albums)")
    ax.set_xlabel("Flow Timestep t (yellow = fine micro-timing / HF texture)")
    ax.set_ylabel("MSE Gain Below LMMSE (%)")
    ax.legend(fontsize=8.3, loc="lower left")

    # Panel 3: Acoustics & Fidelity (Heun ODE vs Each VAE's Oracle Ceiling)
    ax = axes[1, 0]
    specs = [
        ("SM_tail\n(dB)", "sm_tail", 1.0),
        ("ValWid\n(dB)", "val_wid", 1.0),
        ("ModA\n(×10)", "mod_air", 10.0),
        ("Tonal\n(×10)", "tonality", 10.0),
        ("AtkMean\n(×5)", "atk_mean", 5.0),
        ("Seam\n(×5)", "chnk_j", 5.0),
    ]
    x = np.arange(len(specs)); w = 0.19
    ser = [("ACE GT", results["ace"]["oracle_gt"]["median"], "#555555")] + [
        (f"{ALL_SPECS[k]['short']} Heun", results[k]["heun_ode"]["median"], cols[k]) for k in order
    ]
    for i, (lbl, d, col) in enumerate(ser):
        ax.bar(x + (i - 1.5) * w, [d[m] * sc for _, m, sc in specs], width=w * 0.9, color=col, edgecolor="#222", lw=0.5, label=lbl)
    ax.axhline(0.0, color="#222", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels([s[0] for s in specs], fontsize=8.8)
    ax.set_title("3. Acoustics, Tonality, Transient Sharpness & Seam (Heun ODE, 16 Rollouts)")
    ax.legend(ncol=2, fontsize=8.3, loc="lower left")

    # Panel 4: Megadeth Pick-Attack Trajectory + Per-Track Tonality
    ax = axes[1, 1]
    xs = [0, 1, 2]
    for k in order:
        gt_m = results[k]["oracle_gt"]["per_track"]["03_alb_megadeth_well_be_back"]
        gen_m = results[k]["heun_ode"]["per_track"]["03_alb_megadeth_well_be_back"]
        lbl = ALL_SPECS[k]["short"]
        ax.plot(xs, [gt_m["atk_early"], gt_m["atk_mid"], gt_m["atk_late"]], f":{mk[k]}", color=cols[k], lw=1.4, alpha=0.55, label=f"{lbl} GT ceiling")
        ax.plot(xs, [gen_m["atk_early"], gen_m["atk_mid"], gen_m["atk_late"]], f"-{mk[k]}", color=cols[k], lw=2.4, ms=6.5, label=f"{lbl} Heun gen")
    ax.set_xticks(xs); ax.set_xticklabels(["Early (5–11.5s)", "Mid (11.5–19.5s)", "Late (19.5–31s)"])
    ax.set_ylabel("1–8 kHz Flux P95/P50 Sharpness")
    ax.set_title("4. Megadeth Solo Pick-Attack: Codec Ceiling (dotted) vs Heun Gen (solid)")
    ax.legend(fontsize=7.9, ncol=2, loc="best")

    fig.suptitle(
        "Controlled 3-Way Latent Space Head-to-Head: ACE-Step 1.5 VAE vs LeVo2-VAE vs SAME-L\n"
        "Exact Same 495-Train / 66-Val Studio Metal Split | Matched 102M 4-Bar (~5.1–5.2 s) Semi-AR Flow-DiT | 10k Steps | Heun ODE",
        fontsize=12.4, fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def main() -> None:
    t0_all = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cpu_pool = ProcessPoolExecutor(max_workers=8)
    list(cpu_pool.map(int, ["1"] * 8))
    device = torch.device("cuda")

    results: dict[str, Any] = {"seeds": SEEDS}
    wav_root = OUT_DIR / "wavs"

    for vkey in ["ace", "levo2", "samel"]:
        sp = ALL_SPECS[vkey]
        print(f"\n================ Evaluating {sp['label']} ({sp['run_name']}) ================", flush=True)
        stats = json.loads((Path(sp["cache_dir"]) / "cache_stats.json").read_text())
        z_mean = np.array(stats["z_mean_ch"], dtype=np.float32)
        z_std = np.array(stats["z_std_ch"], dtype=np.float32)
        a_mean = np.array(stats["a_mean"], dtype=np.float32)
        a_std = np.array(stats["a_std"], dtype=np.float32)

        vpool = GenericMetalPool(sp, "val", z_mean, z_std, a_mean, a_std, device=None)
        anchors = select_8_metal_anchors(vpool.tracks)
        slugs = [s for s, _ in anchors]
        strata = [tr.get("val_stratum", "val_album") for _, tr in anchors]

        # Build exact same 0.35 relative song windows
        wf_list, rf_list, a_list, p_list = [], [], [], []
        for _, tr in anchors:
            ti = tr["track_idx"]
            s0, nf = tr["start_idx"], tr["n_frames"]
            w_rel = max(0, int((nf - vpool.win_frames) * 0.35))
            cands = vpool.active_ref_starts[ti]
            far = cands[(cands + vpool.ref_frames + vpool.far_gap <= w_rel) | (cands >= w_rel + vpool.win_frames + vpool.far_gap)]
            r_rel = int(far[len(far) // 2]) if len(far) > 0 else int(cands[-1])
            wf = (vpool.latents[s0 + w_rel : s0 + w_rel + vpool.win_frames].astype(np.float32) - z_mean[None, :]) / z_std[None, :]
            rf = (vpool.latents[s0 + r_rel : s0 + r_rel + vpool.ref_frames].astype(np.float32) - z_mean[None, :]) / z_std[None, :]
            wf_list.append(wf.reshape(sp["win_blks"], sp["tok_per_blk"], sp["patch_dim"]))
            rf_list.append(rf.reshape(sp["ref_blks"], sp["ref_tok_per_blk"], sp["patch_dim"]))
            a_list.append(vpool.a_norm[ti])
            p_list.append(vpool.compute_pos_cue(w_rel, nf))

        zw_gt = torch.from_numpy(np.stack(wf_list)).to(device)
        z_pref = zw_gt[:, :1]
        zr = torch.from_numpy(np.stack(rf_list)).to(device)
        aa = torch.from_numpy(np.stack(a_list)).to(device)
        pp = torch.from_numpy(np.array(p_list, dtype=np.float32)).to(device)
        N = len(anchors)
        ones = torch.ones(N, device=device)
        zeros = torch.zeros(N, device=device)

        # Load DiT checkpoint
        ck = torch.load(RUNS_ROOT / sp["run_name"] / "best.pt", map_location="cpu", weights_only=False)
        model = SemiARMetalFlowDiT(**ck["model_cfg"]).to(device).eval()
        model.load_state_dict(ck["ema_state_dict"], strict=True)

        val_zw, val_zr, val_a, val_p, _, val_bnd = vpool.build_fixed_val_set()
        audit = per_t_audit_generic(model, val_zw, val_zr, val_a, val_p, val_bnd, device)
        print("  Per-t gain below LMMSE (alb / bnd):",
              " | ".join(f"t{tv}={d['gain_alb_pct']:+.1f}%/{d['gain_bnd_pct']:+.1f}%" for tv, d in audit.items()), flush=True)

        # Generate latents first (before loading heavy VAE decoder)
        gen_lat: dict[str, list[tuple[int, torch.Tensor]]] = {"heun_ode": [], "sde25": []}
        gen_times: dict[str, float] = {}
        for mode, kwargs in [
            ("heun_ode", dict(steps=24, cfg_scale=1.50, cfg_drop_hist=True, sde_eta=0.0, solver="heun")),
            ("sde25",    dict(steps=32, cfg_scale=1.50, cfg_drop_hist=True, sde_eta=0.25, solver="euler")),
        ]:
            ts_l = []
            for sd in SEEDS:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                zg = sample_semiar_blocks(
                    model, z_pref, sp["win_blks"], zr, zeros, aa, ones, pp, ones, seed=sd, **kwargs
                )
                torch.cuda.synchronize()
                ts_l.append(time.perf_counter() - t0)
                gen_lat[mode].append((sd, zg.cpu()))
            gen_times[mode] = round(float(np.mean(ts_l)), 2)

        del model
        torch.cuda.empty_cache()

        # Load VAE decoder
        if vkey == "ace":
            dec = AutoencoderOobleck.from_pretrained("ACE-Music/Ace-Step1.5", subfolder="vae").to(device, dtype=torch.float32).eval()
        elif vkey == "levo2":
            from codec_bench.codecs.levo2_vendor.components import get_levo2_runtime_dir, load_levo2_oobleck_vae
            dec = load_levo2_oobleck_vae(get_levo2_runtime_dir() / "ckpt/vae/autoencoder_music_1320k.ckpt", device=device)
        else:
            from stable_audio_3 import AutoencoderModel
            dec = AutoencoderModel.from_pretrained("same-l", device="cuda")

        sr = int(sp["sr"])
        blk_samples = int(sp["tok_per_blk"] * sp["patch_frames"] * sp["hop"])
        pref_samples = blk_samples  # 1 block prefix

        # Score & export GT oracle
        gt_wavs = decode_batch_for_vae(vkey, dec, zw_gt, z_mean, z_std, sp["vae_dim"], device)
        gt_jobs = [
            (w, sl, st, sr, pref_samples, blk_samples, str(wav_root / f"gt_{vkey}"), f"{sl}__gt_{vkey}.wav")
            for w, sl, st in zip(gt_wavs, slugs, strata)
        ]
        gt_summ = summarize(list(cpu_pool.map(_score_one, gt_jobs)))

        v_res: dict[str, Any] = {
            "label": sp["label"],
            "run_name": sp["run_name"],
            "ckpt_step": int(ck["step"]),
            "cache_geometry": {
                k: stats[k] for k in ["adj_corr", "eff_rank", "rank_ratio_pct", "ch_std_min", "ch_std_max"] if k in stats
            },
            "per_t_audit": audit,
            "gen_times_s": gen_times,
            "oracle_gt": gt_summ,
        }

        for mode in ("heun_ode", "sde25"):
            rows = []
            for sd, zg_cpu in gen_lat[mode]:
                wavs = decode_batch_for_vae(vkey, dec, zg_cpu, z_mean, z_std, sp["vae_dim"], device)
                jobs = [
                    (w, sl, st, sr, pref_samples, blk_samples, str(wav_root / vkey), f"{sl}__{vkey}_{mode}_s{sd}.wav")
                    for w, sl, st in zip(wavs, slugs, strata)
                ]
                rows.extend(list(cpu_pool.map(_score_one, jobs)))
            summ = summarize(rows)
            v_res[mode] = summ
            md = summ["median"]
            pt_m = summ["per_track"]["03_alb_megadeth_well_be_back"]
            print(
                f"  [{vkey:5s} {mode:8s}] ({gen_times[mode]:4.2f}s/8) | "
                f"SMtl={md['sm_tail']:5.2f} Blm={md['bloom']:+5.2f} ModA={md['mod_air']:.2f} ValW={md['val_wid']:+5.2f} Anti={md['anti_pct']:.1f}% | "
                f"Seam={md['chnk_j']:.2f} (P90={summ['p90_seam']:.2f}) | Ton={md['tonality']:.3f} Pls={md['pulse_ac']:.3f} End={md['end_drop_db']:+.2f} | "
                f"Atk={md['atk_early']:.2f}/{md['atk_late']:.2f} (Mega {pt_m['atk_early']:.2f}/{pt_m['atk_mid']:.2f}/{pt_m['atk_late']:.2f})",
                flush=True,
            )

        results[vkey] = v_res
        del dec
        torch.cuda.empty_cache()

    cpu_pool.shutdown(wait=True)
    (OUT_DIR / "vae_3way_metrics.json").write_text(json.dumps(results, indent=2))
    plot_vae_3way(results, OUT_DIR / "vae_3way_comparison.png")
    print(f"\n3-Way VAE Head-to-Head complete in {(time.perf_counter()-t0_all)/60:.2f} min -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
