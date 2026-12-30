"""Milestone 1 (V3) — Evaluation & Listening Export for CoDiBaseFlowDiTV3 (with LMMSE skip + Carbon fixes)."""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path
import time
from typing import Any

import librosa
import numpy as np
import soundfile as sf
import torch

from codicodec import EncoderDecoder

_spec_t = importlib.util.spec_from_file_location(
    "train_base_v3", Path(__file__).resolve().parent / "02c_train_base_dit_v3.py"
)
_tv3 = importlib.util.module_from_spec(_spec_t)
_spec_t.loader.exec_module(_tv3)

_spec_e1 = importlib.util.spec_from_file_location(
    "eval_base_v1", Path(__file__).resolve().parent / "03_eval_base_dit.py"
)
_ev1 = importlib.util.module_from_spec(_spec_e1)
_spec_e1.loader.exec_module(_ev1)

CoDiBaseFlowDiTV3 = _tv3.CoDiBaseFlowDiTV3
FullTrackLatentPoolV3 = _tv3.FullTrackLatentPoolV3
WIN_CHUNKS = _tv3.WIN_CHUNKS
REF_CHUNKS = _tv3.REF_CHUNKS
N_SLOTS = _tv3.N_SLOTS
LATENT_DIM = _tv3.LATENT_DIM
NULL_GENRE = _tv3.NULL_GENRE
measure_audio_metrics = _ev1.measure_audio_metrics
select_eval_tracks = _ev1.select_eval_tracks

CKPT_DIR = Path("/home/daniel/Projects/codec_bench/runs/base_pilot/checkpoints_v3")
EVAL_DIR = Path("/home/daniel/Projects/codec_bench/runs/base_pilot/eval_v3")
SR = 48000
CHUNK_SAMPLES = 32768


@torch.no_grad()
def sample_chunk_ar_v3(
    model: CoDiBaseFlowDiTV3,
    z_prefix: torch.Tensor | None,
    n_total_chunks: int,
    z_ref: torch.Tensor,
    ref_mask: torch.Tensor,
    a_target: torch.Tensor,
    a_mask: torch.Tensor,
    genre_id: torch.Tensor,
    steps: int = 32,
    cfg_scale: float = 1.0,
    cfg_drop_hist: bool = False,
    sde_eta: float = 0.0,
    seed: int = 42,
) -> torch.Tensor:
    device = z_ref.device
    dev_type = device.type
    B = z_ref.shape[0]
    gen = torch.Generator(device=device).manual_seed(seed)

    with torch.amp.autocast(dev_type, enabled=(dev_type == "cuda"), dtype=torch.bfloat16):
        ref_ctx_c = model.encode_ref(z_ref, ref_mask)
        ref_ctx_u = model.encode_ref(z_ref, torch.zeros_like(ref_mask))

    if z_prefix is not None:
        z_gen = z_prefix.clone()
        start_c = z_prefix.shape[1]
    else:
        z_gen = torch.empty((B, 0, N_SLOTS, LATENT_DIM), device=device, dtype=torch.float32)
        start_c = 0

    ts = torch.linspace(0.0, 1.0, steps + 1, device=device)
    zeros = torch.zeros_like(ref_mask)
    null_g = torch.full_like(genre_id, NULL_GENRE)

    for c in range(start_c, n_total_chunks):
        hist = z_gen[:, -(WIN_CHUNKS - 1) :] if z_gen.shape[1] > 0 else z_gen
        H = hist.shape[1]
        x = torch.randn((B, 1, N_SLOTS, LATENT_DIM), generator=gen, device=device, dtype=torch.float32)
        t_hist = torch.ones((B, H), device=device, dtype=torch.float32)

        for si in range(steps):
            t0, t1 = float(ts[si]), float(ts[si + 1])
            dt = t1 - t0
            t_cur = torch.full((B, 1), t0, device=device, dtype=torch.float32)
            t_all = torch.cat([t_hist, t_cur], dim=1) if H > 0 else t_cur
            x_all = torch.cat([hist, x], dim=1) if H > 0 else x

            with torch.amp.autocast(dev_type, enabled=(dev_type == "cuda"), dtype=torch.bfloat16):
                v_c = model.forward_infer(
                    x_all, t_all, z_ref, ref_mask, a_target, a_mask, genre_id, drop_hist=False, ref_ctx=ref_ctx_c
                )[:, -1:].float()
                if cfg_scale > 1.0 + 1e-5:
                    if cfg_drop_hist:
                        v_u = model.forward_infer(
                            x, t_cur, z_ref, zeros, a_target, zeros, null_g, drop_hist=True, ref_ctx=ref_ctx_u
                        )[:, -1:].float()
                    else:
                        v_u = model.forward_infer(
                            x_all, t_all, z_ref, zeros, a_target, zeros, null_g, drop_hist=False, ref_ctx=ref_ctx_u
                        )[:, -1:].float()
                    v = v_u + cfg_scale * (v_c - v_u)
                else:
                    v = v_c

            if sde_eta > 0.0 and 0.05 <= t0 <= 0.88:
                eps_hat = x - t0 * v
                drift = v - (sde_eta**2) * eps_hat
                noise = torch.randn(x.shape, generator=gen, device=device, dtype=torch.float32)
                x = x + drift * dt + sde_eta * math.sqrt(2.0 * max(1.0 - t0, 1e-4) * dt) * noise
            else:
                x = x + v * dt

        z_gen = torch.cat([z_gen, x], dim=1)
    return z_gen


@torch.inference_mode()
def decode_latents_v3(ed: EncoderDecoder, z_norm: torch.Tensor, z_mean_dim: np.ndarray, z_std_dim: np.ndarray) -> np.ndarray:
    zm = torch.from_numpy(z_mean_dim.astype(np.float32))[None, :, :]
    zs = torch.from_numpy(z_std_dim.astype(np.float32))[None, :, :]
    z_raw = (z_norm.float().cpu() * zs + zm).to("cuda")
    wav = ed.decode(z_raw, mode="autoregressive", max_batch_size=32)
    w = wav.detach().cpu().numpy() if torch.is_tensor(wav) else np.asarray(wav)
    if w.ndim == 3:
        w = w[0]
    if w.shape[0] != 2 and w.shape[-1] == 2:
        w = w.T
    return np.clip(w.astype(np.float32), -1.0, 1.0)


def measure_musicality(wav_2xT: np.ndarray, sr: int = SR) -> dict[str, float]:
    m = 0.5 * (wav_2xT[0] + wav_2xT[1])
    S_mag = np.abs(librosa.stft(m, n_fft=2048, hop_length=512))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
    bm = (freqs >= 200) & (freqs <= 4000)
    p_bm = S_mag[bm] ** 2 + 1e-16
    sfm = float(np.median(np.exp(np.mean(np.log(p_bm), axis=0)) / np.mean(p_bm, axis=0)))
    tonality = 1.0 - sfm
    ons = librosa.onset.onset_strength(y=m, sr=sr, hop_length=512)
    ons = ons - np.mean(ons)
    ac = np.correlate(ons, ons, mode="full")[len(ons) - 1 :]
    ac = ac / (ac[0] + 1e-12)
    fps = sr / 512.0
    pulse = float(np.max(ac[int(0.30 * fps) : int(1.20 * fps)]))
    return {"tonality": tonality, "pulse_ac": pulse}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=CKPT_DIR / "best.pt")
    ap.add_argument("--steps", type=int, default=32)
    args = ap.parse_args()

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    wav_dir = EVAL_DIR / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda")
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    stats = ckpt["stats"]
    z_mean_dim = np.array(stats["z_mean_dim"], dtype=np.float32)
    z_std_dim = np.array(stats["z_std_dim"], dtype=np.float32)
    a_mean = np.array(stats["a_mean"], dtype=np.float32)
    a_std = np.array(stats["a_std"], dtype=np.float32)

    model = CoDiBaseFlowDiTV3(**ckpt["model_cfg"]).to(device).eval()
    model.load_state_dict(ckpt["ema_state_dict"], strict=True)
    print(f"Loaded V3 CoDiCodec EMA checkpoint {args.ckpt} (step {ckpt['step']}, val={ckpt['val_metrics']})", flush=True)

    val_pool = FullTrackLatentPoolV3("val", z_mean_dim, z_std_dim, a_mean, a_std, device=None)
    eval_tracks = select_eval_tracks(val_pool.tracks)

    # First print exact per-t MSE audit vs LMMSE floor on held-out val!
    val_zw, val_zr, val_a, val_g, val_rv = val_pool.build_fixed_val_set()
    B_aud = 16
    zw_a = val_zw[:B_aud].to(device); zr_a = val_zr[:B_aud].to(device)
    aa_a = val_a[:B_aud].to(device); gg_a = val_g[:B_aud].to(device)
    zeros_a = torch.zeros(B_aud, device=device); null_ga = torch.full((B_aud,), NULL_GENRE, device=device)
    tc_a = torch.ones((B_aud, WIN_CHUNKS), device=device); df_a = torch.zeros(B_aud, device=device, dtype=torch.bool)
    gen_a = torch.Generator(device=device).manual_seed(99)
    eps_a = torch.randn(zw_a.shape, generator=gen_a, device=device)
    vs_a = zw_a - eps_a
    per_t_audit = {}
    print("\n=== V3 CODICODEC PER-TIMESTEP VAL MSE vs TRIVIAL LMMSE ===", flush=True)
    for tv in [0.05, 0.20, 0.40, 0.60, 0.80, 0.90, 0.95]:
        tn = torch.full((B_aud, WIN_CHUNKS), tv, device=device)
        xn = (1.0 - tv) * eps_a + tv * zw_a
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            vp = model.forward_teacher(zw_a, tc_a, xn, tn, zr_a, zeros_a, aa_a, zeros_a, null_ga, drop_hist=df_a).float()
        mse_v = float(((vp[:, 6:] - vs_a[:, 6:]) ** 2).mean())
        lmmse = 1.0 / (tv * tv + (1.0 - tv) ** 2)
        per_t_audit[f"{tv:.2f}"] = {"val_ar": mse_v, "lmmse": lmmse, "gain_pct": 100.0 * (lmmse - mse_v) / lmmse}
        print(f"  t={tv:.2f} | val_ar={mse_v:.4f} | lmmse={lmmse:.4f} | gain={100*(lmmse-mse_v)/lmmse:+5.1f}%", flush=True)

    # Prepare the 8 unseen-artist eval tracks
    zw_list, zr_list, a_list, g_list, slugs = [], [], [], [], []
    for tr in eval_tracks:
        ti = tr["track_idx"]
        s0, nc = tr["start_idx"], tr["n_chunks"]
        w_rel = max(0, int((nc - WIN_CHUNKS) * 0.35))
        cands = val_pool.active_ref_starts[ti]
        far = cands[(cands + REF_CHUNKS + 10 <= w_rel) | (cands >= w_rel + WIN_CHUNKS + 10)]
        r_rel = int(far[len(far) // 2]) if len(far) > 0 else int(cands[-1])
        zw_list.append(val_pool.latents[s0 + w_rel : s0 + w_rel + WIN_CHUNKS].astype(np.float32))
        zr_list.append(val_pool.latents[s0 + r_rel : s0 + r_rel + REF_CHUNKS].astype(np.float32))
        a_list.append(val_pool.a_norm[ti])
        g_list.append(val_pool.genre_ids[ti])
        slug = Path(tr["rel"]).stem.replace(" ", "_").replace("'", "").replace("/", "_")[:32]
        slugs.append(f"{tr['genre_name'][:5]}_{slug}")

    zm4, zs4 = z_mean_dim[None, None, :, :], z_std_dim[None, None, :, :]
    zw = torch.from_numpy((np.stack(zw_list) - zm4) / zs4).to(device)
    zr = torch.from_numpy((np.stack(zr_list) - zm4) / zs4).to(device)
    aa = torch.from_numpy(np.stack(a_list)).to(device)
    gg = torch.from_numpy(np.array(g_list, dtype=np.int64)).to(device)
    N = zw.shape[0]
    ones = torch.ones(N, device=device)
    zeros = torch.zeros(N, device=device)
    null_g = torch.full((N,), NULL_GENRE, device=device, dtype=torch.long)

    configs = [
        ("cont_pure_ode_cfg10", 6, False, False, 1.0, False, 0.0),
        ("cont_pure_sde25_cfg10", 6, False, False, 1.0, False, 0.25),
        ("cont_hcfg125_ode", 6, False, True, 1.25, True, 0.0),
        ("cont_hcfg125_sde25", 6, False, True, 1.25, True, 0.25),
        ("cold_ar_ode_cfg20", 0, True, True, 2.0, False, 0.0),
        ("cold_ar_sde25_cfg20", 0, True, True, 2.0, False, 0.25),
    ]

    t0 = time.perf_counter()
    gen_latents: dict[str, torch.Tensor] = {}
    for name, pref_k, use_ref, use_ag, cfg, drop_h, eta in configs:
        tg = time.perf_counter()
        zp = zw[:, :pref_k] if pref_k > 0 else None
        rm = ones if use_ref else zeros
        am = ones if use_ag else zeros
        gi = gg if use_ag else null_g
        zg = sample_chunk_ar_v3(
            model, zp, WIN_CHUNKS, zr, rm, aa, am, gi,
            steps=args.steps, cfg_scale=cfg, cfg_drop_hist=drop_h, sde_eta=eta, seed=42,
        )
        gen_latents[name] = zg.cpu()
        tail_gt, tail_gen = zw[:, pref_k:].cpu(), zg[:, pref_k:].cpu()
        print(f"  Generated {name:22s} in {time.perf_counter()-tg:4.1f}s | std={tail_gen.std():.3f} (gt={tail_gt.std():.3f})", flush=True)

    del model
    torch.cuda.empty_cache()
    ed = EncoderDecoder(device="cuda")
    ed.gen.eval()

    all_metrics: dict[str, list[dict[str, Any]]] = {"codi_oracle_gt": []}
    for name, *_ in configs:
        all_metrics[name] = []

    print("\nDecoding via CoDiCodec autoregressive overlap mode & measuring acoustics + musicality...", flush=True)
    for i in range(N):
        slug = slugs[i]
        wav_gt = decode_latents_v3(ed, zw[i].cpu(), z_mean_dim, z_std_dim)
        if i < 6:
            sf.write(wav_dir / f"{i:02d}_{slug}__00_oracle_gt.wav", wav_gt.T, SR)
        sl_gt = wav_gt[:, 6 * CHUNK_SAMPLES :]
        all_metrics["codi_oracle_gt"].append(
            {"slug": slug, "genre": eval_tracks[i]["genre_name"], **measure_audio_metrics(sl_gt), **measure_musicality(sl_gt)}
        )
        for name, pref_k, *_ in configs:
            wav_g = decode_latents_v3(ed, gen_latents[name][i], z_mean_dim, z_std_dim)
            if i < 6 and name in ("cont_pure_ode_cfg10", "cont_pure_sde25_cfg10", "cont_hcfg125_ode", "cont_hcfg125_sde25", "cold_ar_sde25_cfg20"):
                sf.write(wav_dir / f"{i:02d}_{slug}__{name}.wav", wav_g.T, SR)
            sl = wav_g[:, pref_k * CHUNK_SAMPLES :] if pref_k > 0 else wav_g
            all_metrics[name].append(
                {"slug": slug, "genre": eval_tracks[i]["genre_name"], **measure_audio_metrics(sl), **measure_musicality(sl)}
            )

    keys = [
        "sm_tail", "bloom", "mod_voc", "mod_air", "fill_pct", "crest_db",
        "c_pres", "c_air", "val_wid", "iacc_jump", "sfm_s", "sm_noise", "anti_pct", "chnk_j",
        "tonality", "pulse_ac",
    ]
    summary = {}
    print("\n=== BASE V3 (CODICODEC) SUMMARY (MEDIAN ACROSS 8 UNSEEN-ARTIST TRACKS) ===")
    print(f"{'Mode':22s} | {'SMtl':>5s} {'Blm':>5s} | {'ModV':>4s} {'ModA':>4s} {'Fill%':>5s} {'Crst':>4s} | {'cPrs':>4s} {'cAir':>4s} | {'ValW':>5s} {'IACCj':>5s} | {'S/MN':>4s} {'Anti%':>5s} {'ChnkJ':>5s} | {'Tonal':>5s} {'Pulse':>5s}")
    print("-" * 134)
    for mode_name, rows in all_metrics.items():
        med = {k: float(np.median([r[k] for r in rows])) for k in keys}
        summary[mode_name] = med
        print(
            f"{mode_name:22s} | {med['sm_tail']:+5.1f} {med['bloom']:+5.2f} | "
            f"{med['mod_voc']:4.2f} {med['mod_air']:4.2f} {med['fill_pct']:5.1f} {med['crest_db']:4.1f} | "
            f"{med['c_pres']:4.2f} {med['c_air']:4.2f} | {med['val_wid']:+5.2f} {med['iacc_jump']:5.3f} | "
            f"{med['sm_noise']:4.2f} {med['anti_pct']:5.1f} {med['chnk_j']:5.2f} | "
            f"{med['tonality']:5.3f} {med['pulse_ac']:5.3f}"
        )

    out_json = EVAL_DIR / "base_v3_codi_metrics.json"
    out_json.write_text(json.dumps({"ckpt_step": ckpt["step"], "per_t_audit": per_t_audit, "summary_median": summary, "per_track": all_metrics}, indent=2))
    print(f"\nSaved V3 metrics -> {out_json} and WAVs -> {wav_dir} ({time.perf_counter()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
