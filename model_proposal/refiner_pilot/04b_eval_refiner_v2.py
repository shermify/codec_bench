"""Step 4b (Refiner V2): Head-to-head V1 vs V2 Forensic + Perceptual Listening Evaluation.

Tests:
  1. Pure-Mono (`Side = 0`) Unseen Anchors: can V2 synthesize harmonic stereo from scratch (S/M_Noise <= 1.0)?
  2. Poisoned-Side (`flash_poison`: narrow + -19 dB Side white haze + phase smear) Unseen Anchors:
     does V2 DENOISE Side white noise (`SFM_S` down!) where V1 amplified it?
  3. Clean Identity Unseen Anchors: confirms zero edge dulling on wide studio masters.
  4. Zero-shot Real OOD `ACE-Step Flash` & `Suno_v6` (Orig vs V1 vs V2 `nat` vs V2 `wide_clamped` vs V2 `ar` decode vs `blend60`),
     exporting cleanly named A/B/C listening WAVs into `runs/refiner_pilot/eval_v2/audio/`.
"""

from __future__ import annotations

import importlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import scipy.signal as sig
import soundfile as sf
import torch

sys.path.insert(0, str(Path("/home/daniel/Projects/codec_bench/model_proposal/refiner_pilot")))
from codicodec import EncoderDecoder

_m2 = importlib.import_module("02_build_refiner_cache")
_m2b = importlib.import_module("02b_build_refiner_v2_cache")
_m3 = importlib.import_module("03_train_refiner")
_m4 = importlib.import_module("04_eval_refiner")

SR = _m2.SR
CROP_SAMPLES = _m2.CROP_SAMPLES
load_crop_48k = _m2.load_crop_48k
compute_9d_acoustics = _m2.compute_9d_acoustics
degrade_v2 = _m2b.degrade_v2
CoDiCodecRefinerDiT = _m3.CoDiCodecRefinerDiT
sample_refiner = _m4.sample_refiner
compute_fidelity = _m4.compute_fidelity
compute_full_acoustics = _m4.compute_full_acoustics

V1_CKPT = Path("/home/daniel/Projects/codec_bench/runs/refiner_pilot/checkpoints/refiner_best.pt")
V2_CKPT = Path("/home/daniel/Projects/codec_bench/runs/refiner_pilot/checkpoints_v2/refiner_v2_best.pt")
V1_CACHE = Path("/home/daniel/Projects/codec_bench/runs/refiner_pilot/cache")
OUT_DIR = Path("/home/daniel/Projects/codec_bench/runs/refiner_pilot/eval_v2")


def make_clamped_wide_target(a_in: np.ndarray) -> np.ndarray:
    """Clamped studio-safe wide target: never pushes already-wide bands into anti-phase!"""
    # [sm_tail, bloom, mod_voc, mod_air, fill_pct, crest_db, c_pres, c_bril, c_air]
    a = a_in.astype(np.float32).copy()
    a[0] = max(a[0], min(-4.0, a[0] + 3.0))
    a[1] = max(a[1], min(4.2, a[1] + 1.2))
    a[2] = min(a[2], max(0.22, a[2] - 0.05))
    a[3] = min(a[3], max(0.30, a[3] - 0.08))
    a[4] = max(a[4], min(95.0, a[4] + 6.0))
    a[5] = max(12.0, min(a[5], 14.8))
    # Strict studio correlation floors: NEVER push below real studio stereo width!
    a[6] = max(0.42, min(a[6], a[6] - 0.14)) if a[6] > 0.42 else a[6]
    a[7] = max(0.46, min(a[7], a[7] - 0.14)) if a[7] > 0.46 else a[7]
    a[8] = max(0.52, min(a[8], a[8] - 0.16)) if a[8] > 0.52 else a[8]
    return a


def anti_artifact_audit(wav: np.ndarray, ref_side_for_corr: np.ndarray | None = None) -> dict[str, float]:
    """Compute the exact perceptual artifact indicators: SFM_S, S/M_Noise, Anti%, ChnkJ, S_corr_orig."""
    L, R = wav[0], wav[1]
    M, S = 0.5 * (L + R), 0.5 * (L - R)
    _, _, Zm = sig.stft(M, fs=SR, nperseg=2048, noverlap=1024)
    _, _, Zs = sig.stft(S, fs=SR, nperseg=2048, noverlap=1024)
    _, _, Zl = sig.stft(L, fs=SR, nperseg=2048, noverlap=1024)
    _, _, Zr = sig.stft(R, fs=SR, nperseg=2048, noverlap=1024)
    freqs = np.fft.rfftfreq(2048, 1.0 / SR)
    b_hi = (freqs >= 2000) & (freqs <= 12000)
    b_mid = (freqs >= 300) & (freqs <= 4000)

    Ps_hi = np.abs(Zs[b_hi]) ** 2 + 1e-16
    Pm_hi = np.abs(Zm[b_hi]) ** 2 + 1e-16
    sfm_s = float(np.mean(np.exp(np.mean(np.log(Ps_hi), axis=0)) / np.mean(Ps_hi, axis=0)))
    sfm_m = float(np.mean(np.exp(np.mean(np.log(Pm_hi), axis=0)) / np.mean(Pm_hi, axis=0)))

    cross = np.real(Zl[b_mid] * np.conj(Zr[b_mid]))
    pow_lr = np.abs(Zl[b_mid]) * np.abs(Zr[b_mid]) + 1e-12
    cos_ipd = cross / pow_lr
    w = np.abs(Zl[b_mid]) ** 2 + np.abs(Zr[b_mid]) ** 2
    anti_pct = float(100.0 * np.sum(w[cos_ipd < -0.1]) / (np.sum(w) + 1e-12))

    s_env = np.sqrt(sig.convolve(S**2, np.ones(512) / 512.0, mode="same") + 1e-12)
    b_idx = np.arange(32768, len(S) - 1024, 32768)
    b_jump = float(np.median(np.abs(20.0 * np.log10((s_env[b_idx + 256] + 1e-9) / (s_env[b_idx - 256] + 1e-9)))))
    i_idx = b_idx + 16384
    i_idx = i_idx[i_idx < len(S) - 512]
    i_jump = float(np.median(np.abs(20.0 * np.log10((s_env[i_idx + 256] + 1e-9) / (s_env[i_idx - 256] + 1e-9)))))

    scorr = float("nan")
    if ref_side_for_corr is not None and float(np.std(ref_side_for_corr)) > 1e-6:
        sos = sig.butter(4, [2000, 12000], btype="bandpass", fs=SR, output="sos")
        n50 = len(S) // 2400
        e0 = np.sqrt(np.mean(sig.sosfiltfilt(sos, ref_side_for_corr)[: n50 * 2400].reshape(n50, 2400) ** 2, axis=1) + 1e-12)
        e1 = np.sqrt(np.mean(sig.sosfiltfilt(sos, S)[: n50 * 2400].reshape(n50, 2400) ** 2, axis=1) + 1e-12)
        if np.std(e0) > 1e-9 and np.std(e1) > 1e-9:
            scorr = float(np.corrcoef(e0, e1)[0, 1])

    return {
        "sfm_s": sfm_s,
        "sfm_m": sfm_m,
        "s_m_noise": sfm_s / (sfm_m + 1e-9),
        "anti_pct": anti_pct,
        "chnk_j": b_jump / (i_jump + 1e-6),
        "s_corr_in": scorr,
    }


@torch.inference_mode()
def decode_codi_mode(ed: EncoderDecoder, z: torch.Tensor, mode: str = "parallel") -> np.ndarray:
    w = ed.decode(z.float(), mode=mode, max_batch_size=32)
    if isinstance(w, torch.Tensor):
        w = w.detach().cpu().numpy()
    if w.shape[0] != 2 and w.shape[1] == 2:
        w = w.T
    return w[:, :CROP_SAMPLES].astype(np.float32)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    aud_dir = OUT_DIR / "audio"
    aud_dir.mkdir(parents=True, exist_ok=True)

    c1 = torch.load(V1_CKPT, map_location="cuda", weights_only=False)
    c2 = torch.load(V2_CKPT, map_location="cuda", weights_only=False)
    st = c2["stats"]
    zm, zs = float(st["z_mean"]), float(st["z_std"])
    am = np.array(st["a_mean"], dtype=np.float32)
    asd = np.array(st["a_std"], dtype=np.float32)

    m1 = CoDiCodecRefinerDiT(**c1["cfg"]).to("cuda").eval()
    m1.load_state_dict(c1["ema_state"])
    m2 = CoDiCodecRefinerDiT(**c2["cfg"]).to("cuda").eval()
    m2.load_state_dict(c2["ema_state"])
    print(f"Loaded V1 (step {c1['step']}) & V2 (step {c2['step']}, val_mono={c2['val_metrics']['val_mono_mse']:.4f}, val_poison={c2['val_metrics']['val_poison_mse']:.4f})")

    ed = EncoderDecoder(device="cuda")
    ed.gen.eval()

    val_meta = json.loads((V1_CACHE / "val_meta.json").read_text())
    anchors, seen = [], set()
    for it in val_meta:
        if it["is_anchor"] and it["rel"] not in seen:
            seen.add(it["rel"])
            anchors.append(it)

    # --- SUITES 1, 2, 3 on 6 unseen anchors ---
    suite_res: dict[str, list[dict[str, float]]] = {}
    for ai, item in enumerate(anchors):
        wc = load_crop_48k(Path(item["path"]), item["start_sec"], CROP_SAMPLES)
        slug = Path(item["rel"]).stem.replace(" ", "_").replace("'", "")[:24]
        zc = ed.encode(wc, max_batch_size=32, discrete=False).unsqueeze(0).cuda()

        # Clean identity check
        w_codi = decode_codi_mode(ed, zc[0], "parallel")
        w_v2_cln = decode_codi_mode(ed, sample_refiner(m2, zc, zm, zs, None, t_start=0.0, n_steps=28, w_prof=0.0, sampler="ode", seed=42)[0], "parallel")
        for tag, w in [("clean|codi_oracle", w_codi), ("clean|v2_nat_t0", w_v2_cln)]:
            suite_res.setdefault(tag, []).append({**compute_fidelity(wc, w), **compute_full_acoustics(w), **anti_artifact_audit(w)})

        # Pure-Mono & Flash-Poison tests: V1 vs V2
        for preset in ("pure_mono_dry", "flash_poison"):
            rng = np.random.default_rng(9000 + ai)
            wd = degrade_v2(wc, rng, preset=preset)
            zd = ed.encode(wd, max_batch_size=32, discrete=False).unsqueeze(0).cuda()
            s_in = 0.5 * (wd[0] - wd[1])

            z_v1 = sample_refiner(m1, zd, zm, zs, None, t_start=0.0, n_steps=28, w_prof=0.0, sampler="ode", seed=42)
            z_v2 = sample_refiner(m2, zd, zm, zs, None, t_start=0.0, n_steps=28, w_prof=0.0, sampler="ode", seed=42)
            w_v1 = decode_codi_mode(ed, z_v1[0], "parallel")
            w_v2_par = decode_codi_mode(ed, z_v2[0], "parallel")
            w_v2_ar = decode_codi_mode(ed, z_v2[0], "autoregressive")

            for tag, w in [
                (f"{preset}|0_input", wd),
                (f"{preset}|1_v1_nat_par", w_v1),
                (f"{preset}|2_v2_nat_par", w_v2_par),
                (f"{preset}|3_v2_nat_ar", w_v2_ar),
            ]:
                suite_res.setdefault(tag, []).append({**compute_fidelity(wc, w), **compute_full_acoustics(w), **anti_artifact_audit(w, s_in)})

            if slug in ("killswitch", "ghost", "06._Amy_Winehouse_-_Reha"):
                sf.write(aud_dir / f"S_{slug}_{preset}_0_in.wav", wd.T, SR)
                sf.write(aud_dir / f"S_{slug}_{preset}_1_v1.wav", w_v1.T, SR)
                sf.write(aud_dir / f"S_{slug}_{preset}_2_v2_par.wav", w_v2_par.T, SR)
                sf.write(aud_dir / f"S_{slug}_{preset}_3_v2_ar.wav", w_v2_ar.T, SR)

    print("\n=== UNSEEN ANCHORS (n=6): V1 vs V2 ON CLEAN, PURE-MONO & POISONED-SIDE ===")
    hdr = f"{'Test | Mode':30s} | {'MR↓':>5s} {'Mel↓':>5s} {'Chr↑':>5s} {'Ons↑':>5s} | {'SMtl':>5s} {'Blm':>5s} {'cPrs':>4s} {'cAir':>4s} | {'SFM_S':>5s} {'S/M_N':>5s} {'Anti%':>5s} {'ChnkJ':>5s}"
    print(hdr)
    print("-" * len(hdr))
    agg_s = {}
    for k in sorted(suite_res.keys()):
        rs = suite_res[k]
        m = {kk: float(np.nanmean([r[kk] for r in rs])) for kk in ["mr_stft", "mel_l1_db", "chroma_cos", "onset_r", "sm_tail", "bloom", "c_pres", "c_air", "sfm_s", "s_m_noise", "anti_pct", "chnk_j"]}
        agg_s[k] = m
        print(
            f"{k:30s} | {m['mr_stft']:5.3f} {m['mel_l1_db']:5.2f} {m['chroma_cos']:5.3f} {m['onset_r']:5.3f} | "
            f"{m['sm_tail']:5.1f} {m['bloom']:+5.2f} {m['c_pres']:4.2f} {m['c_air']:4.2f} | "
            f"{m['sfm_s']:5.3f} {m['s_m_noise']:5.2f} {m['anti_pct']:5.1f} {m['chnk_j']:5.2f}"
        )

    # --- SUITE 4: Zero-shot Real OOD ACE-Step Flash & Suno_v6 (V1 vs V2!) ---
    ood = [
        ("Flash_Metal_L1", Path("/home/daniel/Projects/ACE-Music-V1-Flash/runs/spin_test/01_metal_loop1_noabc.wav"), 35.0),
        ("Flash_Metal_L2", Path("/home/daniel/Projects/ACE-Music-V1-Flash/runs/spin_test/02_metal_loop2_noabc.wav"), 35.0),
        ("Flash_Metal_L3", Path("/home/daniel/Projects/ACE-Music-V1-Flash/runs/spin_test/03_metal_loop3_noabc.wav"), 35.0),
        ("Flash_Country", Path("/home/daniel/Projects/ACE-Music-V1-Flash/runs/spin_test/05_country_loop2_noabc.wav"), 35.0),
        ("Suno_v6", Path("/home/daniel/Projects/ACE-Music-V1-Flash/runs/spin_test/The Final Hour-v6.wav"), 45.0),
    ]
    print("\n=== REAL OOD FLASH & SUNO: DIRECT V1 vs V2 HEAD-TO-HEAD ===")
    hdr2 = f"{'Track | Variant':34s} | {'ChrL':>5s} {'OnsL':>5s} | {'SMtl':>5s} {'Blm':>5s} {'ModV':>4s} {'ModA':>4s} {'Crst':>4s} | {'cPrs':>4s} {'cAir':>4s} | {'SFM_S':>5s} {'S/M_N':>5s} {'Anti%':>5s} {'ChnkJ':>5s} {'Scorr':>6s}"
    print(hdr2)
    print("-" * len(hdr2))
    ood_rows = []
    for name, path, st_s in ood:
        wi = load_crop_48k(path, st_s, CROP_SAMPLES)
        ai = compute_9d_acoustics(wi)
        zi = ed.encode(wi, max_batch_size=32, discrete=False).unsqueeze(0).cuda()
        s_in = 0.5 * (wi[0] - wi[1])
        a_wc = torch.from_numpy((make_clamped_wide_target(ai) - am) / asd).unsqueeze(0).cuda()

        z_v1 = sample_refiner(m1, zi, zm, zs, None, t_start=0.0, n_steps=28, w_prof=0.0, sampler="ode", seed=42)
        z_v2_nat = sample_refiner(m2, zi, zm, zs, None, t_start=0.0, n_steps=28, w_prof=0.0, sampler="ode", seed=42)
        z_v2_wide = sample_refiner(m2, zi, zm, zs, a_wc, t_start=0.0, n_steps=28, w_prof=1.8, sampler="ode", seed=42)
        z_v2_b60 = 0.40 * zi + 0.60 * z_v2_nat

        sf.write(aud_dir / f"{name}_0_orig.wav", wi.T, SR)
        variants = [
            ("0_orig", wi),
            ("1_v1_nat_par", decode_codi_mode(ed, z_v1[0], "parallel")),
            ("2_v2_nat_par", decode_codi_mode(ed, z_v2_nat[0], "parallel")),
            ("3_v2_nat_ar", decode_codi_mode(ed, z_v2_nat[0], "autoregressive")),
            ("4_v2_wide_clmp_ar", decode_codi_mode(ed, z_v2_wide[0], "autoregressive")),
            ("5_v2_blend60_ar", decode_codi_mode(ed, z_v2_b60[0], "autoregressive")),
        ]
        for vtag, w in variants:
            if vtag != "0_orig":
                sf.write(aud_dir / f"{name}_{vtag}.wav", w.T, SR)
            f = compute_fidelity(wi, w)
            ac = compute_full_acoustics(w)
            aa = anti_artifact_audit(w, s_in)
            row = {"track": name, "variant": vtag, **f, **ac, **aa}
            ood_rows.append(row)
            print(
                f"{name+'|'+vtag:34s} | {f['chroma_cos']:5.3f} {f['onset_r']:5.3f} | "
                f"{ac['sm_tail']:5.1f} {ac['bloom']:+5.2f} {ac['mod_voc']:4.2f} {ac['mod_air']:4.2f} {ac['crest_db']:4.1f} | "
                f"{ac['c_pres']:4.2f} {ac['c_air']:4.2f} | "
                f"{aa['sfm_s']:5.3f} {aa['s_m_noise']:5.2f} {aa['anti_pct']:5.1f} {aa['chnk_j']:5.2f} {aa['s_corr_in']:+6.3f}"
            )

    (OUT_DIR / "v1_vs_v2_results.json").write_text(json.dumps({"unseen_anchors": agg_s, "ood": ood_rows}, indent=2))
    print(f"\nSaved V1 vs V2 results to {OUT_DIR / 'v1_vs_v2_results.json'} and A/B WAVs to {aud_dir}")


if __name__ == "__main__":
    main()
