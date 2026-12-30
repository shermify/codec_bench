"""Step 2b (Refiner V2): Build shortcut-proof degraded CoDiCodec latent cache (`cache_v2/`),
reusing the exact same artist-balanced clean crops from V1 for a controlled A/B comparison.

Shortcut-breaking degradation mix (train):
  - 45% Pure-Mono (Side=0 globally) or Mono-HF (Side=0 above 0.8-3.5 kHz) -> ZERO residual Side to amplify!
  - 45% Poisoned-Side: narrowed Side + faint uncorrelated HF noise (-24 to -14 dB) + subtle all-pass/micro-delay
        phase smear -> amplifying input Side gets heavily penalized; model must DENOISE Side & synthesize clean stereo!
  - 10% Stereo-intact tonal/mud/FSQ/valley-gating -> preserves already-good stereo when only polish is needed.

Standardized val presets (2 per unseen val track):
  - `pure_mono_dry`: Side=0 globally + valley gating + 14 kHz LPF (pure stereo synthesis litmus test)
  - `flash_poison`:  narrowed Side + -18 dB HF white haze in Side + 0.8 ms Side phase smear + valley gating + crest expansion
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import importlib
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import scipy.signal as sig
import soundfile as sf
import torch

sys.path.insert(0, str(Path("/home/daniel/Projects/codec_bench/model_proposal/refiner_pilot")))
import codicodec.inference as _ci
from codicodec import EncoderDecoder

_m2 = importlib.import_module("02_build_refiner_cache")
SR = _m2.SR
N_CHUNKS = _m2.N_CHUNKS
CROP_SAMPLES = _m2.CROP_SAMPLES
ACOUSTIC_KEYS = _m2.ACOUSTIC_KEYS
load_crop_48k = _m2.load_crop_48k
compute_9d_acoustics = _m2.compute_9d_acoustics
_bp = _m2._bp

V1_CACHE = Path("/home/daniel/Projects/codec_bench/runs/refiner_pilot/cache")
V2_CACHE = Path("/home/daniel/Projects/codec_bench/runs/refiner_pilot/cache_v2")


def _phase_smear_side(s: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply subtle random all-pass / fractional-delay comb smear to Side (mimics phasey AI stereo artifacts)."""
    delay_samp = int(rng.integers(12, 72))  # 0.25 - 1.5 ms
    mix = float(rng.uniform(0.35, 0.70))
    shifted = np.roll(s, delay_samp)
    shifted[:delay_samp] = 0.0
    sign = 1.0 if rng.random() < 0.5 else -1.0
    return (1.0 - mix) * s + sign * mix * shifted


def _apply_valley_gate(mid: np.ndarray, side: np.ndarray, rng: np.random.Generator, hard: bool = False) -> tuple[np.ndarray, np.ndarray]:
    hop = 960  # 20 ms
    n_b = len(mid) // hop
    env = np.sqrt(np.mean(mid[: n_b * hop].reshape(n_b, hop) ** 2, axis=1) + 1e-12)
    thr = np.percentile(env, float(rng.uniform(58, 78) if not hard else 65.0)) + 1e-9
    ratio = np.clip(env / thr, 0.0, 1.0)
    floor_m = float(rng.uniform(0.28, 0.70) if not hard else 0.42)
    floor_s = float(rng.uniform(0.10, floor_m) if not hard else 0.20)
    exp_p = float(rng.uniform(1.3, 2.2) if not hard else 1.7)
    g_m = floor_m + (1.0 - floor_m) * (ratio**exp_p)
    g_s = floor_s + (1.0 - floor_s) * (ratio ** (exp_p + 0.4))
    t_b = np.arange(n_b) * hop + hop // 2
    t_all = np.arange(len(mid))
    return mid * np.interp(t_all, t_b, g_m), side * np.interp(t_all, t_b, g_s)


def _apply_crest_expand(mid: np.ndarray, alpha: float) -> np.ndarray:
    ef = np.sqrt(sig.sosfiltfilt(sig.butter(2, 16.0, btype="lowpass", fs=SR, output="sos"), mid**2).clip(1e-12))
    es = np.sqrt(sig.sosfiltfilt(sig.butter(2, 2.0, btype="lowpass", fs=SR, output="sos"), mid**2).clip(1e-12))
    return mid * np.clip((ef / (es + 1e-6)) ** alpha, 0.62, 1.70)


def degrade_v2(wav: np.ndarray, rng: np.random.Generator, preset: str | None = None) -> np.ndarray:
    """Shortcut-proof V2 degradation: forces harmonic stereo synthesis & Side denoising."""
    L = wav[0].astype(np.float64, copy=True)
    R = wav[1].astype(np.float64, copy=True)
    mid = 0.5 * (L + R)
    side = 0.5 * (L - R)
    orig_rms = float(np.sqrt(np.mean(mid**2) + 1e-12))

    if preset == "pure_mono_dry":
        # Zero Side completely + valley gating + 14 kHz roll-off
        side = np.zeros_like(mid)
        mid, side = _apply_valley_gate(mid, side, rng, hard=True)
        mid = _apply_crest_expand(mid, 0.30)
        sos_lp = sig.butter(4, 14000, btype="lowpass", fs=SR, output="sos")
        mid = sig.sosfiltfilt(sos_lp, mid)
    elif preset == "flash_poison":
        # Narrowed Side + -18 dB uncorrelated HF noise in Side + phase smear + valley gating + crest ungluing + 14.5 kHz LPF
        sos_hi = sig.butter(4, 3200, btype="highpass", fs=SR, output="sos")
        sos_lo = sig.butter(4, 3200, btype="lowpass", fs=SR, output="sos")
        side = 0.42 * sig.sosfiltfilt(sos_lo, side) + 0.12 * sig.sosfiltfilt(sos_hi, side)
        side = _phase_smear_side(side, rng)
        # Inject realistic Flash-like faint white/HF haze directly into Side!
        haze = _bp(rng.standard_normal(len(mid)), 1800, 16500)
        haze = haze / (np.sqrt(np.mean(haze**2)) + 1e-12) * (orig_rms * 0.11)  # ~ -19 dB rel Mid
        side = side + haze
        mid, side = _apply_valley_gate(mid, side, rng, hard=True)
        mid = _apply_crest_expand(mid, 0.35)
        sos_lp = sig.butter(4, 14500, btype="lowpass", fs=SR, output="sos")
        mid = sig.sosfiltfilt(sos_lp, mid)
        side = sig.sosfiltfilt(sos_lp, side)
    else:
        u = rng.random()
        if u < 0.45:
            # MODE 1 (45%): Pure-Mono (22.5%) or Mono-HF above fc (22.5%) -> ZERO HF Side to cheat from!
            if rng.random() < 0.50:
                side = np.zeros_like(mid)
            else:
                fc = float(rng.uniform(800, 3500))
                sos_lo = sig.butter(4, fc, btype="lowpass", fs=SR, output="sos")
                g_lo = float(rng.uniform(0.15, 0.65))
                side = g_lo * sig.sosfiltfilt(sos_lo, side)
                # Optionally add faint pure-noise haze in zeroed HF Side (p=0.40) so model ignores HF Side noise!
                if rng.random() < 0.40:
                    haze = _bp(rng.standard_normal(len(mid)), fc, 17000)
                    haze = haze / (np.sqrt(np.mean(haze**2)) + 1e-12) * (orig_rms * float(rng.uniform(0.03, 0.12)))
                    side = side + haze
        elif u < 0.90:
            # MODE 2 (45%): Poisoned-Side (attenuated Side + uncorrelated HF noise + phase smear!)
            g_lo = float(rng.uniform(0.12, 0.55))
            if rng.random() < 0.65:
                fc = float(rng.uniform(2000, 5500))
                g_hi = float(rng.uniform(0.0, min(0.30, g_lo)))
                sos_lo = sig.butter(4, fc, btype="lowpass", fs=SR, output="sos")
                sos_hi = sig.butter(4, fc, btype="highpass", fs=SR, output="sos")
                side = g_lo * sig.sosfiltfilt(sos_lo, side) + g_hi * sig.sosfiltfilt(sos_hi, side)
            else:
                side = side * g_lo
            if rng.random() < 0.70:
                side = _phase_smear_side(side, rng)
            # ALWAYS inject uncorrelated noise haze into Side in Mode 2 to kill the Side*gain shortcut!
            flo_h = float(rng.uniform(1200, 4500))
            fhi_h = float(rng.uniform(11000, 18000))
            haze = _bp(rng.standard_normal(len(mid)), flo_h, fhi_h)
            haze = haze / (np.sqrt(np.mean(haze**2)) + 1e-12) * (orig_rms * float(rng.uniform(0.04, 0.16)))
            # Modulate haze weakly by Mid envelope 50% of the time (mimics diffusion-coupled background fuzz!)
            if rng.random() < 0.50:
                m_env = np.sqrt(sig.sosfiltfilt(sig.butter(2, 8.0, btype="lowpass", fs=SR, output="sos"), mid**2).clip(1e-12))
                m_env = m_env / (np.mean(m_env) + 1e-9)
                haze = haze * (0.4 + 0.6 * m_env)
            side = side + haze
        else:
            # MODE 3 (10%): Stereo intact, only tonal/dynamics/codec defects
            pass

        # Shared acoustic/tonal/glue degradations
        if rng.random() < 0.65:
            mid, side = _apply_valley_gate(mid, side, rng, hard=False)
        if rng.random() < 0.45:
            mid = _apply_crest_expand(mid, float(rng.uniform(0.18, 0.42)))
        if rng.random() < 0.55:
            fc_lp = float(rng.uniform(9500, 16500))
            sos_lp = sig.butter(4, fc_lp, btype="lowpass", fs=SR, output="sos")
            mid = sig.sosfiltfilt(sos_lp, mid)
            side = sig.sosfiltfilt(sos_lp, side)
        if rng.random() < 0.45:
            mid = mid + float(rng.uniform(0.18, 0.50)) * _bp(mid, 220, 620)
        if rng.random() < 0.35:
            mid = mid - float(rng.uniform(0.12, 0.32)) * _bp(mid, 1800, 5000)

    # RMS-match Mid back to original
    new_rms = float(np.sqrt(np.mean(mid**2) + 1e-12))
    scale = orig_rms / new_rms
    mid = mid * scale
    side = side * scale
    out = np.stack([mid + side, mid - side], axis=0)
    peak = float(np.max(np.abs(out)))
    if peak > 0.99:
        out = out * (0.99 / peak)
    return out.astype(np.float32)


def prep_deg_job(job: tuple[str, float, int, str | None]) -> tuple[np.ndarray, np.ndarray] | None:
    path_str, start_sec, seed, preset = job
    wc = load_crop_48k(Path(path_str), start_sec, CROP_SAMPLES)
    if wc is None:
        return None
    rng = np.random.default_rng(seed)
    wd = degrade_v2(wc, rng, preset=preset)
    ad = compute_9d_acoustics(wd)
    return wd, ad


@torch.inference_mode()
def rebuild_deg_split(ed: EncoderDecoder, split_name: str, val_presets: list[str] | None = None, fsq_prob: float = 0.25) -> None:
    t0 = time.perf_counter()
    meta = json.loads((V1_CACHE / f"{split_name}_meta.json").read_text())
    zc = np.load(V1_CACHE / f"{split_name}_z_clean.npy")
    ac = np.load(V1_CACHE / f"{split_name}_a_clean.npy")
    assert len(meta) == len(zc) == len(ac)

    rng_gpu = np.random.default_rng(777 if split_name == "train" else 888)
    zd_out = np.zeros_like(zc)
    ad_out = np.zeros_like(ac)
    new_meta = []

    batch_cpu = 48
    with ProcessPoolExecutor(max_workers=12) as ex:
        for i0 in range(0, len(meta), batch_cpu):
            sub = meta[i0 : i0 + batch_cpu]
            jobs = []
            for j, item in enumerate(sub):
                idx = i0 + j
                preset = val_presets[idx % len(val_presets)] if val_presets is not None else None
                jobs.append((item["path"], item["start_sec"], 500000 + idx, preset))
            res_list = list(ex.map(prep_deg_job, jobs))
            for j, (item, res) in enumerate(zip(sub, res_list)):
                idx = i0 + j
                preset = val_presets[idx % len(val_presets)] if val_presets is not None else None
                if res is None:
                    zd_out[idx] = zc[idx]
                    ad_out[idx] = ac[idx]
                    new_meta.append({**item, "v2_preset": "fallback_clean"})
                    continue
                wd, ad = res
                use_fsq = (fsq_prob > 0.0 and rng_gpu.random() < fsq_prob) or (preset == "flash_poison")
                if use_fsq:
                    idx_q = ed.encode(wd, max_batch_size=32, discrete=True)
                    lat_q = ed.gen.fsq.indexes_to_codes(idx_q)
                    out_q = ed.latents2dim(lat_q, desired_channels=64)
                    out_q = torch.atanh(out_q.clamp(-0.9995, 0.9995)) / _ci.sigma_rescale
                    zd = out_q.detach().cpu().to(torch.float16).numpy()
                else:
                    zd = ed.encode(wd, max_batch_size=32, discrete=False).detach().cpu().to(torch.float16).numpy()
                zd_out[idx] = zd
                ad_out[idx] = ad
                new_meta.append({**item, "v2_preset": preset or "v2_rand", "used_fsq": bool(use_fsq)})

            if (i0 // batch_cpu) % 8 == 0 or (i0 + batch_cpu) >= len(meta):
                print(f"  [V2 {split_name}] {min(i0 + batch_cpu, len(meta))}/{len(meta)} pairs ({time.perf_counter()-t0:.1f}s)")

    np.save(V2_CACHE / f"{split_name}_z_deg.npy", zd_out)
    np.save(V2_CACHE / f"{split_name}_a_deg.npy", ad_out)
    (V2_CACHE / f"{split_name}_meta.json").write_text(json.dumps(new_meta, indent=2))
    print(f"Saved V2 {split_name}: z_deg={zd_out.shape} ({time.perf_counter()-t0:.1f}s)")


def main() -> None:
    V2_CACHE.mkdir(parents=True, exist_ok=True)
    ed = EncoderDecoder(device="cuda")
    ed.gen.eval()
    rebuild_deg_split(ed, "val", val_presets=["pure_mono_dry", "flash_poison"], fsq_prob=0.0)
    rebuild_deg_split(ed, "train", val_presets=None, fsq_prob=0.25)
    print("V2 shortcut-proof cache complete!")


if __name__ == "__main__":
    main()
