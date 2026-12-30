"""Out-of-the-box stress tests: multi-gen idempotence, sub-frame shift invariance, latent perturbation."""

from __future__ import annotations

from typing import Any

import numpy as np

from codec_bench.audio import align_signals, rms_db
from codec_bench.codecs.base import BaseCodec
from codec_bench.metrics.spectral import bandwise_spectral_metrics, mr_stft_metrics
from codec_bench.types import AudioSignal, EncodedRepresentation


def run_iterated_idempotence(
    codec: BaseCodec,
    audio: AudioSignal,
    generations: int = 10,
    first_pass_recon: AudioSignal | None = None,
    first_pass_encoded: EncodedRepresentation | None = None,
) -> tuple[dict[str, float | None], dict[str, Any]]:
    """Run N-generation iterated encode-decode (x0 -> x1 -> x2 -> ... -> xN) to measure idempotence & drift.

    Exposes hidden codec attractors, code drift, runaway muffling/metallicness, and multi-hop stability.
    """
    sr = audio.sample_rate
    x0 = audio.waveform

    # Generation 1
    if first_pass_recon is not None and first_pass_encoded is not None:
        x1_sig = first_pass_recon
        enc1 = first_pass_encoded
    else:
        res1 = codec.reconstruct(audio)
        x1_sig = res1.reconstructed
        enc1 = res1.encoded

    curve_gens: list[int] = [1]
    curve_mrstft_vs_orig: list[float] = []
    curve_hf_ret_db: list[float | None] = []
    curve_rms_drift_db: list[float] = []
    curve_step_delta: list[float] = []

    def _eval_gen(x_gen: np.ndarray, x_prev: np.ndarray) -> tuple[float, float | None, float, float]:
        r_al, e_al, _ = align_signals(x0, x_gen, max_lag=256)
        m_orig = mr_stft_metrics(r_al, e_al, sr, fft_sizes=(256, 512, 1024, 2048))["mr_stft_combined"]
        bw_m, _ = bandwise_spectral_metrics(r_al, e_al, sr)
        hf_ret = bw_m.get("hf_retention_10k_20k_db")
        rms_d = rms_db(e_al) - rms_db(r_al)
        p_al, g_al, _ = align_signals(x_prev, x_gen, max_lag=256)
        step_d = mr_stft_metrics(p_al, g_al, sr, fft_sizes=(512, 2048))["mr_stft_combined"]
        return m_orig, hf_ret, rms_d, step_d

    m1, hf1, rms1, _ = _eval_gen(x1_sig.waveform, x0)
    curve_mrstft_vs_orig.append(round(m1, 5))
    curve_hf_ret_db.append(round(hf1, 3) if hf1 is not None else None)
    curve_rms_drift_db.append(round(rms1, 3))
    curve_step_delta.append(round(m1, 5))

    prev_sig = x1_sig
    step12_mrstft: float | None = None
    latent_idem_12: float | None = None
    token_match_12: float | None = None

    for g in range(2, generations + 1):
        res_g = codec.reconstruct(prev_sig)
        cur_sig = res_g.reconstructed
        mg, hfg, rmsg, step_g = _eval_gen(cur_sig.waveform, prev_sig.waveform)

        if g == 2:
            step12_mrstft = step_g
            # Compare latent representations between gen 1 and gen 2!
            if enc1.codes is not None and res_g.encoded.codes is not None:
                c1 = np.asarray(enc1.codes)
                c2 = np.asarray(res_g.encoded.codes)
                n_t = min(c1.shape[-1], c2.shape[-1])
                token_match_12 = float(np.mean(c1[..., :n_t] == c2[..., :n_t]) * 100.0)
            if enc1.continuous is not None and res_g.encoded.continuous is not None:
                z1 = np.asarray(enc1.continuous, dtype=np.float64)
                z2 = np.asarray(res_g.encoded.continuous, dtype=np.float64)
                n_t = min(z1.shape[-1], z2.shape[-1])
                v1 = z1[..., :n_t].reshape(-1)
                v2 = z2[..., :n_t].reshape(-1)
                denom = float(np.linalg.norm(v1) * np.linalg.norm(v2)) + 1e-12
                latent_idem_12 = float(np.dot(v1, v2) / denom)

        curve_gens.append(g)
        curve_mrstft_vs_orig.append(round(mg, 5))
        curve_hf_ret_db.append(round(hfg, 3) if hfg is not None else None)
        curve_rms_drift_db.append(round(rmsg, 3))
        curve_step_delta.append(round(step_g, 5))
        prev_sig = cur_sig

    idem_ratio = float(step12_mrstft / max(m1, 1e-6)) if step12_mrstft is not None else None
    gen_last_mrstft = curve_mrstft_vs_orig[-1]
    drift_multiplier = float(gen_last_mrstft / max(m1, 1e-6))

    metrics: dict[str, float | None] = {
        "idem_step12_mrstft": step12_mrstft,
        "idem_step12_ratio": idem_ratio,
        "idem_latent_cos_12": latent_idem_12,
        "idem_token_match_12_pct": token_match_12,
        f"idem_gen{generations}_mrstft": float(gen_last_mrstft),
        f"idem_gen{generations}_drift_mult": drift_multiplier,
        f"idem_gen{generations}_hf_ret_db": curve_hf_ret_db[-1],
        f"idem_gen{generations}_rms_drift_db": curve_rms_drift_db[-1],
    }
    curves = {
        "iterated_idempotence": {
            "generations": curve_gens,
            "mrstft_vs_orig": curve_mrstft_vs_orig,
            "step_delta_mrstft": curve_step_delta,
            "hf_retention_db": curve_hf_ret_db,
            "rms_drift_db": curve_rms_drift_db,
        }
    }
    return metrics, curves


def run_shift_invariance_test(
    codec: BaseCodec,
    audio: AudioSignal,
    base_recon: AudioSignal | None = None,
    shifts: tuple[int, ...] = (1, 17, 128, 320, 1024, 2048),
) -> tuple[dict[str, float | None], dict[str, Any]]:
    """Measure sub-frame & stride-boundary time-shift invariance.

    Shifts input right by `s` samples (zero-padded), reconstructs, shifts left by `s`,
    and compares the shared interior region to the unshifted reconstruction.
    A perfectly shift-invariant codec scores 0.0 MR-STFT divergence across all shifts.
    """
    sr = audio.sample_rate
    max_s = max(shifts)
    if audio.num_samples <= max_s * 3:
        shifts = tuple(s for s in shifts if s < audio.num_samples // 4)
    if not shifts:
        return {}, {}

    if base_recon is None:
        base_recon = codec.reconstruct(audio).reconstructed

    # Compare interior region away from edges so padding boundary effects don't contaminate results
    margin = max(max_s, 2048)
    n_orig = audio.num_samples
    if n_orig - 2 * margin < 4096:
        margin = max_s

    base_interior = base_recon.waveform[:, margin : n_orig - margin]
    orig_interior = audio.waveform[:, margin : n_orig - margin]

    divergences: list[float] = []
    shift_vs_orig_errs: list[float] = []
    per_shift: list[dict[str, Any]] = []

    for s in shifts:
        # Keep exact same tensor length n_orig (pad front with s zeros, drop last s samples)
        # so compiled/Triton kernels don't recompile for new shapes while still testing true alignment shifts.
        shifted_wav = np.zeros_like(audio.waveform)
        shifted_wav[:, s:] = audio.waveform[:, : n_orig - s]
        shifted_sig = AudioSignal(
            waveform=shifted_wav,
            sample_rate=sr,
            name=f"{audio.name}_shift{s}",
            category=audio.category,
            probe_type=audio.probe_type,
        )
        rec = codec.reconstruct(shifted_sig).reconstructed.waveform
        # Unshift left by s: rec[:, s:] corresponds to audio[:, :n_orig - s]
        # Shared interior [margin : n_orig - margin] is valid because margin >= max_s
        interior = rec[:, margin + s : n_orig - margin + s] if (n_orig - margin + s) <= rec.shape[-1] else None
        if interior is None or interior.shape[-1] != base_interior.shape[-1]:
            # Safe fallback using common slice [margin : n_orig - margin - max_s]
            end_idx = n_orig - margin
            if end_idx + s > rec.shape[-1]:
                end_idx = rec.shape[-1] - s
            base_cmp = base_recon.waveform[:, margin:end_idx]
            orig_cmp = audio.waveform[:, margin:end_idx]
            interior = rec[:, margin + s : end_idx + s]
        else:
            base_cmp = base_interior
            orig_cmp = orig_interior

        div_mrstft = mr_stft_metrics(base_cmp, interior, sr, fft_sizes=(256, 512, 1024, 2048))[
            "mr_stft_combined"
        ]
        err_vs_orig = mr_stft_metrics(orig_cmp, interior, sr, fft_sizes=(256, 512, 1024, 2048))[
            "mr_stft_combined"
        ]
        divergences.append(div_mrstft)
        shift_vs_orig_errs.append(err_vs_orig)
        per_shift.append(
            {
                "shift_samples": int(s),
                "shift_ms": round(1000.0 * s / sr, 3),
                "divergence_vs_unshifted_mrstft": round(div_mrstft, 5),
                "error_vs_orig_mrstft": round(err_vs_orig, 5),
            }
        )

    metrics: dict[str, float | None] = {
        "shift_invariance_mean_mrstft": float(np.mean(divergences)),
        "shift_invariance_max_mrstft": float(np.max(divergences)),
        "shift_quality_std_mrstft": float(np.std(shift_vs_orig_errs)),
    }
    return metrics, {"shift_invariance": per_shift}


def run_latent_perturbation_test(
    codec: BaseCodec,
    audio: AudioSignal,
    base_encoded: EncodedRepresentation | None = None,
    base_recon: AudioSignal | None = None,
    levels: tuple[float, ...] = (0.05, 0.15, 0.30),
    seed: int = 12345,
) -> tuple[dict[str, float | None], dict[str, Any]]:
    """Measure decoder stability under calibrated latent noise / token corruption.

    Critical for generative music models (diffusion / flow matching / autoregressive LMs)
    whose predicted latents/tokens always contain residual prediction errors.
    """
    if base_encoded is None or base_recon is None:
        res = codec.reconstruct(audio)
        base_encoded = res.encoded
        base_recon = res.reconstructed

    sr = audio.sample_rate
    rng = np.random.default_rng(seed)
    base_err = mr_stft_metrics(audio.waveform, base_recon.waveform, sr, fft_sizes=(512, 2048))[
        "mr_stft_combined"
    ]

    metrics: dict[str, float | None] = {}
    curve: list[dict[str, Any]] = []
    delta_errs: list[float] = []
    clip_pcts: list[float] = []

    for lvl in levels:
        try:
            p_enc, p_info = codec.perturb_encoded(base_encoded, lvl, rng)
        except NotImplementedError:
            return {}, {}

        p_out, _ = codec.decode(
            p_enc,
            target_sr=audio.sample_rate,
            target_channels=audio.channels,
            target_samples=audio.num_samples,
        )
        p_wav = p_out.waveform
        has_nan = bool(not np.all(np.isfinite(p_wav)))
        if has_nan:
            p_wav = np.nan_to_num(p_wav, nan=0.0, posinf=1.0, neginf=-1.0)
        clip_pct = float(np.mean(np.abs(p_wav) > 0.999) * 100.0)
        clip_pcts.append(clip_pct)

        err_vs_clean = mr_stft_metrics(base_recon.waveform, p_wav, sr, fft_sizes=(512, 2048))[
            "mr_stft_combined"
        ]
        err_vs_orig = mr_stft_metrics(audio.waveform, p_wav, sr, fft_sizes=(512, 2048))["mr_stft_combined"]
        delta = max(0.0, err_vs_orig - base_err)
        delta_errs.append(delta)

        tag = f"{int(round(lvl * 100)):02d}"
        metrics[f"perturb_{tag}_delta_mrstft"] = float(err_vs_clean)
        curve.append(
            {
                "level": lvl,
                "err_vs_clean_recon": round(err_vs_clean, 5),
                "err_vs_orig": round(err_vs_orig, 5),
                "clipping_pct": round(clip_pct, 4),
                "info": p_info,
            }
        )

    # Sensitivity slope: average degradation per unit perturbation level
    if len(levels) >= 2:
        slope = float(np.polyfit(np.array(levels), np.array(delta_errs), 1)[0])
    else:
        slope = float(delta_errs[0] / max(levels[0], 1e-6))

    metrics["perturb_sensitivity_slope"] = slope
    metrics["perturb_max_clipping_pct"] = float(max(clip_pcts)) if clip_pcts else 0.0
    return metrics, {"latent_perturbation": curve}
