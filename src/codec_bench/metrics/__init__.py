"""Metric orchestrator combining spectral, temporal, stereo, artifact, latent, stress, and perceptual metrics."""

from __future__ import annotations

from typing import Any

import numpy as np

from codec_bench.codecs.base import BaseCodec
from codec_bench.metrics.artifacts import detect_grid_modulation_artifacts, probe_specific_forensics
from codec_bench.metrics.latent import latent_bottleneck_metrics
from codec_bench.metrics.perceptual import CLAPEvaluator
from codec_bench.metrics.spectral import bandwise_spectral_metrics, mr_stft_metrics
from codec_bench.metrics.stereo import stereo_geometry_metrics
from codec_bench.metrics.stress import (
    run_iterated_idempotence,
    run_latent_perturbation_test,
    run_shift_invariance_test,
)
from codec_bench.metrics.temporal import transient_and_hpss_metrics, waveform_and_phase_metrics
from codec_bench.types import AudioSignal, ReconstructResult


def evaluate_reconstruction(
    codec: BaseCodec,
    ref_sig: AudioSignal,
    recon_res: ReconstructResult,
    *,
    run_stress: bool = True,
    stress_generations: int = 10,
    clap: CLAPEvaluator | None = None,
    ref_clap_emb: np.ndarray | None = None,
) -> tuple[dict[str, float | None], dict[str, Any], np.ndarray | None]:
    """Compute the full forensic metric bundle for one (codec, audio) pair.

    Returns (metrics_dict, curves_dict, est_clap_embedding_or_None).
    """
    est_sig = recon_res.reconstructed
    sr = ref_sig.sample_rate
    spec = codec.spec()

    metrics: dict[str, float | None] = {
        "encode_time_sec": recon_res.encode_time_sec,
        "decode_time_sec": recon_res.decode_time_sec,
        "rtf": recon_res.rtf,
    }
    curves: dict[str, Any] = {}

    # 1. Spectral & auditory band fidelity
    metrics.update(mr_stft_metrics(ref_sig.waveform, est_sig.waveform, sr))
    bw_m, bw_c = bandwise_spectral_metrics(ref_sig.waveform, est_sig.waveform, sr)
    metrics.update(bw_m)
    curves.update(bw_c)

    # 2. Time-domain, phase-sensitivity gap, transients & HPSS split
    metrics.update(waveform_and_phase_metrics(ref_sig.waveform, est_sig.waveform, sr))
    metrics.update(transient_and_hpss_metrics(ref_sig.waveform, est_sig.waveform, sr))

    # 3. Stereo phase/level geometry & mono-sum compatibility
    metrics.update(stereo_geometry_metrics(ref_sig.waveform, est_sig.waveform, sr))

    # 4. Grid/patch modulation artifact forensics & probe-specific precision diagnostics
    grid_m, grid_c = detect_grid_modulation_artifacts(ref_sig.waveform, est_sig.waveform, sr, spec)
    metrics.update(grid_m)
    curves.update(grid_c)
    metrics.update(probe_specific_forensics(ref_sig, est_sig))

    # 5. Information bottleneck & latent geometry
    metrics.update(latent_bottleneck_metrics(recon_res.encoded, spec))

    # 6. Out-of-the-box stress tests (idempotence, shift invariance, latent perturbation)
    if run_stress:
        idem_m, idem_c = run_iterated_idempotence(
            codec,
            ref_sig,
            generations=stress_generations,
            first_pass_recon=est_sig,
            first_pass_encoded=recon_res.encoded,
        )
        metrics.update(idem_m)
        curves.update(idem_c)

        shift_m, shift_c = run_shift_invariance_test(codec, ref_sig, base_recon=est_sig)
        metrics.update(shift_m)
        curves.update(shift_c)

        pert_m, pert_c = run_latent_perturbation_test(
            codec, ref_sig, base_encoded=recon_res.encoded, base_recon=est_sig
        )
        metrics.update(pert_m)
        curves.update(pert_c)

    # 7. Deep perceptual / semantic similarity via LAION-CLAP
    est_emb: np.ndarray | None = None
    if clap is not None:
        est_emb = clap.embed(est_sig)
        if ref_clap_emb is not None:
            metrics["clap_cosine_sim"] = clap.cosine_similarity(ref_clap_emb, est_emb)

    return metrics, curves, est_emb
