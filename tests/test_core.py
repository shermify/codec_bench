"""Unit tests for codec-bench synthetic probes, forensic metrics, and identity sanity checks."""

from __future__ import annotations

import numpy as np

from codec_bench.metrics.artifacts import detect_grid_modulation_artifacts, probe_specific_forensics
from codec_bench.metrics.spectral import bandwise_spectral_metrics, mr_stft_metrics
from codec_bench.metrics.stereo import stereo_geometry_metrics
from codec_bench.metrics.temporal import transient_and_hpss_metrics, waveform_and_phase_metrics
from codec_bench.probes.synthetic import build_synthetic_suite
from codec_bench.types import AudioSignal, CodecSpec


def _dummy_spec() -> CodecSpec:
    return CodecSpec(
        name="dummy",
        family="test",
        representation="continuous_ae",
        sample_rate=44100,
        channels=2,
        hop_length=4096,
        patch_size=256,
        latent_dim=256,
        latent_rate_hz=44100 / 4096,
        nominal_kbps=None,
        floats_per_sec=256 * 44100 / 4096,
    )


def test_synthetic_suite_shapes_and_bounds() -> None:
    probes = build_synthetic_suite(sr=44100)
    assert len(probes) == 7
    for sig in probes:
        assert sig.channels == 2
        assert sig.sample_rate == 44100
        assert sig.num_samples == 44100 * 6
        assert np.all(np.isfinite(sig.waveform))
        assert float(np.max(np.abs(sig.waveform))) <= 1.0001


def test_identity_reconstruction_perfect_scores() -> None:
    probes = build_synthetic_suite(sr=44100, selected=["dense_polyphonic_mix"])
    sig = probes[0]
    m_spec = mr_stft_metrics(sig.waveform, sig.waveform, sig.sample_rate)
    assert m_spec["mr_stft_combined"] < 1e-5
    assert m_spec["mel_l1_db"] < 1e-4

    m_temp = waveform_and_phase_metrics(sig.waveform, sig.waveform, sig.sample_rate)
    assert m_temp["si_sdr_db"] > 80.0
    assert m_temp["envelope_corr"] > 0.9999
    assert m_temp["phase_resynthesis_gap"] < 1e-4

    m_st = stereo_geometry_metrics(sig.waveform, sig.waveform, sig.sample_rate)
    assert m_st["ipd_err_mid_rad"] is not None and m_st["ipd_err_mid_rad"] < 1e-4
    assert m_st["lr_corr_abs_err"] < 1e-5


def test_grid_modulation_detector_catches_periodic_buzz() -> None:
    sr = 44100
    t = np.arange(sr * 4, dtype=np.float64) / sr
    base = 0.4 * np.sin(2.0 * np.pi * 440.0 * t)
    # Inject a subtle 10.77 Hz amplitude-modulated error (SAME frame rate!)
    mod_err = 0.03 * (0.5 + 0.5 * np.sin(2.0 * np.pi * (44100.0 / 4096.0) * t)) * np.sin(2.0 * np.pi * 3000.0 * t)
    ref = np.stack([base, base], axis=0).astype(np.float32)
    est = np.stack([base + mod_err, base + mod_err], axis=0).astype(np.float32)
    m, _ = detect_grid_modulation_artifacts(ref, est, sr, _dummy_spec())
    assert m["grid_frame_rate_prominence_db"] is not None
    assert m["grid_frame_rate_prominence_db"] > 12.0


def test_stereo_phase_flip_caught_by_ipd_and_mono_penalty() -> None:
    probes = build_synthetic_suite(sr=44100, selected=["dense_polyphonic_mix"])
    sig = probes[0]
    flipped = sig.waveform.copy()
    flipped[1] *= -1.0  # Invert right channel phase!
    m_st = stereo_geometry_metrics(sig.waveform, flipped, sig.sample_rate)
    assert m_st["ipd_err_mid_rad"] is not None and m_st["ipd_err_mid_rad"] > 2.5


def test_probe_specific_forensics_run_cleanly() -> None:
    probes = build_synthetic_suite(sr=44100)
    for sig in probes:
        m = probe_specific_forensics(sig, sig)
        for v in m.values():
            if v is not None:
                assert np.isfinite(v)
    # Check bandwise + transient on dense mix
    mix = probes[-1]
    bw, curves = bandwise_spectral_metrics(mix.waveform, mix.waveform, mix.sample_rate)
    assert len(curves["bandwise_spectral"]) == 6
    assert abs(bw["hf_retention_10k_20k_db"] or 0.0) < 0.01
    tr = transient_and_hpss_metrics(mix.waveform, mix.waveform, mix.sample_rate)
    assert tr["onset_envelope_corr"] > 0.999


def test_clap_frechet_distance_sanity() -> None:
    from codec_bench.metrics.perceptual import CLAPEvaluator

    rng = np.random.default_rng(7)
    a = rng.standard_normal((8, 32)).astype(np.float32)
    b = a + 0.05 * rng.standard_normal((8, 32)).astype(np.float32)
    fad_same = CLAPEvaluator.frechet_distance(a, a)
    fad_diff = CLAPEvaluator.frechet_distance(a, b)
    assert fad_same is not None and fad_same < 1e-4
    assert fad_diff is not None and fad_diff > fad_same


if __name__ == "__main__":
    test_synthetic_suite_shapes_and_bounds()
    test_identity_reconstruction_perfect_scores()
    test_grid_modulation_detector_catches_periodic_buzz()
    test_stereo_phase_flip_caught_by_ipd_and_mono_penalty()
    test_probe_specific_forensics_run_cleanly()
    test_clap_frechet_distance_sanity()
    print("All unit tests passed!")
