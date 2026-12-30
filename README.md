# codec-bench

Critical neural audio codec benchmark and artifact forensics suite for generative music models (EnCodec, SAME-L, SAME-S, MuCodec, and classical psychoacoustic anchors).

## What Makes This Different

Standard MSE or single-pass STFT losses miss many of the weirdest failure modes of neural audio codecs. `codec-bench` combines standard spectral/perceptual metrics with targeted audio-engineering forensics and generative-model stress tests:

- **Phase-Resynthesis Gap**: Compares phase-sensitive SI-SDR against phase-blind 5 ms envelope correlation to identify decoders that synthesize plausible phase rather than preserving sample waveform phase.
- **Periodic Grid / Patch Modulation Detection**: Analyzes the modulation spectrum of the error envelope to catch hidden frame-rate or patch-boundary "chugging" / checkerboard buzz (e.g., 10.77 Hz / 172.3 Hz for SAME, 150 Hz for EnCodec).
- **Multi-Generation Iterated Encode-Decode (Idempotence)**: Runs $N=1\dots 10$ cascaded loops to measure code drift, latent cosine / RVQ token match rate ($M_{1\to 2}$), and runaway high-frequency collapse.
- **Sub-Frame Time-Shift Invariance**: Shifts input audio across prime & stride-boundary offsets (`1, 17, 128, 320, 1024, 2048` samples), encodes/decodes, unshifts, and measures reconstruction divergence.
- **Latent Perturbation Robustness**: Applies calibrated Gaussian noise (continuous autoencoders) or random RVQ token flips (discrete codecs) to measure decoder stability under generative-model prediction errors.
- **Latent Space Geometry & RVQ Entropy**: Tracks SVD effective rank (participation ratio), dead dimensions, channel isotropy, excess kurtosis (Gaussianity for diffusion/flow priors), temporal smoothness, and discrete codebook perplexity/empirical bitrate.
- **Stereo & Phase Geometry Forensics**: Energy-weighted bandwise Inter-Channel Phase Difference (IPD), ILD, Mid/Side drift, Haas ITD micro-delay survival, hard-pan crosstalk, and mono-sum comb-filtering penalty.
- **7 Built-In Synthetic Diagnostic Probes** + arbitrary real music folders (`WAV`, `FLAC`, `MP3`, `OGG`, `M4A`, `AIFF`).
- **Interactive HTML Forensics Lab**: Synchronized **Original / Codec / Residual (+12 dB)** audio A/B switching right alongside signed spectral error maps (`Blue = Lost, Red = Hallucinated/Added`).

## Quick Start

```bash
# List available codecs
uv run codec-bench list-codecs

# Run the default benchmark (EnCodec 6 & 24 kbps, SAME-S, SAME-L) on all 7 synthetic probes
uv run codec-bench run --out runs/baseline

# Run on your own folder of music files (+ synthetic probes)
uv run codec-bench run --audio-dir /path/to/music --out runs/my_music

# Run ONLY on your real music files (skip synthetic probes), comparing EnCodec vs SAME-L vs Opus anchor
uv run codec-bench run --codecs encodec-48k-6kbps,encodec-48k-24kbps,same-s,same-l,opus-24k \
  --audio-dir /path/to/music --no-synthetic --out runs/real_only

# Export synthetic probe WAVs for inspection in your DAW
uv run codec-bench generate-probes --out probes_wav

# Serve the interactive HTML report locally
uv run codec-bench serve runs/baseline
```

## Outputs

Every run creates:
- `report.html` — Interactive forensic workbench with synced A/B/Residual listening & spectrogram inspection
- `metrics.json` — Full structured telemetry, per-generation curves, shift curves, and automated findings
- `summary.csv` — Flat table ready for `pandas.read_csv()`
- `plots/` — High-DPI signed spectral difference maps, musical-band profiles, drift curves, and stress plots
- `audio/` — Original, reconstructed, and +12 dB lag-aligned residual WAV files

## Extending with New Codecs

Subclass `BaseCodec` in `src/codec_bench/codecs/base.py` and register it with `register_codec("my-codec", factory)`.
