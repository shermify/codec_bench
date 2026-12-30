# Neural Audio Codec Benchmark — Forensic Summary

Comparative findings across **12 neural codec paths** (plus **Opus 24k / 64k** classical anchors) evaluated on an RTX 5090 at 44.1 kHz stereo across:
- **7 synthetic forensic probes** (`runs/synthetic_full`, `runs/all_five`, `runs/levo2_synthetic`): Dirac impulses, 20 Hz–20 kHz log chirp + stepped HF tones, SMPTE/CCIF two-tone IMD, stereo phase/Haas/pure-side geometry, sustained harmonic pad + glissando, reverb tail + silence floor, and dense synthetic mix.
- **3 real music excerpts** (`runs/real_music_full`, `runs/real_music`, `runs/levo2_real_music`): *Ghost* (slammed `-8.0 dBFS` rock/metal chorus), *Killswitch* peak (`-10.8 dBFS` metalcore), and *Violin Concerto* (`24-bit/192 kHz` solo violin + orchestra).
- **High-gain guitar torture test** (`runs/killswitch_intro_full`, `runs/levo2_killswitch_intro`): *Killswitch* `0:00–0:15` (isolated high-gain open-string arpeggios with a clean ~7 kHz cabinet roll-off before cymbals enter at `1.5s`).
- **3 vocal + room acoustic benchmarks** (from `runs/phase1_bottleneck`): *Alicia Keys – Fallin'*, *Amy Winehouse – Rehab*, and *Childish Gambino – Redbone* (used for the acoustic continuity, reverb decay, and stem-separation audit).

---

## Quick Comparison (Real Music & Killswitch Intro)

| Codec | Paradigm | Rate / Dim | Params | Real MR-STFT ↓ | Real SI-SDR ↑ | KS Intro 1–4k / 4–10k SNR ↑ | Real CLAP-FAD ↓ | Shift Div ↓ | Gen-5 Drift ↓ | Perturb Slope ↓ |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`dac-44k`** | Conv + Snake + RVQ + GAN (dual-mono) | 15.5 kbps (86.1 Hz × 9cb) | 76.6M | **1.014** | +7.51 dB | 5.6 / **3.4 dB** | 0.0952* | **0.578** | **1.03×** | 0.41 |
| **`encodec-48k-24kbps`** | SEANet Conv + RVQ + GAN | 24 kbps (150 Hz × 16cb) | 14.9M | 1.086 | **+7.61 dB** | **6.0** / 3.2 dB | **0.0113** | 0.792 | 1.28× | 0.30 |
| **`encodec-48k-6kbps`** | SEANet Conv + RVQ + GAN | 6 kbps (150 Hz × 4cb) | 14.9M | 1.232 | +3.19 dB | 4.0 / 3.1 dB | 0.0193 | 0.946 | 1.10× | 0.30 |
| **`same-l`** | 4096× Transformer AE + Softnorm + GAN | 10.8 Hz × 256d (2,756 f/s) | 852.1M | 1.082 | +5.71 dB | 4.8 / 3.1 dB | 0.0165 | 0.761 | 1.32× | 0.67 |
| **`same-s`** | 4096× Chunked Transformer AE + GAN | 10.8 Hz × 256d (2,756 f/s) | 108.2M | 1.120 | +4.52 dB | 3.9 / 3.2 dB | 0.0355 | 0.743† | 1.37× | 0.42 |
| **`levo2-vae`** | 1920× Oobleck 1D Snake-Conv VAE (`kl=1e-4`) + GAN | 25 Hz × 64d (1,600 f/s) | 168.7M | 1.166 | +1.91 dB | 3.8 / 3.3 dB | 0.0261 | 0.836 | 1.58× | 0.27 |
| **`ace-step-1.5-vae`** | 1920× Oobleck 1D Snake-Conv VAE + GAN | 25 Hz × 64d (1,600 f/s) | 168.7M | 1.248 | +1.37 dB | 3.5 / 2.7 dB | 0.0229 | 0.864 | 1.49× | 0.33 |
| **`codicodec`** | Joint-Stereo STFT Consistency AE (**No GAN**) | 11.7 Hz × 64d (750 f/s) | 148.5M | 1.378 | -6.55 dB | 3.6 / 3.1 dB | 0.0209 | 0.901 | 1.23× | **0.24** |
| **`codicodec-discrete`** | Same + FSQ `[11,11,11,11]` (**No GAN**) | **2.38 kbps** (11.7 Hz) | 148.5M | 1.389 | -6.91 dB | 3.5 / 3.0 dB | 0.0218 | 0.941 | 1.27× | 0.27 |
| **`music2latent`** | Dual-Mono STFT Consistency AE (**No GAN**) | 10.8 Hz × 64d×2 (1,378 f/s) | 58.2M | 1.416 | -7.55 dB | 3.5 / 2.7 dB | 0.0846 | 0.920 | 1.21× | 0.29 |
| **`levo2-mixed`** | Mono MusicFM L6 RVQ + 39L ReFlow GPT-2 + Oobleck VAE | **0.35 kbps** (25 Hz × 1cb) | 1242.5M | 1.699 | -46.0 dB | 1.8 / 2.1 dB | 0.0723 | 0.893 | 1.72× | 0.13 |
| **`levo2-dual`** | HTDemucs Split + Dual Mono MusicFM RVQ + 16L Joint ReFlow + VAE | **0.70 kbps** (25 Hz × 2cb) | 1309.4M | 1.795 | -38.7 dB | -1.2 / -1.6 dB | 0.0697 | 1.083 | 1.98× | 0.05 |
| **`mucodec`** | Mono MuQ RVQ + Flow-Matching Mel-VAE + HiFi-GAN | **0.35 kbps** (25 Hz × 1cb) | 1482M | 1.916 | -46.7 dB | 0.2 / -1.3 dB | 0.0613 | 1.043 | 1.43× | **-0.02** |
| *`opus-64k` (anchor)* | *Classical MDCT / pure CELT* | *64 kbps (50 Hz)* | *—* | *0.863* | *+12.87 dB* | *11.0 / 7.5 dB* | *0.0024* | *0.716* | *1.19×* | *—* |

*\*`dac-44k` CLAP-FAD is skewed by `tanh` saturation on slammed `-8 dBFS` Ghost (`0.895`); Killswitch (`0.995`) and Violin (`0.9999`) are top-tier.*
*†`same-s` suffered a catastrophic shift blowup (`81.6` MR-STFT) on `01_impulse_transients` at `shift = 17` samples.*

---

## Per-Codec Forensic Notes

### 1. EnCodec (`encodec-48k-6kbps`, `encodec-48k-24kbps`)
- **Architecture:** 14.9M-param convolutional SEANet + Residual Vector Quantization (`1024` vocab, `150 Hz` / 320-sample hop, 48 kHz stereo with 1s chunk RMS normalization) + multi-scale STFT GAN discriminator.
- **Performance:** Surprisingly competitive baseline at 24 kbps on real music (`MR-STFT 1.086`, best neural `SI-SDR +7.61 dB` and `CLAP-FAD 0.0113`, solid `1–4 kHz` SNR `6.0 dB` on Killswitch intro). Very idempotent (`1.03–1.28×` Gen-5 drift). Struggles badly on pure HF tones (`-52 dB` at 16 kHz, smeared into broadband vertical curtains), crushes metal transients at 6–24 kbps (`0.79–0.83`), exhibits a hard 20 kHz brickwall cutoff, `+4.1 dB` SMPTE IMD, and `+10.9–11.5 dB` periodic modulation at its `150 Hz` frame rate. Over 10 generations, loses `-10 to -12.5 dB` of 10–20 kHz air.
- **Likely Causes:** Low codebook utilization (`7–11%` perplexity) and standard RVQ without factorized L2 normalization waste capacity on high-frequency phase/noise; STFT GAN pushes 8–18 kHz fizz over the Killswitch cab roll-off (`t = 0–1.5s`), while strided convs leak `150 Hz` grid modulation.

### 2. DAC (`dac-44k`)
- **Architecture:** 76.6M-param 1D convolutional encoder/decoder with periodic **Snake** activations, factorized L2-normalized RVQ with quantizer dropout (9 codebooks × `1024` @ `86.13 Hz`, 512-sample hop, 44.1 kHz; batched dual-mono stereo ≈ `15.5 kbps`), `tanh` output ceiling, + multi-period/multi-band STFT GAN.
- **Performance:** **Strongest overall neural waveform reconstructor.** Best neural MR-STFT on real music (`1.014`), Violin Concerto (`0.839`, `+12.47 dB` SI-SDR), Killswitch intro (`1.096`, `+4.59 dB` SI-SDR), and synthetic probes (`1.070`). Class-leading impulse sharpness (`-66.6 dB` pre-ringing, `1.48×` smear), shift invariance (`0.302` synth / `0.578` real), and idempotence (`1.01–1.03×` Gen-5 drift). **Quirks:** On slammed `-8 dBFS` *Ghost*, RMS drops `-1.32 dB`, presence dips `-1.9 dB`, and CLAP falls to `0.895`. Also shows curved Snake-conv aliasing arcs on the chirp (`-25.7 dB`), `86.1 Hz` (`+9.4 dB`) grid modulation, and randomized >4 kHz stereo phase (`IPD_h 1.47–1.54 rad`).
- **Likely Causes:** Quantizer dropout + factorized codes create an unusually clean coarse-to-fine RVQ information sieve and phase lock (explaining `1.01×` idempotence and `1.48×` impulse sharpness). The *Ghost* failure stems directly from the `tanh()` output ceiling combined with **no input gain normalization** (easily fixed by headroom scaling). Dual-mono processing explains >4 kHz IPD drift, and Snake activations + strided `ConvTranspose1d` drive the chirp aliasing arcs.

### 3. SAME-L & SAME-S (`same-l`, `same-s`)
- **Architecture:** Stability AI's transformer autoencoders (`852M` / `108M` params) at 44.1 kHz stereo with **4096× compression** (256-sample patches × 16 stride = `10.77 Hz`, `93 ms` per 256-dim continuous latent), `softnorm` bottleneck with Gaussian noise regularization (`mask_noise` / `noise_regularize`), semantic regularization, phase-aware losses, and GAN discriminators. `SAME-L` uses sliding-window `[1, 1]` attention + sinusoidal decoder blocks; `SAME-S` uses `chunk_size=32` chunked attention.
- **Performance:** `SAME-L` dominates clean acoustic music (*Violin Concerto*: `MR-STFT 0.880`, `+11.42 dB` SI-SDR), has near-ideal Gaussian in-distribution latents (`excess kurtosis +0.07`, `26.5%` SVD rank), cleanest silence floor (`-106.7 dBFS`), `-40 dB` stereo separation, and low IMD (`-23.3 / -61.4 dB`). **Weaknesses:** On high-gain metal (*Killswitch* intro), drops to `+2.74 dB` SI-SDR, softens pick attacks (`0.78`), sprays the **brightest 8–20 kHz fizz** over the `0–1.5s` guitar cab roll-off (`+1.32 dB` noisier flatness), scrambles >4 kHz stereo phase (`IPD_h 1.51 rad`), exhibits `+9–11 dB` grid modulation at both `10.8 Hz` (frame) and `172.3 Hz` (patch), has huge peak overshoots (`+4.9 dB` on slammed masters), highest perturbation slope (`0.67`), and accumulates `+3.1 dB` HF fizz over 10 loops. `SAME-S` adds `-30.5 dB` impulse pre-ringing and a **catastrophic shift-invariance explosion (`81.6` MR-STFT)** on impulses shifted by 17 samples.
- **Likely Causes:** `softnorm` + Gaussian noise injection creates a diffusion-friendly Gaussian manifold, *but* deterministic high-entropy micro-harmonics (distorted guitar) fall inside the noise ball + 93 ms frame window — forcing the GAN decoder to statistically re-synthesize HF fizz. `SAME-S`'s 17-sample explosion and pre-ringing likely stem from its chunked attention (`chunk_midpoint_shift`) and lack of sinusoidal decoder blocks.

### 4. ACE-Step 1.5 VAE (`ace-step-1.5-vae`)
- **Architecture:** 168.7M-param 1D convolutional Oobleck VAE (Snake activations, 48 kHz stereo, `1920×` downsampling `[2,4,4,6,10]` = `25 Hz`, 64-dim Gaussian VAE = `1,600 floats/s`, tiny empirical posterior `std ≈ 0.00028`) + GAN discriminator.
- **Performance:** Blazing fast (`RTF 0.009×`, 115× real-time), #1 transient preservation on real music (`0.99` / `1.05` Killswitch), strong synthetic MR-STFT (`1.243`), clean Gaussian latent (`kurtosis +0.02`), and 2× smoother perturbation tolerance than `SAME-L` (`0.33` vs `0.67`). **Not "near lossless":** Real-music `SI-SDR` averages only `+1.37 dB` (negative on *Ghost* and *Killswitch* peak), lags `DAC`/`EnCodec`/`SAME-L` by 5–9 dB in Sub/Bass/Low-Mid SNR while boosting warmth below 1 kHz (`+0.8–1.1 dB`), over-smooths texture (`Flat Δ -3.45 dB`), drifts `1.49×` over 5 loops, and shows severe synthetic anomalies: **+17.2 dB SMPTE IMD**, **-7.4 dB CCIF 1 kHz diff tone**, curved chirp aliasing arcs, `25 Hz` (`+10.8 dB`) grid modulation, and an elevated **`-60.7 dBFS` silence noise floor** (swamping the `-48 dBFS` quiet tone to `2.6 dB` SNR).
- **Likely Causes:** Tiny KL weight lets the 1D Oobleck conv bottleneck preserve punchy envelopes and smooth manifolds well for its DiT generator (explaining why ACE-Step 1.5 works well downstream), while Snake-conv upsampling + phase-tolerant perceptual/GAN training introduce strong nonlinear IMD, phase re-synthesis, and an elevated decoder bias/noise floor.

### 5. CoDiCodec (`codicodec`, `codicodec-discrete`)
- **Architecture:** Sony CSL Paris's 148.5M-param **GAN-free** joint-stereo (`4ch` complex STFT: `L_re, L_im, R_re, R_im`) Consistency Autoencoder at 48 kHz (`~11.7 Hz × 64d` = `750 floats/s`, 128× compression), trained with FSQ-dropout (`[11,11,11,11]`, `14,641` vocab) so the exact same weights serve continuous latents or **`2.38 kbps` discrete tokens** via 5-step parallel (or 2-step AR) consistency decoding.
- **Performance:** **Direct confirmation that GAN discriminators drive the 8–20 kHz guitar-cab fizz.** Virtually **zero hallucinated fizz** over Killswitch's `0–1.5s` cab roll-off (`Flat Δ -0.45 dB`), no 20 kHz brickwall, no periodic grid modulation spike, crisp transients (`0.98–1.01`), #1 neural CCIF IMD (`-94.2 dB`), #1 quiet `-48 dBFS` tone SNR (`31.5 dB`), #1 continuous effective SVD rank (`29.9%`), and **#1 latent perturbation smoothness (`0.23–0.24` slope)**. FSQ discretization to **2.38 kbps** costs almost nothing (`CLAP-FAD 0.0218` vs `0.0209`, beating `ACE-Step 1.5 VAE`). **Trade-offs:** Re-synthesizes absolute phase (`SI-SDR -5.0 to -6.9 dB`, so time-domain residuals don't cancel the music), lower 1–4 kHz real-music SNR (`3.1–3.6 dB`), `1.53×` synthetic Gen-5 drift, requires overlap-conditioned chunk decoding for 4+ min tracks, and **snapped our 16 kHz pure sine probe down to ~14 kHz** (bin-snapping hallucination on OOD pure HF tones).
- **Likely Causes:** Pure consistency loss in joint-stereo complex STFT space eliminates GAN fizz and aliasing while keeping locally coherent complex phase and stereo width. High compression (`128×` summary embeddings + frequency downsampling) + stochastic denoising explain the lower mid-band SNR, absolute-phase re-synthesis, and OOD pure-tone frequency snapping.

### 6. Music2Latent (`music2latent`)
- **Architecture:** 58.2M-param **GAN-free** 1-step complex-STFT Consistency Autoencoder (44.1 kHz, `4096×` / `10.77 Hz`, `64d` per channel processed as independent mono L/R streams = `1,378 floats/s`). *(Note: Music2Latent2 weights remain unreleased.)*
- **Performance:** Cleanest chirp in the entire neural suite (`-42.6 dB` aliasing/HD — beating `opus-24k`!), zero Killswitch cab-rolloff fizz (`Flat Δ +0.10 dB`), `-60.1 dB` hard-pan isolation, smooth perturbation slope (`0.27–0.29`), and good continuous idempotence (`1.21×`). **Weaknesses:** Independent L/R stochastic decoding completely decouples stereo phase (`IPD_mid 1.49`, `IPD_high 1.57` = random; `SI-SDR -7.6 dB`; weak real-music `CLAP-FAD 0.0846`), introduces STFT pre-ringing (`-35.9 dB`), and leaves a thin horizontal frequency notch near `~14.5 kHz`.
- **Likely Causes:** Same GAN-free advantage as CoDiCodec, directly crippled on stereo music by encoding/decoding L and R independently (the exact limitation CoDiCodec fixed).

### 7. MuCodec (`mucodec`)
- **Architecture:** 1.48B-param ultra-low-bitrate (`0.35 kbps`, `25 Hz × 1` RVQ codebook of `16,384`) codec: mono-averaged MuQ Conformer layer-7 encoder → 2D Flow-Matching Transformer (20 Euler steps over fixed 40.96s windows) → AudioLDM 48 kHz Mel-VAE + HiFi-GAN.
- **Performance:** Remarkable token-corruption immunity (`perturb slope ~0.0–0.18`), and can re-synthesize a rhythmically plausible groove at `0.35 kbps` (`0.11–0.20 kbps` empirical entropy). **Severe real-music breakdown:** Worst real-music MR-STFT (`1.916`), Mel-L1 (`6.68`), and `SI-SDR` (`-46.7 dB`); turns Killswitch's high-gain guitar into static (`-1.3 dB` presence SNR, `+4.9 dB` 14–20 kHz fizz), scoops `-3 dB` bass, **swallows the quiet solo violin passage**, destroys stereo (`-0.56 dB` hard-pan crosstalk, `20/20` sample Haas ITD error, `+36.4 dB` pure-side mono leak), and drifts `1.80×` over 5 loops. Slowest inference (`RTF 0.29–0.53×`).
- **Likely Causes:** Hardcoded mono averaging `(L+R)/2` before MuQ erases all real stereo; `0.35 kbps` semantic bottleneck starves the decoder of exact riffs/voicings, forcing flow-matching + HiFi-GAN to hallucinate texture and stereo from its training prior.

### 8. LeVo 2 / SongGeneration 2 (`levo2-vae`, `levo2-mixed`, `levo2-dual`)
- **Architecture (`lglg666/SongGeneration-Runtime`):** Three-stage evolution of MuCodec replacing AudioLDM Mel-VAE + HiFi-GAN with a 48 kHz stereo `1920×` (`25 Hz × 64d`) Oobleck 1D VAE (`autoencoder_music_1320k.ckpt`, `168.7M` params, `kl=1e-4`, EnCodec STFT discriminator, perceptual MR-STFT, `l1=0`):
  - **`levo2-vae`:** Direct stereo Oobleck encode → decode (posterior mode; `levo2-vae-sample` draws from the `post_std ≈ 0.049` Gaussian posterior with virtually identical metrics).
  - **`levo2-mixed` (`Flow1dVAE1rvq`, `1.24B` params, `0.35 kbps`):** Mono-averaged `(L+R)/2` MusicFM layer-6 → `1×16,384` RVQ @ `25 Hz` → 39L×1200d non-causal RoPE+AdaLN ReFlow GPT-2 (20 Euler steps, CFG=1.5, 40 s window) → Stereo Oobleck VAE.
  - **`levo2-dual` (`HTDemucs` + `Flow1dVAESeparate`, `1.31B` params, `0.70 kbps`):** HTDemucs splits stereo input into `vocal` and `bgm = drums + bass + other` → separate mono-averaged MusicFM encoders (vocal layer 7, bgm layer 3) → `2×16,384` RVQ @ `25 Hz` → 16L×2200d Joint ReFlow GPT-2 → Stereo Oobleck VAE.
- **Performance:**
  - **`levo2-vae` decisively outperforms `ace-step-1.5-vae` on the exact same 168.7M Oobleck blueprint:** Real-music MR-STFT **`1.166`** vs `1.248` (and `1.164` on Killswitch intro, edging out `same-l` `1.182` and tying `encodec-24k` `1.165`), `SI-SDR +1.91 dB`, `#1` transient sharpness (`1.00`), `#1` effective rank (`61.9%`, Gaussian kurtosis `-0.04`), smoother perturbation slope (`0.27` vs `0.33`), **-83.3 dBFS silence floor** (22.6 dB cleaner than ACE-Step's `-60.7 dBFS`), **6× cleaner quiet reverb tail (`0.983` vs `5.996`)**, and **37 dB cleaner SMPTE IMD (`-20.2 dB` vs `+17.2 dB`)**. On vocal+room tracks (*Alicia Keys*, *Amy Winehouse*, *Redbone*, *Violin Concerto*), `levo2-vae` hits `MR-STFT 0.91–0.99` and preserves room reverb widening (`ValWid`) and `IACC` almost identically to the original. Trade-offs: `-2.8 dB` softer 14–20 kHz air, `25 Hz` (`+11.3 dB`) Oobleck grid modulation, Snake chirp aliasing (`-21.5 dB`), and >4 kHz IPD randomization (`1.50 rad`).
  - **`levo2-mixed` (`0.35 kbps`) is a major upgrade over original `mucodec` (`MR-STFT 1.699` vs `1.916`, `Mel-L1 4.89` vs `6.68 dB`, Killswitch intro SNR `+1.8 / +2.1 dB` vs `+0.2 / -1.3 dB` with zero HF fizz)** — proving the 1D Stereo Oobleck VAE + ReFlow GPT-2 dramatically beats AudioLDM Mel-VAE + HiFi-GAN. However, because MusicFM mono-averages `(L+R)/2`, it scores **zero left/right localization** (`ILD_r = +0.02`, `-1.6 dB` hard-pan crosstalk, `20/20` Haas ITD error), collapses Probe 06 reverb tail to mono (`SM_late = -15.7 dB, IACC = 0.947`), and hallucinates anti-phase stereo (`+6.44 dB` excess Side) on *Violin Concerto*.
  - **`levo2-dual` (`0.70 kbps`) exposes the exact cost of HTDemucs dual-track separation:** On vocal pop/rock/R&B (*Ghost* `1.626` vs `1.656`, *Alicia Keys* `1.880` vs `2.205`, *Redbone* `1.829` vs `1.886`), splitting vocals buys cleaner vocal articulation and melody separation. **But it catastrophically damages room reverb, acoustic continuity, and non-vocal instruments:**
    1. **Vacuum-gating of reverb tails:** On *Alicia Keys – Fallin'* and *Redbone*, `levo2-dual` explodes Side dynamic range from `12–14.5 dB → 32.7–35.2 dB` and **flips valley stereo widening (`ValWid`) negative (`+4.0 → -9.3 dB`, `+11.2 → -4.0 dB`)** — literally gating out room reverb between vocal phrases (while `levo2-vae` alone preserves `+4.6` / `+11.5 dB` cleanly).
    2. **Instrumental breakdown:** On *Killswitch* intro (zero vocals, high-gain guitars), Demucs vocal bleed (`-41.7 dBFS`) plus shallow `layer 3` BGM tokens drops `1–4k / 4–10k SNR` to `-1.2 / -1.6 dB`, sprays `+5.2 dB` of 14–20 kHz fizz (`Flat Δ +2.61 dB`), and amplifies Gen-5 drift to `2.39×`.
    3. **Still zero true localization (`ILD_r = -0.03`, `-1.3 dB` hard-pan crosstalk, `19/20` Haas ITD error):** Both vocal and BGM encoders still mono-average `(L+R)/2`, so stereo placement is purely hallucinated from semantic priors.

### 9. Classical Anchors (`opus-24k`, `opus-64k`)
- **Performance:** `opus-24k` drops into **Hybrid mode (SILK speech LPC <8 kHz + starved CELT)** on stereo music, causing an 8 kHz seam and crackly upper-band artifacts (`+2.65 dB` peak overshoot on slammed masters). **`opus-64k` (pure fullband CELT)** sets the true perceptual ceiling: `MR-STFT 0.863`, `CLAP-FAD 0.0024`, `+12.9 dB` SI-SDR, and **+5 to +6 dB higher 1–10 kHz SNR than every neural codec tested** — illustrating how much acoustic fidelity neural codecs still trade away for differentiable/generative-friendly latents.

---

## Acoustic Continuity, Reverb & Spatial Localization Audit (Codecs vs. Phase 1/2 vs. Suno)

Directly measuring **time-resolved stereo panning (`ILD_r`)**, **time-resolved room-width / diffuse-tail tracking (`SM_r`)**, **reverb decay accuracy (`Probe 06`)**, and **vocal-gap stereo widening (`ValWid`, `IACC_jump`)** across all 12 codecs, our Phase 1/2 experiments, and Suno `Replace 2/3` untouched tails isolates *where* acoustic continuity actually dies:

| System / Stage | Real `IPD_mid` ↓ | `ILD_r` (300–4k / 4k–12k) ↑ | `SM_r` (300–4k / 4k–12k) ↑ | Probe 06 Deep Tail (`2.5–3.5s`) | Vocal-Gap Reverb (`ValWid` on *Fallin'* / *Violin*) |
|---|---:|---:|---:|---:|---|
| *Original / `opus-64k`* | *0.40 rad* | *+0.97 / +0.98* | *+0.98 / +0.80* | *+0.05 dB (IACC 0.03)* | *`+4.03` / `+3.43 dB` (steady)* |
| **`levo2-vae`** *(25 Hz × 64d)* | 1.04 rad | +0.62 / +0.65 | **+0.97 / +0.78** | **+2.7 dB (IACC 0.11)** | **`+4.60` / `+3.61 dB` (intact!)** |
| **`ace-step-1.5-vae`** *(25 Hz × 64d)* | 1.03 rad | +0.75 / +0.73 | **+0.98 / +0.73** | **+22.7 dB** *(swamped by -61 dBFS floor)* | `+3.47 dB` (*Violin*) |
| **`same-l`** *(10.8 Hz × 256d)* | **0.90 rad** | **+0.86** / +0.46 | +0.96 / +0.69 | -7.8 dB *(gated below -55 dBFS)* | `+3.30 dB` (*Violin*) |
| **`codicodec`** *(11.7 Hz × 64d, No GAN)* | 1.30 rad | +0.40 / +0.63 | +0.75 / +0.66 | **+1.2 dB (IACC 0.04)** | `+2.87 dB` (*Violin*); `+3.67` at PCA-256 |
| **`dac-44k`** *(dual-mono 15.5 kbps)* | **0.78 rad** | +0.73 / +0.81 | +0.92 / +0.32 | +5.5 dB | `+3.37 dB` (*Violin*; collapses at 1–2 cb) |
| **`encodec-48k-24kbps`** | **0.75 rad** | **+0.90 / +0.87** | +0.73 / +0.10 | -0.9 dB *(**mono-collapsed** IACC 0.91)* | `+2.17 dB` (*Violin*) |
| **`levo2-mixed`** *(mono 0.35 kbps)* | 1.43 rad | **+0.02 / +0.05** | +0.28 / +0.41 | +4.6 dB *(**mono-collapsed** IACC 0.95)* | `+12.84` / `-1.65 dB` *(hallucinated)* |
| **`levo2-dual`** *(Demucs + mono 0.70 kbps)* | 1.38 rad | **-0.03 / -0.04** | +0.46 / +0.50 | +7.2 dB *(hallucinated tail)* | **`-9.27 dB`** (*Fallin'*, `S_dyn` 35 dB **gated!**) |
| **`Phase 2 DiT`** *(mono MERT-v2 → CoDi PCA-256)* | 1.14–1.22 | **-0.02 / -0.03** | +0.26 / +0.33 | — | `+8.77 dB`, `IACC_jump` **4× worse** (`0.04 → 0.17`) |
| **`Suno Replace 2/3`** *(untouched re-decoded tail)* | 1.27–1.42 | **+0.24 / +0.47–0.65** | **+0.70–0.74 / +0.79–0.87** | — | **`IACC_jump` 0.05–0.09, `ValWid` +1.4 to +2.9 dB** |

**Four concrete causal lessons:**
1. **Modern continuous joint-stereo VAEs (`levo2-vae`, `codicodec`, `same-l`) do NOT cause the total collapse of reverb or acoustic continuity** — `levo2-vae` preserves concert-hall decay, valley stereo widening, `IACC`, and `SM_r = +0.97` almost transparently.
2. **Mono semantic bottlenecks (`levo2-mixed`, `levo2-dual`, `mucodec`, `MERT-v2 -> DiT`) are the #1 killer of localization and room continuity:** Averaging `(L+R)/2` drops `ILD_r` to `~0.00` and forces the renderer to hallucinate stereo space from scratch every phrase or chunk. By contrast, **Suno's 25 Hz latent/token stream explicitly carries joint-stereo `Side/Mid(f, t)` (`r = +0.70–0.87`) and signed `ILD` panning (`r = +0.47–0.65`)** even while its Stage 2 vocoder re-synthesizes absolute phase — proving you do *not* need sample-exact phase preservation to maintain rock-steady acoustic space, but you *do* need explicit joint-stereo spatial cues in the generative conditioning stream.
3. **HTDemucs stem splitting (`levo2-dual`) actively strips and gates shared room reverb (`ValWid: +4.0 → -9.3 dB`, `S_dyn: 12 → 35 dB`):** Any pipeline that separates stems before encoding destroys the shared room impulse response (RIR) and early reflections coupling vocals to instruments.
4. **In cascaded / latent-diffusion models (Phase 2), acoustic continuity also breaks from (a) unanchored chunk-to-chunk spatial drift (`IACC_jump` 4×) and (b) truncating low-variance spatial coherence axes (`codi_pca_k256` already drops concert-hall `MSC` `0.53 → 0.30`):** Retaining a persistent low-rate global/slowly-varying **acoustic-space / room-context conditioning** (bandwise `S/M`, `ILD`, `IACC`, and decay profile) alongside causal/context-anchored 25 Hz joint-stereo latents directly targets every failure mode measured above.

---

## Generative Learnability Forensics: Reconstruction Quality ≠ Diffusion Learnability

Codec reconstruction benchmarks alone miss a critical failure mode: whether a generative DiT can actually learn fine micro-timing in the latent space. Controlled `~100M`-param Two-Stream Teacher-Forced Flow-DiT head-to-head pilots ([runs/base_pilot/eval_v3/](file:///home/daniel/Projects/codec_bench/runs/base_pilot/eval_v3/), [runs/acestep_pilot/eval_v3/](file:///home/daniel/Projects/codec_bench/runs/acestep_pilot/eval_v3/), plotted in [codi_vs_acestep_v3_head2head.png](file:///home/daniel/Projects/codec_bench/runs/acestep_pilot/eval_v3/codi_vs_acestep_v3_head2head.png)) on identical `64.3 hrs` lossless studio data (`749` train / `54` unseen-artist val) revealed a decisive gap between **holographic chunk slots** and **time-localized frames**:

| Property / Held-Out Metric (8 Unseen Artists) | `CoDiCodec` (`1.46 Hz` × `8` slots × `64D`) | `ACE-Step 1.5 VAE` (`25 Hz` × `64D`, patch `2 → 80 ms`) |
|---|---|---|
| **Intra-chunk / adjacent-token correlation** | `+0.011` *(mutually orthogonal slots)* | **`+0.295`** *(`26×` stronger local continuity)* |
| **Temporal localization of a single slot** | **100% holographic** (`0.11–0.15` across all `8×85 ms` bins) | **Strictly time-localized** (`40 ms` / `80 ms` frames) |
| **Per-dim std spread / DC offset range** | `0.48–2.06` (`4.3×`), `[-1.21, +1.65]` | **`0.60–1.04` (`1.74×`)**, `[-0.58, +0.69]` |
| **Sub-block crop phase augmentation** | `1×` *(rigid `683 ms` chunk boundaries)* | **`16×` free `40 ms` shifts** per `640 ms` block |
| **Best Unseen Val `ar_clean` (overfitting)** | `1.3819` @ step `1,500` *(overfits → `1.452` by `3k`)* | **`1.2901`** @ step `6,000` *(0 overfitting, `mtl=1.219`)* |
| **Denoising gain vs LMMSE (`t=0.40 / 0.60`)** | `+24.1% / +17.8%` | **`+32.6% / +27.2%`** |
| **Fine micro-timing gain (`t=0.80 / 0.90 / 0.95`)** | `+5.3% / +0.9% / -0.2%` *(hits floor)* | **`+11.1% / +3.5% / +0.8%`** *(`2.1–3.9×` stronger)* |
| **Rhythmic Pulse (`PulseAC`, GT `0.48–0.50`)** | `0.094` (`Pure SDE`) / `0.104` (`HCFG 1.25`) | **`0.220–0.386`** (`Pure`) / **`0.487`** (`HCFG 1.25`) |
| **Listening verdict (Ghost, Killswitch, Fallin')** | Clean timbre/acoustics, but persistent `683 ms` micro-timing scrambling | **Scrambling completely gone**; locked drum/guitar groove + intact room (`SM_tail -4.6`, `Bloom +1.29`, `ValWid +3.57`, `S/M_N 0.99`, `Anti% 1.5%`) |

**Key lesson:** Despite `CoDiCodec`'s top-tier GAN-free reconstruction and perturbation smoothness, packing `683 ms` holographically across 8 orthogonal slots forces all sub-second micro-timing into the razor-thin `t = 0.80–0.95` noise regime where a Flow-DiT cannot cleanly resolve note/transient order. Strictly time-localized `25 Hz` Oobleck latents solve both micro-timing learnability and boundary memorization while preserving full commercial stereo acoustics natively when trained on clean lossless audio. *(Because `levo2-vae` shares the exact same `25 Hz × 64D` Oobleck blueprint with a `22.6 dB` lower silence floor and `37 dB` cleaner IMD, it is a natural drop-in upgrade candidate for production scale.)*

---

## Macro-Block Architecture Forensics: Causal vs. Bidirectional vs. Semi-AR (`runs/metal_pilot/`)

Isolating the generator architecture on an in-distribution narrow-metal corpus (`ACE-Step 1.5 VAE`, `~102M`-param RoPE+AdaLN Flow-DiT, LMMSE skip, `50/50` high-`t` shifted schedule, identical audio budget per step) revealed sharp trade-offs across generation horizons:

### 1. Narrow-Metal v1 (`34.2 hrs`, `20.48 s` window, `3.84 s` prefix → `16.64 s` cont, `12k` steps)
- **Full-Window Bidirectional (`bidir_12k`)** (`val = 1.2687`, `14.3 min` train, `0.18–0.34 s` infer) vs **`0.64 s` Two-Stream Block-Causal (`causal_12k`)** (`val = 1.2377`, `28.2 min` train, `4.5–8.3 s` infer).
- **Finding:** Bidirectional delivered stronger global dynamics and `25×` faster inference, *but* without song-position awareness it prematurely ended *Trivium – In Waves* on a sustained final chord at `~10 s`. Causal stayed locked locally (`PulseAC 0.259` vs `0.104`), but accumulated rollout drift and lacked multi-bar phrasing arcs.

### 2. Expanded Narrow-Metal v2 (`43.37 hrs` / `495` train + same `66` held-out val, `30.72 s` window, `5.12 s` prefix → `25.60 s` cont, `pos_cue`, `10k` steps)
Adding `115` new metal tracks (`63` Lamb of God, `42` Avenged Sevenfold, `10` Disturbed), widening context to `30.72 s`, and conditioning on a 2-float song-position / seconds-to-end cue (`pos_cue = [center_frac, min(sec_rem, 30s)/30s]`) enabled a controlled 3-way Semi-AR block-size ablation ([semiar_3way_comparison.png](file:///home/daniel/Projects/codec_bench/runs/metal_pilot/eval_semiar/semiar_3way_comparison.png), [semiar_3way_metrics.json](file:///home/daniel/Projects/codec_bench/runs/metal_pilot/eval_semiar/semiar_3way_metrics.json)):

| Model (`102.33M`, `10k` steps, zero overfitting) | Val AR (`alb`/`bnd`) | Uncond MSE | `t=0.15` / `t=0.90` | 8×30.7s Infer (`hcfg150`) | `SM_tail` / `ModA` / `ValW` | `Anti%` | Own `Seam` | `Tonal` / `PulseAC` | `EndΔ` (25.6s) |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| *Studio GT Oracle* | — | — | — | — | `-5.93 / 0.29 / +3.44` | `0.1%` | `0.99` | `0.789 / 0.555` | `-0.05 dB` |
| **`0.64 s` Causal** (`8` tok, `sde25`) | **`1.2251`** (`1.220`/`1.251`) | `1.3469` | **`1.030`** / `1.174` | `12.49 s` (`20×` RT) | `-4.25 / 0.25 / +1.29` | **`0.0%`** | `0.90` | **`0.783 / 0.407`** | `+0.03 dB` |
| **`2.56 s` 1–2 bar** (`32` tok, `sde25`) | `1.2490` (`1.244`/`1.272`) | `1.3052` | `1.108` / `1.173` | `3.17 s` (`78×` RT) | `-4.94 / 0.27 / +1.50` | **`0.0%`** | `1.31` | `0.701 / 0.170` | `-0.20 dB` |
| **`5.12 s` 4-bar** (`64` tok, `sde25`) | `1.2535` (`1.249`/`1.275`) | **`1.2919`** | `1.125` / **`1.172`** | **`1.60 s`** (`154×` RT) | `-5.06 / 0.27 / +1.54` | **`0.0%`** | `0.94` | `0.702 / 0.121` | `-0.04 dB` |
| **`5.12 s` 4-bar** (`64` tok, `ode`) | *(same ckpt)* | *(same)* | *(same)* | **`1.61 s`** (`153×` RT) | **`-5.26 / 0.29 / +2.61`** | **`0.0%`** | **`0.82`** | `0.725 / 0.106` | `+0.27 dB` |

**Key empirical & critical-listening findings:**
1. **Data diversity + `30.72 s` context + `pos_cue` paid off immediately:** `0.64 s` causal val MSE dropped `-0.0126` (`1.2377 → 1.2251`), `PulseAC` jumped `0.259 → 0.407`, `Anti%` hit `0.0%`, premature endings disappeared completely (`EndΔ -0.20 to +0.27 dB`), and strictly OOD *Ghost* improved noticeably even though the added bands were closer to metalcore/groove/thrash (notably Avenged Sevenfold's melodic vocal harmonies + Disturbed's anthemic choruses).
2. **Smaller chunks (`0.64 s`) do NOT guarantee sharper short-term transients:** On *Megadeth – We'll Be Back* (where a `-24.4 dB` pause at `3.5–4.5 s` leaves only `~0.6 s` of guitar solo before the `5.12 s` cutover), `0.64 s` immediately flubs the guitar pick attack, whereas `2.56 s` and `5.12 s` preserve crisp attack across the opening seconds.
3. **Intra-block stability vs. hypermeasure phrasing trade-off:**
   - **`5.12 s` (4-bar hypermeasure)** earned the **highest overall musical score** (`8×` faster, lowest `Seam = 0.82` on ODE, exact GT acoustic matches on `ModA/cPrs/S/MN`, full multi-bar vocal/chorus sweeps on *Metallica* and OOD *Ghost*, and **`5.12 s` ODE was the only model to catch *Trivium*'s lower syncopated tail resolution note at `5–6 s`** across the seam). However, on Megadeth's high-transient solo under `sde25`, `5.12 s` lost pick attack around `6–7 s` (1–2 s into its block) and degraded in later blocks.
   - **`2.56 s` (1–2 bar)** stayed **transient-stable longest** on Megadeth (recovering cleanly into `10–12 s` with noticeably better late audio than `5.12 s`), *but* cutting mid-phrase caused the worst hard-boundary structural cliffs (`Seam 1.31` median, `4.69` cliff on *Ghost*).
   - **Sampler matters for delicate musical timing:** Deterministic **ODE** preserved *Trivium*'s fragile syncopated `5–6 s` tail pickup and sustained full-band energy (`EndΔ -0.65 dB` vs `-4.46 dB` for `sde25`), pointing toward **hybrid ODE/SDE schedules** and **boundary overlap collars** as high-leverage zero-retrain inference tests.

### 3. Multi-Seed Variance, Hybrid Samplers & Boundary Overlap Collars (`runs/metal_pilot/eval_multiseed_samplers/`)
Evaluating `15` inference configs × `8` anchors × `4` seeds (`480` rollouts, zero retraining; [multiseed_samplers_comparison.png](file:///home/daniel/Projects/codec_bench/runs/metal_pilot/eval_multiseed_samplers/multiseed_samplers_comparison.png)) separated real behavior from single-seed variance:
- **Multi-seed confirmation:** OOD *Ghost* gains held across multiple random seeds (`s42/101/202`), while `SDE25` produced occasional `~4.6` cliff seeds on *both* `2.56 s` (`4.69`) and `5.12 s` (`4.59`).
- **2nd-order Heun ODE (`24` steps, `2.38 s/8`) beats 1st-order Euler & SDE25:** Raised `b512` `Tonal` (`0.711 → 0.737`), `ValW` (`+2.7 → +3.1 dB`), and pick-attack retention (`Atk 1.49 → 1.49`, zero decay), while comparing `ODE→SDE` (`1.50 → 1.43`) vs `SDE→ODE` (`1.46 → 1.46`) proved **late SDE (`t ≥ 0.60`) actively blurs sharp transients**.
- **Long-horizon (`12–30 s`) stability & overlap collar (`b256_collar4`):** Direct human listening across `12–30 s` revealed a key stability edge: when models begin drifting late in the continuation, **`5.12 s` tends to lose rhythm permanently**, whereas **`2.56 s` stays more stable and can partially self-recover**. Adding a **`0.32 s` (`4`-token) RePaint-release overlap collar (`b256_collar4_ode`)** — stepping back 4 tokens, softly anchoring the overlap through `t=0.65` with a `[1.0, 0.75, 0.50, 0.25]` ramp, then jointly denoising `t ∈ [0.65, 1.0]` — cut `P90 Seam` to **`1.87`** (lowest of all macro-block configs) and eliminated *Ghost*'s `4.69` cliffs across all 4 seeds (`GhMax = 0.86`), making **`b256_collar4`** a top contender. Naive half-stride `5.12 → 2.56 s` discarding was retired (caused `-18 dB` premature fade-outs on some seeds).

### 4. Controlled 3-Way Latent-Space Shootout: `ACE-Step 1.5 VAE` vs `LeVo2-VAE` vs `SAME-L` (`runs/metal_pilot/eval_vae_3way/`)
Trained matched `102M` 4-bar Semi-AR DiTs (`10k` steps, zero overfitting, identical `495`-train / `66`-val metal split) on all three continuous autoencoders ([vae_3way_comparison.png](file:///home/daniel/Projects/codec_bench/runs/metal_pilot/eval_vae_3way/vae_3way_comparison.png)):

| Latent Space (`10k` steps, `Heun ODE`, `8×2` rollouts) | Cache (`adj_corr` / `eff_rank`) | Val AR (`alb`/`bnd`) | Per-`t` % Below LMMSE (`t40`/`t80`/`t90`) | `Seam` (med/P90) | `Tonal` | `Pulse` (`Triv`) | `Atk` E→L (`Mega` E/M/L) | Human Listening Verdict |
|---|---|---|---:|---:|---:|---:|---|---|
| **`ACE-Step 1.5`** (`25 Hz×64D`, `5.12 s`) | `+0.295` / `62.5%` | `1.254` (`1.249`/`1.275`) | `+33.5% / +12.8% / +4.2%` | **`0.96 / 1.90`** | `0.744` | `0.110` (`0.401`) | `1.48→1.48` (`1.62/1.53/1.43`) | **Overall Winner** — most faithful reproduction of original studio timbre; zero MuEncoder baggage |
| **`LeVo2-VAE`** (`25 Hz×64D`, `5.12 s`) | `+0.160` / **`92.1%`** | `1.262` (`1.256`/`1.295`) | `+33.5% / +12.1% / +3.4%` | `1.20 / 2.38` | **`0.745`** | **`0.113`** (**`0.567`**) | `1.46→1.43` (**`1.74/1.57/1.69`**) | **Close #2** — crispest pick attack & Trivium syncopation, slightly less faithful timbre & softer OOD vocals |
| **`SAME-L`** (`10.8 Hz×256D`, `5.20 s`) | **`+0.344`** / `43.2%` | **`1.072`** (`1.067`/`1.097`) | **`+45.0% / +20.4% / +6.1%`** | `1.30 / 2.83` | `0.707` | `0.076` (`0.081`) | `1.38→1.42` (`1.67/1.46/1.42`) | **Fell flat sonically** — despite `+45%` MSE gain & surprising OOD vocal carry (even with instrumental-heavy pretraining), `0.67` perturb slope + `93 ms` hop + GAN sheen hurt fidelity & rhythm |

- **Takeaway:** Reconstruction MSE/MR-STFT rank (`SAME-L` > `LeVo2-VAE` > `ACE-Step`) **inverts** under generative diffusion! `ACE-Step 1.5 VAE` remains our preferred generator latent on fidelity-to-timbre, with `LeVo2-VAE` a close second and `SAME-L` proving that high perturbation sensitivity (`0.67`) + coarser `93 ms` frame rate penalize generative quality even when semantic alignment dramatically lowers latent MSE.

---

## Deterministic DSP Open-Dataset Forensic Audit (`data_prep/`, Zero-LLM Pipeline)

Built a reusable pure-DSP data-prep & curation toolset ([data_prep/](file:///home/daniel/Projects/codec_bench/data_prep/README.md): `dsp_forensics.py`, `quality_gates.py`, `fetch_samples.py`, `audit_datasets.py`) computing ~50 physical/MIR features/track (`~0.33 s/track` on 12 cores, zero VLM/LLM scoring) and audited **251 stratified tracks across 8 datasets** against studio lossless FLAC and MUSDB18-HQ WAV anchors ([dataset_forensic_dashboard.png](file:///home/daniel/Projects/codec_bench/runs/dataset_audit/dataset_forensic_dashboard.png), [audit_summary.json](file:///home/daniel/Projects/codec_bench/runs/dataset_audit/audit_summary.json)):

| Dataset (Source) | N | GOLD / SILV / **USBL** / BRNZ / REJ | Med kbps | Med `BW40` | Cliff `≤16.5k` | `HF Stereo Collapse` | Med `Hole%` | `LUFS` / `Crest` | `SM_tail` / `ValW` / `S/M_Noise` |
|---|---:|---|---:|---:|---:|---:|---:|---|---|
| `studio_ref` (Local FLAC) | 40 | 80 / 20 / **100%** / 0 / 0 | 1004 | 20.6 kHz | 0% | **0%** | 0.2% | -11.3 / 13.9 | -4.1 / +5.0 / **1.06** |
| `musdb18_hq` (Lossless WAV) | 13 | 85 / 8 / **92%** / 0 / 8* | 1411 | 20.8 kHz | 0% | **0%** | 0.3% | -16.6 / 19.6 | -5.3 / +6.2 / 0.84 |
| `suno_ref` (Local WAV) | 13 | 69 / 8 / **77%** / 8 / 15 | 1536 | 20.2 kHz | 8% | 8% | 0.0% | -14.0 / 14.6 | -1.8 / +4.3 / 0.66 |
| `song_describer` (Curated MTG) | 30 | 60 / 37 / **97%** / 0 / 3 | **320** | **20.0 kHz** | 7% | 13% | 0.6% | -11.4 / 14.0 | -5.8 / +4.9 / 0.95 |
| `mtg_jamendo` (UPF CDN 320k) | 40 | 48 / 42 / **90%** / 5 / 5 | **320** | **20.0 kHz** | 8% | 8% | 1.3% | -11.2 / 13.7 | -1.5 / +3.5 / 0.82 |
| `jam_alt` (Vocal VBR MP3) | 35 | 6 / 89 / **94%** / 6 / 0 | 193 | 18.5 kHz | 3% | 26% | 0.3% | -10.1 / 13.5 | -4.0 / +7.4 / 0.60 |
| `fma_full` (CC Archive) | 40 | 0 / 55 / **55%** / 22 / 22 | 148 | 16.0 kHz | **55%** | 10% | 3.1% | -14.3 / 16.9 | -7.2 / +3.5 / 0.57 |
| `jamendo_maxcaps` (HF 362k) | 40 | 0 / 2 / **2%** / 88 / 10 | **96** | **15.2 kHz** | **95%** | **60%** | **7.7%** | -13.0 / 15.9 | -3.3 / +4.2 / **0.05** |

*(`musdb18_hq` sole reject is 1 track `<25 s`.)*

**Key empirical & ear-verified findings:**
1. **Direct confirmation of the "deep-fried open data" hypothesis:** `amaai-lab/JamendoMaxCaps` (362k tracks, the most widely downloaded HF Jamendo mirror used by open models) is **96 kbps MP3** — **95%** have a hard brickwall cliff `≤16.5 kHz`, **60%** suffer `HF_STEREO_COLLAPSE` (MP3 intensity stereo collapses `4–16 kHz` side energy, crashing median `S/M_Noise` to **`0.05`** vs studio `1.06` and official CDN MTG-Jamendo `0.82`), and even its top-scoring sample has audible hi-hat/synth swirl. Only **2%** pass usable gates.
2. **Official UPF/Freesound CDN `MTG-Jamendo` (`320 kbps` MP3, 55.6k tracks) & `SongDescriber` are technically viable (`90–97%` usable)**, with full `20.0 kHz` bandwidth, intact stereo air (`S/M_Noise 0.82–0.95`), and clean dynamics — though ear checks also surfaced **hidden low-bitrate transcodes** (`8–13%` `HF_STEREO_COLLAPSE` even inside `320 kbps` files, undetectable via `ffprobe` alone), **non-music contamination** (underwater hydrophone bubbling inside SongDescriber `1070256`), and **musicality/arrangement variance** (stock ukulele muzak vs real commercial tracks) that require a Stage-2 specialist content/vocal filter.
3. **`FMA Full` is heavily degraded (`55%` usable, `22%` hard rejects)** with `148 kbps` median bitrate, `55%` brickwall cliffs `≤16.5 kHz`, and experimental noise/drone/chipmunk artifacts (`fma_full_s03_r0011`, `fma_full_s02_r0089`). **`Jam-ALT`** (`193 kbps` VBR vocal MP3s) is `94%` usable (`SILVER`), with strong vocal stereo depth (`ValWid +7.4 dB`) but `26%` LAME VBR intensity-stereo collapse above ~6 kHz.
4. **Ear-calibration prevented acoustic false positives:** Initial listening caught two clean `320 kbps` solo acoustic instruments (`mtg_151150` solo piano, `1007274` fingerpicked guitar) falsely flagged for `<12 kHz` bandwidth; exempting gradual harmonic roll-off (`cliff == 0`, lossless or `≥192 kbps`, `tonality ≥ 0.95`, `hpss_harm ≥ 0.90`, `centroid < 750 Hz`) as `SOFT_ACOUSTIC_ROLLOFF` cleanly preserved them (`SILVER`) while keeping true garbage (`fma_full_s03_r0011` noise, `1070256` pond ambience) in `REJECT`.

---

## Production 20k+ Data-Prep Pipeline, Economics & `gemini-embedding-2` vs `MuQ-MuLan` Shootout (`data_prep/`)

Pivoted away from degraded open datasets to a self-owned **20k+ commercial-grade corpus** processed by a resumable 6-stage SQLite→Parquet pipeline ([data_prep/run_pipeline.py](file:///home/daniel/Projects/codec_bench/data_prep/run_pipeline.py), [data_prep/README.md](file:///home/daniel/Projects/codec_bench/data_prep/README.md)) and validated end-to-end on a 100-track stratified pilot ([pilot_inspection_report.md](file:///home/daniel/Projects/codec_bench/runs/pipeline_pilot_100/pilot_inspection_report.md), [pilot_economics.json](file:///home/daniel/Projects/codec_bench/runs/pipeline_pilot_100/pilot_economics.json)) plus a 15-track × 1,262-tag embedding shootout ([gemini_vs_mulan_report.md](file:///home/daniel/Projects/codec_bench/runs/embed_shootout/gemini_vs_mulan_report.md)):

### 1. Measured Throughput & 20,000-Track Economics (`18` CPU cores + `RTX 5090`)
| Stage | Engine / Compute | Measured `s/track` | Local 20k Est (`18c + 5090`) | Optimized 20k Est (`Local Dumps` / `200c GCP`) |
|---|---|---:|---:|---:|
| **Stage 0** Ingest, SHA-256 & Lossless-First Dedup | CPU (`total_cores - 2`) | `0.0036 s` | `1.2 min` | `0.1 min` (`200c`) |
| **Stage 1** Deterministic DSP Forensics & Gating | CPU (`total_cores - 2`) | `0.425 s` | **`2.36 hrs`** | `12.9 min` (`200c`) |
| **Stage 2** Metadata (MusicBrainz) | Live API vs Local Dump | `4.79 s` (API) | `26.6 hrs` (API) | **`~2–3 min`** (`mb_local.py` SQLite) |
| **Stage 3** Lyrics Waterfall (LRCLIB → Embedded) | Live API vs Local Dump | `0.075 s` (API) | `25 min` (API) | **`~30 s`** (LRCLIB SQLite dump) |
| **Stage 4** Unified Async GPU Pass | **RTX 5090** (`PyAV` 4-thr prefetch) | **`0.869 s`** | **`4.83 hrs`** (`~4,140 trk/hr`) | *(No cloud GPU needed)* |
| **Stage 5** Multimodal Audio Tags + 6-Slot Assembly | **`gemini-embedding-2` Batch API** | async 50% off | **~\$62–\$125** (`30–60 s`/trk) | *(+ optional 20 s vocal stem)* |

- **GPU sub-stage breakdown (`0.862 s/trk` steady-state, `0.007 s` decode wait):** `beat_this` beats+downbeats `0.137 s`, `HDEMUCS_HIGH_MUSDB_PLUS` 4-stem `bf16` `0.436 s`, `MMS_FA` `bf16` vocal CTC alignment `0.219 s`, `faster-whisper` (`large-v3-turbo`, lazy fallback) `1.84 s` only when lyrics missing on vocal tracks.
- **Ear-verified vocal alignment:** Monotonic stanza-windowed `MMS_FA` on isolated `HDEMUCS` vocals achieved **`0` non-monotonic lines across 99 tracks**, median LRCLIB agreement **`0.37 s`** (`0.10–0.18 s` on *Ghost*, *Metallica*, *Gloryhammer*, *TOOL – Jambi*), and ear-verified lock even on extreme screamed metal (*Lamb of God – For Your Malice*).

### 2. Embedding Shootout: `gemini-embedding-2` (3072D) vs `MuQ-MuLan-large` (512D) vs `LAION-CLAP`
- **`laion/larger_clap_music` (HF):** Broken/untrained projection weights in HF checkpoint (`cos ≈ 0.001`) — disqualified.
- **`MuQ-MuLan-large` (`xlm-roberta-base` text tower):** Fails both genre (`power_metal` hub collapsed Metallica, Killswitch, Lamb of God, Periphery, TOOL) and audio-engineering text clustering (`plate reverb` nearest neighbors included `anarchic satire (0.89)` and `gamelan footwork (0.88)`!) — retired from default Stage 4.
- **`gemini-embedding-2` (Batch API, Matryoshka `1536-D`):** Textbook text-space clustering (`plate reverb` → `short plate reverb`, `plate hall reverb`, `plate reverb vocals`, `spring reverb`; collapses 1,262 raw Suno tags → 608 orthogonal clusters at `0.80`), strong audio-to-text playing/instrument/vocal/mood recall (*Vivaldi* `fiddle double-stops`/`bowed bass`/`layered string ostinato`, *TOOL – Jambi* `phaser/wah riffs`, *Ghost* `cinematic organ drones`, *The Weeknd* isolated vocal stem → `clean vocal lead` #1). Tight cosine cone (`mean 0.529, std 0.055`) requires **corpus-level z-score/mean-centering + MMR dedup**, and **genres remain exclusively MusicBrainz** (not any audio embedder).

### 3. Final 6-Slot Structured Bag-of-Tags Conditioning Spec (Suno-Inspired, Zero LLM Prose)
Adopted a canonical 6-slot conditioning format (`slots_json` + flat `prompt_6slot` in `dataset_manifest.parquet`) so every training example covers orthogonal axes (preventing inference latent-gap noise via per-slot dropout):
1. **Slot 1 (`genre_era`):** **MusicBrainz local dump ONLY** (`mb_genres` + true original `first_release_year` decade)
2. **Slot 2 (`tempo_meter_key`):** **Deterministic** `beat_this` BPM + meter + Krumhansl-Schmuckler key
3. **Slot 3 (`instruments_vocals`):** **`gemini-embedding-2` (or LoRA-distilled `MERT-v2-FullSong`)** scored against our concrete **89-tag ensembled canonical bank + 18 contrastive foils** via separate modality centering, CSLS (`k=15`), abstention-first Z-score (`>= 1.85` / `2.10` multi-crop), and foil margin (`>= 0.06`), routed across `2 × 15 s` main sub-crops (max-pooled for localized instruments) + `20 s` isolated `HDEMUCS` vocal stem
4. **Slot 4 (`mix_acoustics`):** **Deterministic DSP** (`wide stereo mix`, `stereo room reverb`, `crisp transient punch`, `high dynamic range master` / `loud modern master`, tonal balance)
5. **Slot 5 (`arrangement`):** **Deterministic bar-level contours** (`sparse intro`, `instrumental intro`, `vocal-forward mix` / `balanced band vocals` / `instrument-forward mix`, `chorus lift`, `quiet breakdown`, `dynamic stop-start`, active-bar `fade-out ending`)
6. **Slot 6 (`mood`):** **`gemini-embedding-2` / LoRA `MERT-v2`** mean-pooled across main sub-crops, CSLS+foil gated

### 4. First Full Production Run (`runs/corpus_17k`) & `MERT-v2-FullSong` LoRA Distillation Breakthrough
Processed `17,201` commercial files (`531.9 GB`, `93.4%` lossless FLAC) off a 12 TB USB HDD in **`6.87 hours`** local (`wait_dec = 0.000 s` GPU I/O stall; `224.6 MB/s` Stage 0 HDD read; `98.2%` MusicBrainz match with `3,050` remaster years corrected; `99.93%` GPU success):
- **Final Usable Yield (post-polish):** **`15,108` tracks (`93.0%`) = `1,050.2 hours`** (`12,480 GOLD` / `876.9 hrs`, `2,628 SILVER` / `173.3 hrs`, `244 BRONZE`, `899 REJECT`; `1,113` instrumentals including `464` auto-reclassified via zero-word Whisper).
- **5,000-Track Stratified Teacher Run (`100%` artist coverage = `881/881` artists):** Embedded `10,000 × 15 s` main sub-crops + `4,646 × 20 s` isolated vocal stems (`14,646` clips, `~\$25.26` Batch API, `13 min` wall-clock). Within-song `crop0` vs `crop1` centered cosine median was **`0.345`**, confirming distinct section coverage.
- **Distillation Shootout on Strictly Unseen Artists (`704` train / `88` val / `89` unseen test artists — zero leakage):**
  - Geometry-preserving loss (`Centered Cosine + Symmetric InfoNCE + Relational Gram`) more than **doubled R@1** over standard raw-cosine loss (`13.2% → 28.3–31.0%`), since raw cosine collapses toward the narrow modality cone mean.
  - **LoRA fine-tuning top 8 Conformer layers (`L16..L23`, `r=16`, `3.67M` LoRA params) + 4-head attentive temporal pooling on `MERT-v2-FullSong (632M)`** crushed every frozen encoder:
    - **Main 15 s (`988` unseen clips):** `CntCos = 0.5443` (vs frozen `0.4904`, MuLan Ridge `0.4427`), **`R@1 = 63.3%`** (vs `31.0%` frozen / `9.3%` MuLan!), **`R@5 = 88.7%`**, **`R@10 = 94.2%`**, **`MedRank = 1.0`**; Instrument `Z-corr = 0.807` (`96.3%` strict soft-precision), Mood `Z-corr = 0.769` (`89.8%` strict soft-precision).
    - **Vocal 20 s (`477` unseen clips):** `CntCos = 0.4257`, **`R@1 = 50.9%`**, **`R@5 = 81.6%`**, **`R@10 = 91.0%`**, **`MedRank = 1.0`**; Vocal `Z-corr = 0.765` (`94.0%` strict soft-precision).
  - **Data scaling curve** (`25% → 100%` of train artists) hit its knee around `~530–700` diverse artists (`4k–5k` tracks), proving a single `\$25` teacher run unlocks **unlimited `\$0` local labeling** at **`166 clips/s`** on RTX 5090 (`3.5 min` for the remaining `10,342` tracks / `30,267` clips; `~25 min` for `100k` tracks!). Per-source CSLS calibration achieved near-exact distribution parity across all `15,342` labeled tracks (`44,913` total `1536-D` vectors in `gemini_embeddings_1536.npz`).
- **Stage 6 Bar-Snapped Lyric Section Tagging (`data_prep/section_tagger.py`):**
  - Benchmarked on `11` complete human-tagged gold tracks inside `corpus_17k`: `models/gemini-3.8-flash` (`91.7%` line acc, `85.3%` ±1-line boundary F1, **`100%` Chorus precision**, `0.967` Verse F1, `0.955` Outro F1) beat both `models/gemini-helium` (`90.4%` acc, `82.1%` bound F1) and pure deterministic SSM (`76.8%` acc, `63.5%` bound F1); hybrid `3.8-flash + SSM` consensus hit **`98.2%` line acc / `97.8%` boundary F1**.
  - Ran `models/gemini-3.8-flash` Batch API (50% off, `4` shards, `21.4 min`) across all `13,456` eligible vocal tracks in `corpus_17k`: **`13,452 / 13,456` (`99.97%`) succeeded**, **`12,691` tracks (`94.3%`)** cleared the `conf >= 0.75` abstention gate with exact bar-snapped `[Intro]`/`[Verse]`/`[Pre-Chorus]`/`[Chorus]`/`[Post-Chorus]`/`[Bridge]`/`[Instrumental]`/`[Outro]` timelines persisted to `sidecars/*.json`, `catalog.sqlite`, and `dataset_manifest.parquet`.

---

## `ACE-Step 1.5 VAE` Pre-Encoding Precision Forensics, `ScragVAE` Shootout & Full-Corpus `dit_v1` → `dit_v2` (`runs/corpus_17k`, `runs/dit_v1_*`, `dit_v2/`)

### 1. Critical VAE Precision Discovery (`AutoencoderOobleck` Snake1d Sensitivity)
Benchmarking `ACE-Step 1.5 VAE` (`AutoencoderOobleck`, `48 kHz` stereo → `25.000 Hz × 64D`, `hop=1920`) on RTX 5090 (Python `3.14` + native PyTorch `2.17` cu135 + cuDNN `9.29`) revealed severe sensitivity to low-mantissa encoding in `Snake1d` (`x + (1/beta) * sin(alpha * x)^2`):

| Encode Precision (`AutoencoderOobleck`) | Speed | Latent RMSE vs Strict `fp32` | Decoded Audio SNR | STFT log-mag L1 vs Input |
|---|---:|---:|---:|---:|
| **`fp32` strict (`allow_tf32=False`) + `torch.compile` (2-static-shape)** | **`235–248× RT`** | **`0.00000`** (`fp16` floor `0.00020`) | **`63.34 dB`** | **`1.0555`** |
| `tf32` / `fp16` + `torch.compile` | `454–797× RT` | `0.038–0.040` | `18.45–18.72 dB` | `1.164` (`+0.11` worse) |
| `bf16` (eager or `autocast`) | `250–819× RT` | **`0.40545`** | **`7.61 dB`** | **`1.813`** *(broken)* |

- **2-Static-Shape Compilation Fix:** Passing ~1,500 distinct dynamic final-tile lengths into `torch.compile(..., dynamic=True)` caused a `libcudnn_graph.so.9.29.0` NULL-deref segfault after ~5,375 tracks. Snapping the final tile backward to exact `1525` frames (`>= 25` frames left overlap, exact track end, zero padding) reduced the entire corpus to **2 static compiled shapes (`1525` & `1550` frames)** with `max_abs = 0.00195` (`1` fp16 ULP, `98.1%` bit-exact) across all edge lengths.
- **Full `corpus_17k` Cache (`data_prep/preencode_vae_latents.py`):** Encoded all **`15,098 / 15,098`** `GOLD+SILVER` tracks (**`1,060.8 hours`**, `12.22 GB` NVMe `latents.fp16.bin`, **`0` failures**, `eff_rank = 57.06/64`, `adj_frame_cos = 0.3211`) in strict `fp32` (~4.2 hrs total). *(Note: DiT training itself runs at full `bf16` Tensor Core speed — strict `fp32` is strictly for waveform-domain VAE encode/decode.)*

### 2. Drop-In `ScragVAE` Decoder Shootout (`runs/scragvae_vs_orig/`)
Tested `scragnog/Ace-Step-1.5-ScragVAE` (fine-tuned `AutoencoderOobleck` decoder with frozen encoder) head-to-head on our real music anchors (`ghost`, `killswitch`, `violin_concerto` @ `48 kHz`):

| Codec (`real_music` aggregate) | MR-STFT ↓ | CLAP ↑ | Env Corr ↑ | Shift Div ↓ | `14–20 kHz` dB | Listening Verdict |
|---|---:|---:|---:|---:|---:|---|
| `ace-step-1.5-vae` (orig) | `1.3706` | `0.9914` | `0.9015` | `0.849` | `+0.07 dB` | Turns sharp transients into white-noise haze; slight *Killswitch* smear |
| `ace-step-1.5-scragvae` (full) | `1.2167` | **`0.9935`** | **`0.9067`** | **`0.800`** | `+0.16 dB` | Noticeably crisper transients and reduced smearing |
| **`ace-step-1.5-scragvae-dec`** *(our exact cached encoder!)* | **`1.2121` (-11.6%)** | `0.9925` | `0.9035` | `0.825` | `+1.17 dB` | **Adopted as default drop-in decoder** — zero re-encoding / zero retraining |

### 3. First Scaled Conditioning DiT Runs (`dit_v1`, `281M` params, `1,060 hrs`, ~10 total GPU-hrs on RTX 5090)
Trained a streamlined bidirectional Rectified-Flow DiT (`d=1024, 16L, 16H, SwiGLU, QK-norm, 1D RoPE, AdaLN-Zero`, `12.5 Hz × 128D` patches, `40.96 s` / `512` tokens, `batch=32` @ `5.5–5.8 it/s`) across three quick runs:
- **`dit_v1_run1` (`50k`, `2.4 hrs`, `lyrics=OFF`):** `val_loss` `1.3801 → 1.1933` (`train 1.1911`, `0.002` gap). Immediately confirmed **zero shimmer/distortion and full `20 kHz` studio air + stereo reverb bloom** (`bloom +3.1..+4.3 dB`, `val_wid 5.0–9.8 dB`, `sm_noise 0.72–1.12`) across wildly different unseen artists (`Midnight Oil`, `Grimes`, `Bullet for My Valentine`, `Ayla Nereo`).
- **`dit_v1_run1b` (`+100k → 150k` cum, `4.8 hrs`, `lyrics=OFF`):** `val_loss` `1.1933 → 1.1765` (`train 1.1602`).
- **`dit_v1_run2_lyrics` (`+75k → 225k` cum, `3.6 hrs`, `50 Hz` dense lyrics ON):** `val_loss` plunged **`1.1765 → 1.1617`** (`val_t85: 1.1223 → 1.0973`). With `ScragVAE` decoding, audio quality approached open-model baselines, and *Midnight Oil* (`lrc_mae = 0.09 s`) sang **crystal-clear legible English lyrics** on an unseen artist within 30k steps.

### 4. Critical Bugs & Architecture Audits Fixed in `dit_v2/` (`runs/corpus_17k/cond_cache_v2/`)
Every concrete failure mode surfaced by `dit_v1` listening & code audits was isolated and fixed cleanly in [dit_v2/](file:///home/daniel/Projects/codec_bench/dit_v2/train_dit_v2.py):
1. **CFG Rescaling Space Bug:** Rescaling Rectified-Flow velocity $v_{\text{cfg}}$ directly mixed $(1-\alpha)x_t$ un-removed noise back into $\hat{x}_0$ (audible warping/phase smear). Fixing to exact **$\hat{x}_0$-space rescaling** (Lin et al., 2024 Alg. 2) with **`cfg=3.0`, `cfg_rescale=0.35`, `t_shift=2.5`** eliminated warping *and* restored dense metalcore drums (`Bullet` `pulse_ac 0.17 → 0.58`, `onset 2.1 → 6.5 Hz`, since `cfg_rescale=0.7` damped high-variance drum transients).
2. **Split Musical Anchors vs Mastering Scalars + `tuning_cents` + `key_conf`:** Extrapolating `LUFS`/`crest`/`width` inside CFG pushed quiet tracks (`Ayla Nereo`) to silence (`-23.5 LUFS`), while blindly keeping all `dsp_feats` in `null_kw` turned off Key/BPM CFG and evaluated a `1.97%`-probability training mask. Meanwhile `14.3%` of tracks (`>2,150`) are detuned `>15 cents` off A=440 (*Beds Are Burning* is `+37c` sharp!). `dit_v2` splits AdaLN into **`music_mlp`** (`bpm`, `key` gated at `key_conf >= 0.05`, `key_conf`, **`tuning_cents` locked to `0.0` at inference**, `is_instrumental` — CFG-guided) and **`master_mlp`** (`lufs/lra/crest/width/sm_tail/atk/bw` — held fixed in CFG, backed by explicit `drop_semantic_only = 0.10` + `drop_uncond = 0.05` training dropout).
3. **`50 Hz` Dense Lyrics + `±2.52 s` Receptive Field + `±100 ms` Timing Jitter:** Auditing `129,634` sidecar words proved `12.5 Hz` (`80 ms`) packing dropped `50.8%` of words (`23.8%` of chars) and injected silence holes into `30.2%` of held words. Packing at exact `MMS_FA` native **`50.0 Hz`** (`20 ms/slot`, `0.52%` loss) with dense stretching + `+95` `WORD_START` flag, `±2.52 s` dilated `LyricFrameEncoder`, and `±100 ms` training jitter fixes both bugs and prepares the DiT for a lightweight symbolic timing planner at inference.
4. **Zero-Leakage Union-Find Split & Zero-Truncation T5-128:** Auditing `split_manifest.json` caught `~130` leaked val tracks (`blink-182`, `Alex G`, `Arctic Monkeys`, collab atoms); Union-Find connected-component splitting (`cond_cache_v2/split_v2.json`) achieved **`0` overlap across all 5 identity checks** (`14,269` train / `829` val across `50` unseen components). Raising `T5_MAX_LEN = 96 → 128` eliminated all `504` (`3.34%`) Slot 5/6 truncations (`0.00%` truncated).
5. **Hard-Won DiT Recipe & Plumbing Restored:** Added exact **LMMSE velocity skip** + zero-init `out_proj` + `50/50` shifted flow (`LogitNormal(-0.35, 1.1)` + `Uniform`), per-token **`pos_cue`** (`song_frac`, `from_start`, `to_end`), `25 Hz → 12.5 Hz` **beat/downbeat phase** (`~40%` dropout, trivial 3-line synthesis from `BPM + time_sig` at inference), and persistent `rng_state` + unique `run_salt` per run dir so `--init-from --reset-optim` never replays an earlier batch sequence.

---

## Cross-Cutting Architectural Takeaways for Designing a New Model

1. **GAN discriminators cause the 8–20 kHz "guitar fizz" and aliasing:** Every GAN-trained codec (`EnCodec`, `SAME-L`, `DAC`, `ACE-Step`, `LeVo2-VAE`) showed Snake/conv aliasing arcs and/or HF fizz on distorted guitar cabs (`levo2-vae` reduced cab fizz and fixed ACE-Step's noise floor/IMD, while GAN-free `Music2Latent` and `CoDiCodec` eliminated cab fizz completely).
2. **Time-localized `25 Hz` joint-stereo latents beat holographic chunk slots for generative DiTs:** While `CoDiCodec` excels at GAN-free reconstruction, its `683 ms` holographic slots cripple high-`t` micro-timing denoising (`t=0.80–0.95`) and lock crops to rigid boundaries. `25 Hz` time-localized Oobleck VAEs (`ace-step-1.5-vae`, `levo2-vae`) unlock strong high-`t` denoising, `16×` free phase augmentation, and natural rhythmic groove while preserving joint-stereo `Side/Mid` (`r=+0.97–0.98`) and `ILD` (`r=+0.62–0.75`).
3. **Clean lossless training data + full-space flow preserves acoustics natively:** Training a clean `~100M` Flow-DiT directly on lossless studio FLACs in `ace-step-1.5-vae` space reproduced commercial `SM_tail`, `Bloom`, `ValWid`, stereo coherence, and clean `S/M_Noise` out of the box — pointing to **degraded/deep-fried open datasets + RL/post-training salvage** (not the Oobleck VAE itself) as the primary driver of open-model acoustic collapse.
4. **4-bar Semi-AR macro-blocks (`~5.12 s`) with song-position cues (`pos_cue`) outperform both pure `0.64 s` causal and unconstrained full-window bidirectional:** `5.12 s` gives `8×` speedup, full hypermeasure cadence/pickup resolution, and intact studio acoustics, while revealing a clear frontier between intra-block transient decay (`5.12 s` far half) and mid-phrase boundary cliffs (`2.56 s`).
5. **VAE training recipe matters as much as architecture:** `levo2-vae` and `ace-step-1.5-vae` share the exact same 168.7M Oobleck blueprint, yet `levo2-vae`'s `kl=1e-4` + EnCodec STFT discriminator + perceptual MR-STFT recipe yielded a 22.6 dB lower silence floor, 6× cleaner reverb tail, and 37 dB cleaner IMD.
6. **Standard metrics miss almost all of this:** `CLAP` scored `0.98–0.995+` even when `levo2-dual` vacuum-gated reverb tails (`S_dyn` 35 dB), erased localization (`ILD_r = -0.03`), and sprayed `+5.2 dB` fizz over Killswitch's cab roll-off; our targeted reverb decay, `ValWid`, `IACC_jump`, `ILD_r`, `SM_r`, per-`t` LMMSE audit, and direct human/agent listening pinned every failure to its exact architectural stage.
7. **Input headroom & loudness normalization matter:** Skipping per-chunk gain normalization (`DAC`) causes saturation on modern slammed masters (`-8 dBFS`), while not scaling shared playback headroom clips reconstructed WAVs (`SAME-L`, `Opus`).
