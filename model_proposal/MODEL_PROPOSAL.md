# Generative Music Architecture — Empirical Design & Pilot Log

> **Status:** Living architecture design grounded strictly in hands-on forensics ([FINDINGS.md](file:///home/daniel/Projects/codec_bench/FINDINGS.md), [SUNO_FORENSICS.md](file:///home/daniel/Projects/codec_bench/SUNO_FORENSICS.md)), controlled RTX 5090 pilots (`refiner_pilot`, `base_pilot`, `acestep_pilot`, `metal_pilot`), and full `1,060`-hour conditioning runs (`dit_v1/` → `dit_v2/`). All retired hypotheses are explicitly documented so we carry zero paper baggage forward.

---

## 1. Retired Hypotheses (Disproved Hands-On)

1. **Retired — Subspace / PCA / RRR / Nested-Dropout Coarse–Fine Split on `CoDiCodec` (`runs/phase1_bottleneck/`):**
   - Every linear or learned split (`PCA k128/256`, `RRR`, `Nested-dropout`) degraded `MR-STFT` (`1.291 → 1.52–1.95`) and collapsed concert-hall `MSC` (`0.53 → 0.30`) and `IACC` (`0.49 → 0.29`). Never split a tightly packed latent space artificially.
2. **Retired — Pre-Encoding Dual-Track Stem Splitting (`LeVo 2` / `HTDemucs` style):**
   - Unlike additive speech RVQ, nonlinear stem splitting destroys shared room impulse responses (`ValWid: +4.0 → -9.3 dB`, `S_dyn: 12 → 35 dB`), breaks non-vocal distorted guitar (`Killswitch` intro SNR `-1.6 dB`, `+5.2 dB` HF fizz), and even swaps singer identity in LeVo 2's ContentVec+L7 pipeline (`Ghost` `F2/F3` shifted `+128/+256 Hz`). Keep stem splitting strictly as a downstream audio-to-audio specialist if ever needed.
3. **Retired — `CoDiCodec` (`1.46 Hz` × `8` Holographic Slots) as the Base Generator Latent (`runs/base_pilot/`):**
   - Despite `CoDiCodec`'s top-tier GAN-free reconstruction, zeroing slots `0..7` proved every slot spreads **holographically (`0.11–0.15` uniformly)** across all `8 × 85 ms` bins of the `683 ms` chunk, with `+0.011` adjacent-slot correlation and `4.3×` per-dim std spread (`0.48–2.06`).
   - Even after fixing every training bug (Two-Stream Teacher Forcing, `SlotLinear`, per-dim standardization, bottlenecked `RefEncoder`, exact LMMSE velocity skip, high-`t` shifted schedule, and Carbon's code review fixes), `CoDiCodec V3` (`100.2M` params) memorized rigid `683 ms` chunk boundaries by step `1,500` (`val_ar_clean = 1.382 → 1.452`), hit the LMMSE floor at `t = 0.80–0.95` (`+5.3% / +0.9% / -0.2%`), collapsed rhythmic `PulseAC` to `0.09–0.10` (GT `0.48`), and retained an unmistakable `683 ms` "scrambled micro-timing" feel.
4. **Reframed — Standalone Acoustic Refiner / Remaster Stage (`runs/refiner_pilot/` & `runs/halibut_probe/`):**
   - **Refiner Pilot (`V1 → V2`)** proved an identity-preserving Refiner can avoid neutral-basin dulling (`ΔMR-STFT +0.005` on clean masters) and fix synthetic haze, **but** trying to stereoize or re-spatialize stacked mono voices (`Flash_Country`) causes Haas vocal doubling/phase splitting.
   - **Suno `chirp-halibut` (`/resample`) 3×3 forensics** ([halibut_matrix_forensics.png](file:///home/daniel/Projects/codec_bench/runs/halibut_probe/halibut_matrix_forensics.png)) confirmed the exact same physical limitation in production: `chirp-halibut` anchors Mid (`30–640 Hz: +16 to +24 dB`, $|\gamma|^2=0.99$) while resynthesizing Side from scratch (`ILD_r → 0.04–0.32`), introducing stereo doubling, `2–2.6×` HF Side noise (`S/M_Noise: 0.58 → 1.08–1.50`), and anti-phase HF air (`cB20 = -0.36/-0.56`) — serving mainly as a quick loudness/headroom booster rather than a true shimmer/acoustics fix.
   - **Updated Acoustics Hypothesis:** Full-space pretraining on clean lossless studio FLACs inside `ACE-Step 1.5 VAE` preserved commercial stereo tails, reverb bloom, and valley width **out of the box** (`SM_tail -4.6 dB`, `Bloom +1.29 dB`, `ValWid +3.57 dB`, `S/M_Noise 0.99`, `Anti% 1.5%`). The missing acoustics in open models (`ACE-Step Flash`, `YuE2`, `LeVo 2`) are likely driven primarily by **deep-fried/degraded open training datasets + RL/post-training salvaging the remainder**, not by the `25 Hz` Oobleck VAE or full-space Flow-DiT objective. With clean lossless audio and a solid time-localized stereo VAE, acoustic collapse may largely be a non-issue without needing a heavy Refiner stage.

---

## 2. Proven Foundation: `25 Hz` Time-Localized Joint-Stereo Oobleck VAE + Full-Space Flow-DiT

Our controlled `~100M` head-to-head pilot ([codi_vs_acestep_v3_head2head.png](file:///home/daniel/Projects/codec_bench/runs/acestep_pilot/eval_v3/codi_vs_acestep_v3_head2head.png)) established why **`25 Hz` strictly time-localized continuous stereo latents** (`ACE-Step 1.5 VAE` now, with `levo2-vae` as a drop-in cleaner-floor upgrade) are the right foundation:

| Metric (Matched `~100M` V3 DiT, 64.3 hrs Studio, 8 Unseen Artists) | `CoDiCodec V3` (`1.46 Hz` holistic) | **`ACE-Step 1.5 VAE V3` (`25 Hz` localized)** |
|---|---|---|
| Latent conditioning (`ch_std` range / adjacent token corr) | `0.48–2.06` (`4.3×`) / `+0.011` | **`0.60–1.04` (`1.74×`) / `+0.295`** |
| Best held-out `val_ar_clean` (overfitting behavior) | `1.3819` @ step `1.5k` (overfits → `1.452`) | **`1.2901`** @ step `6k` (**0 overfitting**; `mtl=1.219`) |
| Denoising gain below LMMSE (`t=0.40 / 0.60 / 0.80 / 0.90 / 0.95`) | `+24.1 / +17.8 / +5.3 / +0.9 / -0.2%` | **`+32.6 / +27.2 / +11.1 / +3.5 / +0.8%`** |
| Rhythmic Pulse `PulseAC` (`Pure SDE` / `HCFG 1.25`, GT `0.50`) | `0.094` / `0.104` | **`0.220` (`ODE 0.386`) / `0.487`** |
| Acoustic fidelity (`Pure SDE`: `SM_tail`, `Bloom`, `ValWid`, `S/M_N`, `Anti%`) | `-4.8, +1.70, +3.40, 1.01, 1.3%` | **`-4.6, +1.29, +3.57, 0.99, 1.5%`** |
| Listening verdict (verified by both human & agent ears) | Persistent `683 ms` micro-timing scrambling | **Scrambling gone**; cohesive groove & stereo space |

### Hard-Won DiT Training Recipe (Verified Across V1 → V3 + Code Review)
1. **Exact LMMSE velocity skip:** $\hat{v}_\theta(x_t, t) = \frac{2t-1}{t^2 + (1-t)^2} x_t + \Delta v_\theta(x_t, t)$ with zero-initialized output projection — starts at the exact zero-knowledge LMMSE floor (`1.68` across stratified quantiles) and eliminates high-`t` variance explosion (`t=0.95` fixed from `1.366 → 1.096`).
2. **High-`t` shifted flow schedule:** `50% LogitNormal(+0.35, 1.1) + 50% Uniform` so fine micro-timing (`t = 0.60–0.95`) gets dense gradient signal without starving macro structure (`t < 0.3`).
3. **Clean scale initialization & precision:** `RMSNorm` in fp32 before casting back, `std=0.02` init on discrete/slot embeddings (preventing default `std=1.0` from drowning `t_embed` by `67×`), `dropout_p=0.0` in SDPA (mild dropout `0.06` only on proj/FFN), strict module-type weight decay (`nn.Linear.weight` only; never decay norms, biases, embeddings, or null tokens).
4. **Free `40 ms` continuous crop phase augmentation:** Sampling random windows at arbitrary `40 ms` frame offsets eliminates fixed-grid boundary memorization.
5. **Strict leakage-free conditioning & stratified eval:** Non-overlapping `z_ref` with explicit `ref_valid` flag, deterministic 4-quantile validation (`t ∈ {0.15, 0.40, 0.65, 0.90}`), and direct acoustic + musicality + ear verification on every checkpoint.

---

## 3. Macro-Block Architecture Forensics (`runs/metal_pilot/`)

### Completed Milestone 1 — Narrow-Domain Metal v1: Full-Window Bidirectional vs `0.64 s` Causal (`34.2 hrs`, `20.48 s`)
- Matched `101.92M` Flow-DiTs trained `12k` steps (`batch=48`) on narrow-domain metal with a true in-distribution val split (`55` unseen-album + `11` unseen-band):
  - `Bidir` (`val = 1.2687`, `14.3 min` train, `0.18–0.34 s` infer) vs `Causal 0.64 s` (`val = 1.2377`, `28.2 min` train, `4.5–8.3 s` infer).
  - **Key diagnosis:** Full-window bidirectional ended *Trivium – In Waves* prematurely on a sustained final chord at `~10 s` due to zero song-position awareness; `0.64 s` causal held local groove tighter (`PulseAC 0.259` vs `0.104`) but lacked multi-bar phrasing arcs.

### Completed Milestone 2 — Expanded Metal v2 (`43.37 hrs`, `30.72 s` + `pos_cue`): 3-Way Semi-AR Block-Size Ablation
- Incrementally added `115` in-distribution metal tracks (`63` Lamb of God, `42` Avenged Sevenfold, `10` Disturbed → `495` train / same `66` val), widened context to `30.72 s` (`5.12 s` prefix → `25.60 s` cont), and added a 2-float song-position cue `pos_cue = [center_frac, min(sec_rem, 30s)/30s]`.
- Trained matched `102.33M` models for `10k` steps (`~25.5 min` each, zero overfitting) varying **only** macro-block size ([semiar_3way_comparison.png](file:///home/daniel/Projects/codec_bench/runs/metal_pilot/eval_semiar/semiar_3way_comparison.png)):

| Model (`102.33M`, `30.72 s`, `10k` steps) | Val AR (`alb`/`bnd`) | Uncond | `t=0.15`/`0.90` | 8×30.7s Infer | `SM_tail`/`ModA`/`ValW` | `Anti%` | Own `Seam` | `Tonal`/`Pulse` | `EndΔ` |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| *Studio GT Oracle* | — | — | — | — | `-5.93 / 0.29 / +3.44` | `0.1%` | `0.99` | `0.789 / 0.555` | `-0.05` |
| **`0.64 s` Causal** (`sde25`) | **`1.2251`** (`1.220`/`1.251`) | `1.3469` | **`1.030`**/`1.174` | `12.49 s` | `-4.25 / 0.25 / +1.29` | **`0.0%`** | `0.90` | **`0.783 / 0.407`** | `+0.03` |
| **`2.56 s` 1–2 bar** (`sde25`) | `1.2490` (`1.244`/`1.272`) | `1.3052` | `1.108`/`1.173` | `3.17 s` | `-4.94 / 0.27 / +1.50` | **`0.0%`** | `1.31` | `0.701 / 0.170` | `-0.20` |
| **`5.12 s` 4-bar** (`sde25`) | `1.2535` (`1.249`/`1.275`) | **`1.2919`** | `1.125`/`1.172` | **`1.60 s`** | `-5.06 / 0.27 / +1.54` | **`0.0%`** | `0.94` | `0.702 / 0.121` | `-0.04` |
| **`5.12 s` 4-bar** (`ode`) | *(same)* | *(same)* | *(same)* | **`1.61 s`** | **`-5.26 / 0.29 / +2.61`** | **`0.0%`** | **`0.82`** | `0.725 / 0.106` | `+0.27` |

- **Critical empirical & listening takeaways:**
  1. **`pos_cue` completely cured premature endings** (`EndΔ -0.20 to +0.27 dB` across all three models over `25.6 s`); `+115` diverse metal tracks dropped `0.64 s` val MSE by `-0.0126`, jumped `PulseAC` `0.259 → 0.407`, and lifted strictly OOD *Ghost*.
  2. **Smaller chunks do NOT improve short-term transients:** On *Megadeth* (which has a `-24.4 dB` pause at `3.5–4.5 s` leaving only `~0.6 s` of solo before the `5.12 s` handoff), `0.64 s` immediately flubs pick attack while `2.56 s` and `5.12 s` preserve crisp attack across the opening seconds.
  3. **Core trade-off uncovered by human listening:** **`5.12 s` (4-bar hypermeasure)** wins overall musical phrasing, OOD *Ghost* chorus continuity, syncopated pickup resolution (*Trivium* `5.12 s` ODE was the only sample to hit the `5–6 s` lower tail resolution note), lowest `Seam` (`0.82` ODE), and `8×` speed. However, on *Megadeth*'s high-transient solo (`sde25`), **`2.56 s` stayed transient-stable longest (recovering into `10–12 s` with cleaner late audio)** whereas `5.12 s` lost pick attack around `6–7 s` (1–2 s into its block) and degraded in later blocks — while `2.56 s` suffered mid-phrase boundary cliffs (`Seam 4.69` on *Ghost*).

---

### Completed Milestone 3 — Multi-Seed Variance, Hybrid Samplers & Overlap Collars (`runs/metal_pilot/eval_multiseed_samplers/`)
- `480` rollouts (`15` configs × `8` anchors × `4` seeds, zero retraining; [multiseed_samplers_comparison.png](file:///home/daniel/Projects/codec_bench/runs/metal_pilot/eval_multiseed_samplers/multiseed_samplers_comparison.png)):
  - **2nd-order Heun ODE (`24` steps)** improved clarity, tonality (`0.711 → 0.737`), stereo valleys (`+3.1 dB`), and transient retention (`Atk 1.49 → 1.49`), confirming that late SDE (`t ≥ 0.60`) blurs sharp transients.
  - **Long-horizon (`12–30 s`) rhythmic stability favors `2.56 s` + `0.32 s` overlap collar (`b256_collar4`):** When models begin breaking down past `12 s`, `5.12 s` tends to lose rhythm permanently, whereas `2.56 s` remains more stable and partially self-recovers. Adding a `0.32 s` (`4`-token) RePaint-release overlap collar (`b256_collar4_ode`) cut `P90 Seam` to **`1.87`** and eliminated *Ghost*'s `4.69` cliffs (`GhMax = 0.86` across all 4 seeds). Naive half-stride `5.12 → 2.56 s` discarding was retired (`-18 dB` late fade-outs).

### Completed Milestone 4 — 3-Way Latent-Space Shootout: `ACE-Step 1.5 VAE` vs `LeVo2-VAE` vs `SAME-L` (`runs/metal_pilot/eval_vae_3way/`)
- Matched `102M` 4-bar Semi-AR DiTs (`10k` steps, zero overfitting, identical `495/66` metal split; [vae_3way_comparison.png](file:///home/daniel/Projects/codec_bench/runs/metal_pilot/eval_vae_3way/vae_3way_comparison.png)):
  - **`ACE-Step 1.5 VAE` (`25 Hz × 64D`) — Preferred Overall:** Most faithful studio audio timbre reproduction by human ear, clean rhythm lock (`Trivium Pulse 0.401`, `Seam 0.96/1.90`), zero MuEncoder baggage.
  - **`LeVo2-VAE` (`25 Hz × 64D`) — Close #2:** Sharpest pick attack (`Mega Atk 1.74/1.57/1.69`) and tightest Trivium pulse (`0.567`), but slightly less faithful timbre and weaker OOD vocal carry (`92.1%` isotropic rank).
  - **`SAME-L` (`10.8 Hz × 256D`) — Retired for Generation:** Despite huge latent MSE gains (`val_ar = 1.072`, `+45.0%` below LMMSE, and surprising OOD vocals even without vocal-heavy VAE pretraining), `0.67` perturbation slope + `92.9 ms` hop + GAN sheen caused it to fall flat sonically (`Tonal 0.707`, `Pulse 0.076`, `Trivium 0.081`).

---

## 4. Production Data-Prep Pipeline & Conditioning Architecture (`data_prep/`)

### Completed Milestone 5 — Open-Dataset Forensic Audit (`runs/dataset_audit/`)
Audited `251` tracks across 8 datasets with deterministic DSP ([dataset_forensic_dashboard.png](file:///home/daniel/Projects/codec_bench/runs/dataset_audit/dataset_forensic_dashboard.png)):
- Confirmed open HF datasets are severely degraded: `amaai-lab/JamendoMaxCaps` (362k tracks) is **96 kbps MP3** (`95%` brickwall `≤16.5 kHz`, `60%` HF intensity-stereo collapse, `S/M_Noise = 0.05` vs studio `1.06`, **`2%` usable**); `FMA Full` is `55%` usable (`148 kbps`, `22%` noise/drone rejects); even "curated" `SongDescriber` contained mono underwater pond ambience.
- **Decision:** Skip open datasets entirely and build a clean self-owned **20k+ commercial-grade corpus** with deterministic metadata, beats/downbeats, vocal-aligned lyrics, DSP acoustics, and structured 6-slot conditioning.

### Completed Milestone 6 — Production 6-Stage Data-Prep Pipeline (`data_prep/run_pipeline.py`)
Built, benchmarked (`100`-track pilot + `15`-anchor embedding shootout + live Gemini Batch API E2E verification), and profiled for **20,000+ tracks** (`~7.2 hrs` local on `18c + RTX 5090` with local dumps + `~\$62–\$125` Gemini Batch API, zero cloud GPU needed):
- **Stage 0 (`stage0_ingest.py`):** `total_cores - 2` parallel `mutagen`/`ffprobe` tag extraction, SHA-256 hashing, lossless-first dedup (`0.0036 s/trk`).
- **Stage 1 (`stage1_dsp.py`):** `total_cores - 2` deterministic DSP forensics & `GOLD/SILVER/BRONZE/REJECT` gating (`0.425 s/trk` on 18c; `~13 min` on 200c GCP).
- **Stage 2 (`stage2_metadata.py` + `mb_local.py`):** Offline MusicBrainz `.tar.xz` → indexed SQLite builder (`~0.3 ms/trk`, `~2–3 min` for 20k tracks vs `26.6 hrs` live API) — sole authority for canonical genres and original `first_release_year`.
- **Stage 3 (`stage3_lyrics.py`):** Lyrics waterfall (`LocalLRCLibIndex` offline SQLite dump or LRCLIB API → embedded tags → lazy GPU Whisper fallback).
- **Stage 4 (`stage4_gpu.py` + `arrangement.py`):** Unified async PyAV-prefetched RTX 5090 pass (`~0.87 s/trk`, `~4,140 trk/hr`) combining `beat_this` beats/downbeats/meter, `HDEMUCS` 4-stem `bf16` separation + exact `is_instrumental` gate, deterministic Slot 5 bar-level arrangement & bar-aligned window selection, and monotonic stanza-windowed `MMS_FA` CTC word-level vocal alignment (`0` non-monotonic lines, `0.37 s` median LRCLIB MAE).
- **Stage 5 (`stage5_gemini_tags.py` + `build_tag_bank.py` + `train_mert_lora.py` + `label_local_distill.py`):** Official `gemini-embedding-2` Batch API (`5,000` stratified tracks = `100%` artist coverage, `~\$25`, `1536-D` vectors) distilled into **`MERT-v2-FullSong` LoRA** (`L16..L23`, `r=16`, `R@1 = 63.3%` / `MedRank = 1.0` on unseen artists) for `\$0` local labeling of the remaining `10,342` tracks (`44,913` vectors total in `gemini_embeddings_1536.npz`), scored against an ensembled **89-tag concrete orthogonal bank + 18 contrastive foils** with separate modality centering, CSLS, and foil-margin gating to produce clean **6-slot structured bag-of-tags** (`prompt_6slot`).
- **Stage 6 (`section_tagger.py`):** Bar-snapped `[Intro]`/`[Verse]`/`[Pre-Chorus]`/`[Chorus]`/`[Post-Chorus]`/`[Bridge]`/`[Instrumental]`/`[Outro]` labeling via `models/gemini-3.8-flash` Batch API (`12,691` vocal tracks tagged at `conf >= 0.75`, `0.95` median conf).
- **Stage 7 (`preencode_vae_latents.py`):** Mechanical-HDD sequential (`SequentialFilePrefetcher`, inode order) strict-`fp32` (`allow_tf32=False`, 2-static-shape `1525`/`1550`-frame `torch.compile`) pre-encoding of all `15,098` `GOLD+SILVER` tracks (**`1,060.8 hrs`**, `12.22 GB` NVMe memmap `latents.fp16.bin`, `0` failures). Paired with drop-in **`ScragVAE`** decoder (`-11.6%` real-music `MR-STFT`, cleaner transients & less smear, zero re-encoding).

---

## 5. Production Scaled DiT Architecture (`dit_v1/` → `dit_v2/`)

### Completed Milestone 7 — `dit_v1` Full-Corpus Proof-of-Concept (`281M` params, `1,060 hrs`, ~10 GPU-hrs)
- Trained `MusicDiTV1-base` (`40.96 s` / `512` tokens @ `12.5 Hz`, `batch=32`, `bf16` Tensor Cores @ `5.5–5.8 it/s` on RTX 5090):
  - `dit_v1_run1` (`50k`, `lyrics=OFF`): `val_loss = 1.1933` — confirmed **zero shimmer, full `20 kHz` air, and intact stereo reverb bloom** natively from clean data without a refiner.
  - `dit_v1_run1b` (`150k` cum, `lyrics=OFF`): `val_loss = 1.1765`.
  - `dit_v1_run2_lyrics` (`225k` cum, `50 Hz` dense lyrics ON): `val_loss = 1.1617`, crystal-clear unseen-artist lyrics on tight-LRC tracks (*Midnight Oil*), near-open-model audio quality under `ScragVAE`.
- **Key bugs caught & fixed via V1 audits:** velocity-space vs $\hat{x}_0$-space CFG-rescaling (fixed warping), `cfg_rescale=0.7` crushing dense metalcore drums (tuned to `0.35` + `t_shift=2.5`), `LUFS`/mastering CFG extrapolation & `1.97%` null mask mismatch, `+37c` tape tuning drift (`14.3%` of corpus `>15c` off A=440), `12.5 Hz` lyric char collisions (`50.8%` words) & silence holes (`30.2%`), T5-96 Slot 5/6 truncation (`3.34%`), and artist/collab val leakage (`~130` tracks).

### Current Production Architecture — `dit_v2/` (`283.3M` params, Clean Curriculum Plan)
Implemented and GPU-verified in [dit_v2/build_cond_cache_v2.py](file:///home/daniel/Projects/codec_bench/dit_v2/build_cond_cache_v2.py), [dit_v2/model.py](file:///home/daniel/Projects/codec_bench/dit_v2/model.py), and [dit_v2/train_dit_v2.py](file:///home/daniel/Projects/codec_bench/dit_v2/train_dit_v2.py) (`5.54 it/s` compiled, `20.3 GB` VRAM @ `batch=32 × 512 tok`):
1. **Leakage-free Union-Find split** (`14,269` train / `829` val across `50` components, `0` leaks on all 5 checks) + train-only VAE stats, PCA (`main64` + `vocal32`), and zero-truncation **`flan-t5-base` (`max_len=128`, `0.00%` truncated)**.
2. **Hard-won Flow-DiT core:** Exact **LMMSE velocity skip** + zero-init `out_proj` + `50/50` shifted flow (`LogitNormal(-0.35, 1.1)` + `Uniform`), persistent `rng_state` + unique `run_salt` per run dir.
3. **Split AdaLN conditioning:** `music_mlp` (`bpm`, `key` gated at `key_conf>=0.05`, `key_conf`, `tuning_cents` locked to `0.0` at inference, `is_instrumental` — CFG-guided) vs `master_mlp` (`lufs/lra/crest/width/sm_tail/atk/bw` — fixed in CFG, matched by `drop_semantic_only=0.10` + `drop_uncond=0.05`).
4. **Frame-aligned `12.5 Hz` rhythm/structure + `50 Hz` dense lyrics:** Per-token `pos_cue` (`song_frac`, `from_start`, `to_end`), exact 25 Hz-strided `beat/bar phase` (`40%` dropout), `12.5 Hz` bar-snapped sections, and `50 Hz` dense stretched lyrics with `±100 ms` timing jitter + `±2.52 s` dilated `LyricFrameEncoder` from step 0.
5. **3-Stage Training Curriculum:**
   - **Stage 1 (`40.96 s` / `512` tok, `GOLD+SILVER`, `100k` steps ≈ `5.0 hrs`):** Local acoustics, timbre, pitch, rhythm, and lyrics from step 0.
   - **Stage 2 (`122.88 s` / `1536` tok, `--rope-base 100000`, `batch=8 × accum=4`):** Full song structure (`Intro → Verse → Chorus → Outro`), hook repetition, and multi-minute vocal/room continuity.
   - **Stage 3 (`GOLD`-only cooldown, `--no-ema-warmup --lr 5e-5`, `15k` steps):** Lock final basin onto cleanest lossless studio masters; pair with a lightweight `~30M` symbolic timing planner (trained in ~5 min on our `13.9k` sidecars) for zero-timestamp prompt-to-song inference.
