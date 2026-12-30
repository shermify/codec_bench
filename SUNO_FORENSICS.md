# Suno Audio & Corpus Forensics — Findings & Proposed Architecture

> **Scope & Datasets Analyzed**
> 1. **Controlled Dec 2026 Audio Forensics** ([runs/suno_probes/](file:///home/daniel/Projects/codec_bench/runs/suno_probes/)): Direct WAV/M4A comparisons of identical tracks across Web WAV export (`new2.wav`), Studio WAV export (`new2-studio.wav`), Studio `-5` semitone pitch-shift with tempo-lock off (`new2-pitch-shifted.wav`), unstretched Studio `Replace` clips (`Replace 1`, `Replace 2`, `Replace 3`) paired against unstretched masters (`full-original.wav`, `unedited.wav`), plus controlled `FLAC` / `libopus` / `AAC` and 8-neural-codec benchmark anchors ([FINDINGS.md](file:///home/daniel/Projects/codec_bench/FINDINGS.md)).
> 2. **64,049-Track / 256 GB Personal Archive** ([runs/suno_corpus/](file:///home/daniel/Projects/codec_bench/runs/suno_corpus/), [runs/acoustics_audit/](file:///home/daniel/Projects/codec_bench/runs/acoustics_audit/), [suno.duckdb](file:///home/daniel/Projects/suno-data/data/suno.duckdb)): Complete Suno metadata (`2025-10-25` → `2026-07-30`, `v3.5` → `v5.5`) and `62,115` verified audio files (`60,558` M4A-Opus + `1,323` MP3), including `31,866` explicit Covers, `10,336` Samples, `2,172` Remasters, `1,840` Stems, `1,661` Mashups, and multi-generation lineages up to 12 hops deep, plus an 876-track acoustic continuity / reverb / Remaster / twin-preference audit benchmarked against 135 commercial masters and `ACE-Step Flash`.

---

## Executive Summary: Proposed Suno Architecture

Every claim below is tagged by epistemic confidence:
- **[CONFIRMED]** — Directly proven by physical signal invariants, controlled null tests, or exact population-level statistics (`n = 64,049`).
- **[VERY LIKELY]** — Strongly supported by multiple independent lines of convergent evidence, though a secondary mechanism cannot be 100% excluded from black-box access alone.
- **[HYPOTHESIS]** — Architectural inference consistent with all observations, not directly proven.

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│ STAGE 1 — SEQUENCE GENERATOR ("Birds": chirp-crow v5, chirp-fenix v5.5)     │
│  • 25.000 Hz (40.000 ms / 1,920-sample @ 48 kHz) token grid [CONFIRMED]     │
│  • Causal autoregressive decoding w/ <EOS> stopping, hard kill at           │
│    7:59.36–7:59.40 (11,984–11,985 × 40 ms) [VERY LIKELY]                    │
│  • Unified masked time-aligned conditioning across Cover [0,T],             │
│    Sample/chop_sample [t_a,t_b], and Replace (outside context) [CONFIRMED]  │
│  • audio_weight = conditioning/CFG scale; weirdness = temperature/sampling  │
│    perturbation that flattens <EOS> & amplifies drift [VERY LIKELY]         │
│  • Internal Bark-like coarse-AR + non-causal fine-token hierarchy [HYPOTH.] │
└──────────────────────────────────────┬───────────────────────────────────────┘
                                       │ 25 Hz latent / token stream
                                       ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ STAGE 2 — NEURAL VOCODER / RENDERER (shared across all generative tasks)     │
│  • Fully phase-resynthesizing from 20 Hz to 20 kHz (0.0–0.6 dB sub-bass     │
│    cancel even with ±10 ms floating lag) [CONFIRMED]                        │
│  • Late-2026 silence floor exposes a 50.00 Hz (960-sample) periodic idle    │
│    waveform + 12,000 Hz (48k/4) stride-4 upsampler carrier [CONFIRMED]      │
│  • v5.5 (fenix + flounder) introduced a shared stereo band-profile shift    │
│    (sharp S/M drops at 7.2 kHz & 13.8 kHz) and cleaner 8–12 kHz shimmer     │
│    relative to v5 (crow + carp) [CONFIRMED]                                 │
│  • Dedicated "Fish" audio-to-audio specialists:                             │
│      - chirp-ahi (v4.5) / chirp-flounder (v5.5): gen_stem [CONFIRMED]       │
│      - chirp-carp (v5) / chirp-flounder (v5.5): Remaster ("upsample"),      │
│        0.0 ms onset-locked & partially phase-coherent (+3.5–4.3 dB in       │
│        20–120 Hz) [CONFIRMED]                                               │
└──────────────────────────────────────┬───────────────────────────────────────┘
                                       │ 48 kHz stereo PCM
                                       ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ UPSTREAM STORAGE / TRANSPORT LAYER                                           │
│  • Live 20.000 ms (960-sample) libopus CELT encoder sits UPSTREAM of both   │
│    Web WAV export and Suno Studio ingest [CONFIRMED]                        │
│    - Exact 15,600 Hz CELT Band-20 Side/Mid cliff & 20,000 Hz Band-21 wall   │
│    - Band-20 S/M switches globally phase-locked to 20.000 ms (p < 10^-1600) │
│  • Sparse +3 to +6 dB narrowband 200 Hz-aligned carriers (e.g. 11.2, 14.8,  │
│    10.8, 9.6, 6.8 kHz in 28–29/30 v5.5 tracks; also in WAVs) [CONFIRMED]    │
│  • Post-July 2026: exact 1.0000 Hz (1.0 s) silence-floor comb [CONFIRMED]   │
│    (likely post-Aug 2026 watermark or 1.0 s streaming hop [HYPOTHESIS])     │
└──────────────┬──────────────────────────────────────────┬────────────────────┘
               │                                          │
               ▼                                          ▼
┌────────────────────────────────────┐   ┌─────────────────────────────────────┐
│ STANDARD WEB WAV / M4A EXPORT      │   │ SUNO STUDIO                         │
│  • Decodes upstream Opus asset     │   │  • Decodes same upstream Opus asset │
│  • Applies web brickwall limiter   │   │  • Bypasses web limiter (+3–4 dB    │
│    (-4.7 dBFS, lower Crest, faint  │   │    higher Crest, clean >20 kHz)     │
│    >20 kHz IMD splatter)           │   │  • Optional/hidden elastic tempo-   │
│    [CONFIRMED]                     │   │    lock warp (phase-vocoder shifts  │
│                                    │   │    50.05→49.56 Hz & scrambles phase)│
│                                    │   │  • Clean uncompressed PCM WAV out   │
│                                    │   │    (no re-Opus on export)[CONFIRMED]│
└────────────────────────────────────┘   └─────────────────────────────────────┘
```

---

## Tier 1 — Absolutely Confirmed Findings (Hard Proof)

### 1. Live `20 ms` `libopus` CELT Sits Upstream of Both Studio and WAV Export
*Evidence*: [probe1_mid_side_12_22k.png](file:///home/daniel/Projects/codec_bench/runs/suno_probes/probe1_mid_side_12_22k.png), [probe3_pitch_shift_cliff.png](file:///home/daniel/Projects/codec_bench/runs/suno_probes/probe3_pitch_shift_cliff.png), [probe4_band20_20ms_grid.png](file:///home/daniel/Projects/codec_bench/runs/suno_probes/probe4_band20_20ms_grid.png), [opus_pipeline_forensics.json](file:///home/daniel/Projects/codec_bench/runs/suno_probes/opus_pipeline_forensics.json)

Even when downloading uncompressed `48 kHz` 16-bit PCM WAVs from the web app or Suno Studio, the audio has already been encoded and decoded through a real `20 ms` (`960-sample`) `libopus` CELT layer:

1. **Exact RFC 6716 Opus CELT spectral landmarks**: Across all tested WAVs (`new2.wav`, `new2-studio.wav`, `full-original.wav`, `unedited.wav`) and M4As (`original`, `cover`, `new`, `new_wild`), `Side` drops sharply at **`~15,600 Hz`** (CELT Band 20 = `78 × 200 Hz`, matching `libopus 64k–128k` controls to within ~`12 Hz` — ruling out `16.0 kHz` 32 kHz-Nyquist mono BWE and `17.2 kHz` AAC), followed by a flat intensity-stereo plateau (`S/M = -23.7 to -25.4 dB`) up to an exact **`20,000 Hz`** brickwall (CELT Band 21 = `100 × 200 Hz`).
2. **Global `20.000 ms` (`960-sample`) temporal phase lock (rules out "Opus in training data")**: Bandpass-filtering strictly inside CELT Band 20 (`16.0–19.5 kHz`) and testing `|d(Side/Mid)/dt|` transitions modulo `20.000 ms` (Rayleigh circular test):
   - Controls: `FLAC` (`50 Hz = +0.13 dB`, `R = 0.019`, $\log_{10} p = -0.4$), `AAC 128k` (`50 Hz = +1.51 dB`, `R = 0.009`, $\log_{10} p = -0.1$), `libopus 64k/128k` (`50 Hz = +20.0 dB`, `R = 0.85–0.91`, $\log_{10} p = -687$ to $-820$).
   - Uncompressed Suno WAVs: `new2.wav` (`50.05 Hz = +11.91 dB`, `R = 0.173`, **$p \approx 10^{-127}$**, exact period `20.000 ms`), `full-original.wav` (`50.05 Hz = +19.41 dB`, `R = 0.626`, **$p \approx 10^{-1607}$**), `unedited.wav` (`50.05 Hz = +19.48 dB`, `R = 0.621`, **$p \approx 10^{-1390}$**). A neural generator trained on Opus audio cannot maintain a sample-accurate 960-sample clock across 11,658 consecutive frames without drift.
3. **Pitch-shift & elastic-warp proofs (proves Opus runs *before* Studio, NOT on Studio export)**:
   - On `new2-pitch-shifted.wav` (`-5` semitones, factor $2^{-5/12} = 0.74915$, tempo-lock OFF, `11,191,680` samples = exact `mod 960 = 0`): the `15,600 Hz` Side cliff shifted down to **`11,763 Hz`** (predicted `11,687 Hz`), the `20,000 Hz` Mid brickwall shifted to **`15,135 Hz`** (predicted `14,983 Hz`), `15.8–22 kHz` became pure `-146.3 dB/Hz` silence with **zero** secondary cliff at `15.6`/`20 kHz`, **and the exact `20.000 ms` (`50 Hz`) Opus frame clock reappeared inside shifted Band 20 (`12.0–14.8 kHz`)** (`+7.75 dB`, `R = 0.098`, **$p \approx 2 \times 10^{-29}$**).
   - On `new2-studio.wav` (tempo-lock warp ON): Studio's elastic stretcher literally warped the pre-existing `50.05 Hz` Opus clock down to **`49.56 Hz` (`-0.98%`)** and smeared global `mod 20 ms` phase flat (`R = 0.021`).
4. **Web vs. Studio mastering difference**: Standard web WAV export (`new2.wav`) passes the decoded Opus master through a limiter (`Peak -4.74 dBFS`, `Crest 13.86 dB`, `-118.9 dB/Hz` >20 kHz IMD shelf), whereas Studio (`new2-studio.wav`) bypasses it (`Peak -0.65 dBFS`, `Crest 16.48 dB`, `-138.0 dB/Hz` >20 kHz).

---

### 2. Universal `40.000 ms` (`25.000 Hz`) Generation Quantum & `5.00 s` Sawtooth (`n = 64,049`)
*Evidence*: [probe1_duration_context_ceilings.png](file:///home/daniel/Projects/codec_bench/runs/suno_corpus/probe1_duration_context_ceilings.png)

- **100.0% of all `63,623` generated tracks** across `v3.5` (`chirp-v3`), `v4.5` (`chirp-ahi`, `chirp-auk`, `chirp-bluejay`), `v5` (`chirp-crow`, `chirp-carp`), and `v5.5` (`chirp-fenix`, `chirp-flounder`, `chirp-v1`) have `duration_seconds` quantized to exact integer multiples of **`40.000 ms` (`25.000 Hz` = `1,920 samples` at `48 kHz`)**, with a uniform 50/50 split modulo `80 ms` (`48.1–51.5%`). Because Opus frames are `20 ms`, pure Opus padding would yield `50%` on `40 ms`, not `100.0%`. Only studio exports/uploads (`chirp-chirp`, `17.4%`) and raw stems (`chirp-stem`, `13.0%`) break the `40 ms` grid.
- **`5.00 s` (`125-token`) sawtooth**: In `v5 (chirp-crow)`, 13 of the top 15 exact durations are exact `5k - 0.04 s` (`204.96, 209.96, ..., 269.96 s`), each followed immediately by a ~10× dead zone (`5k + 0.00` to `5k + 0.40 s`). In `v5.5 (chirp-fenix)`, top spikes shift to `5k - 0.08 s` (`244.92, 214.92 s`).
- **Hard 8-minute ceiling (`7:59`) & `v5.5` bimodal runaway regime**:
  - Hard ceiling: **`479.36 s`** (`11,984 × 40 ms`, `0.88%`) in `v5` and **`479.40 s`** (`11,985 × 40 ms`, `3.83%`, `n = 1,058`) in `v5.5`.
  - No power-of-two duration attractors exist (`163.84`, `245.76`, `327.68`, `409.60 s` are all `0.7–1.8×`).
  - `v5.5` shows an abrupt 10× jump at `376–380 s` (`360s: 46` → `370s: 66` → `380s: 479`), matching the user-reported missed-`<EOS>` infinite-outro bug that prompted Suno's Crop tool.

---

### 3. Internal Model Taxonomy: Birds = Generators, Fish = Audio-to-Audio Specialists
*Evidence*: [suno.duckdb](file:///home/daniel/Projects/suno-data/data/suno.duckdb), [probe2_ensemble_psd_and_changelog.png](file:///home/daniel/Projects/codec_bench/runs/suno_corpus/probe2_ensemble_psd_and_changelog.png), [probe4_covers_extends_remasters.png](file:///home/daniel/Projects/codec_bench/runs/suno_corpus/probe4_covers_extends_remasters.png)

- **Main generators (birds)**: `chirp-crow` (`v5`, `31,916` tracks) and `chirp-fenix` (`v5.5`, `27,647` tracks, launched `2026-03-26`) run the full generative task suite (`generate`, `cover`, `vox_cover`, `artist_cover`, `chop_sample_condition`, `sample_condition`, `mashup_condition`, `artist_consistency`, `playlist_condition`, `infill`, `underpainting`, `overpainting`).
- **Audio-to-audio specialists (fish)**:
  - `chirp-ahi` (`v4.5`, `1,721` tracks): `100%` `gen_stem`.
  - `chirp-carp` (`v5`, `1,397` tracks): `1,374` `upsample` (Remaster) + `20` `fixed_infill`.
  - `chirp-flounder` (`v5.5`, `897` tracks): `796` `upsample` (Remaster) + `96` `gen_stem`.
- **Remaster (`upsample`) is sample-locked and partially phase-coherent**: Across `n = 44` paired `(source → remaster)` audio tests, both `chirp-carp` and `chirp-flounder` hold **`0.0 ms` median onset error** and cancel **`+3.04 / +3.61 dB`** (`carp`) and **`+3.53 / +4.30 dB`** (`flounder`) in `20–120 Hz` (fixed / `±10 ms` float), landing right between `CoDiCodec` (`+2.9 dB`) and `ACE-Step 1.5` (`+5.9 dB`). `v5.5 flounder` improves spectral fidelity (`mag_L1 = 6.17 dB` vs `7.37 dB` in `carp`), brightens HF/Mid (`+0.67 dB` vs `-1.08 dB`), and opens Crest (`+0.49 dB` vs `-0.13 dB`).

---

### 4. Stage 2 Fully Re-Synthesizes Absolute Phase (`20 Hz – 20 kHz`) Across All Generative Tasks
*Evidence*: [probe7_clean_replace_null.png](file:///home/daniel/Projects/codec_bench/runs/suno_probes/probe7_clean_replace_null.png), [probe8_105s_silence_and_phase_test.png](file:///home/daniel/Projects/codec_bench/runs/suno_probes/probe8_105s_silence_and_phase_test.png), [probe6_sample_vs_cover.png](file:///home/daniel/Projects/codec_bench/runs/suno_corpus/probe6_sample_vs_cover.png), [probe7_sample_vs_cover_matrices.png](file:///home/daniel/Projects/codec_bench/runs/suno_corpus/probe7_sample_vs_cover_matrices.png)

On completely unstretched, Studio-exported `Replace` clips aligned to `unedited.wav` with **zero time-stretch drift** (`Replace 2` `19–34 s`: lag `+4530.7 ms ± 4.0 ms`; `Replace 3` `85–143 s`, **58 continuous seconds**: lag `-41.888 s ± 4.0 ms`), AND on immediate-parent high-`audio_weight` Covers & Samples:

| Pair / Benchmark Codec | `20–120 Hz` Fixed | `20–120 Hz` `±10 ms` Float | `20–60 Hz` `±10 ms` | `80–14 kHz` `mag_L1` |
|---|---:|---:|---:|---:|
| `opus-64k` *(benchmark control)* | `+18.96 dB` | `+19.49 dB` | — | `4.38 dB` |
| `same-l` / `encodec` / `dac-44k` | `+16.9–18.1 dB` | `+16.9–18.1 dB` | `+9.9–12.9 dB` | `5.70–5.95 dB` |
| `ace-step-1.5-vae` | `+5.91 dB` | `+5.92 dB` | `+2.06 dB` | `6.32 dB` |
| `v5.5 Remaster (chirp-flounder)` | **`+3.53 dB`** | **`+4.30 dB`** | — | `6.17 dB` |
| `codicodec` / `music2latent` | `+1.79–2.84 dB` | `+1.89–2.92 dB` | `+0.72–1.01 dB` | `6.35–6.44 dB` |
| **`Suno Replace 2 (20–34 s)` untouched tail** | **`+0.21 dB`** | **`+0.66 dB`** *(62% neg)* | `+2.19 dB` | **`6.58 dB`** |
| **`Suno Replace 3 (88–142 s)` untouched tail** | **`+0.07 dB`** | **`+0.57 dB`** *(47% neg)* | **`+0.33 dB`** | — |
| **`Suno Cover (aw ≥ 0.6)` best 6 s slice** | **`+0.19 dB`** | **`+0.81 dB`** | — | `~8–10 dB` |
| **`Suno Sample (aw = 0.95)` inside locked 95 s window** | **`+0.12 dB`** | **`+1.12 dB`** | — | **`6.93 dB`** |
| `NULL CTRL: unedited vs unedited(+17 s)` | `+0.02 dB` | `+0.12 dB` | `+0.05 dB` | — |

- Letting lag float per-second by `±4 ms` or `±10 ms` inside `20–120 Hz` (and `20–60 Hz` sub-bass) rules out micro-timing wobble: polarity is literally a ~50/50 coin flip (`47–62%` negative).
- Neither `Replace`, `Cover`, nor `Sample` splices raw audio or phase-preserving waveform-codec frames during generation — **Stage 2 re-synthesizes fresh phase across the entire generated window**, while keeping spectral magnitudes right on top of `CoDiCodec` / `Music2Latent` (`mag_L1 = 6.58–6.93 dB`).

---

### 5. Unified Time-Aligned Masking Across `Cover`, `Sample`, and `Replace`
*Evidence*: [probe6_sample_vs_cover.png](file:///home/daniel/Projects/codec_bench/runs/suno_corpus/probe6_sample_vs_cover.png), [probe7_sample_vs_cover_matrices.png](file:///home/daniel/Projects/codec_bench/runs/suno_corpus/probe7_sample_vs_cover_matrices.png)

Full-song 2D cross-similarity matrices on guaranteed immediate-parent pairs (`Δcreated < 30 min`) confirm that **`Cover`, `chop_sample_condition`, and `Replace` all use time-aligned conditioning**, differing primarily by temporal mask:
- **`Cover` / `vox_cover` / `artist_cover`**: Time-aligned across the **entire song `[0, T]`** (corner-to-corner 1:1 diagonal; `70–80%` BPM ±2 lock; `88–91%` exact key lock; low `0.49–1.23%` `7:59` runaway rate because the source outro anchors `<EOS>`).
- **`Sample` (`chop_sample_condition`)**: Time-aligned tightly (`offset = +0.2 to +1.0 s`, `mag_L1 = 6.93–7.28 dB`) **strictly inside the sampled interior window `[t_start, t_end]`** (observed `29–95 s` continuous 1:1 diagonals), while `[0, t_start)` and `(t_end, T]` diverge freely — explaining both the looser global duration/BPM preservation and the **4.3× higher `7:59` runaway rate (`5.27%`)** when the outro falls outside the masked window.
- **`sample_condition` (non-chopped variant, `n = 219`)**: Drops exact key match to **`28.6%`** and chroma to `0.57` while retaining mel envelope similarity (`0.784`) and hitting `7:59` **`12.33%`** of the time — behaving like timbral/style conditioning rather than time-aligned sequence conditioning.
- **`Replace`**: Inverse mask of `Sample` — conditions time-aligned on surrounding context (`~16–65 s` on each side), unmasks only the edited span, re-decodes the entire context window through Stage 2, and crossfades a short patch (~4 s) back into the master upon confirm.

---

### 6. Measurable `v5` → `v5.5` & Post-July 2026 Shifts
*Evidence*: [probe2_ensemble_psd_and_changelog.png](file:///home/daniel/Projects/codec_bench/runs/suno_corpus/probe2_ensemble_psd_and_changelog.png), [probe3_time_drift_and_weirdness.png](file:///home/daniel/Projects/codec_bench/runs/suno_corpus/probe3_time_drift_and_weirdness.png), [probe5_quiet_tail_chronology.png](file:///home/daniel/Projects/codec_bench/runs/suno_corpus/probe5_quiet_tail_chronology.png), [probe8_105s_silence_and_phase_test.png](file:///home/daniel/Projects/codec_bench/runs/suno_probes/probe8_105s_silence_and_phase_test.png)

1. **`v5.5` stereo band redesign**: `chirp-fenix` (`n = 1,053`) and `chirp-flounder` (`n = 223`) overlap pixel-for-pixel in ensemble `Side/Mid` (`4–22 kHz`), introducing sharp drops at **`7.2 kHz`** (`-17 dB`) and **`13.8 kHz`** (`-22 dB`, then `-27 dB` past `15.6 kHz`) that are absent in `v5` (`chirp-crow` stays at `-12 dB` until `15.6 kHz`).
2. **`v5.5` cleaner shimmer, wider dynamic BPM, and monotonic stereo decorrelation**:
   - `8–12 kHz` shimmer flatness is consistently cleaner in `v5.5` (`-0.55 dB`) than `v5` (`-0.35 dB`) every week from Mar → Jul 2026.
   - Dynamic BPM spread (`max_bpm - min_bpm`) widened from `v5` (`med 11.76`, `avg 16.72 BPM`) to `v5.5` (`med 13.44`, `avg 22.82 BPM`).
   - Across `n = 719` full-length tracks (`t = 60 → 235 s`), **`Flat 4–12 kHz` and `HF/Mid` are completely flat with zero `30/60/90/120 s` chunk stair-steps** in both models, ruling out simple broadband fizz accumulation. However, **`v5.5` L–R correlation (`1–10 kHz`) drifts smoothly and monotonically from `0.78` (`60 s`) down to `0.59` (`235 s`)** — nearly 2× faster at high `weirdness ≥ 0.72` (`-0.050/min`) than low `weirdness < 0.55` (`-0.031/min`), while `v5` stays flat at `0.78`.
3. **Sparse `200 Hz`-aligned `+3–6 dB` carriers across ALL eras (including uncompressed WAVs)**: Present in `28–29 / 30` completely unrelated `v5.5` tracks (`11.2, 10.8, 14.8, 9.6, 6.8, 12.8 kHz`), shifted to different `200 Hz` bins in `v5` (`13.6, 14.8, 8.2, 8.0 kHz`), present at `+5 to +8 dB` in Dec 2026 uncompressed WAVs (`new2.wav`, `unedited.wav`), and completely absent in `libopus 128k` pink-noise control (`-0.35 to +0.41 dB`).
4. **Dec 2026 silence-floor fingerprints (`50 Hz` idle template + `1.0000 Hz` comb) did NOT exist pre-August 2026**:
   - Dec 2026 `Replace 1/2/3` leading silence (`-87.8 to -91.6 dBFS`) is **not digital zero**: `61–70%` of variance is a deterministic `960-sample` (`50.00 Hz`) periodic waveform (`r = +0.99822` at `shift = 0` between independent Studio runs `Replace 2` & `Replace 3`), dominated by **`850 Hz` (`+58 dB`)** and **`12,000 Hz` (`48k/4`, `+49.8 dB`; no `16 kHz` stride-3 peak)**, overlaid with a **`1.0000 Hz` (`1.0 s`) integer comb (`+25 to +37 dB`, `lag = 1 s` residual `r = +0.469`)**.
   - Across `n = 43` quiet tails (`<-60 dBFS`) mined from `v5` (Oct 2025–Q2 2026) and `v5.5` (Mar–Jul 2026), **both signatures are completely absent** (`50 Hz` var `1.4–2.9%`, template corr `+0.05–0.08`, `850 Hz` `+3–6 dB`, `1 s` residual `r = -0.015`). Both turned on post-July 2026.
5. **Multi-generation Cover drift**: Across a 12-generation lineage (*Halcyon Blade* → *God Particle2*), `Flat 8–12 kHz` drifted from `-1.11 → -0.26 dB`, `HF/Mid` brightened `-20.6 → -11.9 dB`, and Crest compressed `16.25 → 12.01 dB`.

---

### 7. Acoustic Continuity, Reverb Bloom, Stereo Width & Paired Remaster Audit (`n = 876` Suno vs. `n = 135` Commercial)
*Evidence*: [suno_vs_commercial_acoustics.png](file:///home/daniel/Projects/codec_bench/runs/acoustics_audit/suno_vs_commercial_acoustics.png), [suno_corpus_acoustics.json](file:///home/daniel/Projects/codec_bench/runs/acoustics_audit/suno_corpus_acoustics.json), [commercial_calibration.json](file:///home/daniel/Projects/codec_bench/runs/acoustics_audit/commercial_calibration.json), [acoustics_probe.py](file:///home/daniel/Projects/codec_bench/scripts/acoustics_probe.py)

Evaluating transient-locked decay (`Tail150`), post-transient stereo room width (`SM_tail`) & bloom (`Bloom`), 1–20 Hz envelope modulation (`ModV` / `ModA`), time-frequency occupancy (`Fill%`), bandwise L/R correlation below the `15.6 kHz` Opus cliff (`cPres`, `cBril`, `cAir 10–15.2 kHz`), valley stereo widening (`ValWid`), and `160 ms` spatial stability (`IACC_jump`) across 7 genres (`n = 349` Suno `v5`/`v5.5`), `120` paired Remasters, `160` branched-vs-unbranched twin pairs, `135` commercial studio masters, and `ACE-Step Flash`:

1. **Joint-stereo spatial cues are explicitly preserved inside Suno's `25 Hz` stream:** Even across untouched `Replace 2/3` tails where Stage 2 completely re-synthesizes absolute phase (`0.07 dB` cancel, `IPD = 1.27–1.42 rad`), Suno preserves time-resolved `Side/Mid(f, t)` (`SM_r = +0.70–0.87`) and signed panning `ILD(f, t)` (`ILD_r = +0.47–0.65` in `4–14 kHz`), in contrast to mono-averaged open tokenizers (`ILD_r ≈ 0.00`).
2. **`v5` → `v5.5` was a major mix-glue & reverb-bloom jump with deliberate HF stereo tightening:**
   - Across all 7 genres, `Fill%` jumped **`+9.4 pts`** (`77.2% → 86.6%`; `metal` hit `97.3%`, matching commercial Prog Metal `97.6%`), post-transient stereo `Bloom` rose `+3.16 → +3.77 dB` (`pop +2.70 → +5.32 dB`, `acoustic/country +1.23 → +2.55 dB`), `ModA` tightened (`0.45 → 0.41`; `metal 0.33 → 0.29`), and `Dyn` tightened (`6.7 → 5.7 dB`; `metal 6.7 → 3.3 dB`).
   - Simultaneously, `v5.5` tightened `10–15.2 kHz` Air stereo (`cAir 0.85 → 0.93`, matching the `7.2 / 13.8 kHz` stereo shelf) to kill HF shimmer while widening `1–10 kHz` on metal (`0.74/0.84 → 0.66/0.66`). Local `v6` WAVs open `cAir` back down to `0.66`.
3. **Suno beats open models (`ACE-Step Flash`) on acoustic continuity, bloom, and spatial steadiness — *not* commercial stereo width:**
   - Matched against commercial metal (`SM_tail -2.9 to -3.6 dB`, `cPres/cBril 0.40–0.47`), every Suno `v5`/`v5.5` genre sits **3–6 dB narrower (`SM_tail -9.1 to -12.5 dB`)**, yet stays rock-steady (`IACC_jump 0.045–0.064`), densely filled (`Fill% 87–97%`), and bloomy (`Bloom +3.2 to +5.3 dB`). `ACE-Step Flash (Metal)` fails all matched-metal glue metrics at once (`ModV/ModA 0.35/0.49`, `Fill% 81%`, `Crest 18.9 dB`, `Dyn 9.6 dB`).
4. **Paired Remaster audit (`n = 60` `chirp-carp` v5 vs. `n = 60` `chirp-flounder` v5.5) & `v6` (`chirp-halibut`) update:**
   - `chirp-carp` (v5) moved few metrics consistently (`dyn +0.18 dB`, $p = 0.0035$; `cBril -0.023`, $p = 0.048$).
   - **`chirp-flounder` (v5.5)** behaved as a highly consistent mastering refiner (`70–87%` win rate, $p < 10^{-4}$): widening `SM_tail` (`+0.725 dB`, `80%`), `cPres` (`-0.031`, `73%`), and `ValWid` (`+0.441 dB`, `68%`); de-muddying `Fill%` (`-0.64 pts`, `87%`) and `SEnt` (`-0.004`, `77%`); opening `Crest` (`+0.242 dB`, `70%`) and `ModV` (`+0.005`, `77%`); and tightening `cAir` (`+0.012`, `80%`). **Crucially, `Tail150`, `Bloom`, `ModA`, and `Dyn` did not move ($p > 0.09$)** — confirming a refiner cannot invent macro sustain/bloom missing from the base track.
   - *Practical caveat & late-2026 `v6` architecture (`chirp-halibut` `/resample` 3×3 matrix — **CONFIRMED**, [halibut_matrix_forensics.png](file:///home/daniel/Projects/codec_bench/runs/halibut_probe/halibut_matrix_forensics.png), [halibut_matrix_metrics.json](file:///home/daniel/Projects/codec_bench/runs/halibut_probe/halibut_matrix_metrics.json)):* Late-2026 Suno simplified to **`chirp-hawk`**, **`chirp-hawk-wild`** (generators), and **`chirp-halibut`** (single remaster specialist on `/resample`) with explicit `style_profile` (`natural`, `boost`, `clarity`) × `variation_category` (`subtle`, `normal`, `high`). Controlled 3×3 forensics on `One Last Sunrise v9` (`297.60 s`, `48 kHz _paid_wm.wav` — also confirming S3 paid WAVs carry literal `_paid_wm.wav` keys) revealed a **completely new Mid-phase-anchored, Side-resynthesizing architecture**:
     - **Low/Mid `Mid` (`30–640 Hz`) is waveform-locked (`+15.8 to +24.1 dB`, $|\gamma|^2 = 0.977–0.997$, zero drift over `297.6 s`)** even on `high` variation (vs. `+3.5 dB` in `v5.5 flounder`), while **`Side` at the exact same `30–640 Hz` band is completely regenerated from scratch (`+0.0 to +0.3 dB`, $|\gamma|^2 = 0.017–0.139`)**, collapsing original signed L/R panning (`ILD_r`: `+0.23–0.32` `subtle` → `+0.09–0.24` `normal` → `+0.04–0.19` `high`).
     - **`variation_category`** cleanly ramps the `>700 Hz` Mid/Side edit depth: `subtle` keeps partial Mid phase to `10–15 kHz` (`2–3 kHz: |\gamma|^2 = 0.65`), `normal` sits mid-way (`2–6 kHz: +2.1 to +3.0 dB`), and `high` fully re-synthesizes phase above `2 kHz` (`|\gamma|^2 ≈ 0.09`, `ModV 0.19 → 0.24`).
     - **`style_profile`** cleanly separates mastering targets: `natural` tightens/darkens (`SM_tail -6.9 → -9.2 dB`, `Air -18.0 → -22.2 dB`, `cPres 0.71–0.72` — still mild neutral-basin pull on already-wide metal); `boost` widens dramatically (`SM_tail -4.7 to -5.9 dB`, `cPres 0.46–0.55`, `Crest 15.5 → 17.4 dB`); `clarity` keeps `Mid` focused (`cPres 0.62–0.75`) while stripping reverb `Bloom` (`+1.51 → -0.25 dB` on `high`) and pumping bright HF stereo (`cAir → 0.02`).
     - **Persistent HF/Side warts & Opus Band-20 shift:** Unlike `00_orig` (classic Opus Band-20 intensity-stereo collapse: `16–19.5 kHz S/M = -23.9 dB`, `cB20 = +0.99`), all 9 `halibut` remasters clear out harsh `>15 kHz Mid` (`-11 to -26 dB`) while generating wide stereo `Side` up to `20 kHz` (`S/M = -7.1 to +9.7 dB`, retaining the `20 kHz` wall and `50 Hz` clock `+8.3 to +14.3 dB`). However, every `halibut` run doubled `S/M_Noise` (`0.58 → 1.08–1.50`), and `normal/boost` (`cB20 = -0.36`) + `high/clarity` (`cB20 = -0.56`, `SFM_S = 0.370`) injected noisy anti-phase HF air. (Note: Suno's official MCP `audio-create` with `"Remaster ... natural ... subtle"` also routed invisibly to `chirp-halibut` under the hood — `+27.3 dB` Mid match at `lag = 0` to `subtle/natural` — while masking card metadata as `type: generate`.)
5. **Twin preference (`n = 160` pairs) & `weirdness`:** Across `80` `v5` + `80` `v5.5` branched-vs-unbranched twin pairs, low-level acoustic metrics showed almost no separation (only minor tighter loudness preference in `v5.5`, `ΔDyn = -0.22 dB`, $p = 0.016$) — confirming both Suno twins already clear the acoustic-continuity floor, so human selection is driven by musicality rather than acoustic defect filtering. Higher `weirdness` mildly narrows HF stereo in `v5.5` (`cBril` $\rho = +0.192$, `cAir` $\rho = +0.196$, $p \approx 0.013$).

---

## Tier 2 — Very Likely (Strong Convergent Evidence)

1. **Stage 1 is a causal autoregressive (AR) `25 Hz` token generator with `<EOS>` stopping — not a fixed-canvas diffusion model**:
   - *Convergent proof*: (a) The missed-`<EOS>` infinite-outro bug slamming into `7:59.36` / `7:59.40`, (b) `weirdness` cranking `7:59` hits **19×** (`0.06% → 1.16%`) by flattening `<EOS>` logits, (c) `Sample` modes (unanchored outro) suffering **4.3–10×** more `7:59` runaways than full-timeline `Cover`, (d) `1–3 s` streaming first-chunk latency, and (e) `v5.5`'s smooth monotonic `t = 60 → 235 s` stereo decorrelation with zero discrete chunk stair-steps.
   - *What could still qualify this*: A hybrid AR-coarse + fast non-causal/flow-matching Stage-2 renderer (explaining both `<EOS>` runaways and 3–5 s full-song generation speed).
2. **Stage 2 is a `50 Hz` (`960-sample`) `ConvTranspose1d` GAN vocoder / phase-free decoder (final stride `4` → `12 kHz`) receiving `25 Hz` representations (`2×` upsample)**:
   - *Convergent proof*: `100.0%` `40 ms` (`25 Hz`) duration quantum + `960-sample` (`50 Hz`) periodic idle waveform (`r = 0.9982` across runs) + `+49.8 dB` `12,000 Hz` (`48k/4`) stride-4 carrier + `0 dB` sub-bass phase cancellation (`mag_L1 = 6.58 dB`, matching mel-vocoder / consistency decoders like `CoDiCodec` / `Music2Latent`).
   - *Caveat*: Because the `50 Hz` / `850 Hz` / `12 kHz` idle floor only appeared in Dec 2026 `Replace` WAVs (absent in pre-Aug 2026 `v5`/`v5.5` quiet tails), it is confirmed for the late-2026 Replace vocoder path, and only inferred by continuity for earlier `v5`/`v5.5` decoders.
3. **`audio_weight` acts as a CFG / cross-attention conditioning scale, and `weirdness` acts as sampling temperature / perturbation**:
   - *Convergent proof*: On full-timeline `cover`, `audio_weight` ramps smoothly `0.0 → 0.6` and slightly over-sharpens/rolls over above `0.8` (classic CFG curve). On `weirdness`, increasing it simultaneously drives `19×` more `<EOS>` misses, wider BPM drift (`8.5 → 13.4 BPM`), and `~2×` faster stereo decorrelation over time (`-0.050/min` vs `-0.031/min`).
4. **The `5.00 s` (`125-token`) duration sawtooth comes from `5 s` inference/streaming blocks or trailing-silence trimming snapped to 5 s boundaries**:
   - *Convergent proof*: Exact `5k - 0.04 s` (`v5`) and `5k - 0.08 s` (`v5.5`) spikes followed by a 10× dead zone immediately after every `5.00 s` boundary.

---

## Tier 3 — Informed Hypotheses & Open Assumptions (Not Directly Proven)

1. **Bark-style hierarchical RVQ separation (causal coarse semantic tokens + non-causal fine acoustic tokens)**:
   - *Status*: Consistent with `1–3 s` streaming latency, fast 3–5 s full-track rendering, persistent voice/timbre identity across generations, and `25 Hz` `<EOS>` behavior — **but** black-box audio cannot distinguish a non-causal fine-RVQ stage (Bark/SoundStorm) from a fast few-step flow-matching / consistency Stage-2 decoder (like `CoDiCodec`/`Music2Latent`) conditioned on `25 Hz` AR semantic tokens. Either architecture produces `0 dB` phase cancel (`mag_L1 ≈ 6.6 dB`).
2. **Origin of the `1.0000 Hz` (`1.0 s`) silence comb (post-July 2026 only)**:
   - *Hypothesis A (strongest)*: **Post-August 2026 audio watermarking** embedded in `1.0 s` (`48,000-sample`) payload frames — cleanly explaining why it was absent (`r = -0.015`) in pre-August 2026 `v5`/`v5.5` quiet tails and appeared at `+25–37 dB` (`r = +0.469`) in Dec 2026.
   - *Hypothesis B*: A `1.0 s` streaming overlap-add window introduced in late-2026 Studio/Replace decoding. *(Testable by checking cross-track phase correlation of the `1.0 s` residual between two completely different Dec 2026 songs: identical phase → streaming chunk; decorrelated per-track payload → watermark.)*
3. **Origin of the sparse `+3–6 dB` `200 Hz`-aligned carriers (`11.2, 14.8, 10.8, 9.6, 6.8 kHz`)**:
   - *Hypothesis A*: A **frequency-domain watermark** embedded upstream of Opus storage (explains sparse irregular subset of `200 Hz` bins, presence in `29/30` independent songs and uncompressed WAVs, absence in `libopus`, and frequency-set change from `v5` to `v5.5`).
   - *Hypothesis B*: A `5 ms` (`240-sample` = `200 Hz`) STFT/mel-vocoder filterbank or Snake-activation resonance inside Stage 2 (explains why `chirp-fenix` and `chirp-flounder` share the exact same carrier bins).
4. **Exact role of `style_weight`**:
   - We did not yet isolate `style_weight` holding `audio_weight` and `weirdness` fixed; likely text/tag CFG scale (orthogonal to `audio_weight` audio-conditioning CFG).
5. **Why `Replace 1` (web export) tiled an exact `10.000 s` mono silence buffer with a `3 s` settling transient, whereas `Replace 2` & `Replace 3` (Studio) had flat `-87.8 dBFS` stereo silence**:
   - Likely a web-export vs Studio padding/normalizer difference (`Replace 1` had `Lavf60.16.100` + mono limiter + `-0.19 LSB` DC bias; `Replace 2/3` bypassed the web limiter).

---

## High-Value Next Probes (If Continuing Later)

1. **Cross-track `1.0 s` residual test on two different Dec 2026 silence clips**: Separates `1.0 s` audio watermark (different per-track payload) from `1.0 s` streaming chunk (identical phase).
2. ~~**Paired `chirp-halibut` (`/resample`) matrix**~~ *(DONE — see Tier 1 §7.4 above and [halibut_matrix_forensics.png](file:///home/daniel/Projects/codec_bench/runs/halibut_probe/halibut_matrix_forensics.png)).*
3. **Controlled `style_weight` vs `weirdness` 2D grid**: Isolate text-tag adherence (via CLAP text–audio similarity) as a function of `style_weight` and `weirdness` holding parent and `audio_weight` fixed.
4. **Compare `concat` ("Get Whole Song") clips against their `extend` parent**: Directly tests whether `Get Whole Song` splices the original parent audio cleanly (`+20 dB` cancel) or re-renders across the extend seam.
