# Music Data-Prep Pipeline & Forensic Toolset (`data_prep/`)

Resumable, SQLite-backed (`catalog.sqlite` → `dataset_manifest.parquet`) 6-stage music curation, alignment, and structured 6-slot conditioning pipeline engineered for **20,000+ track** scale — **zero audio-to-text LLM prose captioning**.

---

## Architecture & Module Map

| Stage | Module(s) | Compute / Source | Output |
|---|---|---|---|
| **0. Ingest & Dedup** | `stage0_ingest.py` | CPU (`total_cores - 2`) | SHA-256 `track_id`, full `mutagen`/`ffprobe` embedded tags, lossless-first dedup (`FLAC/WAV > M4A/MP3`) |
| **1. DSP Forensics** | `stage1_dsp.py`, `dsp_forensics.py`, `quality_gates.py` | CPU (`total_cores - 2`) | ~50 physical/MIR features, ITU-R BS.1770-4 LUFS/crest, true BW/brickwalls, `HF_STEREO_COLLAPSE`, `SM_tail`/`ValWid`, `GOLD/SILVER/BRONZE/REJECT` |
| **2. Metadata** | `stage2_metadata.py`, `mb_local.py` | Local MB SQLite dump (or live API) | **Canonical genres** (MB-only), community tags, original `first_release_year`, artist country, MBIDs |
| **3. Lyrics Waterfall** | `stage3_lyrics.py` | Local LRCLIB SQLite (or API) → Embedded | Synced LRC line timestamps, plain lyrics, or queued for Stage 4 Whisper fallback |
| **4. Unified GPU** | `stage4_gpu.py`, `arrangement.py` | **RTX 5090** (async 4-thread `PyAV`) | `beat_this` beats/downbeats/meter, `HDEMUCS` 4-stem `bf16` + exact `is_instrumental`, Slot 5 arrangement + bar-aligned windows, monotonic stanza `MMS_FA` word-level alignment + lazy `faster-whisper` fallback |
| **5. Multimodal Tags & 6-Slot Prompt** | `stage5_gemini_tags.py`, `build_tag_bank.py`, `train_mert_lora.py`, `label_local_distill.py` | **`gemini-embedding-2` Batch API** (`5k` teacher) + **Local LoRA `MERT-v2-FullSong`** (`\$0` @ `166 clips/s`) | `1536-D` `fp16` multi-crop & vocal-stem embeddings (`gemini_embeddings_1536.npz`), 3-template ensembled 89-tag bank + 18 foils, per-source modality-centered CSLS+foil scoring, structured `slots_json` + flat `prompt_6slot` |
| **6. Lyric Sections (Bar-Snapped)** | `section_tagger.py` | **`gemini-3.8-flash` Batch API** (50% off) + Deterministic SSM check | Bar-snapped `[Intro]`/`[Verse]`/`[Pre-Chorus]`/`[Chorus]`/`[Bridge]`/`[Instrumental]`/`[Outro]` timelines (`sidecars/*.json` + `sections_json` / `section_structure` in Parquet; abstains cleanly when `conf < 0.75`) |
| **Orchestrators** | `run_pipeline.py`, `run_pilot.py`, `audit_datasets.py` | Unified CLI | Production 20k+ runner, pilot economics profiler, and open-dataset forensic auditor |

---

## Measured 20,000-Track Throughput & Economics (`18c Desktop + RTX 5090`)

| Stage | Measured `s/track` | Local 20k (`18c + 5090`) | Scaled 20k (`Local Dumps` / `200c GCP`) |
|---|---:|---:|---:|
| Stage 0 Ingest & Dedup | `0.0036 s` | `1.2 min` | `0.1 min` (`200c`) |
| Stage 1 DSP Forensics | `0.425 s` | `2.36 hrs` | `12.9 min` (`200c`) |
| Stage 2 MusicBrainz | `0.0003 s` (local) / `4.79 s` (API) | `26.6 hrs` (API) | **`~2–3 min`** (`mb_local.py`) |
| Stage 3 LRCLIB Lyrics | `0.075 s` (API) | `25 min` (API) | **`~30 s`** (LRCLIB SQLite) |
| Stage 4 Unified GPU Pass | `0.869 s` (`~4,140 trk/hr`) | **`4.83 hrs`** | *(No cloud GPU needed)* |
| Stage 5 `gemini-embedding-2` | Batch API (`$3.25 / 1M` audio tok) | **~\$62–\$125** (`30–60 s`/trk) | Optional `+20 s` vocal stem (`+\$40`) |

---

## 20k+ Production Runbook

### 1. Prepare Local Offline Dumps (One-Time Setup for 20k+ Scale)
1. **MusicBrainz JSONL dumps** (from `https://data.metabrainz.org/pub/musicbrainz/data/json-dumps/LATEST/`):
   Download `artist.tar.xz` (~1.7 GB) and **`release.tar.xz`** (~23 GB — holds full album/track recordings, `84%` release-group genres, ISRCs, and original `first-release-date`; `recording.tar.xz` only holds standalone non-album tracks!). Stream directly via `xz -T4` + parallel `orjson` into a single reusable SQLite DB (`~10 min` total, `12.7 GB` indexed):
   ```bash
   uv run python -u data_prep/mb_local.py build \
       --artist-dump /mnt/901d2bc5-4b6e-4bbb-aaaf-0ba36b7f14ef/data/dumps/artist.tar.xz \
       --release-dump /mnt/901d2bc5-4b6e-4bbb-aaaf-0ba36b7f14ef/data/dumps/release.tar.xz \
       --out /mnt/901d2bc5-4b6e-4bbb-aaaf-0ba36b7f14ef/data/dumps/musicbrainz_local.sqlite
   ```
2. **LRCLIB SQLite dump** (from `https://lrclib.net/` Database Dumps):
   Use the **30 GB Classic** dump (not the 73 GB Full dump). The Full dump adds historical edit revisions and bulky YAML word-sync trees (`2.3×` larger), whereas Stage 4 already runs `HDEMUCS` + stanza-windowed `MMS_FA` forced alignment directly against your exact waveform (avoiding CD pressing / lead-in timing offsets). Pass the uncompressed Classic `.sqlite3` to `--lrclib-sqlite`.

### 2. Mechanical-HDD-Optimal Storage Layout & Run Command (`Stages 0 → 5`)
Keep raw audio + read-only dumps on the **12 TB spinning HDD** (`/mnt/901d...`), and point `--out-dir` at your **NVMe** (`/home/daniel/Projects/codec_bench/runs/...`) so SQLite WAL writes and cached 45 s Gemini MP3 clips (`~14 GB` for 20k tracks) never compete with sequential platter reads:
- All stages traverse files in physical `(parent_dir, inode)` order via a **single sequential reader thread** (`POSIX_FADV_SEQUENTIAL` + `POSIX_FADV_DONTNEED` after read so 532 GB of FLACs never evicts the MusicBrainz/LRCLIB SQLite B-tree pages from your 91 GB RAM).
- Stage 1 decodes purely in RAM via `PyAV` (`0.000` diff vs `ffmpeg`, zero subprocess forks, zero competing HDD seeks).
- Stage 4 asynchronously caches each track's 45 s Gemini MP3 clip onto NVMe so **Stage 5 performs zero reads on the 12 TB HDD**.

```bash
# Stages 0-4 + submit sharded Gemini Batch API jobs (50% discount):
OMP_NUM_THREADS=1 uv run python -u data_prep/run_pipeline.py \
    --music-root /mnt/901d2bc5-4b6e-4bbb-aaaf-0ba36b7f14ef/music \
    --out-dir /home/daniel/Projects/codec_bench/runs/corpus_17k \
    --mb-sqlite /mnt/901d2bc5-4b6e-4bbb-aaaf-0ba36b7f14ef/data/dumps/musicbrainz_local.sqlite \
    --lrclib-sqlite /mnt/901d2bc5-4b6e-4bbb-aaaf-0ba36b7f14ef/data/dumps/lrclib-classic.sqlite3 \
    --gemini-mode batch \
    --vocal-stem-embed

# Poll & ingest completed Gemini Batch API shards, run corpus z-scoring, and export final Parquet:
uv run python -u data_prep/run_pipeline.py \
    --out-dir /home/daniel/Projects/codec_bench/runs/corpus_17k \
    --gemini-mode poll --wait-batch

# Or run Stage 5 100% locally for $0 using your distilled MERT-v2-FullSong LoRA checkpoints (~25 min per 100k tracks on RTX 5090!):
OMP_NUM_THREADS=1 uv run python -u data_prep/run_pipeline.py \
    --out-dir /home/daniel/Projects/codec_bench/runs/corpus_next \
    --stage5-only \
    --gemini-mode local_distill \
    --distill-models-dir /home/daniel/Projects/codec_bench/runs/corpus_17k/distill_models
```

### 3. Re-Scoring / Expanding the Tag Bank Later (`< 4 s`, Zero Audio Re-Decoding)
Because `gemini_embeddings_1536.npz` stores every track's `1536-D` `fp16` vectors (`~134 MB` for `44.9k` clips across 15.3k tracks), edit `data_prep/build_tag_bank.py`, rebuild the text bank (`< \$0.005`), and re-score all tracks instantaneously:
```bash
uv run python data_prep/build_tag_bank.py
uv run python data_prep/run_pipeline.py --out-dir runs/corpus_17k --gemini-mode score_only
```

---

## 6-Slot Structured Bag-of-Tags Output Schema (`dataset_manifest.parquet`)
Every non-rejected track receives both a structured `slots_json` dict (for independent per-slot dropout during DiT training) and a canonical flat `prompt_6slot` string:
1. **`genre_era`** — MusicBrainz canonical genres + true original release decade *(never audio-embedder genres)*
2. **`tempo_meter_key`** — `beat_this` BPM + meter + Krumhansl-Schmuckler key
3. **`instruments_vocals`** — `gemini-embedding-2` curated playing/instruments + vocal delivery (physically gated by `HDEMUCS`; optional isolated vocal stem)
4. **`mix_acoustics`** — 100% deterministic DSP (`wide stereo mix`, `stereo room reverb`, `crisp transient punch`, `high dynamic range master` / `loud modern master`, tonal balance)
5. **`arrangement`** — 100% deterministic bar-level energy & vocal contours (`sparse intro`, `instrumental intro`, `chorus lift`, `quiet breakdown`, `dynamic stop-start`, `fade-out ending`)
6. **`mood`** — `gemini-embedding-2` curated MMR-deduplicated mood tags
