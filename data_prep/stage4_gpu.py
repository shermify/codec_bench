"""Stage 4 — Unified High-Throughput Async-Prefetched GPU Enrichment Pipeline (RTX 5090).

Decodes each audio file ONCE via background PyAV CPU threads (bounded prefetch queue so GPU
never stalls on I/O), then executes 4 fast GPU tasks in sequence on the decoded audio:
  1. Beat & Downbeat Tracking (`beat_this`)      -> beats_s, downbeats_s, bpm, time_sig_est
  2. 4-Stem Separation (`HDEMUCS`, bf16 batched) -> vocals/drums/bass/other RMS, vocal activity mask,
                                                    bulletproof physical `is_instrumental` gate
  3. Open-Vocabulary Tagging (`MuQ-MuLan-large`) -> 512-D fp16 embedding (saved to NPZ!) +
                                                    physically-gated tags across 5 axes
  4. Vocal-Stem Time-Aligned Lyrics (`MMS_FA` CTC forced alignment + optional `faster-whisper`
     fallback for vocal tracks lacking lyrics)   -> word- & line-level timestamps, alignment
                                                    confidence, LRCLIB agreement MAE, bar-snapping

Logs exact per-substage wall-clock timings (`t_beat_this`, `t_hdemucs`, `t_mulan`, `t_align`,
`t_whisper`) for transparent throughput & 20k-track economics profiling.
"""

from __future__ import annotations

import io
import json
import queue
import re
import subprocess
import threading
import time
import types
import unicodedata
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import av
import numpy as np
import torch
import torchaudio
from beat_this.inference import Audio2Beats
from scipy.ndimage import median_filter
from transformers.masking_utils import create_bidirectional_mask
from transformers.modeling_outputs import BaseModelOutput

from data_prep.arrangement import analyze_arrangement_and_windows
from data_prep.hdd_io import SequentialFilePrefetcher
from data_prep.pipeline_db import log_stage_run, open_db
from data_prep.tag_taxonomy import derive_dsp_production_tags, flat_taxonomy, select_mulan_tags

DEMUCS_SR = 44100


def _decode_stereo_44k(path_or_bytes: str | bytes, max_sec: float = 900.0) -> np.ndarray | None:
    """Fast zero-subprocess PyAV decode to float32 stereo [2, T] @ 44.1 kHz, with ffmpeg fallback on path."""
    try:
        src: Any = io.BytesIO(path_or_bytes) if isinstance(path_or_bytes, (bytes, bytearray)) else path_or_bytes
        with av.open(src, mode="r") as container:
            if not container.streams.audio:
                return None
            stream = container.streams.audio[0]
            stream.thread_type = "AUTO"
            resampler = av.audio.resampler.AudioResampler(format="fltp", layout="stereo", rate=DEMUCS_SR)
            max_samples = int(max_sec * DEMUCS_SR)
            chunks: list[np.ndarray] = []
            total = 0
            for frame in container.decode(stream):
                for rframe in resampler.resample(frame):
                    arr = rframe.to_ndarray()
                    chunks.append(arr)
                    total += arr.shape[1]
                if total >= max_samples:
                    break
            for rframe in resampler.resample(None):
                chunks.append(rframe.to_ndarray())
            if chunks:
                wav = np.concatenate(chunks, axis=1).astype(np.float32, copy=False)
                if wav.shape[1] > max_samples:
                    wav = wav[:, :max_samples]
                return wav
    except Exception:
        pass

    # Fallback to ffmpeg subprocess for malformed MP3/FLAC frames that PyAV rejects
    if isinstance(path_or_bytes, str):
        try:
            res = subprocess.run(
                [
                    "ffmpeg", "-v", "error", "-t", f"{max_sec:.1f}", "-i", path_or_bytes,
                    "-f", "f32le", "-acodec", "pcm_f32le", "-ac", "2", "-ar", str(DEMUCS_SR), "pipe:1",
                ],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True, timeout=60,
            )
            raw = np.frombuffer(res.stdout, dtype=np.float32)
            if raw.size >= 2 * DEMUCS_SR:
                return raw.reshape(-1, 2).T.copy()
        except Exception:
            pass
    return None


def _write_mp3_clip(wav_stereo: np.ndarray, dst: Path, sr: int = DEMUCS_SR, kbps: int = 128) -> bool:
    try:
        pcm = (np.clip(wav_stereo, -1.0, 1.0).T * 32767.0).astype("<i2").tobytes()
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-f", "s16le", "-ar", str(sr), "-ac", "2",
             "-i", "pipe:0", "-b:a", f"{kbps}k", str(dst)],
            input=pcm, check=True, timeout=30,
        )
        return True
    except Exception:
        return False


def _patch_muq_for_transformers_v5(mulan: Any) -> None:
    enc = mulan.mulan_module.audio.model.model.conformer
    enc.config._attn_implementation = "sdpa"

    def patched_forward(self, hidden_states, attention_mask=None, output_hidden_states=False, **kwargs):
        all_hidden = () if output_hidden_states else None
        if attention_mask is not None:
            expand_mask = attention_mask.unsqueeze(-1).repeat(1, 1, hidden_states.shape[2])
            hidden_states = hidden_states.masked_fill(~expand_mask, 0.0)
        attn_mask = create_bidirectional_mask(
            config=self.config, inputs_embeds=hidden_states, attention_mask=attention_mask
        )
        hidden_states = self.dropout(hidden_states)
        rel_pos = self.embed_positions(hidden_states) if self.embed_positions is not None else None
        for layer in self.layers:
            if output_hidden_states:
                all_hidden = all_hidden + (hidden_states,)
            hidden_states = layer(hidden_states, attention_mask=attn_mask, relative_position_embeddings=rel_pos)
        hidden_states = self.layer_norm(hidden_states)
        if output_hidden_states:
            all_hidden = all_hidden + (hidden_states,)
        return BaseModelOutput(last_hidden_state=hidden_states, hidden_states=all_hidden)

    enc.forward = types.MethodType(patched_forward, enc)


def _separate_hdemucs_batched(
    model: torch.nn.Module,
    mix: torch.Tensor,  # [2, T] on GPU @ 44.1 kHz
    sr: int = DEMUCS_SR,
    seg_s: float = 10.0,
    overlap: float = 0.10,
    batch_size: int = 32,
    use_bf16: bool = True,
) -> torch.Tensor:
    """High-throughput batched overlap-add HDEMUCS separation (~725x RT on RTX 5090)."""
    C, T = mix.shape
    ref = mix.mean(0)
    ref_mean = ref.mean()
    ref_std = ref.std() + 1e-8
    mix_norm = (mix - ref_mean) / ref_std

    seg = int(seg_s * sr)
    hop = max(1, int(seg * (1.0 - overlap)))
    starts = list(range(0, max(1, T - seg + 1), hop))
    if starts[-1] + seg < T:
        starts.append(max(0, T - seg))

    chunks = []
    for s in starts:
        c = mix_norm[:, s : s + seg]
        if c.shape[1] < seg:
            c = torch.nn.functional.pad(c, (0, seg - c.shape[1]))
        chunks.append(c)
    chunks_t = torch.stack(chunks, dim=0)  # [N, 2, seg]

    out = torch.zeros((4, C, T), device=mix.device, dtype=torch.float32)
    wsum = torch.zeros((1, 1, T), device=mix.device, dtype=torch.float32)
    win = torch.hann_window(seg, device=mix.device, dtype=torch.float32).clamp_min(1e-3)[None, None, :]

    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        for i in range(0, len(starts), batch_size):
            y = model(chunks_t[i : i + batch_size]).float()  # [B, 4, 2, seg]
            for j, s in enumerate(starts[i : i + batch_size]):
                L = min(seg, T - s)
                out[:, :, s : s + L] += y[j, :, :, :L] * win[:, :, :L]
                wsum[:, :, s : s + L] += win[:, :, :L]

    out = (out / wsum.clamp_min(1e-6)) * ref_std + ref_mean
    return out  # [4, 2, T] order: drums, bass, other, vocals


def _compute_vocal_activity(
    voc_mono: np.ndarray, mix_mono: np.ndarray, sr: int = DEMUCS_SR, hop_s: float = 0.1
) -> tuple[list[list[float]], float]:
    hop = int(sr * hop_s)
    n_f = len(voc_mono) // hop
    if n_f < 2:
        return [], 0.0
    v = voc_mono[: n_f * hop].reshape(n_f, hop)
    m = mix_mono[: n_f * hop].reshape(n_f, hop)
    v_rms = np.sqrt(np.mean(v * v, axis=1) + 1e-12)
    m_rms = np.sqrt(np.mean(m * m, axis=1) + 1e-12)
    m_med = float(np.median(m_rms[m_rms > 1e-4])) if np.any(m_rms > 1e-4) else 0.05
    # Active vocal frame: clear vocal energy above noise floor & meaningful share of local mix
    active = (v_rms > max(0.012, 0.11 * m_med)) & ((v_rms / (m_rms + 1e-6)) > 0.085)
    active = median_filter(active.astype(np.uint8), size=5).astype(bool)

    # Extract merged segments (merge gaps <= 1.0s, drop blips < 0.5s)
    segs: list[list[float]] = []
    in_seg = False
    s0 = 0
    for i, a in enumerate(active):
        if a and not in_seg:
            s0 = i
            in_seg = True
        elif not a and in_seg:
            segs.append([round(s0 * hop_s, 2), round(i * hop_s, 2)])
            in_seg = False
    if in_seg:
        segs.append([round(s0 * hop_s, 2), round(n_f * hop_s, 2)])

    merged: list[list[float]] = []
    for st, en in segs:
        if merged and st - merged[-1][1] <= 1.0:
            merged[-1][1] = en
        else:
            merged.append([st, en])
    merged = [s for s in merged if (s[1] - s[0]) >= 0.5]
    active_s = round(sum(s[1] - s[0] for s in merged), 2)
    return merged, active_s


def _clean_word_for_mms(word: str) -> str:
    s = unicodedata.normalize("NFKD", word).encode("ascii", "ignore").decode("ascii").lower()
    s = re.sub(r"[^a-z']", "", s)
    s = s.strip("'")
    return s


def _snap_to_downbeat(t: float, downbeats: np.ndarray) -> tuple[int, float]:
    if len(downbeats) == 0:
        return -1, 0.0
    idx = int(np.searchsorted(downbeats, t, side="right")) - 1
    if idx < 0:
        idx = 0
    return idx, round(float(t - downbeats[idx]), 3)


def _ctc_min_frames(tokens: list[list[int]]) -> int:
    """Exact minimum CTC input frames needed: len(flat_tokens) + n_consecutive_repeats."""
    flat = [t for word_toks in tokens for t in word_toks]
    if not flat:
        return 0
    repeats = sum(1 for a, b in zip(flat, flat[1:]) if a == b)
    return len(flat) + repeats


def _align_lyrics_mms(
    emission_lp: torch.Tensor,  # [T_em, 29] log_softmax on CPU/GPU
    dur_s: float,
    tokenizer: Any,
    aligner: Any,
    *,
    synced_lines: list[dict[str, Any]],
    plain_lyrics: str,
    downbeats: np.ndarray,
) -> dict[str, Any]:
    """Run MMS_FA CTC forced alignment in either LRCLIB-guided window mode or global mode."""
    T_em = int(emission_lp.shape[0])
    if T_em < 10 or dur_s <= 0:
        return {"align_method": "none", "lines": [], "align_conf": 0.0, "align_lrc_mae_s": None}

    sec_per_frame = dur_s / float(T_em)

    def _run_span(em_slice: torch.Tensor, t_offset_s: float, orig_words: list[str], use_star_bookends: bool) -> tuple[list[dict[str, Any]], float]:
        clean_pairs = [(ow, _clean_word_for_mms(ow)) for ow in orig_words]
        clean_pairs = [(ow, cw) for (ow, cw) in clean_pairs if cw]
        if not clean_pairs:
            return [], 0.0
        transcript = [cw for _, cw in clean_pairs]
        if use_star_bookends:
            transcript_in = ["*"] + transcript + ["*"]
        else:
            transcript_in = transcript
        tokens = tokenizer(transcript_in)
        if em_slice.shape[0] <= _ctc_min_frames(tokens) + 2:
            return [], 0.0
        word_spans = aligner(em_slice, tokens)
        if use_star_bookends:
            word_spans = word_spans[1:-1]

        words_out: list[dict[str, Any]] = []
        confs: list[float] = []
        for (ow, _), spans in zip(clean_pairs, word_spans):
            if not spans:
                continue
            f0 = spans[0].start
            f1 = spans[-1].end
            # Length-weighted average token probability
            num = sum(sp.score * max(1, sp.end - sp.start) for sp in spans)
            den = sum(max(1, sp.end - sp.start) for sp in spans)
            conf = float(num / max(1, den))
            confs.append(conf)
            words_out.append({
                "word": ow,
                "t_start": round(t_offset_s + f0 * sec_per_frame, 3),
                "t_end": round(t_offset_s + f1 * sec_per_frame, 3),
                "conf": round(conf, 3),
            })
        return words_out, float(np.mean(confs)) if confs else 0.0

    # --- MODE 1: LRCLIB-Guided Monotonic Stanza/Line Alignment (prevents overlap & global drift!) ---
    if synced_lines:
        # Filter non-lyric structural tags
        clean_lrc = [
            lrc for lrc in synced_lines
            if lrc["text"].strip() and not re.fullmatch(r"[\[\(][^\]\)]*[\]\)]", lrc["text"].strip())
        ]
        # Group consecutive lines into contiguous stanzas (split if gap > 6.0s or > 4 lines)
        # Aligning each stanza in ONE forced_align call guarantees 100% strict monotonicity across lines!
        stanzas: list[list[dict[str, Any]]] = []
        for lrc in clean_lrc:
            if not stanzas:
                stanzas.append([lrc])
            else:
                prev = stanzas[-1][-1]
                if len(stanzas[-1]) >= 4 or (float(lrc["t_start"]) - float(prev["t_end"])) > 6.0:
                    stanzas.append([lrc])
                else:
                    stanzas[-1].append(lrc)

        lines_out: list[dict[str, Any]] = []
        lrc_deltas: list[float] = []
        all_confs: list[float] = []
        prev_t_end = 0.0

        for stz in stanzas:
            w_start = max(prev_t_end, max(0.0, float(stz[0]["t_start"]) - 1.5))
            w_end = min(dur_s, float(stz[-1]["t_end"]) + 2.0)
            if w_end <= w_start + 0.3:
                w_end = min(dur_s, w_start + 2.0)
            f0 = max(0, int(w_start / sec_per_frame))
            f1 = min(T_em, int(w_end / sec_per_frame))
            em_slice = emission_lp[f0:f1]
            t_off = f0 * sec_per_frame

            flat_tr: list[str] = ["*"]
            slices: list[tuple[dict[str, Any], list[str], int, int]] = []
            for lrc in stz:
                pairs = [(ow, _clean_word_for_mms(ow)) for ow in lrc["text"].split()]
                pairs = [(ow, cw) for (ow, cw) in pairs if cw]
                if not pairs:
                    slices.append((lrc, [], 0, 0))
                    continue
                i0 = len(flat_tr)
                for _, cw in pairs:
                    flat_tr.append(cw)
                i1 = len(flat_tr)
                slices.append((lrc, [ow for ow, _ in pairs], i0, i1))
                flat_tr.append("*")

            all_spans = None
            if any(i1 > i0 for _, _, i0, i1 in slices):
                tokens = tokenizer(flat_tr)
                if em_slice.shape[0] > _ctc_min_frames(tokens) + 2:
                    all_spans = aligner(em_slice, tokens)

            for lrc, orig_kept, i0, i1 in slices:
                words_out: list[dict[str, Any]] = []
                l_confs: list[float] = []
                if all_spans is not None and i1 > i0:
                    for ow, spans in zip(orig_kept, all_spans[i0:i1]):
                        if not spans:
                            continue
                        s0, s1 = spans[0].start, spans[-1].end
                        num = sum(sp.score * max(1, sp.end - sp.start) for sp in spans)
                        den = sum(max(1, sp.end - sp.start) for sp in spans)
                        c = float(num / max(1, den))
                        l_confs.append(c)
                        words_out.append({
                            "word": ow,
                            "t_start": round(t_off + s0 * sec_per_frame, 3),
                            "t_end": round(t_off + s1 * sec_per_frame, 3),
                            "conf": round(c, 3),
                        })
                if words_out:
                    ls = words_out[0]["t_start"]
                    le = words_out[-1]["t_end"]
                    line_conf = float(np.mean(l_confs))
                    lrc_deltas.append(abs(ls - float(lrc["t_start"])))
                    all_confs.append(line_conf)
                else:
                    ls = max(prev_t_end, float(lrc["t_start"]))
                    le = max(ls + 0.3, float(lrc["t_end"]))
                    line_conf = 0.0
                prev_t_end = max(prev_t_end, le)
                bar_idx, bar_off = _snap_to_downbeat(ls, downbeats)
                lines_out.append({
                    "t_start": round(ls, 3),
                    "t_end": round(le, 3),
                    "lrc_t_start": float(lrc["t_start"]),
                    "bar_idx": bar_idx,
                    "bar_offset_s": bar_off,
                    "conf": round(line_conf, 3),
                    "text": lrc["text"].strip(),
                    "words": words_out,
                })
        return {
            "align_method": "lrc_guided_mms_fa",
            "lines": lines_out,
            "align_conf": round(float(np.mean(all_confs)) if all_confs else 0.0, 3),
            "align_lrc_mae_s": round(float(np.median(lrc_deltas)) if lrc_deltas else -1.0, 3),
        }

    # --- MODE 2: Global CTC Alignment on Plain Lyrics (inserts '*' between lines for solos/ad-libs) ---
    raw_lines = [ln.strip() for ln in (plain_lyrics or "").splitlines() if ln.strip()]
    # Filter structural markers like [Verse 1], [Chorus]
    raw_lines = [ln for ln in raw_lines if not re.fullmatch(r"[\[\(][^\]\)]*[\]\)]", ln)]
    if not raw_lines:
        return {"align_method": "none", "lines": [], "align_conf": 0.0, "align_lrc_mae_s": None}

    flat_transcript: list[str] = ["*"]
    line_slices: list[tuple[str, list[str], int, int]] = []  # (orig_line, orig_words_kept, start_idx, end_idx)
    for ln in raw_lines:
        orig_w = ln.split()
        pairs = [(ow, _clean_word_for_mms(ow)) for ow in orig_w]
        pairs = [(ow, cw) for (ow, cw) in pairs if cw]
        if not pairs:
            continue
        i0 = len(flat_transcript)
        for _, cw in pairs:
            flat_transcript.append(cw)
        i1 = len(flat_transcript)
        line_slices.append((ln, [ow for ow, _ in pairs], i0, i1))
        flat_transcript.append("*")

    if not line_slices:
        return {"align_method": "failed_too_long", "lines": [], "align_conf": 0.0, "align_lrc_mae_s": None}

    tokens = tokenizer(flat_transcript)
    if T_em <= _ctc_min_frames(tokens) + 4:
        return {"align_method": "failed_too_long", "lines": [], "align_conf": 0.0, "align_lrc_mae_s": None}
    all_spans = aligner(emission_lp, tokens)

    lines_out = []
    all_confs = []
    for ln, orig_kept, i0, i1 in line_slices:
        words_out = []
        l_confs = []
        for ow, spans in zip(orig_kept, all_spans[i0:i1]):
            if not spans:
                continue
            f0, f1 = spans[0].start, spans[-1].end
            num = sum(sp.score * max(1, sp.end - sp.start) for sp in spans)
            den = sum(max(1, sp.end - sp.start) for sp in spans)
            c = float(num / max(1, den))
            l_confs.append(c)
            words_out.append({
                "word": ow,
                "t_start": round(f0 * sec_per_frame, 3),
                "t_end": round(f1 * sec_per_frame, 3),
                "conf": round(c, 3),
            })
        if not words_out:
            continue
        ls, le = words_out[0]["t_start"], words_out[-1]["t_end"]
        lc = float(np.mean(l_confs))
        all_confs.append(lc)
        bar_idx, bar_off = _snap_to_downbeat(ls, downbeats)
        lines_out.append({
            "t_start": round(ls, 3),
            "t_end": round(le, 3),
            "bar_idx": bar_idx,
            "bar_offset_s": bar_off,
            "conf": round(lc, 3),
            "text": ln,
            "words": words_out,
        })

    return {
        "align_method": "global_mms_fa",
        "lines": lines_out,
        "align_conf": round(float(np.mean(all_confs)) if all_confs else 0.0, 3),
        "align_lrc_mae_s": None,
    }


WHISPER_HALLUC_RE = re.compile(
    r"(?:thank(?:s| you) for (?:watching|listening)|subscribe (?:to|for|cho)|"
    r"subtitles? by|captioned by|translated by|amara\.org|all rights reserved|www\.\S+)",
    re.I,
)


def _transcribe_whisper_vocals(
    whisper_model: Any, voc_16k_np: np.ndarray, downbeats: np.ndarray
) -> dict[str, Any]:
    segments, info = whisper_model.transcribe(
        voc_16k_np,
        beam_size=3,
        vad_filter=True,
        word_timestamps=True,
        condition_on_previous_text=False,
    )
    lines_out: list[dict[str, Any]] = []
    probs: list[float] = []
    for seg in segments:
        txt = (seg.text or "").strip()
        if not txt or WHISPER_HALLUC_RE.search(txt):
            continue
        words_out = []
        for w in (seg.words or []):
            words_out.append({
                "word": (w.word or "").strip(),
                "t_start": round(float(w.start), 3),
                "t_end": round(float(w.end), 3),
                "conf": round(float(w.probability), 3),
            })
            probs.append(float(w.probability))
        ls, le = round(float(seg.start), 3), round(float(seg.end), 3)
        bar_idx, bar_off = _snap_to_downbeat(ls, downbeats)
        lines_out.append({
            "t_start": ls,
            "t_end": le,
            "bar_idx": bar_idx,
            "bar_offset_s": bar_off,
            "conf": round(float(np.mean([w["conf"] for w in words_out])) if words_out else 0.5, 3),
            "text": txt,
            "words": words_out,
        })
    return {
        "align_method": "whisper_vocals",
        "whisper_lang": getattr(info, "language", ""),
        "lines": lines_out,
        "align_conf": round(float(np.mean(probs)) if probs else 0.0, 3),
        "align_lrc_mae_s": None,
    }


def run_stage4_gpu(
    db_path: Path,
    sidecar_dir: Path,
    embeddings_npz: Path | None = None,
    *,
    device: str = "cuda",
    hdemucs_overlap: float = 0.10,
    hdemucs_batch: int = 16,
    decode_threads: int = 4,
    enable_mulan: bool = False,
    enable_whisper_fallback: bool = True,
    whisper_model_name: str = "large-v3-turbo",
    vocal_clips_dir: Path | None = None,
    gemini_clips_dir: Path | None = None,
    dual_window: bool = False,
) -> dict[str, Any]:
    conn = open_db(db_path)
    sidecar_dir.mkdir(parents=True, exist_ok=True)
    if vocal_clips_dir is not None:
        vocal_clips_dir.mkdir(parents=True, exist_ok=True)
    if gemini_clips_dir is not None:
        gemini_clips_dir.mkdir(parents=True, exist_ok=True)
    t_total0 = time.perf_counter()
    started = time.time()

    # CRITICAL FOR SPINNING HDD: walk in physical disk/inode order, NEVER random sha256 track_id!
    todo = conn.execute(
        """SELECT track_id, path, artist, title, dsp_json, lyrics_json FROM tracks
           WHERE is_duplicate=0 AND st_dsp=1 AND st_gpu=0 AND tier != 'REJECT'
           ORDER BY COALESCE(inode, 0), path"""
    ).fetchall()

    if not todo:
        conn.close()
        return {"n_processed": 0, "wall_s": 0.0}

    # --- Load GPU Models Once ---
    t_load0 = time.perf_counter()
    loaded_names = "beat_this + HDEMUCS + MMS_FA" + (" + MuQ-MuLan" if enable_mulan else "")
    print(f"  [Stage 4 GPU] Loading {loaded_names} on {device}...", flush=True)
    beat_tracker = Audio2Beats(checkpoint_path="final0", device=device, dbn=False)

    hdemucs_bundle = torchaudio.pipelines.HDEMUCS_HIGH_MUSDB_PLUS
    hdemucs = hdemucs_bundle.get_model().to(device).eval()

    mulan = None
    tax_pairs, tax_text_emb = [], None
    resamp_24k = None
    if enable_mulan:
        from muq import MuQMuLan
        mulan = MuQMuLan.from_pretrained("OpenMuQ/MuQ-MuLan-large").to(device).eval()
        _patch_muq_for_transformers_v5(mulan)
        tax_pairs, tax_prompts = flat_taxonomy()
        with torch.inference_mode():
            tax_text_emb = mulan(texts=tax_prompts).float()  # [N_tags, 512]
        resamp_24k = torchaudio.transforms.Resample(DEMUCS_SR, 24000).to(device)

    fa_bundle = torchaudio.pipelines.MMS_FA
    fa_model = fa_bundle.get_model().to(device).eval()
    fa_tokenizer = fa_bundle.get_tokenizer()
    fa_aligner = fa_bundle.get_aligner()

    resamp_16k = torchaudio.transforms.Resample(DEMUCS_SR, 16000).to(device)

    whisper_model = None  # lazy-load ONLY if a vocal track actually lacks lyrics!
    t_load = time.perf_counter() - t_load0
    print(f"  [Stage 4 GPU] Models loaded in {t_load:.2f}s. Starting async decode prefetch ({decode_threads} threads)...", flush=True)

    # --- HDD-Optimal Decoupled Prefetch: 1 Sequential Disk Reader -> N RAM-Only PyAV Decoders -> GPU ---
    raw_q: queue.Queue[Any] = queue.Queue(maxsize=12)
    ready_q: queue.Queue[Any] = queue.Queue(maxsize=6)
    _STOP = object()
    todo_dicts = [dict(r) for r in todo]
    n_dec_threads = max(1, min(decode_threads, 3))

    def _seq_reader_worker() -> None:
        pf = SequentialFilePrefetcher(todo_dicts, path_getter=lambda x: x["path"], max_items=24, max_bytes=1200 << 20)
        for item, raw in pf:
            raw_q.put((item, raw))
        pf.close()
        for _ in range(n_dec_threads):
            raw_q.put(_STOP)

    def _ram_decoder_worker() -> None:
        while True:
            entry = raw_q.get()
            if entry is _STOP:
                break
            item, raw = entry
            t_d0 = time.perf_counter()
            wav = _decode_stereo_44k(raw) if raw is not None else None
            if wav is None:
                wav = _decode_stereo_44k(item["path"])
            item["_wav"] = wav
            item["_t_dec"] = time.perf_counter() - t_d0
            ready_q.put(item)

    reader_th = threading.Thread(target=_seq_reader_worker, daemon=True)
    reader_th.start()
    threads = [threading.Thread(target=_ram_decoder_worker, daemon=True) for _ in range(n_dec_threads)]
    for th in threads:
        th.start()

    # Background NVMe MP3 writer pool (zero GPU stall when caching Gemini / vocal clips!)
    mp3_pool = ThreadPoolExecutor(max_workers=2)
    mp3_futs: list[Any] = []

    # Load existing embeddings if resuming
    emb_dict: dict[str, np.ndarray] = {}
    if enable_mulan and embeddings_npz is not None and embeddings_npz.exists():
        loaded = np.load(embeddings_npz)
        emb_dict = {k: loaded[k] for k in loaded.files}

    timings = {"wait_dec": [], "beat_this": [], "hdemucs": [], "mulan": [], "mms_fa": [], "whisper": [], "total_track": []}
    t_loop0 = time.perf_counter()
    n_ok = 0
    n_whisper = 0

    for idx in range(1, len(todo) + 1):
        tw0 = time.perf_counter()
        item = ready_q.get()
        t_wait = time.perf_counter() - tw0
        timings["wait_dec"].append(t_wait)

        tid = item["track_id"]
        wav_np = item.pop("_wav")
        if wav_np is None or wav_np.shape[1] < DEMUCS_SR * 5:
            conn.execute("UPDATE tracks SET st_gpu=-1, updated_at=? WHERE track_id=?", (time.time(), tid))
            continue

        t_trk0 = time.perf_counter()
        try:
            dur_s = float(wav_np.shape[1]) / DEMUCS_SR
            dsp = json.loads(item["dsp_json"]) if item["dsp_json"] else {}
            lyr = json.loads(item["lyrics_json"]) if item["lyrics_json"] else {}

            # --- 4A. Beat & Downbeat Tracking (beat_this) ---
            tb0 = time.perf_counter()
            beats_s, downbeats_s = beat_tracker(wav_np.T, DEMUCS_SR)
            torch.cuda.synchronize()
            timings["beat_this"].append(time.perf_counter() - tb0)

            beats_s = np.asarray(beats_s, dtype=np.float64)
            downbeats_s = np.asarray(downbeats_s, dtype=np.float64)
            if len(beats_s) >= 4:
                ibis = np.diff(beats_s)
                ibis = ibis[(ibis > 0.2) & (ibis < 2.0)]
                bpm_bt = round(float(60.0 / np.median(ibis)), 2) if len(ibis) else 0.0
                beat_stab = round(float(max(0.0, 1.0 - np.std(ibis) / (np.mean(ibis) + 1e-6))), 3) if len(ibis) >= 4 else 0.0
            else:
                bpm_bt, beat_stab = 0.0, 0.0

            time_sig = ""
            if len(downbeats_s) >= 3 and len(beats_s) >= 6:
                bpb = []
                for d0, d1 in zip(downbeats_s[:-1], downbeats_s[1:]):
                    cnt = int(np.sum((beats_s >= d0 - 0.04) & (beats_s < d1 - 0.04)))
                    if 2 <= cnt <= 9:
                        bpb.append(cnt)
                if bpb:
                    mode_b = Counter(bpb).most_common(1)[0][0]
                    time_sig = f"{mode_b}/4" if mode_b != 6 else "6/8"

            # --- 4B. 4-Stem Separation (HDEMUCS bf16 batched) ---
            th0 = time.perf_counter()
            mix_gpu = torch.from_numpy(wav_np).to(device, non_blocking=True)  # [2, T]
            stems = _separate_hdemucs_batched(
                hdemucs, mix_gpu, sr=DEMUCS_SR, seg_s=10.0, overlap=hdemucs_overlap, batch_size=hdemucs_batch, use_bf16=True
            )
            torch.cuda.synchronize()
            timings["hdemucs"].append(time.perf_counter() - th0)

            mix_rms = float(mix_gpu.pow(2).mean().sqrt().item()) + 1e-8
            stem_ratios = [round(float(stems[k].pow(2).mean().sqrt().item()) / mix_rms, 4) for k in range(4)]
            drums_r, bass_r, other_r, vocal_r = stem_ratios

            voc_mono_gpu = stems[3].mean(0)  # [T]
            mix_mono_gpu = mix_gpu.mean(0)   # [T]
            voc_mono_np = voc_mono_gpu.cpu().numpy()
            mix_mono_np = mix_mono_gpu.cpu().numpy()
            voc_segs, voc_active_s = _compute_vocal_activity(voc_mono_np, mix_mono_np, sr=DEMUCS_SR)
            voc_active_pct = round(100.0 * voc_active_s / max(1.0, dur_s), 1)
            is_instrumental = bool(vocal_r < 0.085 and voc_active_s < 12.0)

            # Deterministic Slot 5 arrangement tags + bar-aligned windows for Stage 5 Gemini Embedding 2
            arr_info = analyze_arrangement_and_windows(
                mix_mono_np, voc_mono_np, downbeats_s, sr=DEMUCS_SR,
                is_instrumental=is_instrumental, vocal_rms_ratio=vocal_r,
                drums_rms_ratio=drums_r, voc_segs=voc_segs,
            )

            # Optional async NVMe clip exports (eliminates Stage 5 re-reading the 12 TB HDD completely!)
            vocal_clip_path = ""
            if vocal_clips_dir is not None and not is_instrumental and arr_info.get("vocal_window_s"):
                v0, v1 = arr_info["vocal_window_s"]
                vs0, vs1 = int(v0 * DEMUCS_SR), int(v1 * DEMUCS_SR)
                voc_st = stems[3, :, vs0:vs1].cpu().numpy().copy()
                if voc_st.shape[1] >= DEMUCS_SR * 5:
                    vpath = vocal_clips_dir / f"{tid}_voc.mp3"
                    mp3_futs.append(mp3_pool.submit(_write_mp3_clip, voc_st, vpath, DEMUCS_SR, 96))
                    vocal_clip_path = str(vpath)

            gemini_main_clip_path = ""
            gemini_contrast_clip_path = ""
            if gemini_clips_dir is not None and arr_info.get("main_window_s"):
                m0, m1 = arr_info["main_window_s"]
                ms0, ms1 = int(m0 * DEMUCS_SR), int(m1 * DEMUCS_SR)
                if ms1 - ms0 >= DEMUCS_SR * 5:
                    mpath = gemini_clips_dir / f"{tid}_main.mp3"
                    mp3_futs.append(mp3_pool.submit(_write_mp3_clip, wav_np[:, ms0:ms1].copy(), mpath, DEMUCS_SR, 128))
                    gemini_main_clip_path = str(mpath)
                if dual_window and arr_info.get("contrast_window_s"):
                    c0, c1 = arr_info["contrast_window_s"]
                    cs0, cs1 = int(c0 * DEMUCS_SR), int(c1 * DEMUCS_SR)
                    if cs1 - cs0 >= DEMUCS_SR * 5:
                        cpath = gemini_clips_dir / f"{tid}_contrast.mp3"
                        mp3_futs.append(mp3_pool.submit(_write_mp3_clip, wav_np[:, cs0:cs1].copy(), cpath, DEMUCS_SR, 128))
                        gemini_contrast_clip_path = str(cpath)
            # Keep bounded async MP3 writer queue
            while len(mp3_futs) >= 16:
                mp3_futs.pop(0).result()

            # --- 4C. Optional MuQ-MuLan Tagging (disabled by default when using Gemini Embedding 2) ---
            mulan_tags: dict[str, Any] = {}
            if enable_mulan and mulan is not None and resamp_24k is not None:
                tm0 = time.perf_counter()
                mix_24k = resamp_24k(mix_mono_gpu.unsqueeze(0)).squeeze(0)
                seg24 = 24000 * 10
                L24 = int(mix_24k.shape[0])
                if L24 >= seg24:
                    starts24 = [int(L24 * p) for p in (0.18, 0.45, 0.72) if int(L24 * p) + seg24 <= L24]
                    if not starts24:
                        starts24 = [0]
                    clips24 = torch.stack([mix_24k[s : s + seg24] for s in starts24], dim=0)
                else:
                    clips24 = torch.nn.functional.pad(mix_24k, (0, seg24 - L24)).unsqueeze(0)
                with torch.inference_mode():
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        a_emb = mulan(wavs=clips24).float()
                    mean_emb = a_emb.mean(dim=0)
                    mean_emb = mean_emb / (mean_emb.norm() + 1e-8)
                    sims = mulan.calc_similarity(a_emb, tax_text_emb).float().mean(dim=0).cpu().numpy()
                torch.cuda.synchronize()
                timings["mulan"].append(time.perf_counter() - tm0)
                emb_dict[tid] = mean_emb.cpu().numpy().astype(np.float16)
                mulan_tags = select_mulan_tags(sims, tax_pairs, is_instrumental=is_instrumental, drums_rms_ratio=drums_r)
                del mix_24k, clips24, a_emb, mean_emb

            # Resample vocal stem to 16 kHz and immediately free large 44.1 kHz GPU tensors
            voc_16k = None if is_instrumental else resamp_16k(voc_mono_gpu.unsqueeze(0))  # [1, T_16k]
            del mix_gpu, stems, voc_mono_gpu, mix_mono_gpu

            # --- 4D. Forced Alignment (MMS_FA on 16k isolated vocals) or Whisper Fallback ---
            lyr_source = lyr.get("source", "none")
            synced_lines = lyr.get("synced_lines") or []
            plain_lyrics = lyr.get("plain_lyrics") or ""
            align_res: dict[str, Any] = {"align_method": "instrumental" if is_instrumental else "none", "lines": [], "align_conf": 0.0, "align_lrc_mae_s": None}
            lyr_source_final = "instrumental" if is_instrumental else lyr_source

            if not is_instrumental and voc_16k is not None:
                if synced_lines or plain_lyrics:
                    ta0 = time.perf_counter()
                    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        step16 = 16000 * 60
                        em_parts = []
                        n_samp = int(voc_16k.shape[1])
                        for s in range(0, n_samp, step16):
                            seg = voc_16k[:, s : s + step16]
                            # Skip <0.1s tail remainder on exact 60s-multiple tracks (avoids conv kernel > len crash!)
                            if seg.shape[1] < 1600:
                                if not em_parts:
                                    seg = torch.nn.functional.pad(seg, (0, 1600 - seg.shape[1]))
                                else:
                                    break
                            em_parts.append(fa_model(seg)[0].float())
                        emission_lp = torch.cat(em_parts, dim=1)[0]  # [T_em, 29] already log-probs + star=0.0!
                    align_res = _align_lyrics_mms(
                        emission_lp, dur_s, fa_tokenizer, fa_aligner,
                        synced_lines=synced_lines, plain_lyrics=plain_lyrics, downbeats=downbeats_s,
                    )
                    del emission_lp, em_parts, voc_16k
                    torch.cuda.synchronize()
                    timings["mms_fa"].append(time.perf_counter() - ta0)
                elif enable_whisper_fallback and voc_active_s >= 10.0:
                    tws0 = time.perf_counter()
                    voc_16k_np = voc_16k[0].cpu().numpy()
                    del voc_16k
                    if whisper_model is None:
                        # Release PyTorch cached blocks so CTranslate2's separate CUDA allocator has full headroom
                        torch.cuda.empty_cache()
                        # Preload ONLY cu12 cublas shims (distinct .so.12 SONAME — NEVER preload cu12 libcudnn.so.9,
                        # which shares SONAME with cu13 PyTorch's system cuDNN 9 and would hijack conv1d!)
                        import ctypes, site
                        for sp in site.getsitepackages():
                            for rel in (
                                "nvidia/cublas/lib/libcublasLt.so.12",
                                "nvidia/cublas/lib/libcublas.so.12",
                            ):
                                cand = Path(sp) / rel
                                if cand.exists():
                                    try:
                                        ctypes.CDLL(str(cand), mode=ctypes.RTLD_GLOBAL)
                                    except OSError:
                                        pass
                        from faster_whisper import WhisperModel
                        print(f"  [Stage 4 GPU] Lazy-loading faster-whisper ({whisper_model_name}) for vocal track without lyrics...", flush=True)
                        whisper_model = WhisperModel(whisper_model_name, device="cuda", compute_type="float16")
                    align_res = _transcribe_whisper_vocals(whisper_model, voc_16k_np, downbeats_s)
                    n_w_out = sum(len(ln.get("words") or []) for ln in align_res["lines"])
                    if n_w_out == 0 or (n_w_out < 5 and float(align_res.get("align_conf") or 0.0) < 0.25):
                        # Whisper confirmed zero/non-speech vocals (e.g. synth/lead bleed into HDEMUCS vocal stem)
                        is_instrumental = True
                        lyr_source_final = "instrumental"
                        align_res = {"align_method": "instrumental", "lines": [], "align_conf": 0.0, "align_lrc_mae_s": None}
                        arr_tags = [t for t in arr_info["arrangement_tags"] if t not in ("vocal-forward mix", "balanced band vocals", "instrument-forward mix", "instrumental intro")]
                        if "instrumental arrangement" not in arr_tags:
                            arr_tags.insert(0, "instrumental arrangement")
                        arr_info["arrangement_tags"] = arr_tags
                    else:
                        lyr_source_final = "whisper_vocals"
                    n_whisper += 1
                    timings["whisper"].append(time.perf_counter() - tws0)
                else:
                    del voc_16k

            # Save per-track compact sidecar JSON (beats, downbeats, vocal_activity, aligned words/lines)
            sidecar_path = sidecar_dir / f"{tid}.json"
            sidecar_payload = {
                "track_id": tid,
                "artist": item["artist"],
                "title": item["title"],
                "duration_s": round(dur_s, 3),
                "bpm_beat_this": bpm_bt,
                "time_sig_est": time_sig,
                "beats_s": [round(float(x), 3) for x in beats_s],
                "downbeats_s": [round(float(x), 3) for x in downbeats_s],
                "vocal_activity_segments": voc_segs,
                "is_instrumental": is_instrumental,
                "lyrics_source": lyr_source_final,
                "align_method": align_res["align_method"],
                "align_conf": align_res["align_conf"],
                "align_lrc_mae_s": align_res["align_lrc_mae_s"],
                "aligned_lines": align_res["lines"],
            }
            sidecar_path.write_text(json.dumps(sidecar_payload, ensure_ascii=False))

            n_words = sum(len(ln.get("words", [])) for ln in align_res["lines"])
            gpu_summary = {
                "bpm_beat_this": bpm_bt,
                "time_sig_est": time_sig,
                "n_beats": int(len(beats_s)),
                "n_downbeats": int(len(downbeats_s)),
                "beat_stability": beat_stab,
                "drums_rms_ratio": drums_r,
                "bass_rms_ratio": bass_r,
                "other_rms_ratio": other_r,
                "vocal_rms_ratio": vocal_r,
                "vocal_active_s": voc_active_s,
                "vocal_active_pct": voc_active_pct,
                "is_instrumental": is_instrumental,
                "lyrics_source_final": lyr_source_final,
                "align_method": align_res["align_method"],
                "align_conf": align_res["align_conf"],
                "align_lrc_mae_s": align_res["align_lrc_mae_s"],
                "align_n_lines": len(align_res["lines"]),
                "align_n_words": n_words,
                "sidecar_path": str(sidecar_path),
                "mulan_tags": mulan_tags,
                "arrangement_tags": arr_info["arrangement_tags"],
                "main_window_s": arr_info["main_window_s"],
                "contrast_window_s": arr_info["contrast_window_s"],
                "vocal_window_s": arr_info["vocal_window_s"],
                "vocal_clip_path": vocal_clip_path,
                "gemini_main_clip_path": gemini_main_clip_path,
                "gemini_contrast_clip_path": gemini_contrast_clip_path,
            }
            gpu_summary["dsp_prod_tags"] = derive_dsp_production_tags(dsp, gpu_summary)

            conn.execute(
                "UPDATE tracks SET st_gpu=1, gpu_json=?, updated_at=? WHERE track_id=?",
                (json.dumps(gpu_summary, ensure_ascii=False), time.time(), tid),
            )
            n_ok += 1
            timings["total_track"].append(time.perf_counter() - t_trk0)
        except Exception as e:
            print(f"  [Stage 4 GPU WARN] track {tid} ({item.get('title','')[:40]}) failed: {e}", flush=True)
            conn.execute(
                "UPDATE tracks SET st_gpu=-1, gpu_json=?, updated_at=? WHERE track_id=?",
                (json.dumps({"error": str(e)[:200]}), time.time(), tid),
            )
            torch.cuda.empty_cache()

        if idx % 25 == 0 or idx == len(todo):
            conn.commit()
        if idx % 50 == 0 or idx == len(todo):
            el = time.perf_counter() - t_loop0
            print(
                f"  [Stage 4 GPU] {idx:5d}/{len(todo)} ({el:.1f}s, {idx/max(1e-3, el):.2f} trk/s | "
                f"bt={np.mean(timings['beat_this']) if timings['beat_this'] else 0:.2f}s "
                f"sep={np.mean(timings['hdemucs']) if timings['hdemucs'] else 0:.2f}s "
                f"fa={np.mean(timings['mms_fa']) if timings['mms_fa'] else 0:.2f}s "
                f"wh={n_whisper} wait={np.mean(timings['wait_dec']):.3f}s)",
                flush=True,
            )

    reader_th.join(timeout=5.0)
    for th in threads:
        th.join(timeout=5.0)
    for fut in mp3_futs:
        fut.result()
    mp3_pool.shutdown(wait=True)

    # Save compact fp16 MuQ-MuLan embedding store only if enabled
    if enable_mulan and emb_dict and embeddings_npz is not None:
        embeddings_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(embeddings_npz, **emb_dict)

    finished = time.time()
    loop_wall_s = time.perf_counter() - t_loop0
    total_wall_s = time.perf_counter() - t_total0
    sub_means = {k: round(float(np.mean(v)), 4) if v else 0.0 for k, v in timings.items()}
    notes = {
        "model_load_s": round(t_load, 2),
        "loop_wall_s": round(loop_wall_s, 2),
        "n_whisper_fallback": n_whisper,
        "substage_mean_s": sub_means,
        "hdemucs_overlap": hdemucs_overlap,
        "hdemucs_batch": hdemucs_batch,
    }
    log_stage_run(conn, "stage4_gpu", started, finished, len(todo), n_ok, 1, notes)
    conn.close()
    return {
        "n_processed": len(todo),
        "n_succeeded": n_ok,
        "n_whisper_fallback": n_whisper,
        "model_load_s": round(t_load, 2),
        "loop_wall_s": round(loop_wall_s, 2),
        "total_wall_s": round(total_wall_s, 2),
        "sec_per_track_steady": round(loop_wall_s / max(1, n_ok), 4),
        "substage_mean_s": sub_means,
    }
