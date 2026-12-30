"""Deterministic Slot 5 Arrangement / Structure Analyzer & Section-Aware Window Picker.

Uses exact bar-level energy contours (from `beat_this` downbeats) + `HDEMUCS` stem activity
to derive:
  1. Deterministic Slot 5 arrangement tags (`sparse intro`, `instrumental intro`, `chorus lift`,
     `quiet breakdown`, `dynamic stop-start`, `fade out` / `hard ending`, `vocal-forward mix`, etc.)
  2. Optimal bar-aligned representative audio windows (`<= 80 s`) for `gemini-embedding-2`:
     - `main_window_s`: 45 s bar-snapped window maximizing mix energy + vocal presence (chorus/verse core)
     - `contrast_window_s`: optional 30 s bar-snapped contrasting section (intro/bridge/solo)
     - `vocal_window_s`: 20 s peak-vocal window for isolated vocal-stem embedding
"""

from __future__ import annotations

from typing import Any

import numpy as np


def analyze_arrangement_and_windows(
    mix_mono: np.ndarray,
    voc_mono: np.ndarray,
    downbeats_s: np.ndarray,
    sr: int = 44100,
    *,
    is_instrumental: bool = False,
    vocal_rms_ratio: float = 0.0,
    drums_rms_ratio: float = 0.0,
    voc_segs: list[list[float]] | None = None,
    main_win_s: float = 45.0,
    voc_win_s: float = 20.0,
) -> dict[str, Any]:
    """Compute bar-level energy contour, Slot 5 tags, and optimal bar-aligned Gemini windows."""
    dur_s = float(len(mix_mono)) / float(sr)
    if dur_s < 8.0:
        return {
            "arrangement_tags": ["instrumental"] if is_instrumental else [],
            "main_window_s": [0.0, round(dur_s, 2)],
            "contrast_window_s": None,
            "vocal_window_s": None,
        }

    # Build bar boundaries from downbeats (fallback to uniform 2.0 s grid if sparse)
    db = np.asarray(downbeats_s, dtype=np.float64)
    if len(db) >= 8:
        edges = db[(db >= 0.0) & (db <= dur_s)]
        if edges[0] > 1.0:
            edges = np.concatenate([[0.0], edges])
        if dur_s - edges[-1] > 1.0:
            edges = np.concatenate([edges, [dur_s]])
    else:
        edges = np.arange(0.0, dur_s, 2.0)
        if dur_s - edges[-1] > 0.5:
            edges = np.concatenate([edges, [dur_s]])

    n_bars = max(1, len(edges) - 1)
    bar_db = np.zeros(n_bars, dtype=np.float64)
    bar_voc = np.zeros(n_bars, dtype=np.float64)
    for i in range(n_bars):
        s0 = int(edges[i] * sr)
        s1 = max(s0 + 1, int(edges[i + 1] * sr))
        m_rms = float(np.sqrt(np.mean(mix_mono[s0:s1] ** 2) + 1e-12))
        v_rms = float(np.sqrt(np.mean(voc_mono[s0:s1] ** 2) + 1e-12))
        bar_db[i] = 20.0 * np.log10(m_rms + 1e-9)
        bar_voc[i] = v_rms / (m_rms + 1e-6)

    # Interior active body reference (15%..85% of song)
    b_lo = max(0, int(n_bars * 0.15))
    b_hi = max(b_lo + 1, int(n_bars * 0.85))
    body_db = bar_db[b_lo:b_hi]
    active_body = body_db[body_db > -45.0]
    med_db = float(np.median(active_body)) if len(active_body) else float(np.median(bar_db))
    std_db = float(np.std(active_body)) if len(active_body) else 0.0

    tags: list[str] = []

    # 1. Instrumental / vocal arrangement density
    if is_instrumental:
        tags.append("instrumental arrangement")
    else:
        if voc_segs and voc_segs[0][0] >= 12.0:
            tags.append("instrumental intro")
        # Calibrated against 14.7k commercial vocal tracks (p10=0.247, p25=0.334, p50=0.410, p75=0.489, p90=0.575)
        if vocal_rms_ratio >= 0.52:
            tags.append("vocal-forward mix")
        elif vocal_rms_ratio >= 0.27:
            tags.append("balanced band vocals")
        else:
            tags.append("instrument-forward mix")

    if drums_rms_ratio < 0.04:
        tags.append("drumless arrangement")

    # 2. Intro dynamics
    intro_bars = bar_db[: max(1, int(n_bars * 0.14))]
    if len(intro_bars) >= 2 and (med_db - float(np.median(intro_bars))) >= 4.5:
        tags.append("sparse intro")
    elif len(intro_bars) >= 2 and abs(float(np.median(intro_bars)) - med_db) <= 1.8:
        tags.append("full-band intro")

    # 3. Chorus lift (8-bar sliding max vs interior median)
    if n_bars >= 16:
        k8 = min(8, max(2, n_bars // 6))
        win8 = np.convolve(bar_db, np.ones(k8) / k8, mode="valid")
        p85 = float(np.percentile(win8, 90))
        if (p85 - med_db) >= 2.2:
            tags.append("chorus lift")

    # 4. Quiet breakdown (interior 4-bar trough >= 4.8 dB below body median followed by rebound)
    if n_bars >= 20:
        k4 = 4
        win4 = np.convolve(bar_db[b_lo:b_hi], np.ones(k4) / k4, mode="valid")
        if len(win4) >= 4:
            min_i = int(np.argmin(win4))
            if (med_db - win4[min_i]) >= 4.8 and min_i < len(win4) - 2 and (float(np.max(win4[min_i + 1 :])) - win4[min_i]) >= 3.5:
                tags.append("quiet breakdown")

    # 5. Dynamic variance / stop-start groove
    if std_db >= 3.6:
        tags.append("dynamic stop-start")
    elif std_db <= 1.4 and n_bars >= 12:
        tags.append("steady driving groove")

    # 6. Ending type (fade out vs hard stop) — trim trailing silent/dead-tail bars first so
    # normal chord decay + 2 s of ending silence doesn't falsely trigger fade-out on hard endings!
    active_end = n_bars
    while active_end > 4 and bar_db[active_end - 1] < (med_db - 28.0):
        active_end -= 1
    active_bars = bar_db[:active_end]
    n_act = len(active_bars)
    tail_bars = active_bars[max(0, int(n_act * 0.84)) :]
    if len(tail_bars) >= 4:
        tail_drop = float(tail_bars[0] - tail_bars[-1])
        diffs = np.diff(tail_bars)
        x_idx = np.arange(len(tail_bars), dtype=np.float64)
        slope = float(np.polyfit(x_idx, tail_bars, 1)[0])
        if tail_drop >= 10.0 and float(np.mean(diffs <= 0.3)) >= 0.75 and slope <= -1.0:
            tags.append("fade-out ending")
        elif float(tail_bars[-1]) > med_db - 5.5 and tail_drop < 4.0:
            tags.append("abrupt hard ending")

    # --- Select Optimal Bar-Aligned `main_window_s` (<= 80 s) for Gemini Embedding 2 ---
    win_len = min(main_win_s, max(10.0, dur_s - 1.0))
    best_t0 = max(0.0, min(dur_s - win_len, dur_s * 0.30))
    best_score = -1e9
    for i in range(n_bars):
        t0 = float(edges[i])
        if t0 + win_len > dur_s + 0.5:
            break
        j = int(np.searchsorted(edges, t0 + win_len, side="right")) - 1
        j = max(i + 1, min(n_bars, j))
        # Favor energetic, vocal-present interior chorus+verse windows
        e_norm = float(np.mean(bar_db[i:j])) - med_db
        v_bonus = (2.5 * float(np.mean(bar_voc[i:j]))) if not is_instrumental else 0.0
        # Slight penalty for very start/end edges
        mid_frac = (t0 + 0.5 * win_len) / dur_s
        edge_pen = 1.5 if (mid_frac < 0.15 or mid_frac > 0.88) else 0.0
        sc = e_norm + v_bonus - edge_pen
        if sc > best_score:
            best_score = sc
            best_t0 = t0
    main_w = [round(best_t0, 2), round(min(dur_s, best_t0 + win_len), 2)]

    # Optional contrasting 30 s window (non-overlapping with main_w, e.g. verse/bridge/intro)
    contrast_w = None
    if dur_s >= 95.0:
        c_len = 30.0
        best_c0 = None
        best_diff = -1.0
        main_db_mean = float(np.mean(bar_db[(edges[:-1] >= main_w[0]) & (edges[:-1] < main_w[1])])) if n_bars > 1 else med_db
        for i in range(n_bars):
            t0 = float(edges[i])
            t1 = t0 + c_len
            if t1 > dur_s - 2.0:
                break
            # Non-overlapping with main window
            if not (t1 <= main_w[0] + 2.0 or t0 >= main_w[1] - 2.0):
                continue
            j = max(i + 1, min(n_bars, int(np.searchsorted(edges, t1, side="right")) - 1))
            seg_db = float(np.mean(bar_db[i:j]))
            if seg_db < med_db - 14.0:
                continue  # skip near-silent intros/outros
            diff = abs(seg_db - main_db_mean)
            if diff > best_diff:
                best_diff = diff
                best_c0 = t0
        if best_c0 is not None:
            contrast_w = [round(best_c0, 2), round(min(dur_s, best_c0 + c_len), 2)]

    # Peak vocal window (20 s) for isolated vocal-stem embedding
    voc_w = None
    if not is_instrumental and dur_s >= 22.0:
        v_len = min(voc_win_s, dur_s - 1.0)
        best_v0, best_vs = best_t0, -1.0
        for i in range(n_bars):
            t0 = float(edges[i])
            if t0 + v_len > dur_s:
                break
            j = max(i + 1, min(n_bars, int(np.searchsorted(edges, t0 + v_len, side="right")) - 1))
            vs = float(np.mean(bar_voc[i:j]))
            if vs > best_vs:
                best_vs = vs
                best_v0 = t0
        voc_w = [round(best_v0, 2), round(min(dur_s, best_v0 + v_len), 2)]

    return {
        "arrangement_tags": tags,
        "main_window_s": main_w,
        "contrast_window_s": contrast_w,
        "vocal_window_s": voc_w,
    }
