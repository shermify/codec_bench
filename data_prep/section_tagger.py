"""Lyric + Bar-Grid Section Tagger & Benchmark (Deterministic SSM vs Gemini 3.8 Flash vs Gemini Helium).

Uses our already-computed NVMe `sidecars/*.json` (`aligned_lines`, `downbeats_s`, `vocal_activity_segments`)
— ZERO audio re-decoding and ZERO HDD reads — to assign canonical Western song sections:
  Vocal sections  : `intro`, `verse`, `pre-chorus`, `chorus`, `post-chorus`, `bridge`, `outro`
  Bar-snapped gaps: `[Intro]` (leading >=4 bars), `[Instrumental]` (interior >=4 bars), `[Outro]` (trailing >=4 bars)

Every boundary locks strictly to an exact `aligned_lines[i]["t_start"]` and nearest `beat_this` downbeat.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import numpy as np
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data_prep.pipeline_db import log_stage_run, open_db
from data_prep.stage5_gemini_tags import DOWNLOAD_BASE, _upload_file_resumable

API_BASE = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_SECTION_MODEL = "models/gemini-3.8-flash"
VALID_LABELS = ("intro", "verse", "pre-chorus", "chorus", "post-chorus", "bridge", "outro")

_SEC_HDR_RE = re.compile(
    r"^\s*[\[\(]\s*(intro|verse|pre-?chorus|post-?chorus|chorus|hook|refrain|bridge|outro|interlude|break|solo|instrumental|breakdown)[^\]\)]*[\]\)]\s*$",
    re.I,
)


def load_gemini_api_key() -> str:
    key = os.environ.get("GEMINI_API_KEY", "")
    if not key:
        env_p = Path("/home/daniel/Projects/codec_bench/.env")
        if env_p.exists():
            for ln in env_p.read_text().splitlines():
                s = ln.strip()
                if s.startswith("GEMINI_API_KEY="):
                    key = s.split("=", 1)[1].strip().strip('"').strip("'")
                    break
    if not key:
        raise RuntimeError("GEMINI_API_KEY missing")
    return key


def normalize_section_label(raw: str) -> str:
    s = (raw or "").strip().lower().replace("_", "-").replace(" ", "-")
    if s in ("hook", "refrain", "chorus"):
        return "chorus"
    if "pre" in s and "chorus" in s:
        return "pre-chorus"
    if "post" in s and "chorus" in s:
        return "post-chorus"
    if "verse" in s:
        return "verse"
    if "bridge" in s:
        return "bridge"
    if "intro" in s:
        return "intro"
    if "outro" in s:
        return "outro"
    if any(k in s for k in ("solo", "inst", "break", "interlude")):
        return "instrumental"
    return "verse"


def _norm_text(s: str) -> str:
    s = re.sub(r"[^a-z0-9'\s]", " ", (s or "").lower())
    return re.sub(r"\s+", " ", s).strip()


def _line_sim(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    wa, wb = set(a.split()), set(b.split())
    jacc = len(wa & wb) / max(1, len(wa | wb))
    if jacc < 0.25:
        return jacc
    return 0.5 * jacc + 0.5 * SequenceMatcher(None, a, b).ratio()


def _snap_downbeat(t: float, downbeats: list[float]) -> tuple[int, float]:
    if not downbeats:
        return -1, round(t, 3)
    arr = np.asarray(downbeats, dtype=np.float64)
    idx = int(np.argmin(np.abs(arr - t)))
    return idx, round(float(arr[idx]), 3)


def _bars_between(t0: float, t1: float, downbeats: list[float]) -> int:
    if not downbeats or t1 <= t0:
        return int(round(max(0.0, t1 - t0) / 2.0))
    arr = np.asarray(downbeats, dtype=np.float64)
    return int(np.sum((arr > t0 + 0.15) & (arr < t1 - 0.15)))


def build_line_table(sidecar: dict[str, Any]) -> list[dict[str, Any]]:
    lines = sidecar.get("aligned_lines") or []
    db = sidecar.get("downbeats_s") or []
    out = []
    prev_end = 0.0
    for i, ln in enumerate(lines):
        ts = float(ln.get("t_start", 0.0))
        te = float(ln.get("t_end", ts + 1.0))
        gap_s = max(0.0, ts - prev_end)
        gap_b = _bars_between(prev_end, ts, db)
        b_idx = int(ln.get("bar_idx", -1))
        if b_idx < 0 and db:
            b_idx, _ = _snap_downbeat(ts, db)
        out.append({
            "idx": i,
            "t_start": round(ts, 2),
            "t_end": round(te, 2),
            "bar": b_idx,
            "gap_s": round(gap_s, 1),
            "gap_bars": gap_b,
            "text": (ln.get("text") or "").strip(),
            "norm": _norm_text(ln.get("text") or ""),
        })
        prev_end = max(prev_end, te)
    return out


# =====================================================================
# METHOD 1: DETERMINISTIC TEXT SELF-SIMILARITY + BAR/GAP TAGGER ($0!)
# =====================================================================
def tag_sections_deterministic(sidecar: dict[str, Any]) -> dict[str, Any]:
    """Pure deterministic chorus-repetition SSM + stanza-gap + Western form rules."""
    rows = build_line_table(sidecar)
    L = len(rows)
    if L < 8:
        return {"confidence": 0.0, "sections": [], "line_labels": []}

    # 1. Line-by-line similarity matrix S[i, j]
    S = np.zeros((L, L), dtype=np.float32)
    norms = [r["norm"] for r in rows]
    for i in range(L):
        S[i, i] = 1.0
        for j in range(i + 1, L):
            v = _line_sim(norms[i], norms[j])
            S[i, j] = S[j, i] = v

    # 2. Detect repeating contiguous blocks via off-diagonal runs (works even with ZERO pause!)
    # A line i is "repeated elsewhere" if it belongs to a >=2-line diagonal match spaced >= 4 lines apart
    rep_score = np.zeros(L, dtype=np.float32)
    rep_partner_cnt = np.zeros(L, dtype=np.int32)
    for i in range(L):
        # Find distinct non-adjacent positions j where a 2-line or 3-line window matches
        hits = []
        for j in range(L):
            if abs(i - j) < 4:
                continue
            # Check 2-line forward or backward diagonal consistency
            s_cur = S[i, j]
            if s_cur < 0.62:
                continue
            ok_nb = False
            if i + 1 < L and j + 1 < L and S[i + 1, j + 1] >= 0.58:
                ok_nb = True
            if i - 1 >= 0 and j - 1 >= 0 and S[i - 1, j - 1] >= 0.58:
                ok_nb = True
            if ok_nb:
                hits.append((j, s_cur))
        # Deduplicate hits within 3 lines of each other (count distinct occurrences!)
        distinct = []
        for j, sc in sorted(hits):
            if not distinct or j - distinct[-1][0] >= 4:
                distinct.append((j, sc))
        if distinct:
            rep_partner_cnt[i] = len(distinct)
            rep_score[i] = float(np.mean([sc for _, sc in distinct]))

    # Smooth 1-line internal gaps inside a repeating chorus block (e.g. a slightly varied 3rd line)
    is_rep = (rep_partner_cnt >= 1) & (rep_score >= 0.64)
    for i in range(1, L - 1):
        if not is_rep[i] and is_rep[i - 1] and is_rep[i + 1] and rows[i]["gap_s"] < 3.0:
            is_rep[i] = True
    # Drop isolated 1-line repeating blips unless backed by >= 2 occurrences
    for i in range(L):
        prev_r = is_rep[i - 1] if i > 0 else False
        next_r = is_rep[i + 1] if i + 1 < L else False
        if is_rep[i] and not prev_r and not next_r and rep_partner_cnt[i] < 2:
            is_rep[i] = False

    # 3. Group contiguous runs of is_rep vs non-rep (also splitting non-rep runs on large gaps >= 3.5s / >= 2 bars)
    raw_spans: list[dict[str, Any]] = []
    cur_start = 0
    for i in range(1, L):
        split = False
        if bool(is_rep[i]) != bool(is_rep[i - 1]):
            split = True
        elif rows[i]["gap_s"] >= 3.5 or rows[i]["gap_bars"] >= 2:
            split = True
        if split:
            raw_spans.append({"start": cur_start, "end": i - 1, "is_rep": bool(is_rep[cur_start])})
            cur_start = i
    raw_spans.append({"start": cur_start, "end": L - 1, "is_rep": bool(is_rep[cur_start])})

    # Cluster repeating spans by cross-span text similarity to separate Chorus vs Pre-Chorus!
    rep_idxs = [k for k, sp in enumerate(raw_spans) if sp["is_rep"] and (sp["end"] - sp["start"] + 1) >= 2]
    if not rep_idxs:
        return {"confidence": 0.15, "sections": [], "line_labels": ["verse"] * L}

    def _span_sim(a: dict[str, Any], b: dict[str, Any]) -> float:
        sub = S[a["start"] : a["end"] + 1, b["start"] : b["end"] + 1]
        if sub.size == 0:
            return 0.0
        return float(0.5 * (sub.max(axis=1).mean() + sub.max(axis=0).mean()))

    clusters: list[list[int]] = []
    for ri in rep_idxs:
        placed = False
        for cl in clusters:
            if _span_sim(raw_spans[ri], raw_spans[cl[0]]) >= 0.58:
                cl.append(ri)
                placed = True
                break
        if not placed:
            clusters.append([ri])

    # Main Chorus cluster = cluster with >=2 spans maximizing (n_spans * total_lines)
    valid_cl = [cl for cl in clusters if len(cl) >= 2]
    if not valid_cl:
        # Try lowering threshold slightly or mark low confidence
        return {"confidence": 0.25, "sections": [], "line_labels": ["verse"] * L}

    chorus_cl = max(valid_cl, key=lambda cl: (len(cl), sum(raw_spans[k]["end"] - raw_spans[k]["start"] + 1 for k in cl)))
    chorus_set = set(chorus_cl)

    # Check if any other repeating cluster immediately precedes chorus >= 2 times -> pre-chorus!
    pre_set = set()
    post_set = set()
    for cl in valid_cl:
        if cl is chorus_cl:
            continue
        if sum(1 for k in cl if (k + 1) in chorus_set) >= max(2, len(cl) - 1):
            pre_set.update(cl)
        elif sum(1 for k in cl if (k - 1) in chorus_set) >= max(2, len(cl) - 1):
            post_set.update(cl)

    first_chorus_k = min(chorus_set)
    last_chorus_k = max(chorus_set)
    second_last_chorus_k = sorted(chorus_set)[-2] if len(chorus_set) >= 2 else first_chorus_k
    dur_s = float(sidecar.get("duration_s") or rows[-1]["t_end"] or 180.0)

    # Assign labels to every span
    sections: list[dict[str, Any]] = []
    for k, sp in enumerate(raw_spans):
        st, en = sp["start"], sp["end"]
        n_ln = en - st + 1
        t0_frac = rows[st]["t_start"] / max(1.0, dur_s)
        if k in chorus_set:
            lbl = "chorus"
        elif k in pre_set:
            lbl = "pre-chorus"
        elif k in post_set:
            lbl = "post-chorus"
        elif k == 0 and n_ln <= 4 and (rows[en + 1]["gap_s"] >= 2.5 if en + 1 < L else False) and t0_frac < 0.15:
            lbl = "intro"
        elif k > last_chorus_k and t0_frac >= 0.72:
            lbl = "outro"
        elif len(chorus_set) >= 2 and second_last_chorus_k < k < last_chorus_k and t0_frac >= 0.50:
            lbl = "bridge"
        else:
            lbl = "verse"

        # Merge consecutive identical non-chorus labels if gap is small
        if sections and sections[-1]["label"] == lbl and lbl in ("verse", "outro") and rows[st]["gap_s"] < 5.0:
            sections[-1]["end_line"] = en
        else:
            sections.append({"label": lbl, "start_line": st, "end_line": en})

    line_labels = ["verse"] * L
    for sec in sections:
        for i in range(sec["start_line"], sec["end_line"] + 1):
            line_labels[i] = sec["label"]

    mean_rep_sim = float(np.mean([rep_score[i] for k in chorus_set for i in range(raw_spans[k]["start"], raw_spans[k]["end"] + 1)]))
    has_verse = any(s["label"] == "verse" for s in sections)
    conf = min(0.95, 0.45 + 0.15 * min(3, len(chorus_set)) + 0.25 * mean_rep_sim - (0.0 if has_verse else 0.25))
    return {"confidence": round(conf, 3), "sections": sections, "line_labels": line_labels}


# =====================================================================
# METHOD 2: CONSTRAINED LLM + TIMING-GRID TAGGER (Gemini 3.8 Flash / Helium)
# =====================================================================
LLM_SYSTEM = (
    "You are an expert music structure analyst. Segment the provided time-aligned song lyrics into "
    "standard Western song sections by outputting ONLY a JSON object partitioning line indices 0..N-1 "
    "with no gaps or overlaps.\n"
    "Allowed labels: intro, verse, pre-chorus, chorus, post-chorus, bridge, outro.\n"
    "Rules:\n"
    "- Use lyrical repetition, rhyme scheme, hook phrasing, bar indices [b###], and inter-line gaps [+X.Xs] together.\n"
    "- Repeated hook/refrain blocks are 'chorus' (even in hip-hop/rap).\n"
    "- Short setup lines recurring right before chorus are 'pre-chorus'.\n"
    "- A contrasting non-repeating section after the 2nd chorus leading into the final chorus is 'bridge'.\n"
    "- Short spoken/ad-lib opening before Verse 1 is 'intro'; trailing refrain/sign-off after final chorus is 'outro'.\n"
    "- Never rewrite lyrics. Set confidence in [0.0, 1.0] (low <0.55 if structure is ambiguous/freestyle/through-composed)."
)

RESPONSE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "confidence": {"type": "NUMBER"},
        "sections": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "label": {
                        "type": "STRING",
                        "enum": list(VALID_LABELS),
                    },
                    "start_line": {"type": "INTEGER"},
                    "end_line": {"type": "INTEGER"},
                },
                "required": ["label", "start_line", "end_line"],
            },
        },
    },
    "required": ["confidence", "sections"],
}


def build_llm_user_prompt(sidecar: dict[str, Any], genre_hint: str = "") -> tuple[str, int]:
    rows = build_line_table(sidecar)
    L = len(rows)
    dur = float(sidecar.get("duration_s") or 0.0)
    bpm = float(sidecar.get("bpm_beat_this") or 0.0)
    n_bars = len(sidecar.get("downbeats_s") or [])
    header = f"Track: genre={genre_hint or 'unknown'}, bpm={bpm:.0f}, dur={dur:.0f}s, bars={n_bars}, lines=0..{L-1}\n"
    body = []
    for r in rows:
        gap_tok = f"+{r['gap_s']:.0f}s" if r["gap_s"] >= 1.0 else "+0s"
        body.append(f"{r['idx']}|b{r['bar']}|{gap_tok} {r['text']}")
    return header + "\n".join(body), L


def parse_llm_sections(raw_obj: dict[str, Any], L: int) -> dict[str, Any]:
    conf = float(raw_obj.get("confidence", 0.0) or 0.0)
    raw_secs = raw_obj.get("sections") or []
    line_labels: list[str | None] = [None] * L
    clean_secs: list[dict[str, Any]] = []
    for sec in sorted(raw_secs, key=lambda x: int(x.get("start_line", 0))):
        lbl = normalize_section_label(str(sec.get("label", "verse")))
        if lbl not in VALID_LABELS:
            lbl = "verse"
        st = max(0, min(L - 1, int(sec.get("start_line", 0))))
        en = max(st, min(L - 1, int(sec.get("end_line", st))))
        for i in range(st, en + 1):
            if line_labels[i] is None:
                line_labels[i] = lbl
    # Fill any tiny missed index from nearest neighbor
    for i in range(L):
        if line_labels[i] is None:
            line_labels[i] = line_labels[i - 1] if i > 0 and line_labels[i - 1] else "verse"

    # Guard 1: `intro` is ONLY allowed at the start of the song (no mid-song "[Intro]" on ad-libs!)
    seen_non_intro = False
    for i in range(L):
        if line_labels[i] == "intro":
            if seen_non_intro:
                line_labels[i] = line_labels[i - 1] if (i > 0 and line_labels[i - 1] != "intro") else "verse"
        else:
            seen_non_intro = True

    # Rebuild contiguous clean_secs
    cur_l = line_labels[0]
    cur_s = 0
    for i in range(1, L):
        if line_labels[i] != cur_l:
            clean_secs.append({"label": cur_l, "start_line": cur_s, "end_line": i - 1})
            cur_l, cur_s = line_labels[i], i
    clean_secs.append({"label": cur_l, "start_line": cur_s, "end_line": L - 1})
    return {"confidence": round(conf, 3), "sections": clean_secs, "line_labels": line_labels}


def tag_sections_llm(
    sidecar: dict[str, Any],
    *,
    model: str = "models/gemini-3.8-flash",
    api_key: str,
    genre_hint: str = "",
    thinking_budget: int | None = 0,
) -> dict[str, Any]:
    prompt, L = build_llm_user_prompt(sidecar, genre_hint=genre_hint)
    if L < 4:
        return {"confidence": 0.0, "sections": [], "line_labels": [], "usage": {}}
    gen_cfg: dict[str, Any] = {
        "temperature": 0.0,
        "responseMimeType": "application/json",
        "responseSchema": RESPONSE_SCHEMA,
    }
    if thinking_budget is not None:
        gen_cfg["thinkingConfig"] = {"thinkingBudget": thinking_budget}

    payload = {
        "systemInstruction": {"parts": [{"text": LLM_SYSTEM}]},
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": gen_cfg,
    }
    url = f"{API_BASE}/{model}:generateContent"
    last_err = ""
    for attempt in range(4):
        try:
            r = requests.post(url, headers={"x-goog-api-key": api_key, "Content-Type": "application/json"}, json=payload, timeout=60)
            if r.status_code == 200:
                data = r.json()
                txt = data["candidates"][0]["content"]["parts"][0]["text"]
                parsed = parse_llm_sections(json.loads(txt), L)
                parsed["usage"] = data.get("usageMetadata") or {}
                return parsed
            # If thinkingConfig unsupported by a specific model (e.g. helium), retry once without it!
            if r.status_code == 400 and "thinking" in r.text.lower() and "thinkingConfig" in payload["generationConfig"]:
                payload["generationConfig"].pop("thinkingConfig", None)
                continue
            last_err = f"HTTP {r.status_code}: {r.text[:220]}"
        except Exception as e:
            last_err = str(e)
        time.sleep(1.5 * (attempt + 1))
    return {"confidence": 0.0, "sections": [], "line_labels": ["verse"] * L, "error": last_err, "usage": {}}


# =====================================================================
# BAR-SNAPPED FULL TIMELINE ASSEMBLY (Vocals + Instrumental Gaps)
# =====================================================================
def snap_sections_to_timeline(sidecar: dict[str, Any], vocal_sections: list[dict[str, Any]], min_gap_bars: int = 4, min_gap_s: float = 7.0) -> list[dict[str, Any]]:
    """Combine vocal section spans with deterministic bar-snapped Intro / Instrumental / Outro gaps."""
    rows = build_line_table(sidecar)
    db = sidecar.get("downbeats_s") or []
    dur = float(sidecar.get("duration_s") or (rows[-1]["t_end"] if rows else 0.0))
    if not rows or not vocal_sections:
        return []

    timeline: list[dict[str, Any]] = []
    # Leading instrumental intro?
    first_t = rows[0]["t_start"]
    if first_t >= min_gap_s and _bars_between(0.0, first_t, db) >= min_gap_bars and vocal_sections[0]["label"] != "intro":
        b1, t1_snap = _snap_downbeat(first_t, db)
        timeline.append({"label": "intro", "kind": "instrumental", "t_start": 0.0, "t_end": round(t1_snap, 2), "bar_start": 0, "bar_end": b1, "line_range": None})

    for idx_s, sec in enumerate(vocal_sections):
        st, en = sec["start_line"], sec["end_line"]
        # Check for long instrumental gap immediately BEFORE this vocal section
        if idx_s > 0:
            prev_en = vocal_sections[idx_s - 1]["end_line"]
            gt0 = rows[prev_en]["t_end"]
            gt1 = rows[st]["t_start"]
            if (gt1 - gt0) >= min_gap_s and _bars_between(gt0, gt1, db) >= min_gap_bars:
                gb0, ts0 = _snap_downbeat(gt0, db)
                gb1, ts1 = _snap_downbeat(gt1, db)
                timeline.append({"label": "instrumental", "kind": "instrumental", "t_start": ts0, "t_end": ts1, "bar_start": gb0, "bar_end": gb1, "line_range": None})
        b0, _ = _snap_downbeat(rows[st]["t_start"], db)
        b1, _ = _snap_downbeat(rows[en]["t_end"], db)
        timeline.append({
            "label": sec["label"],
            "kind": "vocal",
            "t_start": rows[st]["t_start"],
            "t_end": rows[en]["t_end"],
            "bar_start": b0,
            "bar_end": b1,
            "line_range": [st, en],
        })

    # Trailing instrumental outro?
    last_t = rows[-1]["t_end"]
    if (dur - last_t) >= min_gap_s and _bars_between(last_t, dur, db) >= min_gap_bars:
        b0, ts0 = _snap_downbeat(last_t, db)
        timeline.append({"label": "outro", "kind": "instrumental", "t_start": ts0, "t_end": round(dur, 2), "bar_start": b0, "bar_end": len(db), "line_range": None})

    # Guard 2: Merge adjacent identical sections (e.g. vocal [Outro] + trailing instrumental [Outro])!
    merged: list[dict[str, Any]] = []
    for item in timeline:
        if merged and merged[-1]["label"] == item["label"] and item["label"] in ("intro", "outro", "instrumental"):
            merged[-1]["t_end"] = max(merged[-1]["t_end"], item["t_end"])
            merged[-1]["bar_end"] = max(merged[-1]["bar_end"], item["bar_end"])
            if merged[-1]["line_range"] is None and item["line_range"] is not None:
                merged[-1]["line_range"] = item["line_range"]
                merged[-1]["kind"] = "mixed"
            elif merged[-1]["line_range"] is not None and item["line_range"] is None:
                merged[-1]["kind"] = "mixed"
        else:
            merged.append(item)
    return merged


# =====================================================================
# STAGE 6 PRODUCTION RUNNER (Batch API 50% off | Sync | Deterministic)
# =====================================================================
def _chorus_iou(a_labels: list[str], b_labels: list[str]) -> float:
    if not a_labels or len(a_labels) != len(b_labels):
        return 0.0
    ac = np.asarray([x == "chorus" for x in a_labels])
    bc = np.asarray([x == "chorus" for x in b_labels])
    u = int((ac | bc).sum())
    return round(int((ac & bc).sum()) / float(u), 3) if u > 0 else 0.0


def _persist_track_sections(
    conn: sqlite3.Connection,
    tid: str,
    sidecar_path: Path,
    sidecar: dict[str, Any],
    parsed: dict[str, Any],
    *,
    model_name: str,
    min_conf: float = 0.75,
) -> tuple[bool, int]:
    """Cross-verify with deterministic SSM, apply abstention gate, update sidecar + SQLite."""
    det = tag_sections_deterministic(sidecar)
    det_iou = _chorus_iou(det["line_labels"], parsed["line_labels"])
    conf = float(parsed.get("confidence", 0.0) or 0.0)
    keep = bool(parsed.get("sections")) and (conf >= min_conf or (conf >= (min_conf - 0.10) and det_iou >= 0.60))
    timeline = snap_sections_to_timeline(sidecar, parsed["sections"]) if keep else []

    sec_payload = {
        "section_model": model_name,
        "section_conf": round(conf, 3),
        "section_det_conf": det["confidence"],
        "section_det_iou": det_iou,
        "section_abstained": not bool(timeline),
        "sections": timeline,
        "raw_vocal_sections": parsed.get("sections") or [],
    }
    sidecar["section_model"] = model_name
    sidecar["section_conf"] = sec_payload["section_conf"]
    sidecar["section_det_iou"] = det_iou
    sidecar["section_abstained"] = sec_payload["section_abstained"]
    sidecar["sections"] = timeline
    sidecar_path.write_text(json.dumps(sidecar, ensure_ascii=False))

    conn.execute(
        "UPDATE tracks SET st_sections=1, sections_json=?, updated_at=? WHERE track_id=?",
        (json.dumps(sec_payload, ensure_ascii=False), time.time(), tid),
    )
    return bool(timeline), len(timeline)


def _select_pending_section_tracks(conn: sqlite3.Connection, max_tracks: int = 0) -> tuple[list[dict[str, Any]], list[str]]:
    """Return (eligible_vocal_items, skipped_track_ids) for pending st_sections=0 tracks."""
    rows = conn.execute(
        """SELECT track_id, meta_json, gpu_json FROM tracks
           WHERE is_duplicate=0 AND st_gpu=1 AND tier != 'REJECT' AND st_sections=0
           ORDER BY track_id"""
    ).fetchall()
    # Skip tids already queued in active gemini_sections batch jobs
    queued: set[str] = set()
    for bj in conn.execute(
        "SELECT keys_json FROM batch_jobs WHERE provider='gemini_sections' AND state NOT IN ('JOB_STATE_FAILED','JOB_STATE_CANCELLED','BATCH_STATE_FAILED','BATCH_STATE_CANCELLED')"
    ).fetchall():
        if bj["keys_json"]:
            queued |= set(json.loads(bj["keys_json"]))

    eligible: list[dict[str, Any]] = []
    skipped: list[str] = []
    for r in rows:
        tid = r["track_id"]
        if tid in queued:
            continue
        gpu = json.loads(r["gpu_json"]) if r["gpu_json"] else {}
        sc_p = Path(gpu.get("sidecar_path") or "")
        if gpu.get("is_instrumental") or gpu.get("whisper_loop_flag") or not sc_p.exists():
            skipped.append(tid)
            continue
        n_lines = int(gpu.get("align_n_lines") or 0)
        if n_lines < 8:
            skipped.append(tid)
            continue
        meta = json.loads(r["meta_json"]) if r["meta_json"] else {}
        eligible.append({
            "track_id": tid,
            "sidecar_path": sc_p,
            "genre": ", ".join((meta.get("mb_genres") or [])[:2]),
        })
        if max_tracks > 0 and len(eligible) >= max_tracks:
            break
    return eligible, skipped


def submit_section_batch_jobs(
    db_path: Path,
    batch_work_dir: Path,
    *,
    model: str = DEFAULT_SECTION_MODEL,
    shard_size: int = 4000,
    max_tracks: int = 0,
) -> dict[str, Any]:
    api_key = load_gemini_api_key()
    batch_work_dir.mkdir(parents=True, exist_ok=True)
    conn = open_db(db_path)
    eligible, skipped = _select_pending_section_tracks(conn, max_tracks=max_tracks)

    # Mark skipped tracks (instrumentals / <8 lines / Whisper loops) cleanly as st_sections=1 with empty sections
    now = time.time()
    for tid in skipped:
        conn.execute(
            "UPDATE tracks SET st_sections=1, sections_json=?, updated_at=? WHERE track_id=?",
            (json.dumps({"section_model": "skipped", "section_conf": 0.0, "section_abstained": True, "sections": []}), now, tid),
        )
    if skipped:
        conn.commit()

    if not eligible:
        conn.close()
        return {"submitted_jobs": [], "n_requests": 0, "n_skipped": len(skipped)}

    t0 = time.perf_counter()
    print(f"  [Stage 6 Sections Batch] Building prompts for {len(eligible)} vocal tracks ({len(skipped)} inst/short skipped)...", flush=True)
    submitted: list[str] = []

    for shard_i in range(0, len(eligible), shard_size):
        shard = eligible[shard_i : shard_i + shard_size]
        s_idx = shard_i // shard_size
        jsonl_path = batch_work_dir / f"gemini_sections_shard_{s_idx:04d}.jsonl"
        shard_keys: list[str] = []
        with open(jsonl_path, "w", encoding="utf-8") as f:
            for item in shard:
                sc = json.loads(item["sidecar_path"].read_text())
                prompt, L = build_llm_user_prompt(sc, genre_hint=item["genre"])
                if L < 8:
                    continue
                shard_keys.append(item["track_id"])
                req = {
                    "key": item["track_id"],
                    "request": {
                        "system_instruction": {"parts": [{"text": LLM_SYSTEM}]},
                        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                        "generation_config": {
                            "temperature": 0.0,
                            "response_mime_type": "application/json",
                            "response_schema": RESPONSE_SCHEMA,
                            "thinking_config": {"thinking_budget": 0},
                        },
                    },
                }
                f.write(json.dumps(req, ensure_ascii=False) + "\n")

        if not shard_keys:
            jsonl_path.unlink(missing_ok=True)
            continue

        mb = jsonl_path.stat().st_size / 1e6
        print(f"  [Stage 6 Sections Batch] Uploading shard {s_idx} ({len(shard_keys)} tracks, {mb:.1f} MB)...", flush=True)
        fname = _upload_file_resumable(jsonl_path, api_key, f"music-sections-shard-{s_idx:04d}")
        op = None
        for attempt in range(3):
            resp = requests.post(
                f"{API_BASE}/{model}:batchGenerateContent",
                headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
                json={"batch": {"display_name": f"music-sections-shard-{s_idx:04d}", "input_config": {"file_name": fname}}},
                timeout=60,
            )
            if resp.status_code == 200:
                op = resp.json()
                break
            if attempt == 2:
                raise RuntimeError(f"batchGenerateContent failed: {resp.status_code} {resp.text[:300]}")
            time.sleep(4.0 * (attempt + 1))
        assert op is not None
        jname = op.get("name", "")
        state = (op.get("metadata") or {}).get("state", "BATCH_STATE_PENDING")
        ts_now = time.time()
        conn.execute(
            """INSERT OR REPLACE INTO batch_jobs(job_name, provider, shard_idx, state, n_items, input_file, keys_json, responses_file, created_at, updated_at)
               VALUES (?, 'gemini_sections', ?, ?, ?, ?, ?, '', ?, ?)""",
            (jname, s_idx, state, len(shard_keys), fname, json.dumps(shard_keys), ts_now, ts_now),
        )
        conn.commit()
        submitted.append(jname)
        jsonl_path.unlink(missing_ok=True)
        print(f"  [Stage 6 Sections Batch] Submitted {jname} ({state})", flush=True)

    conn.close()
    return {"submitted_jobs": submitted, "n_requests": len(eligible), "n_skipped": len(skipped), "wall_s": round(time.perf_counter() - t0, 2)}


def poll_and_ingest_section_batches(
    db_path: Path,
    *,
    model: str = DEFAULT_SECTION_MODEL,
    min_conf: float = 0.75,
    wait_until_done: bool = False,
    poll_interval_s: float = 20.0,
    max_wait_s: float = 14400.0,
) -> dict[str, Any]:
    api_key = load_gemini_api_key()
    conn = open_db(db_path)
    t0 = time.perf_counter()
    started = time.time()
    n_ingested = 0
    n_kept = 0
    n_err = 0
    states: dict[str, str] = {}

    # Build quick tid -> sidecar_path lookup
    tid_to_sc = {}
    for r in conn.execute("SELECT track_id, gpu_json FROM tracks WHERE is_duplicate=0 AND st_gpu=1").fetchall():
        g = json.loads(r["gpu_json"]) if r["gpu_json"] else {}
        if g.get("sidecar_path"):
            tid_to_sc[r["track_id"]] = Path(g["sidecar_path"])

    while True:
        active = conn.execute(
            "SELECT * FROM batch_jobs WHERE provider='gemini_sections' AND state NOT IN ('INGESTED','JOB_STATE_FAILED','JOB_STATE_CANCELLED','BATCH_STATE_FAILED','BATCH_STATE_CANCELLED')"
        ).fetchall()
        if not active:
            break

        pending_any = False
        for row in active:
            jname = row["job_name"]
            r = requests.get(f"{API_BASE}/{jname}", headers={"x-goog-api-key": api_key}, timeout=30)
            if r.status_code != 200:
                states[jname] = f"HTTP_{r.status_code}"
                pending_any = True
                continue
            data = r.json()
            meta = data.get("metadata") or {}
            state = meta.get("state") or data.get("state") or ("BATCH_STATE_SUCCEEDED" if data.get("done") else "BATCH_STATE_RUNNING")
            states[jname] = state

            if state in ("JOB_STATE_SUCCEEDED", "BATCH_STATE_SUCCEEDED") or (data.get("done") and not data.get("error")):
                resp_obj = data.get("response") or meta.get("output") or {}
                resp_file = resp_obj.get("responsesFile") or resp_obj.get("responses_file") or ""
                records: list[tuple[str, dict[str, Any]]] = []
                keys_fb = json.loads(row["keys_json"]) if row["keys_json"] else []

                if resp_file:
                    dl = requests.get(
                        f"{DOWNLOAD_BASE}/{resp_file}:download",
                        params={"alt": "media"},
                        headers={"x-goog-api-key": api_key},
                        timeout=300,
                    )
                    dl.raise_for_status()
                    for li, ln in enumerate(dl.text.splitlines()):
                        if not ln.strip():
                            continue
                        obj = json.loads(ln)
                        k = obj.get("key") or (keys_fb[li] if li < len(keys_fb) else "")
                        records.append((k, obj.get("response") or {}))

                for tid, robj in records:
                    sc_p = tid_to_sc.get(tid)
                    if not sc_p or not sc_p.exists():
                        continue
                    try:
                        cands = robj.get("candidates") or []
                        txt = cands[0]["content"]["parts"][0]["text"]
                        sc = json.loads(sc_p.read_text())
                        L = len(sc.get("aligned_lines") or [])
                        if L < 4:
                            continue
                        parsed = parse_llm_sections(json.loads(txt), L)
                        kept, _ = _persist_track_sections(conn, tid, sc_p, sc, parsed, model_name=model, min_conf=min_conf)
                        n_ingested += 1
                        if kept:
                            n_kept += 1
                    except Exception:
                        n_err += 1

                conn.execute(
                    "UPDATE batch_jobs SET state='INGESTED', responses_file=?, updated_at=? WHERE job_name=?",
                    (str(resp_file), time.time(), jname),
                )
                conn.commit()
                states[jname] = "INGESTED"
                print(f"  [Stage 6 Poll] Ingested {jname} -> cumulative {n_ingested} tracks ({n_kept} kept, {n_err} parse errs)", flush=True)
                if row["input_file"]:
                    try:
                        requests.delete(f"{API_BASE}/{row['input_file']}", headers={"x-goog-api-key": api_key}, timeout=15)
                    except Exception:
                        pass
            elif state in ("JOB_STATE_FAILED", "JOB_STATE_CANCELLED", "BATCH_STATE_FAILED", "BATCH_STATE_CANCELLED") or data.get("error"):
                conn.execute("UPDATE batch_jobs SET state='BATCH_STATE_FAILED', updated_at=? WHERE job_name=?", (time.time(), jname))
                conn.commit()
                states[jname] = "BATCH_STATE_FAILED"
            else:
                conn.execute("UPDATE batch_jobs SET state=?, updated_at=? WHERE job_name=?", (state, time.time(), jname))
                conn.commit()
                pending_any = True

        if not pending_any or not wait_until_done or (time.perf_counter() - t0) >= max_wait_s:
            break
        print(f"  [Stage 6 Poll] elapsed={time.perf_counter()-t0:.0f}s | {dict(Counter(states.values()))} | ingested={n_ingested}", flush=True)
        time.sleep(poll_interval_s)

    if n_ingested > 0:
        log_stage_run(
            conn, "stage6_sections", started, time.time(), n_ingested + n_err, n_kept, 1,
            {"model": model, "n_ingested": n_ingested, "n_kept": n_kept, "n_err": n_err, "min_conf": min_conf},
        )
    conn.close()
    return {"states": states, "n_ingested": n_ingested, "n_kept": n_kept, "n_err": n_err, "wall_s": round(time.perf_counter() - t0, 1)}


def run_stage6_sections(
    db_path: Path,
    batch_work_dir: Path,
    *,
    mode: str = "batch",
    model: str = DEFAULT_SECTION_MODEL,
    min_conf: float = 0.75,
    shard_size: int = 4000,
    max_tracks: int = 0,
    wait_batch: bool = True,
    http_workers: int = 8,
) -> dict[str, Any]:
    """Unified Stage 6 orchestrator (`batch`, `poll`, `sync`, `det`, `off`)."""
    if mode == "off":
        return {"mode": "off"}
    if mode == "batch":
        sub = submit_section_batch_jobs(db_path, batch_work_dir, model=model, shard_size=shard_size, max_tracks=max_tracks)
        if wait_batch:
            pol = poll_and_ingest_section_batches(db_path, model=model, min_conf=min_conf, wait_until_done=True)
            return {"submit": sub, "poll": pol}
        return {"submit": sub}
    if mode == "poll":
        return poll_and_ingest_section_batches(db_path, model=model, min_conf=min_conf, wait_until_done=wait_batch)

    conn = open_db(db_path)
    t0 = time.perf_counter()
    started = time.time()
    eligible, skipped = _select_pending_section_tracks(conn, max_tracks=max_tracks)
    now = time.time()
    for tid in skipped:
        conn.execute(
            "UPDATE tracks SET st_sections=1, sections_json=?, updated_at=? WHERE track_id=?",
            (json.dumps({"section_model": "skipped", "section_conf": 0.0, "section_abstained": True, "sections": []}), now, tid),
        )
    conn.commit()

    n_done = n_kept = 0
    if mode == "det":
        for item in eligible:
            sc = json.loads(item["sidecar_path"].read_text())
            det = tag_sections_deterministic(sc)
            kept, _ = _persist_track_sections(conn, item["track_id"], item["sidecar_path"], sc, det, model_name="deterministic_ssm", min_conf=min_conf)
            n_done += 1
            if kept:
                n_kept += 1
            if n_done % 500 == 0:
                conn.commit()
    elif mode == "sync":
        api_key = load_gemini_api_key()
        def _do(item: dict[str, Any]):
            sc = json.loads(item["sidecar_path"].read_text())
            res = tag_sections_llm(sc, model=model, api_key=api_key, genre_hint=item["genre"])
            return item, sc, res
        with ThreadPoolExecutor(max_workers=http_workers) as ex:
            for item, sc, res in ex.map(_do, eligible):
                if not res.get("error"):
                    kept, _ = _persist_track_sections(conn, item["track_id"], item["sidecar_path"], sc, res, model_name=model, min_conf=min_conf)
                    n_done += 1
                    if kept:
                        n_kept += 1
                if n_done % 100 == 0:
                    conn.commit()
    conn.commit()
    if n_done:
        log_stage_run(conn, "stage6_sections", started, time.time(), n_done, n_kept, http_workers, {"mode": mode, "model": model})
    conn.close()
    return {"mode": mode, "n_done": n_done, "n_kept": n_kept, "n_skipped": len(skipped), "wall_s": round(time.perf_counter() - t0, 1)}


# =====================================================================
# BENCHMARK AGAINST HUMAN-TAGGED GOLD TRACKS IN CATALOG.SQLITE
# =====================================================================
def extract_gold_line_labels(raw_lyrics: str, aligned_lines: list[dict[str, Any]]) -> tuple[list[str | None], int]:
    """Align raw human `[Verse]/[Chorus]` headers onto exact `sidecar["aligned_lines"]` indices."""
    # Build ordered list of (norm_line, section_label) from raw_lyrics
    raw_seq: list[tuple[str, str]] = []
    cur_sec: str | None = None
    for ln in raw_lyrics.splitlines():
        s = ln.strip()
        if not s:
            continue
        m = _SEC_HDR_RE.match(s)
        if m:
            cur_sec = normalize_section_label(m.group(1))
            continue
        nt = _norm_text(s)
        if nt and cur_sec:
            raw_seq.append((nt, cur_sec))
    if not raw_seq:
        return [], 0

    # Monotonic pointer matching from aligned_lines -> raw_seq
    al_labels: list[str | None] = [None] * len(aligned_lines)
    ptr = 0
    matched = 0
    for i, al in enumerate(aligned_lines):
        nt = _norm_text(al.get("text") or "")
        if not nt:
            continue
        best_j, best_sc = -1, 0.0
        for j in range(max(0, ptr - 2), min(len(raw_seq), ptr + 14)):
            sc = _line_sim(nt, raw_seq[j][0])
            if sc > best_sc:
                best_sc, best_j = sc, j
        if best_sc >= 0.55 and best_j >= 0:
            al_labels[i] = raw_seq[best_j][1]
            ptr = best_j + 1
            matched += 1
    return al_labels, matched


def score_predictions(gold_list: list[list[str | None]], pred_list: list[list[str]], collapse_pre: bool = False) -> dict[str, Any]:
    """Compute exact per-line accuracy, macro-F1, Chorus F1, Verse F1, and boundary +-1 line F1."""
    y_true, y_pred = [], []
    b_tp = b_fp = b_fn = 0

    def _map(lbl: str) -> str:
        if collapse_pre and lbl in ("pre-chorus", "post-chorus"):
            return "verse"
        return lbl

    for g_arr, p_arr in zip(gold_list, pred_list):
        if len(g_arr) != len(p_arr):
            continue
        g_bounds, p_bounds = set(), set()
        prev_g, prev_p = None, None
        for i, (g, p) in enumerate(zip(g_arr, p_arr)):
            if g is None or g == "instrumental":
                continue
            gm, pm = _map(g), _map(p)
            y_true.append(gm)
            y_pred.append(pm)
            if prev_g is not None and gm != prev_g:
                g_bounds.add(i)
            if prev_p is not None and pm != prev_p:
                p_bounds.add(i)
            prev_g, prev_p = gm, pm
        # Boundary F1 with +-1 line tolerance
        used_g = set()
        for pb in p_bounds:
            hit = next((gb for gb in (pb, pb - 1, pb + 1) if gb in g_bounds and gb not in used_g), None)
            if hit is not None:
                b_tp += 1
                used_g.add(hit)
            else:
                b_fp += 1
        b_fn += len(g_bounds - used_g)

    n = len(y_true)
    acc = sum(1 for a, b in zip(y_true, y_pred) if a == b) / max(1, n)
    per_cls = {}
    for cls in ("verse", "chorus", "pre-chorus", "bridge", "intro", "outro"):
        tp = sum(1 for a, b in zip(y_true, y_pred) if a == cls and b == cls)
        fp = sum(1 for a, b in zip(y_true, y_pred) if a != cls and b == cls)
        fn = sum(1 for a, b in zip(y_true, y_pred) if a == cls and b != cls)
        if tp + fn == 0:
            continue
        pr = tp / max(1, tp + fp)
        rc = tp / max(1, tp + fn)
        f1 = 2 * pr * rc / max(1e-8, pr + rc)
        per_cls[cls] = {"n": tp + fn, "p": round(pr, 3), "r": round(rc, 3), "f1": round(f1, 3)}
    bp = b_tp / max(1, b_tp + b_fp)
    br = b_tp / max(1, b_tp + b_fn)
    bf1 = 2 * bp * br / max(1e-8, bp + br)
    return {"n_lines": n, "line_acc": round(acc * 100, 1), "bound_f1_pm1": round(bf1 * 100, 1), "per_class": per_cls}


def run_benchmark(out_dir: Path, models: list[str]) -> None:
    api_key = load_gemini_api_key()
    db = sqlite3.connect(out_dir / "catalog.sqlite")
    db.row_factory = sqlite3.Row

    complete_items = []
    partial_chorus_items = []
    for row in db.execute("SELECT track_id, artist, title, ingest_json, lyrics_json, meta_json, gpu_json FROM tracks WHERE is_duplicate=0 AND st_gpu=1 AND tier IN ('GOLD','SILVER')"):
        ing = json.loads(row["ingest_json"]) if row["ingest_json"] else {}
        lyr = json.loads(row["lyrics_json"]) if row["lyrics_json"] else {}
        meta = json.loads(row["meta_json"]) if row["meta_json"] else {}
        gpu = json.loads(row["gpu_json"]) if row["gpu_json"] else {}
        sc_p = gpu.get("sidecar_path") or ""
        if not sc_p or not Path(sc_p).exists():
            continue
        best_txt, best_hdrs = "", []
        for txt in (ing.get("embedded_lyrics") or "", lyr.get("plain_lyrics") or ""):
            if not txt:
                continue
            hdrs = [normalize_section_label(_SEC_HDR_RE.match(ln).group(1)) for ln in txt.splitlines() if _SEC_HDR_RE.match(ln)]
            if len(hdrs) > len(best_hdrs):
                best_txt, best_hdrs = txt, hdrs
        if len(best_hdrs) < 3:
            continue
        sc = json.loads(Path(sc_p).read_text())
        al = sc.get("aligned_lines") or []
        if len(al) < 12:
            continue
        g_lbls, matched = extract_gold_line_labels(best_txt, al)
        if matched < len(al) * 0.65:
            continue
        genre = ", ".join((meta.get("mb_genres") or [])[:2])
        uniq = set(best_hdrs)
        item = {"tid": row["track_id"], "artist": row["artist"], "title": row["title"], "genre": genre, "sidecar": sc, "gold": g_lbls}
        if "verse" in uniq and "chorus" in uniq:
            complete_items.append(item)
        elif "chorus" in uniq and len(partial_chorus_items) < 20:
            partial_chorus_items.append(item)

    # Also pick 8 iconic diverse mainstream rock/pop/metal/country tracks for visual inspection!
    spot_queries = [
        ("Metallica", "Master of Puppets"), ("Ozzy Osbourne", "Crazy Train"), ("Taylor Swift", "Love Story"),
        ("Billie Eilish", "Ocean Eyes"), ("Adele", "Hello"), ("Fleetwood Mac", "Dreams"),
        ("Iron Maiden", "The Trooper"), ("AC/DC", "Back in Black"),
    ]
    spot_items = []
    for a_q, t_q in spot_queries:
        r = db.execute(
            "SELECT track_id, artist, title, meta_json, gpu_json FROM tracks WHERE is_duplicate=0 AND st_gpu=1 AND artist LIKE ? AND title LIKE ? LIMIT 1",
            (f"%{a_q}%", f"%{t_q}%"),
        ).fetchone()
        if not r:
            r = db.execute(
                "SELECT track_id, artist, title, meta_json, gpu_json FROM tracks WHERE is_duplicate=0 AND st_gpu=1 AND artist LIKE ? LIMIT 1",
                (f"%{a_q}%",),
            ).fetchone()
        if r:
            gpu = json.loads(r["gpu_json"])
            meta = json.loads(r["meta_json"]) if r["meta_json"] else {}
            sc = json.loads(Path(gpu["sidecar_path"]).read_text())
            if len(sc.get("aligned_lines") or []) >= 12:
                spot_items.append({"tid": r["track_id"], "artist": r["artist"], "title": r["title"], "genre": ", ".join((meta.get("mb_genres") or [])[:2]), "sidecar": sc})
    db.close()

    print(f"Benchmark sets: {len(complete_items)} COMPLETE human-tagged tracks | {len(partial_chorus_items)} partial [Chorus] tracks | {len(spot_items)} diverse spot-checks\n")

    # 1. Run Deterministic on complete_items
    det_res = [tag_sections_deterministic(it["sidecar"]) for it in complete_items]
    det_preds = [r["line_labels"] for r in det_res]
    det_sc = score_predictions([it["gold"] for it in complete_items], det_preds)
    det_sc_col = score_predictions([it["gold"] for it in complete_items], det_preds, collapse_pre=True)
    print(f"[DETERMINISTIC SSM ($0)]  LineAcc={det_sc['line_acc']:5.1f}% (no-pre={det_sc_col['line_acc']:5.1f}%) | BoundF1(+-1)={det_sc['bound_f1_pm1']:5.1f}% | mean_conf={np.mean([r['confidence'] for r in det_res]):.2f}")
    print(f"    per_class: {det_sc['per_class']}")

    # 2. Run each requested Gemini model on complete_items + spot_items in parallel
    model_results: dict[str, list[dict[str, Any]]] = {}
    for m in models:
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=6) as ex:
            res_c = list(ex.map(lambda it: tag_sections_llm(it["sidecar"], model=m, api_key=api_key, genre_hint=it["genre"]), complete_items))
        dt = time.perf_counter() - t0
        model_results[m] = res_c
        preds = [r["line_labels"] for r in res_c]
        errs = [r.get("error") for r in res_c if r.get("error")]
        in_tok = sum((r.get("usage") or {}).get("promptTokenCount", 0) for r in res_c)
        out_tok = sum((r.get("usage") or {}).get("candidatesTokenCount", 0) for r in res_c)
        sc_m = score_predictions([it["gold"] for it in complete_items], preds)
        sc_m_col = score_predictions([it["gold"] for it in complete_items], preds, collapse_pre=True)
        print(f"\n[{m}] ({dt:.1f}s, errs={len(errs)}, avg_tok={in_tok/max(1,len(res_c)):.0f} in / {out_tok/max(1,len(res_c)):.0f} out)")
        if errs:
            print(f"    sample error: {errs[0]}")
        print(f"    LineAcc={sc_m['line_acc']:5.1f}% (no-pre={sc_m_col['line_acc']:5.1f}%) | BoundF1(+-1)={sc_m['bound_f1_pm1']:5.1f}% | mean_conf={np.mean([r['confidence'] for r in res_c]):.2f}")
        print(f"    per_class: {sc_m['per_class']}")

        # Also check Hybrid Abstention (where Det & LLM agree on chorus overlap >= 0.60 OR LLM conf >= 0.85)
        kept_g, kept_p = [], []
        for it, dr, lr in zip(complete_items, det_res, res_c):
            d_c = np.asarray([x == "chorus" for x in dr["line_labels"]])
            l_c = np.asarray([x == "chorus" for x in lr["line_labels"]])
            inter = int((d_c & l_c).sum())
            union = int((d_c | l_c).sum())
            iou = inter / max(1, union) if union > 0 else 0.0
            if iou >= 0.55 or lr["confidence"] >= 0.88:
                kept_g.append(it["gold"])
                kept_p.append(lr["line_labels"])
        if kept_g:
            sc_h = score_predictions(kept_g, kept_p)
            print(f"    HYBRID ABSTAIN ({len(kept_g)}/{len(complete_items)} kept): LineAcc={sc_h['line_acc']:5.1f}% | BoundF1(+-1)={sc_h['bound_f1_pm1']:5.1f}% | ChorusF1={sc_h['per_class'].get('chorus',{}).get('f1')}")

    # 3. Visual spot-check on diverse iconic songs comparing Det vs best LLM!
    print("\n" + "=" * 96)
    print("VISUAL SPOT-CHECK ON ICONIC DIVERSE TRACKS (Bar-Snapped Timelines)")
    print("=" * 96)
    best_m = models[0]
    for m in models:
        if any(not r.get("error") for r in model_results[m]):
            best_m = m
            break
    with ThreadPoolExecutor(max_workers=6) as ex:
        spot_llm = list(ex.map(lambda it: tag_sections_llm(it["sidecar"], model=best_m, api_key=api_key, genre_hint=it["genre"]), spot_items))
    for it, lr in zip(spot_items, spot_llm):
        dr = tag_sections_deterministic(it["sidecar"])
        tl_det = snap_sections_to_timeline(it["sidecar"], dr["sections"])
        tl_llm = snap_sections_to_timeline(it["sidecar"], lr["sections"])
        fmt = lambda tl: " -> ".join(f"[{s['label'].title()} b{s['bar_start']}@{s['t_start']:.0f}s]" for s in tl)
        print(f"\n  [{it['artist']} - {it['title']}] ({it['genre']})")
        print(f"    DET (conf={dr['confidence']:.2f}): {fmt(tl_det) if tl_det else '(abstained)'}")
        print(f"    LLM (conf={lr['confidence']:.2f}, {best_m.split('/')[-1]}): {fmt(tl_llm) if tl_llm else '(abstained)'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--mode", choices=["benchmark", "batch", "poll", "sync", "det"], default="benchmark")
    ap.add_argument("--models", nargs="+", default=["models/gemini-3.8-flash", "models/gemini-helium"])
    ap.add_argument("--model", default=DEFAULT_SECTION_MODEL)
    ap.add_argument("--min-conf", type=float, default=0.75)
    ap.add_argument("--shard-size", type=int, default=4000)
    ap.add_argument("--max-tracks", type=int, default=0)
    ap.add_argument("--wait-batch", action="store_true")
    args = ap.parse_args()
    if args.mode == "benchmark":
        run_benchmark(args.out_dir, args.models)
    else:
        res = run_stage6_sections(
            args.out_dir / "catalog.sqlite",
            args.out_dir / "gemini_batch_tmp",
            mode=args.mode,
            model=args.model,
            min_conf=args.min_conf,
            shard_size=args.shard_size,
            max_tracks=args.max_tracks,
            wait_batch=args.wait_batch,
        )
        print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
