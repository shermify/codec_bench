"""Apples-to-Apples Shootout: `gemini-embedding-2` (3072-D) vs `MuQ-MuLan-large` (512-D)
on 15 Diverse Musical Anchors × 1,262 Reverse-Engineered Suno Tags.

Evaluates:
  1. Text-space clustering & synonym deduplication quality (nearest neighbors + cluster collapse)
  2. Zero-shot tagging across ALL 5 facets:
     - core genres (181 tags) -> does Gemini fix MuQ-MuLan's metal hub collapse?
     - vocal delivery (87 tags) -> full mix vs isolated HDEMUCS vocal stem!
     - instruments / playing (463 tags) -> MMR-deduplicated top-5
     - production / spatial / dynamics (180+ tags) -> can it hear mix/stereo/reverb?
     - mood / energy (159 tags) -> MMR-deduplicated top-4
  3. Audio-to-Audio genre/artist clustering separation (intra-pair vs inter-genre gap)
  4. Audio-to-Text modality gap distribution

Caches all API embeddings to `runs/embed_shootout/` so we never re-embed twice.
"""

from __future__ import annotations

import base64
import json
import os
import sqlite3
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import requests
import torch
import torchaudio
from muq import MuQMuLan

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data_prep.stage4_gpu import _decode_stereo_44k, _separate_hdemucs_batched

OUT_DIR = Path("/home/daniel/Projects/codec_bench/runs/embed_shootout")
SUNO_TAGS_PATH = Path("/home/daniel/Downloads/suno-tags.json")
MODEL_NAME = "models/gemini-embedding-2"
API_BASE = "https://generativelanguage.googleapis.com/v1beta"


def load_api_key() -> str:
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
        raise RuntimeError("GEMINI_API_KEY not found in env or .env")
    return key


def l2norm(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-8)


def embed_texts_gemini(texts: list[str], api_key: str, cache_path: Path) -> np.ndarray:
    if cache_path.exists():
        arr = np.load(cache_path)
        if arr.shape[0] == len(texts):
            return arr
    # Use batchEmbedContents in chunks of 100
    url = f"{API_BASE}/{MODEL_NAME}:batchEmbedContents"
    out = np.zeros((len(texts), 3072), dtype=np.float32)
    sess = requests.Session()
    for i in range(0, len(texts), 100):
        batch = texts[i : i + 100]
        reqs = [
            {"model": MODEL_NAME, "content": {"parts": [{"text": t}]}}
            for t in batch
        ]
        for attempt in range(4):
            r = sess.post(url, params={"key": api_key}, json={"requests": reqs}, timeout=60)
            if r.status_code == 200:
                embs = r.json()["embeddings"]
                for j, e in enumerate(embs):
                    out[i + j] = np.asarray(e["values"], dtype=np.float32)
                break
            time.sleep(1.5 * (attempt + 1))
        else:
            raise RuntimeError(f"Gemini batchEmbedContents failed at {i}: {r.status_code} {r.text[:200]}")
    out = l2norm(out)
    np.save(cache_path, out)
    return out


def encode_mp3_slice(path: str, start_s: float, dur_s: float) -> bytes:
    return subprocess.check_output([
        "ffmpeg", "-v", "error", "-ss", f"{start_s:.2f}", "-t", f"{dur_s:.2f}",
        "-i", path, "-ac", "2", "-ar", "44100", "-b:a", "192k", "-f", "mp3", "pipe:1",
    ])


def encode_pcm_to_mp3(wav_stereo_44k: np.ndarray, start_s: float, dur_s: float) -> bytes:
    s0 = int(start_s * 44100)
    s1 = int((start_s + dur_s) * 44100)
    sl = np.clip(wav_stereo_44k[:, s0:s1], -1.0, 1.0)
    pcm = (sl.T * 32767.0).astype("<i2").tobytes()
    p = subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "s16le", "-ar", "44100", "-ac", "2", "-i", "pipe:0",
         "-b:a", "192k", "-f", "mp3", "pipe:1"],
        input=pcm, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True,
    )
    return p.stdout


def embed_audio_gemini(mp3_bytes: bytes, api_key: str) -> np.ndarray:
    url = f"{API_BASE}/{MODEL_NAME}:embedContent"
    b64 = base64.b64encode(mp3_bytes).decode("ascii")
    payload = {"content": {"parts": [{"inline_data": {"mime_type": "audio/mp3", "data": b64}}]}}
    for attempt in range(4):
        r = requests.post(url, params={"key": api_key}, json=payload, timeout=60)
        if r.status_code == 200:
            v = np.asarray(r.json()["embedding"]["values"], dtype=np.float32)
            return v / (np.linalg.norm(v) + 1e-8)
        time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"Gemini audio embed failed: {r.status_code} {r.text[:200]}")


def mmr_topk(
    scores: np.ndarray,
    raw_sims: np.ndarray,
    text_embs: np.ndarray,
    k: int = 5,
    max_tag_cos: float = 0.80,
) -> list[tuple[int, float, float]]:
    """Greedy MMR diversity filter: reject near-duplicate synonym tags (cos >= max_tag_cos)."""
    order = np.argsort(-scores)
    picked: list[tuple[int, float, float]] = []
    for idx in order:
        if len(picked) >= k:
            break
        if scores[idx] <= -5.0:
            break
        if any(float(text_embs[idx] @ text_embs[p[0]]) >= max_tag_cos for p in picked):
            continue
        picked.append((int(idx), float(scores[idx]), float(raw_sims[idx])))
    return picked


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    api_key = load_api_key()

    tags = [t for t in json.loads(SUNO_TAGS_PATH.read_text()) if t.get("status") == "active"]
    tag_texts = [t["text"] for t in tags]
    tag_texts_desc = [f"{t['text']} ({t['description']})" if t.get("description") else t["text"] for t in tags]
    print(f"Loaded {len(tags)} active Suno tags.", flush=True)

    # Load our 15 diverse anchors (3 from pilot_100 + 12 from multigenre_spot)
    anchors: list[dict[str, Any]] = []
    emb_p = np.load("/home/daniel/Projects/codec_bench/runs/pipeline_pilot_100/muq_embeddings.npz")
    emb_mg = np.load("/home/daniel/Projects/codec_bench/runs/pipeline_multigenre_spot/muq_embeddings.npz")

    for db_p, emb_z, filt in [
        ("/home/daniel/Projects/codec_bench/runs/pipeline_pilot_100/catalog.sqlite", emb_p,
         "AND (title LIKE '%Square Hammer%' OR title LIKE '%Concerto%' OR artist LIKE '%Killswitch%')"),
        ("/home/daniel/Projects/codec_bench/runs/pipeline_multigenre_spot/catalog.sqlite", emb_mg, ""),
    ]:
        conn = sqlite3.connect(db_p)
        conn.row_factory = sqlite3.Row
        rows = conn.execute(f"SELECT track_id, artist, title, path, duration_s, gpu_json, dsp_json FROM tracks WHERE is_duplicate=0 {filt}").fetchall()
        conn.close()
        for r in rows:
            if r["track_id"] in emb_z.files:
                anchors.append({
                    "track_id": r["track_id"],
                    "artist": r["artist"],
                    "title": r["title"],
                    "path": r["path"],
                    "dur_s": float(r["duration_s"] or 180.0),
                    "gpu": json.loads(r["gpu_json"]),
                    "dsp": json.loads(r["dsp_json"]),
                    "mulan_emb": emb_z[r["track_id"]].astype(np.float32),
                })

    print(f"Loaded {len(anchors)} diverse musical anchors.", flush=True)

    # --- 1. Embed all 1,262 tags in Gemini Embedding 2 (both short text AND text+description!) ---
    t0 = time.perf_counter()
    G_txt_short = embed_texts_gemini(tag_texts, api_key, OUT_DIR / "gemini_tags_short.npy")
    G_txt_desc = embed_texts_gemini(tag_texts_desc, api_key, OUT_DIR / "gemini_tags_desc.npy")
    print(f"Gemini tag embeddings ready in {time.perf_counter()-t0:.1f}s: {G_txt_short.shape}", flush=True)

    # --- 2. Embed all 1,262 tags in MuQ-MuLan for direct apples-to-apples ---
    mulan_cache = OUT_DIR / "mulan_tags_short.npy"
    if mulan_cache.exists():
        M_txt_short = np.load(mulan_cache)
    else:
        t0 = time.perf_counter()
        mulan = MuQMuLan.from_pretrained("OpenMuQ/MuQ-MuLan-large").to("cuda").eval()
        parts = []
        with torch.inference_mode():
            for i in range(0, len(tag_texts), 64):
                e = mulan(texts=tag_texts[i : i + 64]).float()
                parts.append(l2norm(e.cpu().numpy()))
        M_txt_short = np.concatenate(parts, axis=0)
        np.save(mulan_cache, M_txt_short)
        del mulan
        torch.cuda.empty_cache()
        print(f"MuQ-MuLan tag embeddings ready in {time.perf_counter()-t0:.1f}s: {M_txt_short.shape}", flush=True)

    # --- 3. Embed 45 s interior audio clips of all 15 anchors in Gemini Embedding 2 ---
    g_aud_cache = OUT_DIR / "gemini_audio_45s.npz"
    g_aud_map: dict[str, np.ndarray] = {}
    if g_aud_cache.exists():
        z = np.load(g_aud_cache)
        g_aud_map = {k: z[k] for k in z.files}

    todo_aud = [a for a in anchors if a["track_id"] not in g_aud_map]
    if todo_aud:
        t0 = time.perf_counter()
        print(f"Embedding {len(todo_aud)} x 45s audio clips via Gemini Embedding 2...", flush=True)

        def _do_one(a: dict[str, Any]) -> tuple[str, np.ndarray]:
            # Pick active interior 45s window starting at ~30% into track (chorus/verse core)
            dur = a["dur_s"]
            clip_len = min(45.0, max(15.0, dur - 4.0))
            start_s = max(0.0, min(dur - clip_len - 1.0, dur * 0.30))
            mp3 = encode_mp3_slice(a["path"], start_s, clip_len)
            vec = embed_audio_gemini(mp3, api_key)
            return a["track_id"], vec

        with ThreadPoolExecutor(max_workers=4) as ex:
            for tid, vec in ex.map(_do_one, todo_aud):
                g_aud_map[tid] = vec
        np.savez_compressed(g_aud_cache, **g_aud_map)
        print(f"Embedded {len(todo_aud)} audio clips in {time.perf_counter()-t0:.1f}s!", flush=True)

    # --- 4. BONUS: Embed isolated HDEMUCS vocal stems (30s) on 5 contrasting vocal anchors ---
    voc_targets = ["Square Hammer", "Prophets of Treason", "I Feel It Coming", "FORMATION", "Hardwired"]
    g_voc_cache = OUT_DIR / "gemini_vocal_stem_30s.npz"
    g_voc_map: dict[str, np.ndarray] = {}
    if g_voc_cache.exists():
        z = np.load(g_voc_cache)
        g_voc_map = {k: z[k] for k in z.files}

    todo_voc = [a for a in anchors if any(t.lower() in a["title"].lower() for t in voc_targets) and a["track_id"] not in g_voc_map]
    if todo_voc:
        print(f"Separating & embedding isolated vocal stems for {len(todo_voc)} vocal anchors...", flush=True)
        hdemucs = torchaudio.pipelines.HDEMUCS_HIGH_MUSDB_PLUS.get_model().to("cuda").eval()
        for a in todo_voc:
            wav = _decode_stereo_44k(a["path"])
            stems = _separate_hdemucs_batched(hdemucs, torch.from_numpy(wav).to("cuda"), overlap=0.10, batch_size=16)
            voc_st = stems[3].cpu().numpy()  # [2, T]
            del stems
            start_s = max(0.0, min(a["dur_s"] - 32.0, a["dur_s"] * 0.30))
            mp3 = encode_pcm_to_mp3(voc_st, start_s, 30.0)
            g_voc_map[a["track_id"]] = embed_audio_gemini(mp3, api_key)
        del hdemucs
        torch.cuda.empty_cache()
        np.savez_compressed(g_voc_cache, **g_voc_map)

    # Build aligned matrices [15, D]
    G_aud = l2norm(np.stack([g_aud_map[a["track_id"]] for a in anchors], axis=0))
    M_aud = l2norm(np.stack([a["mulan_emb"] for a in anchors], axis=0))

    # --- REPORT GENERATION ---
    rep: list[str] = []
    rep.append("# Shootout: `gemini-embedding-2` (3072D) vs `MuQ-MuLan-large` (512D)\n")

    # SECTION 1: Text-Space Geometry & Synonym Clustering
    rep.append("## 1. Text-Space Clustering & Synonym Deduplication (1,262 Suno Tags)")
    probes = ["palm-muted chugs", "plate reverb", "apocalyptic", "synthwave", "wide stereo mix", "clean vocal lead"]
    t2i = {t["text"].lower(): i for i, t in enumerate(tags)}
    for pr in probes:
        if pr not in t2i:
            continue
        i0 = t2i[pr]
        g_sim = G_txt_short @ G_txt_short[i0]
        m_sim = M_txt_short @ M_txt_short[i0]
        g_nn = [f"{tag_texts[j]} ({g_sim[j]:.2f})" for j in np.argsort(-g_sim)[1:6]]
        m_nn = [f"{tag_texts[j]} ({m_sim[j]:.2f})" for j in np.argsort(-m_sim)[1:6]]
        rep.append(f"- **`{pr}`**")
        rep.append(f"  - Gemini-2 NN: {', '.join(g_nn)}")
        rep.append(f"  - MuQ-MuLan NN: {', '.join(m_nn)}")

    # Synonym collapse count at cos >= 0.85
    def count_canonical(E: np.ndarray, thr: float = 0.85) -> int:
        kept: list[int] = []
        for i in range(len(E)):
            if not any(float(E[i] @ E[j]) >= thr for j in kept):
                kept.append(i)
        return len(kept)

    rep.append(
        f"\n- **Synonym dedup collapse (1,262 → unique clusters):** "
        f"Gemini-2 `@0.85`: `{count_canonical(G_txt_short, 0.85)}`, `@0.80`: `{count_canonical(G_txt_short, 0.80)}` | "
        f"MuQ-MuLan `@0.85`: `{count_canonical(M_txt_short, 0.85)}`, `@0.80`: `{count_canonical(M_txt_short, 0.80)}`\n"
    )

    # SECTION 2: Audio-to-Audio Clustering & Modality Gap
    rep.append("## 2. Audio-to-Audio Separation & Audio-Text Modality Gap")
    G_aa = G_aud @ G_aud.T
    M_aa = M_aud @ M_aud.T
    G_at = G_aud @ G_txt_short.T
    M_at = M_aud @ M_txt_short.T
    G_at_d = G_aud @ G_txt_desc.T

    # Check same-artist pairs (Periphery x2, TOOL x2, Pearl Jam x2, Gloryhammer x2) vs cross-genre pairs (Vivaldi / Beyoncé / Weeknd vs Metal)
    same_pairs, cross_pairs = [], []
    for i in range(len(anchors)):
        for j in range(i + 1, len(anchors)):
            ai, aj = anchors[i]["artist"].lower(), anchors[j]["artist"].lower()
            if ai == aj:
                same_pairs.append((i, j))
            is_non_m_i = any(x in ai for x in ("serenissima", "beyonc", "weeknd"))
            is_non_m_j = any(x in aj for x in ("serenissima", "beyonc", "weeknd"))
            if is_non_m_i != is_non_m_j:
                cross_pairs.append((i, j))

    g_same = np.mean([G_aa[i, j] for i, j in same_pairs])
    g_cross = np.mean([G_aa[i, j] for i, j in cross_pairs])
    m_same = np.mean([M_aa[i, j] for i, j in same_pairs])
    m_cross = np.mean([M_aa[i, j] for i, j in cross_pairs])

    rep.append(f"- **Audio-Audio Same-Artist vs Cross-Genre Gap:**")
    rep.append(f"  - **Gemini-2:** same-artist=`{g_same:.3f}` vs cross-genre=`{g_cross:.3f}` (**separation `+{g_same-g_cross:.3f}`**)")
    rep.append(f"  - **MuQ-MuLan:** same-artist=`{m_same:.3f}` vs cross-genre=`{m_cross:.3f}` (**separation `+{m_same-m_cross:.3f}`**)")
    rep.append(f"- **Audio-to-Text Similarity Distribution (15 tracks × 1,262 tags):**")
    rep.append(f"  - **Gemini-2 (short tag):** mean=`{G_at.mean():.3f}`, std=`{G_at.std():.3f}`, p99=`{np.percentile(G_at, 99):.3f}`, max=`{G_at.max():.3f}`")
    rep.append(f"  - **Gemini-2 (tag+desc):**  mean=`{G_at_d.mean():.3f}`, std=`{G_at_d.std():.3f}`, p99=`{np.percentile(G_at_d, 99):.3f}`, max=`{G_at_d.max():.3f}`")
    rep.append(f"  - **MuQ-MuLan (short tag):** mean=`{M_at.mean():.3f}`, std=`{M_at.std():.3f}`, p99=`{np.percentile(M_at, 99):.3f}`, max=`{M_at.max():.3f}`\n")

    # SECTION 3: Per-Facet Zero-Shot Tagging Shootout across ALL 15 Anchors
    # Build facet index masks
    idx_core = [i for i, t in enumerate(tags) if t.get("type") == "core"]
    idx_voc = [i for i, t in enumerate(tags) if t.get("type") == "vocal"]
    idx_inst = [
        i for i, t in enumerate(tags)
        if t.get("type") == "production"
        and any(f.startswith("source.") or f == "process.articulation" for f in (t.get("facets") or []))
        and not any(f in ("process.spatial", "process.dynamics") for f in (t.get("facets") or []))
    ]
    idx_prod = [
        i for i, t in enumerate(tags)
        if t.get("type") == "production"
        and any(f in ("process.spatial", "process.dynamics") or f.startswith("quality.") for f in (t.get("facets") or []))
    ]
    idx_mood = [i for i, t in enumerate(tags) if t.get("type") == "mood"]

    def _facet_picks(S_raw: np.ndarray, T_emb: np.ndarray, subset: list[int], row_i: int, k: int = 4, alpha: float = 0.55, thr_cos: float = 0.78) -> str:
        sub_raw = S_raw[:, subset]  # [15, M_sub]
        sub_cent = sub_raw - alpha * sub_raw.mean(axis=0, keepdims=True)
        sub_E = T_emb[subset]
        picks = mmr_topk(sub_cent[row_i], sub_raw[row_i], sub_E, k=k, max_tag_cos=thr_cos)
        return ", ".join(f"{tag_texts[subset[idx]]} ({raw:.2f})" for idx, _, raw in picks)

    rep.append("## 3. Zero-Shot Tagging Shootout (All 15 Diverse Anchors, MMR Dedup + Mean-Centering `α=0.55`)\n")
    for row_i, a in enumerate(anchors):
        is_inst = a["gpu"].get("is_instrumental", False)
        rep.append(f"### `{a['artist']} — {a['title']}` (Inst=`{is_inst}`)")
        for fname, fidx, kk in [
            ("Genre (core)", idx_core, 4),
            ("Vocal (full mix)", idx_voc, 3),
            ("Inst/Playing", idx_inst, 4),
            ("Mix/Spatial/Dyn", idx_prod, 4),
            ("Mood", idx_mood, 4),
        ]:
            if fname.startswith("Vocal") and is_inst:
                rep.append(f"- **{fname}:** `[instrumental — HDEMUCS gated]`")
                continue
            g_s = _facet_picks(G_at, G_txt_short, fidx, row_i, k=kk)
            gd_s = _facet_picks(G_at_d, G_txt_desc, fidx, row_i, k=kk)
            m_s = _facet_picks(M_at, M_txt_short, fidx, row_i, k=kk)
            rep.append(f"- **{fname}:**")
            rep.append(f"  - `Gemini-2 (short)`: {g_s}")
            if fname in ("Genre (core)", "Inst/Playing", "Mix/Spatial/Dyn"):
                rep.append(f"  - `Gemini-2 (+desc)`: {gd_s}")
            rep.append(f"  - `MuQ-MuLan`       : {m_s}")

        # Isolated vocal stem check if available!
        if a["track_id"] in g_voc_map:
            v_emb = g_voc_map[a["track_id"]]
            v_sims = (v_emb @ G_txt_short[idx_voc].T)
            # Also compare raw top-4 without centering (since only 5 tracks in voc_map)
            v_picks = mmr_topk(v_sims, v_sims, G_txt_short[idx_voc], k=4, max_tag_cos=0.78)
            vs_str = ", ".join(f"{tag_texts[idx_voc[idx]]} ({raw:.2f})" for idx, _, raw in v_picks)
            rep.append(f"- **Vocal (`Gemini-2` on ISOLATED HDEMUCS VOCAL STEM, raw):** {vs_str}")
        rep.append("")

    report_path = OUT_DIR / "gemini_vs_mulan_report.md"
    report_path.write_text("\n".join(rep))
    print(f"\nReport written -> {report_path}")
    # Print concise stdout preview of sections 1 & 2
    print("\n".join(rep[:45]))


if __name__ == "__main__":
    main()
