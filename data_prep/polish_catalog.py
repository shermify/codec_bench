"""Zero-Re-Decode In-Place Catalog Polish & Calibration Pass.

Re-applies calibrated quality gates, arrangement vocal-balance thresholds, noisy fade-out
tag cleanup, and Whisper zero-word instrumental / hallucination / loop cleanup directly
against an existing `catalog.sqlite` + `sidecars/`, then re-assembles `prompt_6slot` and
re-exports `dataset_manifest.parquet` — ZERO audio re-decoding and ZERO HDD mount required!
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data_prep.pipeline_db import export_manifest_parquet, open_db
from data_prep.quality_gates import classify_track
from data_prep.stage4_gpu import WHISPER_HALLUC_RE
from data_prep.stage5_gemini_tags import score_and_assemble_6slot


def _is_severe_whisper_loop(lines: list[dict]) -> bool:
    words = []
    ltxts = []
    for ln in lines:
        lt = (ln.get("text") or "").strip()
        if lt:
            ltxts.append(lt.lower())
        if ln.get("words"):
            words.extend([w.get("word", "") for w in ln["words"] if w.get("word")])
        elif lt:
            words.extend(lt.split())
    if len(words) >= 40 and (len(set(w.lower() for w in words)) / len(words)) < 0.12:
        return True
    if len(ltxts) >= 8:
        _, tc = Counter(ltxts).most_common(1)[0]
        if tc >= 8 and (tc / len(ltxts)) > 0.55:
            return True
    return False


def polish_catalog(out_dir: Path, *, strip_old_fadeout: bool = True) -> dict:
    t0 = time.perf_counter()
    db_path = out_dir / "catalog.sqlite"
    gem_npz = out_dir / "gemini_embeddings_1536.npz"
    manifest_pq = out_dir / "dataset_manifest.parquet"
    conn = open_db(db_path)

    rows = conn.execute(
        "SELECT track_id, tier, st_dsp, st_gpu, dsp_json, gpu_json FROM tracks WHERE is_duplicate=0"
    ).fetchall()

    before_tiers = Counter()
    after_tiers = Counter()
    stats = {
        "n_unique": len(rows),
        "promoted_silver_to_gold": 0,
        "tier_changed_other": 0,
        "arr_vocal_recalibrated": 0,
        "arr_fadeout_stripped": 0,
        "whisper_halluc_lines_removed": 0,
        "whisper_reclassified_instrumental": 0,
        "whisper_loops_flagged": 0,
    }
    now = time.time()

    for r in rows:
        tid = r["track_id"]
        old_tier = r["tier"]
        before_tiers[old_tier] += 1
        new_tier = old_tier
        dsp_changed = False
        gpu_changed = False

        dsp = json.loads(r["dsp_json"]) if r["dsp_json"] else None
        if r["st_dsp"] == 1 and dsp:
            res = classify_track(dsp)
            new_tier = res["tier"]
            if (
                new_tier != old_tier
                or res["warnings"] != dsp.get("warnings")
                or res["hard_rejects"] != dsp.get("hard_rejects")
                or res["quality_score"] != dsp.get("quality_score")
            ):
                dsp["tier"] = new_tier
                dsp["hard_rejects"] = res["hard_rejects"]
                dsp["warnings"] = res["warnings"]
                dsp["quality_score"] = res["quality_score"]
                dsp_changed = True
                if old_tier == "SILVER" and new_tier == "GOLD":
                    stats["promoted_silver_to_gold"] += 1
                elif new_tier != old_tier:
                    stats["tier_changed_other"] += 1
        after_tiers[new_tier] += 1

        gpu = json.loads(r["gpu_json"]) if r["gpu_json"] else None
        if r["st_gpu"] == 1 and gpu:
            # 1. Whisper hallucination line scrub + 0-word instrumental reclassification + loop flag
            if gpu.get("align_method") == "whisper_vocals":
                sc_path_str = gpu.get("sidecar_path") or ""
                sc_path = Path(sc_path_str) if sc_path_str else None
                if sc_path and sc_path.exists():
                    sc = json.loads(sc_path.read_text())
                    orig_lines = sc.get("aligned_lines") or []
                    clean_lines = [ln for ln in orig_lines if not WHISPER_HALLUC_RE.search((ln.get("text") or ""))]
                    n_rm = len(orig_lines) - len(clean_lines)
                    if n_rm > 0:
                        stats["whisper_halluc_lines_removed"] += n_rm

                    words_all = []
                    confs_all = []
                    for ln in clean_lines:
                        if ln.get("words"):
                            words_all.extend([w for w in ln["words"] if w.get("word")])
                            confs_all.extend([float(w.get("conf", 0.5)) for w in ln["words"] if w.get("word")])
                        elif (ln.get("text") or "").strip():
                            words_all.extend((ln["text"]).split())
                            confs_all.append(float(ln.get("conf", 0.5)))

                    n_words = len(words_all)
                    avg_conf = round(sum(confs_all) / len(confs_all), 3) if confs_all else 0.0
                    sc_dirty = n_rm > 0

                    if n_words == 0 or (n_words < 5 and avg_conf < 0.25):
                        gpu["is_instrumental"] = True
                        gpu["lyrics_source_final"] = "instrumental"
                        gpu["align_method"] = "instrumental"
                        gpu["align_n_lines"] = 0
                        gpu["align_n_words"] = 0
                        gpu["align_conf"] = 0.0
                        sc["is_instrumental"] = True
                        sc["lyrics_source"] = "instrumental"
                        sc["align_method"] = "instrumental"
                        sc["align_conf"] = 0.0
                        sc["aligned_lines"] = []
                        sc_dirty = True
                        gpu_changed = True
                        stats["whisper_reclassified_instrumental"] += 1
                    else:
                        is_loop = _is_severe_whisper_loop(clean_lines)
                        if is_loop:
                            gpu["whisper_loop_flag"] = True
                            sc["whisper_loop_flag"] = True
                            sc_dirty = True
                            gpu_changed = True
                            stats["whisper_loops_flagged"] += 1
                        if n_rm > 0:
                            gpu["align_n_lines"] = len(clean_lines)
                            gpu["align_n_words"] = n_words
                            gpu["align_conf"] = avg_conf
                            sc["align_conf"] = avg_conf
                            sc["aligned_lines"] = clean_lines
                            gpu_changed = True

                    if sc_dirty:
                        sc_path.write_text(json.dumps(sc, ensure_ascii=False))

            # 2. Recalibrate Slot 5 arrangement tags (vocal_rms_ratio & strip old noisy fade-out ending)
            old_arr = list(gpu.get("arrangement_tags") or [])
            new_arr = list(old_arr)
            if strip_old_fadeout and "fade-out ending" in new_arr:
                new_arr = [t for t in new_arr if t != "fade-out ending"]
                stats["arr_fadeout_stripped"] += 1

            is_inst = bool(gpu.get("is_instrumental", False))
            vr = float(gpu.get("vocal_rms_ratio") or 0.0)
            voc_tags = {"vocal-forward mix", "balanced band vocals", "instrument-forward mix"}
            new_arr = [t for t in new_arr if t not in voc_tags]
            if is_inst:
                new_arr = [t for t in new_arr if t != "instrumental intro"]
                if "instrumental arrangement" not in new_arr:
                    new_arr.insert(0, "instrumental arrangement")
            else:
                vtag = "vocal-forward mix" if vr >= 0.52 else ("balanced band vocals" if vr >= 0.27 else "instrument-forward mix")
                insert_at = 1 if ("instrumental intro" in new_arr and new_arr[0] == "instrumental intro") else 0
                new_arr.insert(insert_at, vtag)

            if new_arr != old_arr:
                gpu["arrangement_tags"] = new_arr
                gpu_changed = True
                stats["arr_vocal_recalibrated"] += 1

        if dsp_changed and gpu_changed:
            conn.execute(
                "UPDATE tracks SET tier=?, quality_score=?, dsp_json=?, gpu_json=?, updated_at=? WHERE track_id=?",
                (new_tier, dsp["quality_score"], json.dumps(dsp, ensure_ascii=False), json.dumps(gpu, ensure_ascii=False), now, tid),
            )
        elif dsp_changed:
            conn.execute(
                "UPDATE tracks SET tier=?, quality_score=?, dsp_json=?, updated_at=? WHERE track_id=?",
                (new_tier, dsp["quality_score"], json.dumps(dsp, ensure_ascii=False), now, tid),
            )
        elif gpu_changed:
            conn.execute(
                "UPDATE tracks SET gpu_json=?, updated_at=? WHERE track_id=?",
                (json.dumps(gpu, ensure_ascii=False), now, tid),
            )

    conn.commit()
    conn.close()

    # Re-assemble prompt_6slot and re-export manifest Parquet
    res_s5 = score_and_assemble_6slot(db_path, gem_npz)
    conn = open_db(db_path)
    n_exp = export_manifest_parquet(conn, manifest_pq)
    conn.close()

    stats["before_tiers"] = dict(before_tiers)
    stats["after_tiers"] = dict(after_tiers)
    stats["stage5_reassembled"] = res_s5
    stats["manifest_rows"] = n_exp
    stats["wall_s"] = round(time.perf_counter() - t0, 2)
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description="In-place zero-re-decode polish pass on catalog.sqlite + manifest.")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--keep-fadeout", action="store_true")
    args = ap.parse_args()
    res = polish_catalog(args.out_dir, strip_old_fadeout=(not args.keep_fadeout))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
