"""Experiment #1 — Step 0: Build a clean, leak-free Narrow-Domain Metal/Hard-Rock split
directly from the already-cached 25 Hz ACE-Step 1.5 VAE latents (zero re-encoding!).

Validation has two explicit in-distribution strata:
  1. unseen_album (55 tracks): 4 complete held-out albums from core training bands
     - Metallica: 72 Seasons (tracks 01..12)
     - Megadeth:  The Sick, The Dying... And The Dead! (tracks 120..133)
     - Trivium:   In Waves deluxe (tracks 209..226)
     - Gloryhammer: 2019 - Legends From Beyond The Galactic Terrorvortex (11 tracks)
  2. unseen_band (11 tracks): completely unseen metal bands
     - Ghost (anchor + 1 track from 2010s Metal moved out of train -> zero band leak)
     - Killswitch Engage (anchor + 1 track from 2010s Metal moved out of train -> zero band leak)
     - 7 original unseen 2010s Metal val tracks (Elder, Nails, Ozzy, Sleep, Spectral Voice, The Sword, Witchcraft)

Excludes Violin Concerto (OOD classical) and all pop/R&B/80s tracks.
Saves sliced fp16 pools to /home/daniel/Projects/codec_bench/runs/metal_pilot/cache/.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

SRC_DIR = Path("/home/daniel/Projects/codec_bench/runs/acestep_pilot/cache")
OUT_DIR = Path("/home/daniel/Projects/codec_bench/runs/metal_pilot/cache")

SR = 48000
HOP = 1920
ACOUSTIC_KEYS = ["sm_tail", "bloom", "mod_voc", "mod_air", "fill_pct", "crest_db", "c_pres", "c_bril", "c_air"]


def classify_metal_track(src_split: str, tr: dict[str, Any]) -> str | None:
    """Return 'train', 'val_album', 'val_band', or None (exclude)."""
    if tr["genre_id"] != 0:
        return None
    rel_l = tr["rel"].lower()
    art_l = tr["artist"].lower()
    if "violin" in rel_l:
        return None

    # Original val tracks (all unseen bands: Ghost, Killswitch, 7 x 2010s Metal)
    if src_split == "val":
        return "val_band"

    # Remove the 2 stray Ghost / Killswitch tracks from 2010s Metal train so those bands are 100% unseen!
    if "ghost" in art_l or "killswitch" in art_l:
        return "val_band"

    # Hold out 4 complete albums from core bands
    if "metal_narrow" in rel_l:
        name = Path(tr["rel"]).name
        try:
            num = int(name.split(" - ")[0])
        except ValueError:
            num = -1
        if 1 <= num <= 12 and art_l == "metallica":
            return "val_album"  # 72 Seasons
        if 120 <= num <= 133 and art_l == "megadeth":
            return "val_album"  # The Sick, The Dying... And The Dead!
        if 209 <= num <= 226 and art_l == "trivium":
            return "val_album"  # In Waves (complete deluxe)

    if "2019 - legends from beyond the galactic terrorvortex" in rel_l:
        return "val_album"

    return "train"


def pack_split(
    items: list[tuple[np.ndarray, np.ndarray, dict[str, Any], str]],
    split_name: str,
) -> dict[str, Any]:
    z_list, r_list, meta = [], [], []
    cursor = 0
    for lat_arr, rms_arr, tr, stratum in items:
        s0, nf = tr["start_idx"], tr["n_frames"]
        z_sl = np.array(lat_arr[s0 : s0 + nf], dtype=np.float16)
        r_sl = np.array(rms_arr[s0 : s0 + nf], dtype=np.float16)
        z_list.append(z_sl)
        r_list.append(r_sl)
        rec = dict(tr)
        rec["track_idx"] = len(meta)
        rec["start_idx"] = cursor
        rec["n_frames"] = int(nf)
        rec["val_stratum"] = stratum  # 'train', 'val_album', or 'val_band'
        meta.append(rec)
        cursor += int(nf)

    z_cat = np.concatenate(z_list, axis=0)
    r_cat = np.concatenate(r_list, axis=0)
    np.save(OUT_DIR / f"{split_name}_latents.npy", z_cat)
    np.save(OUT_DIR / f"{split_name}_rms_db.npy", r_cat)
    (OUT_DIR / f"{split_name}_tracks.json").write_text(json.dumps(meta, indent=2))
    hrs = len(z_cat) * HOP / SR / 3600.0
    print(f"Saved {split_name:5s}: {len(meta):3d} tracks, {len(z_cat):,d} frames ({hrs:.2f} hrs), {z_cat.nbytes/1e6:.1f} MB")
    return {"n_tracks": len(meta), "n_frames": int(len(z_cat)), "hours": round(hrs, 3), "tracks": meta}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tr_lat = np.load(SRC_DIR / "train_latents.npy", mmap_mode="r")
    tr_rms = np.load(SRC_DIR / "train_rms_db.npy", mmap_mode="r")
    tr_meta = json.loads((SRC_DIR / "train_tracks.json").read_text())

    va_lat = np.load(SRC_DIR / "val_latents.npy", mmap_mode="r")
    va_rms = np.load(SRC_DIR / "val_rms_db.npy", mmap_mode="r")
    va_meta = json.loads((SRC_DIR / "val_tracks.json").read_text())

    train_items, val_items = [], []
    for tr in tr_meta:
        cls = classify_metal_track("train", tr)
        if cls == "train":
            train_items.append((tr_lat, tr_rms, tr, "train"))
        elif cls in ("val_album", "val_band"):
            val_items.append((tr_lat, tr_rms, tr, cls))
    for tr in va_meta:
        cls = classify_metal_track("val", tr)
        if cls in ("val_album", "val_band"):
            val_items.append((va_lat, va_rms, tr, cls))

    # Strict leak assertion: no unseen_band artist appears in train!
    tr_artists = {t["artist"].lower() for _, _, t, _ in train_items}
    vb_artists = {t["artist"].lower() for _, _, t, s in val_items if s == "val_band"}
    leak = tr_artists & vb_artists
    assert not leak, f"Unseen-band artist leak detected: {leak}"
    assert not any("ghost" in a or "killswitch" in a for a in tr_artists), "Ghost/Killswitch leak!"

    tr_info = pack_split(train_items, "train")
    va_info = pack_split(val_items, "val")

    n_alb = sum(1 for t in va_info["tracks"] if t["val_stratum"] == "val_album")
    n_bnd = sum(1 for t in va_info["tracks"] if t["val_stratum"] == "val_band")
    print(f"  Val breakdown: {n_alb} unseen_album tracks + {n_bnd} unseen_band tracks (0 artist leak verified)")

    # Compute metal-only channel standardization stats strictly on train!
    z_tr = np.load(OUT_DIR / "train_latents.npy", mmap_mode="r")
    sample = z_tr[:: max(1, len(z_tr) // 300000)].astype(np.float32)
    z_mean_ch = sample.mean(axis=0)
    z_std_ch = np.maximum(sample.std(axis=0), 0.1)
    a_arr = np.array([t["acoustics_9d"] for t in tr_info["tracks"]], dtype=np.float32)

    stats = {
        "sr": SR,
        "hop": HOP,
        "frame_sec": HOP / SR,
        "latent_dim": 64,
        "acoustic_keys": ACOUSTIC_KEYS,
        "z_mean_ch": z_mean_ch.tolist(),
        "z_std_ch": z_std_ch.tolist(),
        "z_ch_std_min": float(z_std_ch.min()),
        "z_ch_std_max": float(z_std_ch.max()),
        "a_mean": a_arr.mean(0).tolist(),
        "a_std": [max(float(s), 1e-4) for s in a_arr.std(0)],
        "train_tracks": tr_info["n_tracks"],
        "train_frames": tr_info["n_frames"],
        "train_hours": tr_info["hours"],
        "val_tracks": va_info["n_tracks"],
        "val_album_tracks": n_alb,
        "val_band_tracks": n_bnd,
        "val_frames": va_info["n_frames"],
        "val_hours": va_info["hours"],
    }
    (OUT_DIR / "cache_stats.json").write_text(json.dumps(stats, indent=2))
    print(
        f"Metal cache stats: ch_mean=[{z_mean_ch.min():+.3f}, {z_mean_ch.max():+.3f}], "
        f"ch_std=[{z_std_ch.min():.3f}, {z_std_ch.max():.3f}]"
    )


if __name__ == "__main__":
    main()
