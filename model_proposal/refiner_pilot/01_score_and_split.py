"""Step 1 of CoDiCodec Refiner Pilot: Score all local commercial tracks on bandwidth & studio acoustics,
filter out defective/mono/bandwidth-starved tracks, and build an artist-disjoint train/val split.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import re
import subprocess
from typing import Any

import numpy as np
import scipy.signal as sig
import soundfile as sf

MUSIC_ROOT = Path("/home/daniel/Projects/codec_bench/music")
OUT_DIR = Path("/home/daniel/Projects/codec_bench/runs/refiner_pilot")
ANCHOR_PATTERNS = [
    "ghost.flac",
    "killswitch.flac",
    "violin_concerto.flac",
    "amy winehouse - rehab",
    "alicia keys - fallin",
    "childish gambino - redbone",
]


def load_mid_clip_48k(path: Path, dur_sec: float = 45.0) -> tuple[np.ndarray, float] | None:
    """Fast decode of a middle 45 s stereo 48 kHz segment + total duration."""
    try:
        info = sf.info(str(path))
        total_dur = info.frames / float(info.samplerate)
        if total_dur < 25.0:
            return None
        sr = info.samplerate
        start_sec = max(5.0, (total_dur - dur_sec) * 0.45)
        start = min(int(start_sec * sr), max(0, info.frames - int(20 * sr)))
        n_frames = min(int(dur_sec * sr), info.frames - start)
        y, sr = sf.read(str(path), start=start, frames=n_frames, dtype="float32", always_2d=True)
        if y.shape[1] == 1:
            y = np.repeat(y, 2, axis=1)
        elif y.shape[1] > 2:
            y = y[:, :2]
        if sr != 48000:
            # Fast polyphase resample (exact for 44100 -> 48000: up=160, down=147)
            if sr == 44100:
                y = np.stack(
                    [sig.resample_poly(y[:, 0], 160, 147), sig.resample_poly(y[:, 1], 160, 147)], axis=1
                ).astype(np.float32)
            else:
                g = int(np.gcd(48000, sr))
                y = np.stack(
                    [sig.resample_poly(y[:, 0], 48000 // g, sr // g), sig.resample_poly(y[:, 1], 48000 // g, sr // g)],
                    axis=1,
                ).astype(np.float32)
        return y, total_dur
    except Exception:
        # ffprobe duration + ffmpeg slice
        try:
            dur_s = subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-show_entries",
                    "format=duration",
                    "-of",
                    "default=noprint_wrappers=1:nokey=1",
                    str(path),
                ]
            ).decode().strip()
            total_dur = float(dur_s)
        except Exception:
            total_dur = 120.0
        if total_dur < 25.0:
            return None
        start_sec = max(5.0, (total_dur - dur_sec) * 0.45)
        raw = subprocess.check_output(
            [
                "ffmpeg",
                "-v",
                "error",
                "-ss",
                f"{start_sec:.2f}",
                "-t",
                f"{dur_sec:.2f}",
                "-i",
                str(path),
                "-f",
                "f32le",
                "-ac",
                "2",
                "-ar",
                "48000",
                "pipe:1",
            ]
        )
        if len(raw) < 48000 * 2 * 4 * 15:
            return None
        return np.frombuffer(raw, dtype=np.float32).reshape(-1, 2).copy(), total_dur


def _bp(x: np.ndarray, sr: int, flo: float, fhi: float) -> np.ndarray:
    sos = sig.butter(4, [flo, min(fhi, sr * 0.48)], btype="bandpass", fs=sr, output="sos")
    return sig.sosfiltfilt(sos, x)


def parse_artist(path: Path) -> str:
    """Extract normalized artist key from common Track/Artist naming conventions for disjoint splitting."""
    parent = path.parent.name
    # Artist-specific album folders
    for fixed in ("Periphery", "TOOL", "Pearl Jam", "Gloryhammer"):
        if fixed.lower() in str(path).lower():
            return fixed.lower()
    stem = path.stem
    # Patterns like "01 - Metallica - 72 Seasons" or "06. Amy Winehouse - Rehab"
    stem_clean = re.sub(r"^\d+[\.\s\-_]+", "", stem).strip()
    if " - " in stem_clean:
        artist = stem_clean.split(" - ", 1)[0].strip().lower()
        artist = re.sub(r"\s*\(.*?\)", "", artist).strip()
        if artist:
            return artist
    return f"{parent.lower()}::{stem_clean[:20].lower()}"


def score_track(path_str: str) -> dict[str, Any]:
    path = Path(path_str)
    rel = str(path.relative_to(MUSIC_ROOT))
    collection = path.parent.name
    artist = parse_artist(path)
    low = rel.lower()
    is_anchor = any(pat in low for pat in ANCHOR_PATTERNS)

    try:
        res = load_mid_clip_48k(path, dur_sec=45.0)
    except Exception as e:
        return {"path": path_str, "rel": rel, "error": str(e)}
    if res is None:
        return {"path": path_str, "rel": rel, "error": "too_short_or_decode_fail"}

    y, total_dur = res
    sr = 48000
    L, R = y[:, 0], y[:, 1]
    mid = 0.5 * (L + R)
    side = 0.5 * (L - R)
    rms_mid = float(np.sqrt(np.mean(mid**2) + 1e-12))
    if rms_mid < 1e-4:
        return {"path": path_str, "rel": rel, "error": "silent"}

    crest_db = float(20.0 * np.log10((float(np.max(np.abs(y))) + 1e-12) / rms_mid))
    L_n, R_n, mid_n, side_n = L / rms_mid, R / rms_mid, mid / rms_mid, side / rms_mid

    # Effective bandwidth via Welch PSD (0-24 kHz)
    f_psd, P_psd = sig.welch(mid_n, fs=sr, nperseg=4096)
    psd_db = 10.0 * np.log10(P_psd + 1e-16)
    e_1_4k = float(np.mean(psd_db[(f_psd >= 1000) & (f_psd <= 4000)]))
    e_16_19k = float(np.mean(psd_db[(f_psd >= 16000) & (f_psd <= 19000)]))
    hf_rolloff_db = e_16_19k - e_1_4k  # typical studio > -45 dB; dead MP3/12kHz cutoff < -58 dB
    # Effective bandwidth: highest freq within 45 dB of 1-4 kHz mean
    above = f_psd[psd_db > (e_1_4k - 45.0)]
    eff_bw_hz = float(above[-1]) if len(above) > 0 else 0.0

    # Transient-locked SM_tail & Bloom (500-8000 Hz)
    hop = sr // 200  # 5 ms
    mid_bp = _bp(mid_n, sr, 500, 8000)
    side_bp = _bp(side_n, sr, 500, 8000)
    n_f = len(mid_bp) // hop
    m_env = np.sqrt(np.mean(mid_bp[: n_f * hop].reshape(n_f, hop) ** 2, axis=1) + 1e-12)
    s_env = np.sqrt(np.mean(side_bp[: n_f * hop].reshape(n_f, hop) ** 2, axis=1) + 1e-12)
    dm = np.maximum(0.0, np.diff(np.log(m_env + 1e-6), prepend=np.log(m_env[0] + 1e-6)))
    pks, _ = sig.find_peaks(dm, distance=50, prominence=np.percentile(dm, 85))
    pks = pks[(pks >= 6) & (pks + 60 < n_f)]
    if len(pks) > 60:
        pks = pks[np.argsort(dm[pks])[-60:]]
    win = np.arange(-4, 60)
    if len(pks) >= 4:
        m_st = np.array([m_env[p + win] for p in pks])
        s_st = np.array([s_env[p + win] for p in pks])
        mpk = np.max(m_st[:, 4:8], axis=1, keepdims=True) + 1e-9
        mdb = 20.0 * np.log10(np.median(m_st / mpk, axis=0) + 1e-9)
        sdb = 20.0 * np.log10(np.median(s_st / mpk, axis=0) + 1e-9)
        sm = sdb - mdb
        sm_tail = float(np.mean(sm[24:54]))
        bloom = float(np.mean(sm[24:54]) - np.mean(sm[4:8]))
    else:
        sm_tail = float(10.0 * np.log10((np.mean(side_bp**2) + 1e-12) / (np.mean(mid_bp**2) + 1e-12)))
        bloom = 0.0

    # ModV, ModA
    mods = {}
    for bname, flo, fhi in [("voc", 1000, 4000), ("air", 4000, 12000)]:
        xb = _bp(mid_n, sr, flo, fhi)
        eb = np.sqrt(np.mean(xb[: n_f * hop].reshape(n_f, hop) ** 2, axis=1) + 1e-12)
        en = (eb - np.mean(eb)) / (np.mean(eb) + 1e-9)
        fm, Pm = sig.welch(en, fs=200.0, nperseg=min(1024, len(en)))
        mods[bname] = float(np.sqrt(np.trapezoid(Pm[(fm >= 1.0) & (fm <= 20.0)], fm[(fm >= 1.0) & (fm <= 20.0)])))

    # Bandwise L/R correlations
    corrs = {}
    for bname, flo, fhi in [("pres", 1000, 4000), ("bril", 4000, 10000), ("air", 10000, 15200)]:
        Lb = _bp(L_n, sr, flo, fhi)
        Rb = _bp(R_n, sr, flo, fhi)
        corrs[bname] = float(np.sum(Lb * Rb) / (np.sqrt(np.sum(Lb**2) * np.sum(Rb**2)) + 1e-12))

    # Fast TF Fill% via STFT (no resample needed)
    _, _, Z = sig.stft(mid_n, fs=sr, nperseg=2048, noverlap=1024)
    freqs_z = np.fft.rfftfreq(2048, 1.0 / sr)
    m_z = (freqs_z >= 250) & (freqs_z <= 8000)
    Z_db = 20.0 * np.log10(np.abs(Z[m_z]) + 1e-9)
    fill_pct = float(100.0 * np.mean(Z_db > (np.percentile(Z_db, 95) - 25.0)))

    return {
        "path": path_str,
        "rel": rel,
        "collection": collection,
        "artist": artist,
        "is_anchor": is_anchor,
        "duration_sec": round(total_dur, 2),
        "eff_bw_hz": round(eff_bw_hz, 1),
        "hf_rolloff_db": round(hf_rolloff_db, 2),
        "sm_tail": round(sm_tail, 3),
        "bloom": round(bloom, 3),
        "mod_voc": round(mods["voc"], 4),
        "mod_air": round(mods["air"], 4),
        "fill_pct": round(fill_pct, 2),
        "crest_db": round(crest_db, 2),
        "c_pres": round(corrs["pres"], 4),
        "c_bril": round(corrs["bril"], 4),
        "c_air": round(corrs["air"], 4),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_files = sorted(
        [
            p
            for p in MUSIC_ROOT.rglob("*")
            if p.suffix.lower() in {".flac", ".m4a", ".wav"} and "/suno/" not in str(p).lower()
        ]
    )
    print(f"Scanning {len(all_files)} commercial audio files (excluding /suno/)...")

    rows: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=12) as ex:
        futs = [ex.submit(score_track, str(p)) for p in all_files]
        for fut in as_completed(futs):
            r = fut.result()
            if "error" in r:
                errors.append(r)
            else:
                rows.append(r)
    rows.sort(key=lambda x: x["rel"])

    # Quality filtering for studio Refiner pool (always keep canonical anchors in val)
    clean_rows = []
    rejected = []
    for r in rows:
        reasons = []
        if r["duration_sec"] < 45.0:
            reasons.append("short<45s")
        if r["eff_bw_hz"] < 15000.0 and not r["is_anchor"]:
            reasons.append(f"low_bw<{r['eff_bw_hz']:.0f}Hz")
        if r["sm_tail"] < -18.0 and not r["is_anchor"]:
            reasons.append(f"near_mono({r['sm_tail']:.1f}dB)")
        if r["c_pres"] > 0.97 and r["c_bril"] > 0.97 and not r["is_anchor"]:
            reasons.append("mono_corr>0.97")
        if reasons:
            r["reject_reasons"] = reasons
            rejected.append(r)
        else:
            clean_rows.append(r)

    # Artist-disjoint train / val split (~12% val artists + all anchor artists)
    anchor_artists = {r["artist"] for r in clean_rows if r["is_anchor"]}
    non_anchor_artists = sorted({r["artist"] for r in clean_rows if r["artist"] not in anchor_artists})

    val_artists = set(anchor_artists)
    for a in non_anchor_artists:
        h = int(hashlib.md5(a.encode("utf-8")).hexdigest()[:8], 16) % 100
        if h < 12:
            val_artists.add(a)

    train_tracks = [r for r in clean_rows if r["artist"] not in val_artists]
    val_tracks = [r for r in clean_rows if r["artist"] in val_artists]

    print(f"\n=== STUDIO DATA PREP SUMMARY ===")
    print(f"  Total scanned       : {len(all_files)}")
    print(f"  Decode/short errors : {len(errors)}")
    print(f"  Quality rejected    : {len(rejected)}")
    if rejected:
        from collections import Counter
        rc = Counter(reason.split("<")[0].split("(")[0] for r in rejected for reason in r["reject_reasons"])
        print(f"    Rejection causes  : {dict(rc)}")
    print(f"  Clean studio pool   : {len(clean_rows)} tracks ({sum(r['duration_sec'] for r in clean_rows)/3600:.2f} hrs)")
    print(f"  Train (disjoint)    : {len(train_tracks)} tracks ({sum(r['duration_sec'] for r in train_tracks)/3600:.2f} hrs, {len({r['artist'] for r in train_tracks})} artists)")
    print(f"  Val   (disjoint)    : {len(val_tracks)} tracks ({sum(r['duration_sec'] for r in val_tracks)/3600:.2f} hrs, {len({r['artist'] for r in val_tracks})} artists, {sum(r['is_anchor'] for r in val_tracks)} anchors)")

    # Print collection breakdown
    from collections import Counter
    print("\n  Train collections:", dict(Counter(r["collection"] for r in train_tracks).most_common()))
    print("  Val   collections:", dict(Counter(r["collection"] for r in val_tracks).most_common()))

    manifest = {
        "total_scanned": len(all_files),
        "n_errors": len(errors),
        "n_rejected": len(rejected),
        "train_tracks": train_tracks,
        "val_tracks": val_tracks,
        "rejected_sample": rejected[:30],
    }
    out_path = OUT_DIR / "dataset_manifest.json"
    out_path.write_text(json.dumps(manifest, indent=2))
    print(f"\nSaved manifest: {out_path}")


if __name__ == "__main__":
    main()
