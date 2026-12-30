"""Audio I/O, high-precision resampling, alignment, and conditioning utilities."""

from __future__ import annotations

from math import gcd
from pathlib import Path
import shutil
import subprocess

import numpy as np
import soundfile as sf
from scipy import signal

from codec_bench.types import AudioSignal

SUPPORTED_EXTENSIONS = {".wav", ".flac", ".ogg", ".mp3", ".m4a", ".aif", ".aiff", ".opus", ".aac"}


def _ffprobe_audio_info(path: Path) -> tuple[int, int, float]:
    """Return (sample_rate, channels, duration_sec) using ffprobe."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "a:0",
        "-show_entries",
        "stream=sample_rate,channels:format=duration",
        "-of",
        "default=noprint_wrappers=1",
        str(path),
    ]
    out = subprocess.check_output(cmd, text=True)
    sr, ch, dur = 44100, 2, 0.0
    for line in out.splitlines():
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip()
        if k == "sample_rate" and v.isdigit():
            sr = int(v)
        elif k == "channels" and v.isdigit():
            ch = int(v)
        elif k == "duration":
            try:
                dur = float(v)
            except ValueError:
                pass
    return sr, ch, dur


def _load_via_ffmpeg(
    path: Path,
    offset_sec: float = 0.0,
    duration_sec: float | None = None,
    target_sr: int | None = None,
) -> tuple[np.ndarray, int]:
    """Decode any ffmpeg-supported container/codec losslessly into float32 (C, T)."""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError(f"Cannot decode {path} without ffmpeg.")
    native_sr, channels, _ = _ffprobe_audio_info(path)
    out_sr = target_sr if target_sr is not None else native_sr
    channels = max(1, min(channels, 2))

    cmd = ["ffmpeg", "-v", "error"]
    if offset_sec > 0.0:
        cmd += ["-ss", f"{offset_sec:.3f}"]
    cmd += ["-i", str(path), "-vn"]
    if duration_sec is not None:
        cmd += ["-t", f"{duration_sec:.3f}"]
    cmd += [
        "-ac",
        str(channels),
        "-ar",
        str(out_sr),
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "pipe:1",
    ]
    raw = subprocess.check_output(cmd)
    pcm = np.frombuffer(raw, dtype=np.float32)
    n_frames = len(pcm) // channels
    pcm = pcm[: n_frames * channels].reshape(n_frames, channels).T.copy()
    return pcm, out_sr


def find_peak_activity_offset(
    path: Path | str,
    window_sec: float = 15.0,
    skip_intro_frac: float = 0.10,
) -> tuple[float, float, float]:
    """Fast low-SR scan to locate the highest-RMS active window in a track.

    Returns (best_offset_sec, best_rms_db, total_duration_sec).
    """
    p = Path(path)
    _, _, total_dur = _ffprobe_audio_info(p)
    if total_dur <= window_sec + 1.0:
        return 0.0, 0.0, total_dur

    # Scan quickly at 8 kHz mono via ffmpeg (takes ~0.15s for a 4-minute 192kHz FLAC!)
    scan_sr = 8000
    wav, _ = _load_via_ffmpeg(p, offset_sec=0.0, duration_sec=None, target_sr=scan_sr)
    mono = np.mean(wav, axis=0).astype(np.float64)
    win = int(round(window_sec * scan_sr))
    step = int(round(1.0 * scan_sr))
    start_min = int(round(len(mono) * skip_intro_frac))
    end_max = max(start_min + 1, len(mono) - win)

    if len(mono) <= win:
        rms = float(20.0 * np.log10(np.sqrt(np.mean(mono**2) + 1e-12) + 1e-12))
        return 0.0, rms, len(mono) / scan_sr

    # Cumulative sum of squares for O(N) exact sliding RMS
    sq = np.concatenate([[0.0], np.cumsum(mono**2)])
    best_i = start_min
    best_e = -1.0
    for i in range(start_min, end_max, step):
        e = float((sq[i + win] - sq[i]) / win)
        if e > best_e:
            best_e = e
            best_i = i

    best_db = float(10.0 * np.log10(best_e + 1e-12))
    return float(best_i / scan_sr), best_db, float(len(mono) / scan_sr)


def load_audio(
    path: Path | str,
    target_sr: int | None = None,
    max_duration_sec: float | None = None,
    offset_sec: float = 0.0,
    auto_peak_excerpt: bool = False,
    force_stereo: bool = True,
) -> AudioSignal:
    """Load audio file (with automatic ffmpeg fallback for MP4-FLAC, M4A, 192kHz, etc.) into float32 AudioSignal."""
    p = Path(path)
    chosen_offset = float(offset_sec)
    meta: dict[str, object] = {"source_path": str(p.resolve())}

    if auto_peak_excerpt and max_duration_sec is not None and offset_sec == 0.0:
        try:
            best_off, best_db, total_dur = find_peak_activity_offset(p, window_sec=max_duration_sec)
            chosen_offset = best_off
            meta["total_duration_sec"] = round(total_dur, 2)
            meta["excerpt_offset_sec"] = round(chosen_offset, 2)
            meta["excerpt_rms_db"] = round(best_db, 2)
        except Exception:
            chosen_offset = 0.0

    waveform: np.ndarray | None = None
    sr: int | None = None

    # Fast soundfile path (handles standard WAV/FLAC/OGG directly with exact frame seeking)
    try:
        with sf.SoundFile(str(p)) as f:
            sr = int(f.samplerate)
            start_frame = int(round(chosen_offset * sr))
            if start_frame > 0 and start_frame < len(f):
                f.seek(start_frame)
            frames = int(round(max_duration_sec * sr)) if max_duration_sec is not None else -1
            data = f.read(frames=frames, dtype="float32", always_2d=True)
            waveform = data.T.astype(np.float32)
            meta.setdefault("native_sample_rate", sr)
            meta.setdefault("total_duration_sec", round(len(f) / sr, 2))
    except Exception:
        # Robust ffmpeg fallback (handles MP4-wrapped FLAC, ALAC, M4A, embedded covers, etc.)
        native_sr, _, total_dur = _ffprobe_audio_info(p)
        meta.setdefault("native_sample_rate", native_sr)
        meta.setdefault("total_duration_sec", round(total_dur, 2))
        waveform, sr = _load_via_ffmpeg(
            p,
            offset_sec=chosen_offset,
            duration_sec=max_duration_sec,
            target_sr=None,
        )

    assert waveform is not None and sr is not None
    if max_duration_sec is not None:
        max_samples = int(round(max_duration_sec * sr))
        waveform = waveform[:, :max_samples]

    meta["excerpt_offset_sec"] = round(chosen_offset, 2)
    meta["description"] = (
        f"Real music track ({p.name}, native {meta.get('native_sample_rate', sr)} Hz, "
        f"excerpt {chosen_offset:.1f}s–{chosen_offset + waveform.shape[-1] / sr:.1f}s)."
    )

    sig = AudioSignal(
        waveform=waveform,
        sample_rate=int(sr),
        name=p.stem,
        category="real",
        probe_type="real_music",
        metadata=meta,
    )
    if force_stereo:
        sig = sig.to_stereo()
    if target_sr is not None and sig.sample_rate != target_sr:
        sig = resample_signal(sig, target_sr)
    return sig


def save_audio(sig: AudioSignal, path: Path | str, subtype: str = "PCM_24") -> Path:
    """Save AudioSignal to WAV (clamped to [-1, 1] to prevent integer wraparound)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    wav = np.clip(sig.waveform, -1.0, 1.0).T  # (T, C)
    sf.write(str(p), wav, sig.sample_rate, subtype=subtype)
    return p


def resample_array(waveform: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """High-quality polyphase resampling on (C, T) float32 array."""
    if orig_sr == target_sr:
        return waveform.astype(np.float32, copy=False)
    g = gcd(orig_sr, target_sr)
    up = target_sr // g
    down = orig_sr // g
    # scipy.signal.resample_poly with Kaiser window beta=14 gives ~120dB stopband attenuation
    out = signal.resample_poly(waveform, up, down, axis=-1, window=("kaiser", 14.0))
    return np.ascontiguousarray(out, dtype=np.float32)


def resample_signal(sig: AudioSignal, target_sr: int) -> AudioSignal:
    """Resample an AudioSignal to target_sr."""
    if sig.sample_rate == target_sr:
        return sig
    wav = resample_array(sig.waveform, sig.sample_rate, target_sr)
    return AudioSignal(
        waveform=wav,
        sample_rate=target_sr,
        name=sig.name,
        category=sig.category,
        probe_type=sig.probe_type,
        metadata=dict(sig.metadata),
    )


def match_length(ref: np.ndarray, est: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Trim two (C, T) arrays to their shared minimum length."""
    n = min(ref.shape[-1], est.shape[-1])
    return ref[..., :n], est[..., :n]


def estimate_lag_samples(
    ref: np.ndarray,
    est: np.ndarray,
    max_lag: int = 512,
) -> tuple[int, float]:
    """Estimate integer sample delay of `est` relative to `ref` via FFT cross-correlation.

    Returns (lag_samples, peak_correlation) where positive lag means `est` is delayed
    relative to `ref` (so `est[:, lag:]` aligns with `ref[:, :-lag]`).
    """
    ref_m = np.mean(ref, axis=0) if ref.ndim == 2 else ref
    est_m = np.mean(est, axis=0) if est.ndim == 2 else est
    n = min(len(ref_m), len(est_m))
    ref_m = ref_m[:n] - np.mean(ref_m[:n])
    est_m = est_m[:n] - np.mean(est_m[:n])

    norm = float(np.linalg.norm(ref_m) * np.linalg.norm(est_m))
    if norm < 1e-12:
        return 0, 0.0

    # FFT-based cross-correlation: corr[k] = sum_t est[t + k] * ref[t]
    fft_len = 1 << (2 * n - 1).bit_length()
    r_fft = np.fft.rfft(ref_m, n=fft_len)
    e_fft = np.fft.rfft(est_m, n=fft_len)
    cc = np.fft.irfft(e_fft * np.conj(r_fft), n=fft_len)

    max_lag = min(max_lag, n // 4)
    if max_lag <= 0:
        return 0, float(cc[0] / norm)

    # Positive lags: 0..max_lag; Negative lags: fft_len-max_lag..fft_len-1
    pos = cc[: max_lag + 1]
    neg = cc[fft_len - max_lag :]
    window = np.concatenate([neg, pos])
    lags = np.arange(-max_lag, max_lag + 1)
    idx = int(np.argmax(np.abs(window)))
    best_lag = int(lags[idx])
    peak_corr = float(window[idx] / norm)
    return best_lag, peak_corr


def align_signals(
    ref: np.ndarray,
    est: np.ndarray,
    max_lag: int = 256,
    min_corr_to_shift: float = 0.25,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Align `est` to `ref` within ±max_lag samples if correlation warrants it.

    Returns (ref_aligned, est_aligned, applied_lag).
    """
    ref, est = match_length(ref, est)
    lag, corr = estimate_lag_samples(ref, est, max_lag=max_lag)
    if abs(corr) < min_corr_to_shift or lag == 0:
        return ref, est, 0
    if lag > 0:
        return ref[..., :-lag], est[..., lag:], lag
    else:
        shift = -lag
        return ref[..., shift:], est[..., :-shift], lag


def rms_db(x: np.ndarray, eps: float = 1e-12) -> float:
    val = float(np.sqrt(np.mean(np.square(x, dtype=np.float64)) + eps))
    return float(20.0 * np.log10(val + eps))


def peak_db(x: np.ndarray, eps: float = 1e-12) -> float:
    val = float(np.max(np.abs(x)))
    return float(20.0 * np.log10(val + eps))
