"""Probe suite builders and real-audio directory loader."""

from __future__ import annotations

from pathlib import Path

from codec_bench.audio import SUPPORTED_EXTENSIONS, load_audio
from codec_bench.probes.synthetic import build_synthetic_suite
from codec_bench.types import AudioSignal


def load_audio_directory(
    directory: Path | str,
    target_sr: int = 44100,
    max_duration_sec: float | None = 15.0,
    offset_sec: float = 0.0,
    auto_peak_excerpt: bool = True,
    recursive: bool = True,
    max_files: int | None = None,
) -> list[AudioSignal]:
    """Load all supported audio files from a directory as stereo float32 AudioSignals."""
    root = Path(directory)
    if not root.exists():
        raise FileNotFoundError(f"Audio path does not exist: {root}")

    if root.is_file():
        files = [root]
    else:
        pattern = "**/*" if recursive else "*"
        files = sorted(
            p for p in root.glob(pattern) if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        )
        if max_files is not None and max_files > 0:
            files = files[:max_files]

    signals: list[AudioSignal] = []
    for p in files:
        sig = load_audio(
            p,
            target_sr=target_sr,
            max_duration_sec=max_duration_sec,
            offset_sec=offset_sec,
            auto_peak_excerpt=auto_peak_excerpt,
            force_stereo=True,
        )
        signals.append(sig)
    return signals


__all__ = ["build_synthetic_suite", "load_audio_directory"]
