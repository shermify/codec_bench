"""Core data structures for codec-bench."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class AudioSignal:
    """In-memory audio signal in float32, shape (channels, samples), range roughly [-1, 1]."""

    waveform: np.ndarray  # shape: (C, T), float32
    sample_rate: int
    name: str = "unnamed"
    category: str = "real"  # e.g., "synthetic", "real"
    probe_type: str | None = None  # e.g., "impulse_train", "two_tone_imd", "real_music"
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        arr = np.asarray(self.waveform, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[np.newaxis, :]
        if arr.ndim != 2:
            raise ValueError(f"Expected 1D or 2D waveform, got shape {arr.shape}")
        self.waveform = np.ascontiguousarray(arr, dtype=np.float32)

    @property
    def channels(self) -> int:
        return int(self.waveform.shape[0])

    @property
    def num_samples(self) -> int:
        return int(self.waveform.shape[1])

    @property
    def duration_sec(self) -> float:
        return self.num_samples / float(self.sample_rate)

    def to_stereo(self) -> AudioSignal:
        if self.channels == 2:
            return self
        if self.channels == 1:
            stereo = np.repeat(self.waveform, 2, axis=0)
        else:
            stereo = self.waveform[:2]
        return AudioSignal(
            waveform=stereo,
            sample_rate=self.sample_rate,
            name=self.name,
            category=self.category,
            probe_type=self.probe_type,
            metadata=dict(self.metadata),
        )

    def to_mono(self) -> np.ndarray:
        """Return 1D mono float32 waveform."""
        return np.mean(self.waveform, axis=0).astype(np.float32)


@dataclass
class CodecSpec:
    """Architectural and bitrate metadata for a neural or classical audio codec."""

    name: str
    family: str  # e.g., "encodec", "same", "classical"
    representation: str  # "discrete_rvq" | "continuous_ae" | "transform_classical"
    sample_rate: int
    channels: int
    hop_length: int  # temporal downsampling ratio (samples per latent frame)
    patch_size: int | None  # sub-frame patch size if applicable (e.g. 256 for SAME)
    latent_dim: int | None  # channels per latent frame (continuous) or num codebooks (discrete)
    latent_rate_hz: float  # sample_rate / hop_length
    nominal_kbps: float | None  # explicit kbps for discrete/classical, None for float continuous
    floats_per_sec: float | None  # for continuous codecs: latent_dim * latent_rate_hz
    codebook_size: int | None = None
    num_codebooks: int | None = None
    param_count_m: float | None = None
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "family": self.family,
            "representation": self.representation,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "hop_length": self.hop_length,
            "patch_size": self.patch_size,
            "latent_dim": self.latent_dim,
            "latent_rate_hz": round(self.latent_rate_hz, 4),
            "nominal_kbps": self.nominal_kbps,
            "floats_per_sec": round(self.floats_per_sec, 2) if self.floats_per_sec is not None else None,
            "codebook_size": self.codebook_size,
            "num_codebooks": self.num_codebooks,
            "param_count_m": round(self.param_count_m, 2) if self.param_count_m is not None else None,
            "notes": self.notes,
        }


@dataclass
class EncodedRepresentation:
    """Container returned by BaseCodec.encode() holding raw latents/codes and auxiliary info."""

    # Continuous latent tensor (B, D, T_lat) as numpy float32 or torch.Tensor
    continuous: Any | None = None
    # Discrete codes (B, K, T_lat) as integer tensor/array
    codes: Any | None = None
    # Codec-specific state needed for decode (e.g. EnCodec audio_scales, original_length)
    aux: dict[str, Any] = field(default_factory=dict)
    encode_time_sec: float = 0.0


@dataclass
class ReconstructResult:
    """Result of a single encode -> decode pass."""

    reconstructed: AudioSignal
    encoded: EncodedRepresentation
    encode_time_sec: float
    decode_time_sec: float

    @property
    def total_time_sec(self) -> float:
        return self.encode_time_sec + self.decode_time_sec

    @property
    def rtf(self) -> float:
        """Real-time factor (processing time / audio duration; lower is faster)."""
        dur = max(self.reconstructed.duration_sec, 1e-6)
        return self.total_time_sec / dur


@dataclass
class ItemEvaluation:
    """Full forensic evaluation of one codec on one audio item."""

    codec_name: str
    item_name: str
    category: str
    probe_type: str | None
    duration_sec: float
    sample_rate: int
    metrics: dict[str, float | None] = field(default_factory=dict)
    curves: dict[str, Any] = field(default_factory=dict)  # e.g., iterated drift curve, bandwise errors
    artifacts: dict[str, str] = field(default_factory=dict)  # relative paths to wav/png files
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "codec_name": self.codec_name,
            "item_name": self.item_name,
            "category": self.category,
            "probe_type": self.probe_type,
            "duration_sec": round(self.duration_sec, 4),
            "sample_rate": self.sample_rate,
            "metrics": self.metrics,
            "curves": self.curves,
            "artifacts": self.artifacts,
            "notes": self.notes,
        }


@dataclass
class BenchmarkSummary:
    """Top-level benchmark report structure."""

    run_id: str
    timestamp: str
    device: str
    eval_sample_rate: int
    codecs: dict[str, dict[str, Any]]
    items: list[dict[str, Any]]
    evaluations: list[dict[str, Any]]
    aggregates: dict[str, dict[str, Any]]
    findings: list[dict[str, Any]]
    output_dir: str

    def save_json(self, path: Path) -> None:
        import json

        def _clean(obj: Any) -> Any:
            if isinstance(obj, (np.floating, float)):
                if np.isnan(obj) or np.isinf(obj):
                    return None
                return float(obj)
            if isinstance(obj, (np.integer, int)):
                return int(obj)
            if isinstance(obj, np.ndarray):
                return [_clean(x) for x in obj.tolist()]
            if isinstance(obj, dict):
                return {str(k): _clean(v) for k, v in obj.items()}
            if isinstance(obj, (list, tuple)):
                return [_clean(v) for v in obj]
            return obj

        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            json.dump(_clean(self.__dict__), f, indent=2)
