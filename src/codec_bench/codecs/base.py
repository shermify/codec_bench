"""Base interface for neural and classical audio codec adapters."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from codec_bench.audio import resample_signal
from codec_bench.types import AudioSignal, CodecSpec, EncodedRepresentation, ReconstructResult


def _sync_device(device: str) -> None:
    if device.startswith("cuda"):
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()


class BaseCodec(ABC):
    """Abstract base adapter for all audio codecs evaluated by codec-bench."""

    def __init__(self, device: str = "cuda") -> None:
        self.device = device
        self._loaded = False

    @abstractmethod
    def spec(self) -> CodecSpec:
        """Return architectural and bitrate specification of this codec."""

    @abstractmethod
    def load(self) -> None:
        """Load model weights onto self.device."""

    def ensure_loaded(self) -> None:
        if not self._loaded:
            self.load()
            self._loaded = True

    def warmup(self, sample_rate: int = 44100, duration_sec: float = 6.0) -> None:
        """Run a silent warmup pass so JIT/Triton/CUDA kernel compilation doesn't skew RTF timings."""
        self.ensure_loaded()
        n = int(round(sample_rate * duration_sec))
        dummy = AudioSignal(
            waveform=np.zeros((2, n), dtype=np.float32),
            sample_rate=sample_rate,
            name="_warmup",
            category="internal",
        )
        _ = self.reconstruct(dummy)

    def unload(self) -> None:
        """Release model weights and clear GPU memory."""
        self._loaded = False
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    @abstractmethod
    def _encode_native(self, audio: AudioSignal) -> EncodedRepresentation:
        """Encode an AudioSignal already at the codec's native sample rate and channel count."""

    @abstractmethod
    def _decode_native(self, encoded: EncodedRepresentation) -> AudioSignal:
        """Decode an EncodedRepresentation back into an AudioSignal at native sample rate."""

    def _prepare_input(self, audio: AudioSignal) -> AudioSignal:
        """Resample and adjust channels to match the codec's native format."""
        s = self.spec()
        sig = audio
        if s.channels == 2 and sig.channels != 2:
            sig = sig.to_stereo()
        elif s.channels == 1 and sig.channels != 1:
            sig = AudioSignal(
                waveform=sig.to_mono()[np.newaxis, :],
                sample_rate=sig.sample_rate,
                name=sig.name,
                category=sig.category,
                probe_type=sig.probe_type,
                metadata=dict(sig.metadata),
            )
        if sig.sample_rate != s.sample_rate:
            sig = resample_signal(sig, s.sample_rate)
        return sig

    def encode(self, audio: AudioSignal) -> EncodedRepresentation:
        self.ensure_loaded()
        native_in = self._prepare_input(audio)
        _sync_device(self.device)
        t0 = time.perf_counter()
        enc = self._encode_native(native_in)
        _sync_device(self.device)
        enc.encode_time_sec = time.perf_counter() - t0
        enc.aux.setdefault("orig_sample_rate", audio.sample_rate)
        enc.aux.setdefault("orig_channels", audio.channels)
        enc.aux.setdefault("orig_num_samples", audio.num_samples)
        enc.aux.setdefault("native_num_samples", native_in.num_samples)
        return enc

    def decode(
        self,
        encoded: EncodedRepresentation,
        target_sr: int | None = None,
        target_channels: int | None = None,
        target_samples: int | None = None,
    ) -> tuple[AudioSignal, float]:
        self.ensure_loaded()
        _sync_device(self.device)
        t0 = time.perf_counter()
        out = self._decode_native(encoded)
        _sync_device(self.device)
        decode_sec = time.perf_counter() - t0

        # Trim native padding if present
        native_len = encoded.aux.get("native_num_samples")
        if native_len is not None and out.num_samples != native_len:
            if out.num_samples > native_len:
                out = AudioSignal(
                    waveform=out.waveform[:, :native_len],
                    sample_rate=out.sample_rate,
                    name=out.name,
                    category=out.category,
                    probe_type=out.probe_type,
                    metadata=dict(out.metadata),
                )
            else:
                pad = native_len - out.num_samples
                padded = np.pad(out.waveform, ((0, 0), (0, pad)), mode="constant")
                out = AudioSignal(
                    waveform=padded,
                    sample_rate=out.sample_rate,
                    name=out.name,
                    category=out.category,
                    probe_type=out.probe_type,
                    metadata=dict(out.metadata),
                )

        sr_out = target_sr if target_sr is not None else encoded.aux.get("orig_sample_rate", out.sample_rate)
        if out.sample_rate != sr_out:
            out = resample_signal(out, sr_out)

        ch_out = target_channels if target_channels is not None else encoded.aux.get("orig_channels", out.channels)
        if ch_out == 2 and out.channels == 1:
            out = out.to_stereo()

        n_out = target_samples if target_samples is not None else encoded.aux.get("orig_num_samples")
        if n_out is not None and out.num_samples != n_out:
            if out.num_samples > n_out:
                wav = out.waveform[:, :n_out]
            else:
                wav = np.pad(out.waveform, ((0, 0), (0, n_out - out.num_samples)), mode="constant")
            out = AudioSignal(
                waveform=wav,
                sample_rate=out.sample_rate,
                name=out.name,
                category=out.category,
                probe_type=out.probe_type,
                metadata=dict(out.metadata),
            )
        return out, decode_sec

    def reconstruct(self, audio: AudioSignal) -> ReconstructResult:
        """Encode and decode an AudioSignal, returning reconstruction at the input's SR/shape."""
        enc = self.encode(audio)
        recon, dec_sec = self.decode(
            enc,
            target_sr=audio.sample_rate,
            target_channels=audio.channels,
            target_samples=audio.num_samples,
        )
        recon.name = audio.name
        recon.category = audio.category
        recon.probe_type = audio.probe_type
        return ReconstructResult(
            reconstructed=recon,
            encoded=enc,
            encode_time_sec=enc.encode_time_sec,
            decode_time_sec=dec_sec,
        )

    def perturb_encoded(
        self,
        encoded: EncodedRepresentation,
        level: float,
        rng: np.random.Generator,
    ) -> tuple[EncodedRepresentation, dict[str, Any]]:
        """Apply calibrated latent perturbation to test generative-model robustness.

        Args:
            encoded: EncodedRepresentation from encode().
            level: Perturbation magnitude (0.05 = light, 0.15 = moderate, 0.30 = heavy).
                - Continuous codecs: additive Gaussian noise with std = level * std(latent).
                - Discrete codecs: random codebook replacement with probability = level * 0.2
                  (so level=0.05 -> 1% token corruption, 0.15 -> 3%, 0.30 -> 6%).
        """
        raise NotImplementedError(f"{self.spec().name} does not support latent perturbation.")
