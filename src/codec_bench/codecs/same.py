"""Stability AI SAME (Semantically-Aligned Music autoEncoder: SAME-L & SAME-S) adapter."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from codec_bench.codecs.base import BaseCodec
from codec_bench.types import AudioSignal, CodecSpec, EncodedRepresentation


class SAMEAdapter(BaseCodec):
    """Stability AI SAME-L / SAME-S continuous transformer music autoencoder (4096x compression)."""

    def __init__(
        self,
        variant: str = "same-l",
        device: str = "cuda",
        chunked: bool = False,
    ) -> None:
        super().__init__(device=device)
        self.variant = variant.lower()
        if self.variant not in {"same-l", "same-s"}:
            raise ValueError(f"Unsupported SAME variant '{variant}'. Expected 'same-l' or 'same-s'.")
        self.chunked = chunked
        self._ae: Any = None
        self._param_count_m: float | None = None
        self._sample_rate = 44100
        self._hop = 4096
        self._patch = 256
        self._latent_dim = 256

    def spec(self) -> CodecSpec:
        rate_hz = self._sample_rate / self._hop  # 10.7666 Hz
        floats_per_sec = self._latent_dim * rate_hz
        # Nominal FP16 / FP32 raw unquantized float throughput for reference (not entropy-coded kbps)
        return CodecSpec(
            name=self.variant,
            family="same",
            representation="continuous_ae",
            sample_rate=self._sample_rate,
            channels=2,
            hop_length=self._hop,
            patch_size=self._patch,
            latent_dim=self._latent_dim,
            latent_rate_hz=rate_hz,
            nominal_kbps=None,
            floats_per_sec=floats_per_sec,
            codebook_size=None,
            num_codebooks=None,
            param_count_m=self._param_count_m,
            notes=(
                f"Stability AI {self.variant.upper()} continuous transformer autoencoder: "
                f"4096x temporal compression (256-sample patch × 16 stride = {rate_hz:.2f} Hz, "
                f"{self._latent_dim}-dim softnorm bottleneck, stereo 44.1 kHz)."
            ),
        )

    def load(self) -> None:
        from stable_audio_3 import AutoencoderModel

        self._ae = AutoencoderModel.from_pretrained(self.variant, device=self.device)
        self._sample_rate = int(self._ae.sample_rate)
        self._param_count_m = sum(p.numel() for p in self._ae.autoencoder.parameters()) / 1e6

    def unload(self) -> None:
        self._ae = None
        super().unload()

    @torch.inference_mode()
    def _encode_native(self, audio: AudioSignal) -> EncodedRepresentation:
        wav_t = torch.from_numpy(audio.waveform).to(dtype=torch.float32)  # (2, T)
        latents = self._ae.encode(wav_t, audio.sample_rate, chunked=self.chunked)
        # latents: (1, D=256, T_lat)
        lat_cpu = latents.detach().cpu().float().numpy()
        return EncodedRepresentation(
            continuous=lat_cpu,
            codes=None,
            aux={
                "latents_tensor": latents.detach().cpu(),
                "native_sr": self._sample_rate,
            },
        )

    @torch.inference_mode()
    def _decode_native(self, encoded: EncodedRepresentation) -> AudioSignal:
        latents = encoded.aux["latents_tensor"].to(self.device)
        out = self._ae.decode(latents, chunked=self.chunked)
        # out: (1, 2, T_dec)
        wav = out[0].detach().cpu().float().numpy()
        return AudioSignal(waveform=wav, sample_rate=encoded.aux["native_sr"])

    def perturb_encoded(
        self,
        encoded: EncodedRepresentation,
        level: float,
        rng: np.random.Generator,
    ) -> tuple[EncodedRepresentation, dict[str, Any]]:
        """Add calibrated zero-mean Gaussian noise (sigma = level * std(latents)) to continuous latents."""
        lat_t = encoded.aux["latents_tensor"]
        lat_np = lat_t.float().numpy()
        lat_std = float(np.std(lat_np))
        sigma = float(level * max(lat_std, 1e-6))
        noise = rng.normal(0.0, sigma, size=lat_np.shape).astype(np.float32)
        perturbed_np = lat_np + noise
        perturbed_t = torch.from_numpy(perturbed_np).to(dtype=lat_t.dtype)

        new_aux = dict(encoded.aux)
        new_aux["latents_tensor"] = perturbed_t
        return (
            EncodedRepresentation(
                continuous=perturbed_np,
                codes=None,
                aux=new_aux,
            ),
            {"mode": "gaussian_latent_noise", "level": level, "sigma": sigma, "latent_std": lat_std},
        )
