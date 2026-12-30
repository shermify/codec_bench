"""Sony CSL Paris CoDiCodec (Joint-Stereo GAN-Free Consistency Autoencoder, Continuous & FSQ Discrete) adapter."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from codec_bench.codecs.base import BaseCodec
from codec_bench.types import AudioSignal, CodecSpec, EncodedRepresentation


class CoDiCodecAdapter(BaseCodec):
    """Sony CSL Paris CoDiCodec (arXiv:2509.09836): unified continuous & 2.38 kbps FSQ discrete stereo codec."""

    def __init__(
        self,
        discrete: bool = False,
        mode: str = "parallel",
        denoising_steps: int | None = None,
        seed: int = 42,
        device: str = "cuda",
    ) -> None:
        super().__init__(device=device)
        self.discrete = bool(discrete)
        self.mode = mode  # "parallel" (5 steps default) or "ar" (2 steps default)
        self.denoising_steps = denoising_steps
        self.seed = int(seed)
        self._encdec: Any = None
        self._param_count_m: float | None = None
        self._sr = 48000
        self._hop = 4096  # ~11.72 Hz @ 48 kHz (64-dim continuous = 128x stereo compression)
        self._latent_dim = 64
        self._fsq_codebook_size = 11**4  # 14,641 from fsq_levels=[11, 11, 11, 11]

    def spec(self) -> CodecSpec:
        rate_hz = self._sr / self._hop  # 11.71875 Hz
        if self.discrete:
            name = "codicodec-discrete" if self.mode == "parallel" else f"codicodec-discrete-{self.mode}"
            return CodecSpec(
                name=name,
                family="codicodec",
                representation="discrete_fsq",
                sample_rate=self._sr,
                channels=2,
                hop_length=self._hop,
                patch_size=1024,
                latent_dim=self._latent_dim,
                latent_rate_hz=rate_hz,
                nominal_kbps=2.38,
                floats_per_sec=None,
                codebook_size=self._fsq_codebook_size,
                num_codebooks=16,  # 64d / 4d per FSQ token = 16 FSQ tokens per ~11.7 Hz step
                param_count_m=self._param_count_m,
                notes=(
                    f"Sony CSL CoDiCodec FSQ-discrete mode ({self.mode} consistency decode, GAN-free joint stereo 48 kHz, "
                    f"2.38 kbps, FSQ [11,11,11,11] = {self._fsq_codebook_size} vocab)."
                ),
            )
        else:
            name = "codicodec" if self.mode == "parallel" else f"codicodec-{self.mode}"
            return CodecSpec(
                name=name,
                family="codicodec",
                representation="continuous_ae",
                sample_rate=self._sr,
                channels=2,
                hop_length=self._hop,
                patch_size=1024,
                latent_dim=self._latent_dim,
                latent_rate_hz=rate_hz,
                nominal_kbps=None,
                floats_per_sec=self._latent_dim * rate_hz,
                param_count_m=self._param_count_m,
                notes=(
                    f"Sony CSL CoDiCodec continuous mode ({self.mode} consistency decode, GAN-free joint stereo 48 kHz, "
                    f"~{rate_hz:.2f} Hz × 64d = {self._latent_dim * rate_hz:.0f} floats/s, 128x compression)."
                ),
            )

    def load(self) -> None:
        from codicodec import EncoderDecoder

        self._encdec = EncoderDecoder(device=self.device)
        self._encdec.gen.eval()
        self._param_count_m = sum(p.numel() for p in self._encdec.gen.parameters()) / 1e6

    def unload(self) -> None:
        self._encdec = None
        super().unload()

    @torch.inference_mode()
    def _encode_native(self, audio: AudioSignal) -> EncodedRepresentation:
        # CoDiCodec expects [audio_channels, waveform_samples]
        wav = audio.waveform.astype(np.float32)  # (2, T)
        raw_lat = self._encdec.encode(wav, discrete=self.discrete)
        if isinstance(raw_lat, torch.Tensor):
            lat_t = raw_lat.detach().cpu()
        else:
            lat_t = torch.from_numpy(np.asarray(raw_lat))

        if self.discrete:
            # Discrete indices shape is typically (T_chunks, N_tokens) -> map to (1, K, T_frames) for telemetry
            arr = lat_t.numpy().astype(np.int64)
            flat_1d = arr.reshape(-1)
            # Group into 16 parallel FSQ token streams if divisible, else 1 stream
            if len(flat_1d) >= 16 and len(flat_1d) % 16 == 0:
                codes_3d = flat_1d.reshape(-1, 16).T[np.newaxis, :, :]  # (1, 16, T_steps)
            else:
                codes_3d = flat_1d[np.newaxis, np.newaxis, :]
            return EncodedRepresentation(
                continuous=None,
                codes=codes_3d,
                aux={"raw_latent": lat_t, "native_sr": self._sr},
            )
        else:
            # Continuous shape: (T_chunks, L_per_chunk, D=64) -> flatten time to (1, D, T_total)
            arr = lat_t.float().numpy()
            if arr.ndim == 3:
                d = arr.shape[-1]
                cont = arr.reshape(-1, d).T[np.newaxis, :, :]  # (1, D, T_total)
            elif arr.ndim == 2:
                cont = arr.T[np.newaxis, :, :]
            else:
                cont = arr[np.newaxis, np.newaxis, :]
            return EncodedRepresentation(
                continuous=cont,
                codes=None,
                aux={"raw_latent": lat_t, "native_sr": self._sr},
            )

    @torch.inference_mode()
    def _decode_native(self, encoded: EncodedRepresentation) -> AudioSignal:
        lat_t = encoded.aux["raw_latent"].to(self.device)
        # Seed consistency noise deterministically for reproducible shift/perturbation forensics
        torch.manual_seed(self.seed)
        if self.device.startswith("cuda"):
            torch.cuda.manual_seed_all(self.seed)

        dec = self._encdec.decode(lat_t, mode=self.mode, denoising_steps=self.denoising_steps)
        if isinstance(dec, torch.Tensor):
            dec_np = dec.detach().cpu().float().numpy()
        else:
            dec_np = np.asarray(dec, dtype=np.float32)

        dec_np = np.squeeze(dec_np)
        if dec_np.ndim == 2:
            if dec_np.shape[0] == 2 and dec_np.shape[1] > 2:
                wav = dec_np
            elif dec_np.shape[1] == 2 and dec_np.shape[0] > 2:
                wav = dec_np.T
            else:
                wav = dec_np
        else:
            wav = dec_np[np.newaxis, :]

        return AudioSignal(waveform=np.ascontiguousarray(wav, dtype=np.float32), sample_rate=self._sr)

    def perturb_encoded(
        self,
        encoded: EncodedRepresentation,
        level: float,
        rng: np.random.Generator,
    ) -> tuple[EncodedRepresentation, dict[str, Any]]:
        raw_t = encoded.aux["raw_latent"]
        if self.discrete:
            flip_prob = float(min(0.5, max(0.0, level * 0.2)))
            arr = raw_t.numpy().copy()
            mask = rng.random(arr.shape) < flip_prob
            rand_toks = rng.integers(0, self._fsq_codebook_size, size=arr.shape, dtype=arr.dtype)
            arr[mask] = rand_toks[mask]
            new_aux = dict(encoded.aux)
            new_aux["raw_latent"] = torch.from_numpy(arr)
            return (
                EncodedRepresentation(continuous=None, codes=None, aux=new_aux),
                {"mode": "fsq_token_flip", "target_flip_prob": flip_prob, "actual_flip_rate": float(np.mean(mask))},
            )
        else:
            arr = raw_t.float().numpy()
            lat_std = float(np.std(arr))
            sigma = float(level * max(lat_std, 1e-6))
            pert = (arr + rng.normal(0.0, sigma, size=arr.shape)).astype(np.float32)
            new_aux = dict(encoded.aux)
            new_aux["raw_latent"] = torch.from_numpy(pert).to(dtype=raw_t.dtype)
            return (
                EncodedRepresentation(continuous=None, codes=None, aux=new_aux),
                {"mode": "gaussian_latent_noise", "level": level, "sigma": sigma, "latent_std": lat_std},
            )
