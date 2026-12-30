"""Sony CSL Paris Music2Latent (Complex-STFT Consistency Autoencoder, GAN-free) adapter."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from codec_bench.codecs.base import BaseCodec
from codec_bench.types import AudioSignal, CodecSpec, EncodedRepresentation


class Music2LatentAdapter(BaseCodec):
    """Sony CSL Paris Music2Latent Consistency Autoencoder (44.1 kHz, 4096x / 10.77 Hz, 64d/ch, GAN-free)."""

    def __init__(
        self,
        denoising_steps: int = 1,
        seed: int = 42,
        device: str = "cuda",
    ) -> None:
        super().__init__(device=device)
        self.denoising_steps = int(denoising_steps)
        self.seed = int(seed)
        self._encdec: Any = None
        self._param_count_m: float | None = None
        self._sr = 44100
        self._hop = 4096  # 512 STFT hop * 8x temporal downsampling = 10.7666 Hz
        self._latent_dim_per_ch = 64

    def spec(self) -> CodecSpec:
        name = "music2latent" if self.denoising_steps == 1 else f"music2latent-{self.denoising_steps}step"
        rate_hz = self._sr / self._hop
        # Stereo encodes L and R as independent 64-dim streams -> 128 floats per stereo frame
        stereo_dim = self._latent_dim_per_ch * 2
        return CodecSpec(
            name=name,
            family="music2latent",
            representation="continuous_ae",
            sample_rate=self._sr,
            channels=2,
            hop_length=self._hop,
            patch_size=512,  # STFT hop
            latent_dim=stereo_dim,
            latent_rate_hz=rate_hz,
            nominal_kbps=None,
            floats_per_sec=stereo_dim * rate_hz,
            param_count_m=self._param_count_m,
            notes=(
                f"Sony CSL Music2Latent v1 Consistency Autoencoder (GAN-free, complex STFT domain, "
                f"{self.denoising_steps}-step consistency decoding, 4096x / {rate_hz:.2f} Hz, "
                f"64d×2 stereo = {stereo_dim}d @ 44.1 kHz). Note: Music2Latent2 weights remain unreleased."
            ),
        )

    def load(self) -> None:
        from huggingface_hub import hf_hub_download
        from music2latent import EncoderDecoder

        ckpt_path = hf_hub_download("SonyCSLParis/music2latent", "music2latent.pt")
        self._encdec = EncoderDecoder(load_path_inference=ckpt_path, device=self.device)
        self._encdec.gen.eval()
        self._param_count_m = sum(p.numel() for p in self._encdec.gen.parameters()) / 1e6

    def unload(self) -> None:
        self._encdec = None
        super().unload()

    @torch.inference_mode()
    def _encode_native(self, audio: AudioSignal) -> EncodedRepresentation:
        # Note: despite upstream docstring, music2latent.encode_audio_inference expects (channels, samples)
        # and crops length to a multiple of 4096 + 3*512; pad right so the full clip is preserved.
        wav = audio.waveform.astype(np.float32)  # (2, T)
        t_orig = wav.shape[-1]
        step = self._hop  # 4096
        extra = 3 * 512
        n_blocks = int(np.ceil(max(0, t_orig - extra) / step)) + 1
        t_pad = n_blocks * step + extra
        if t_pad > t_orig:
            wav = np.pad(wav, ((0, 0), (0, t_pad - t_orig)), mode="constant")

        lat = self._encdec.encode(wav)  # torch.Tensor shape (2, 64, T_lat)
        if isinstance(lat, torch.Tensor):
            lat_t = lat.detach().cpu().float()
        else:
            lat_t = torch.from_numpy(np.asarray(lat, dtype=np.float32))

        # Flatten stereo channels into (1, 128, T_lat) for unified latent geometry telemetry
        c, d, t_lat = lat_t.shape
        cont_unified = lat_t.reshape(1, c * d, t_lat).numpy()

        return EncodedRepresentation(
            continuous=cont_unified,
            codes=None,
            aux={
                "latents_tensor": lat_t,  # preserve (2, 64, T_lat) for music2latent.decode
                "native_sr": self._sr,
            },
        )

    @torch.inference_mode()
    def _decode_native(self, encoded: EncodedRepresentation) -> AudioSignal:
        lat_t = encoded.aux["latents_tensor"].to(self.device)
        # Seed consistency noise deterministically so shift/perturbation diagnostics isolate model behavior
        torch.manual_seed(self.seed)
        if self.device.startswith("cuda"):
            torch.cuda.manual_seed_all(self.seed)

        dec = self._encdec.decode(lat_t, denoising_steps=self.denoising_steps)
        if isinstance(dec, torch.Tensor):
            dec_np = dec.detach().cpu().float().numpy()
        else:
            dec_np = np.asarray(dec, dtype=np.float32)

        # music2latent.decode returns (channels, samples) or (samples, channels) depending on version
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
        """Add calibrated zero-mean Gaussian noise (sigma = level * std(latents)) to consistency latents."""
        lat_t = encoded.aux["latents_tensor"]
        lat_np = lat_t.float().numpy()
        lat_std = float(np.std(lat_np))
        sigma = float(level * max(lat_std, 1e-6))
        noise = rng.normal(0.0, sigma, size=lat_np.shape).astype(np.float32)
        pert_np = lat_np + noise
        c, d, t_lat = pert_np.shape

        new_aux = dict(encoded.aux)
        new_aux["latents_tensor"] = torch.from_numpy(pert_np).to(dtype=lat_t.dtype)
        return (
            EncodedRepresentation(continuous=pert_np.reshape(1, c * d, t_lat), codes=None, aux=new_aux),
            {"mode": "gaussian_latent_noise", "level": level, "sigma": sigma, "latent_std": lat_std},
        )
