"""ACE-Step 1.5 1D Convolutional Oobleck VAE (48 kHz stereo, 1920x / 25 Hz, 64-dim continuous) adapter."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

from codec_bench.codecs.base import BaseCodec
from codec_bench.types import AudioSignal, CodecSpec, EncodedRepresentation


class ACEStepVAEAdapter(BaseCodec):
    """ACE-Step 1.5 1D Oobleck VAE via diffusers.AutoencoderOobleck.

    Supports drop-in fine-tuned decoders (e.g. `scragnog/Ace-Step-1.5-ScragVAE`)
    either end-to-end (`repo_id=...`, `subfolder=None`) or as a hybrid swap
    (`decoder_repo_id=...` loaded onto the original encoder).
    """

    def __init__(
        self,
        repo_id: str = "ACE-Music/Ace-Step1.5",
        subfolder: str | None = "vae",
        decoder_repo_id: str | None = None,
        decoder_subfolder: str | None = None,
        codec_name: str | None = None,
        sample_posterior: bool = False,
        device: str = "cuda",
    ) -> None:
        super().__init__(device=device)
        self.repo_id = repo_id
        self.subfolder = subfolder
        self.decoder_repo_id = decoder_repo_id
        self.decoder_subfolder = decoder_subfolder
        self.codec_name = codec_name
        self.sample_posterior = sample_posterior
        self._vae: Any = None
        self._param_count_m: float | None = None
        self._sr = 48000
        self._hop = 1920  # 2 * 4 * 4 * 6 * 10
        self._latent_dim = 64

    def spec(self) -> CodecSpec:
        if self.codec_name:
            name = self.codec_name
        else:
            name = "ace-step-1.5-vae" if not self.sample_posterior else "ace-step-1.5-vae-sample"
        rate_hz = self._sr / self._hop  # 25.0 Hz
        src_desc = f"{self.repo_id}/{self.subfolder}" if self.subfolder else self.repo_id
        if self.decoder_repo_id:
            dec_desc = f"{self.decoder_repo_id}/{self.decoder_subfolder}" if self.decoder_subfolder else self.decoder_repo_id
            src_desc = f"enc={src_desc} + dec={dec_desc}"
        return CodecSpec(
            name=name,
            family="ace-step",
            representation="continuous_ae",
            sample_rate=self._sr,
            channels=2,
            hop_length=self._hop,
            patch_size=None,
            latent_dim=self._latent_dim,
            latent_rate_hz=rate_hz,
            nominal_kbps=None,
            floats_per_sec=self._latent_dim * rate_hz,
            param_count_m=self._param_count_m,
            notes=(
                f"ACE-Step 1.5 1D Oobleck Conv VAE ({src_desc}): "
                f"1920x downsampling (25 Hz, 64-dim Gaussian VAE, stereo 48 kHz, "
                f"{'posterior sample' if self.sample_posterior else 'posterior mode'})."
            ),
        )

    def load(self) -> None:
        from diffusers import AutoencoderOobleck

        kwargs = {"subfolder": self.subfolder} if self.subfolder else {}
        self._vae = AutoencoderOobleck.from_pretrained(self.repo_id, **kwargs).to(
            self.device, dtype=torch.float32
        )
        if self.decoder_repo_id:
            dkw = {"subfolder": self.decoder_subfolder} if self.decoder_subfolder else {}
            dec_vae = AutoencoderOobleck.from_pretrained(self.decoder_repo_id, **dkw)
            dec_sd = {k: v for k, v in dec_vae.state_dict().items() if k.startswith("decoder.")}
            self._vae.load_state_dict(dec_sd, strict=False)
            self._vae.to(self.device, dtype=torch.float32)
            del dec_vae
        self._vae.eval()
        self._param_count_m = sum(p.numel() for p in self._vae.parameters()) / 1e6

    def unload(self) -> None:
        self._vae = None
        super().unload()

    @torch.inference_mode()
    def _encode_native(self, audio: AudioSignal) -> EncodedRepresentation:
        wav = audio.waveform  # (2, T)
        t_orig = wav.shape[-1]
        # Pad right to multiple of hop (1920) so all strided conv/upsample layers align cleanly
        t_pad = int(math.ceil(t_orig / self._hop) * self._hop)
        if t_pad > t_orig:
            wav_in = np.pad(wav, ((0, 0), (0, t_pad - t_orig)), mode="constant")
        else:
            wav_in = wav

        x = torch.from_numpy(wav_in).unsqueeze(0).to(self.device, dtype=torch.float32)  # (1, 2, T_pad)
        dist = self._vae.encode(x, return_dict=True).latent_dist
        z = dist.sample() if self.sample_posterior else dist.mode()  # (1, 64, T_lat)
        post_std = float(dist.std.mean().item()) if hasattr(dist, "std") else None

        z_cpu = z.detach().cpu().float()
        return EncodedRepresentation(
            continuous=z_cpu.numpy(),
            codes=None,
            aux={
                "latents_tensor": z_cpu,
                "native_sr": self._sr,
                "posterior_mean_std": post_std,
            },
        )

    @torch.inference_mode()
    def _decode_native(self, encoded: EncodedRepresentation) -> AudioSignal:
        z = encoded.aux["latents_tensor"].to(self.device, dtype=torch.float32)
        out = self._vae.decode(z, return_dict=True).sample  # (1, 2, T_dec)
        wav = out[0].detach().cpu().float().numpy()
        return AudioSignal(waveform=wav, sample_rate=encoded.aux["native_sr"])

    def perturb_encoded(
        self,
        encoded: EncodedRepresentation,
        level: float,
        rng: np.random.Generator,
    ) -> tuple[EncodedRepresentation, dict[str, Any]]:
        """Add calibrated zero-mean Gaussian noise (sigma = level * std(latents)) to continuous VAE latents."""
        lat_t = encoded.aux["latents_tensor"]
        lat_np = lat_t.float().numpy()
        lat_std = float(np.std(lat_np))
        sigma = float(level * max(lat_std, 1e-6))
        noise = rng.normal(0.0, sigma, size=lat_np.shape).astype(np.float32)
        pert_np = lat_np + noise
        new_aux = dict(encoded.aux)
        new_aux["latents_tensor"] = torch.from_numpy(pert_np).to(dtype=lat_t.dtype)
        return (
            EncodedRepresentation(continuous=pert_np, codes=None, aux=new_aux),
            {"mode": "gaussian_latent_noise", "level": level, "sigma": sigma, "latent_std": lat_std},
        )
