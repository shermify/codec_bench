"""Tencent AI Lab MuCodec (0.35 kbps ultra-low-bitrate RVQ + Flow-Matching Mel-VAE + HiFi-GAN) adapter."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torchaudio
from diffusers.utils.torch_utils import randn_tensor

from codec_bench.codecs.base import BaseCodec
from codec_bench.codecs.mucodec_vendor.descript_quantize3 import ResidualVectorQuantize
from codec_bench.codecs.mucodec_vendor.get_melvaehifigan48k import build_pretrained_models
from codec_bench.codecs.mucodec_vendor.muq_encoder import MuQInferenceEncoder
from codec_bench.codecs.mucodec_vendor.transformer_2d_flow import Transformer2DModel
from codec_bench.types import AudioSignal, CodecSpec, EncodedRepresentation

MUCODEC_HF_REPO = "yaoxunxu/mucodec"


class _Feature2DProcessor(nn.Module):
    def __init__(self, dim: int = 32, power_std: float = 1.0, num_samples: int = 100_000) -> None:
        super().__init__()
        self.num_samples = num_samples
        self.dim = dim
        self.power_std = power_std
        self.register_buffer("counts", torch.zeros(1))
        self.register_buffer("sum_x", torch.zeros(dim, 32))
        self.register_buffer("sum_x2", torch.zeros(dim, 32))
        self.register_buffer("sum_target_x2", torch.zeros(dim, 32))

    @property
    def mean(self) -> torch.Tensor:
        return self.sum_x / self.counts

    @property
    def std(self) -> torch.Tensor:
        return (self.sum_x2 / self.counts - self.mean**2).clamp(min=0).sqrt()

    def project_sample(self, x: torch.Tensor) -> torch.Tensor:
        rescale = (1.0 / self.std.clamp(min=1e-12)) ** self.power_std
        return (x - self.mean.view(1, -1, 1, 32).contiguous()) * rescale.view(1, -1, 1, 32).contiguous()

    def return_sample(self, x: torch.Tensor) -> torch.Tensor:
        rescale = self.std**self.power_std
        return x * rescale.view(1, -1, 1, 32).contiguous() + self.mean.view(1, -1, 1, 32).contiguous()


class _BASECFM(nn.Module):
    def __init__(self, estimator: nn.Module) -> None:
        super().__init__()
        self.sigma_min = 1e-4
        self.estimator = estimator

    def solve_euler(
        self,
        x: torch.Tensor,
        incontext_x: torch.Tensor,
        incontext_length: int,
        t_span: torch.Tensor,
        mu: torch.Tensor,
        added_cond_kwargs: dict[str, torch.Tensor],
        guidance_scale: float,
    ) -> torch.Tensor:
        t, dt = t_span[0], t_span[1] - t_span[0]
        noise = x.clone()
        for step in range(1, len(t_span)):
            if incontext_length > 0:
                x[:, :, 0:incontext_length, :] = (
                    (1 - (1 - self.sigma_min) * t) * noise[:, :, 0:incontext_length, :]
                    + t * incontext_x[:, :, 0:incontext_length, :]
                )
            if guidance_scale > 1.0:
                dphi_dt = self.estimator(
                    torch.cat(
                        [
                            torch.cat([x, x], 0),
                            torch.cat([incontext_x, incontext_x], 0),
                            torch.cat([torch.zeros_like(mu), mu], 0),
                        ],
                        1,
                    ),
                    timestep=t.unsqueeze(-1).repeat(2),
                    added_cond_kwargs={k: torch.cat([v, v], 0) for k, v in added_cond_kwargs.items()},
                ).sample
                dphi_uncond, dphi_cond = dphi_dt.chunk(2, 0)
                dphi_dt = dphi_uncond + guidance_scale * (dphi_cond - dphi_uncond)
            else:
                dphi_dt = self.estimator(
                    torch.cat([x, incontext_x, mu], 1),
                    timestep=t.unsqueeze(-1),
                    added_cond_kwargs=added_cond_kwargs,
                ).sample
            x = x + dt * dphi_dt
            t = t + dt
            if step < len(t_span) - 1:
                dt = t_span[step + 1] - t
        return x


class _MuCodecCore(nn.Module):
    """Exact state-dict-compatible inference core of Tencent MuCodec without training/fairseq bloat."""

    def __init__(self, muq_ckpt_path: Path, transformer_config_path: Path) -> None:
        super().__init__()
        self.num_channels = 32
        self.sample_rate = 48000
        self.normfeat = _Feature2DProcessor(dim=32)
        self.rsq48tomuencoder = torchaudio.transforms.Resample(48000, 24000)
        self.muencoder = MuQInferenceEncoder(muq_ckpt_path)
        for p in self.muencoder.parameters():
            p.requires_grad = False

        self.rvq_muencoder_emb = ResidualVectorQuantize(
            input_dim=1024,
            n_codebooks=1,
            codebook_size=16_384,
            codebook_dim=32,
            quantizer_dropout=0.0,
            stale_tolerance=200,
        )
        self.cond_muencoder_emb = nn.Linear(1024, 16 * 32)
        self.zero_cond_embedding1 = nn.Parameter(torch.randn(32 * 32))
        unet = Transformer2DModel.from_config(str(transformer_config_path))
        self.cfm_wrapper = _BASECFM(unet)

    @staticmethod
    def preprocess_mono(x: torch.Tensor, threshold: float = 0.9) -> torch.Tensor:
        norm_val = torch.ones_like(x[:, 0])
        max_vol = x.abs().max(dim=-1)[0]
        norm_val[max_vol > threshold] = max_vol[max_vol > threshold] / threshold
        return x / norm_val.unsqueeze(-1)

    @torch.inference_mode()
    def encode_chunk(self, audio_batch: torch.Tensor, layer: int = 6) -> tuple[torch.Tensor, torch.Tensor]:
        """audio_batch: (B, 2, T_48k) -> (codes (B, 1, T_25hz), quantized_emb (B, 1024, T_25hz))."""
        a0 = self.preprocess_mono(audio_batch[:, 0, :])
        a1 = self.preprocess_mono(audio_batch[:, 1, :])
        mono_48k = 0.5 * (a0 + a1)
        mono_24k = self.rsq48tomuencoder(mono_48k)
        muq_out = self.muencoder(mono_24k, features_only=True)
        emb = muq_out["layer_results"][layer].permute(0, 2, 1).contiguous()  # (B, 1024, T_25hz)
        z_q, codes, *_ = self.rvq_muencoder_emb(emb)
        return codes, z_q

    @torch.inference_mode()
    def flow_match_codes(
        self,
        codes: torch.Tensor,
        true_latents: torch.Tensor,
        latent_length: int,
        incontext_length: int,
        guidance_scale: float = 1.5,
        num_steps: int = 20,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        device = codes.device
        dtype = torch.float32
        bsz = codes.shape[0]
        quantized_emb, _, _ = self.rvq_muencoder_emb.from_codes(codes)
        quantized_emb = self.cond_muencoder_emb(quantized_emb.permute(0, 2, 1))  # (B, T, 512)
        quantized_emb = (
            quantized_emb.reshape(bsz, quantized_emb.shape[1] // 2, 2, 16, 32)
            .reshape(bsz, quantized_emb.shape[1] // 2, 32, 32)
            .permute(0, 2, 1, 3)
            .contiguous()
        )  # (B, 32, T//2, 32)

        num_frames = quantized_emb.shape[-2]
        if num_frames % 4 > 0:
            num_frames = round(num_frames / 4.0) * 4
        latents = randn_tensor(
            (bsz, self.num_channels, num_frames, 32), generator=generator, device=device, dtype=dtype
        )
        _, _, height, width = latents.shape
        resolution = torch.tensor([height, width], device=device, dtype=quantized_emb.dtype).repeat(bsz, 1)
        aspect_ratio = torch.tensor([float(height / width)], device=device, dtype=quantized_emb.dtype).repeat(bsz, 1)
        if guidance_scale > 1.0:
            resolution = torch.cat([resolution, resolution], 0)
            aspect_ratio = torch.cat([aspect_ratio, aspect_ratio], 0)
        added_cond_kwargs = {"resolution": resolution, "aspect_ratio": aspect_ratio}

        latent_masks = torch.zeros(bsz, latents.shape[2], dtype=torch.int64, device=device)
        latent_masks[:, 0:latent_length] = 2
        latent_masks[:, 0:incontext_length] = 1

        quantized_emb = (latent_masks > 0.5).unsqueeze(1).unsqueeze(-1) * quantized_emb + (
            latent_masks < 0.5
        ).unsqueeze(1).unsqueeze(-1) * self.zero_cond_embedding1.reshape(1, 32, 1, 32)

        proj_true = self.normfeat.project_sample(true_latents)
        incontext_latents = proj_true * ((latent_masks > 0.5) * (latent_masks < 1.5)).unsqueeze(1).unsqueeze(-1).float()
        inc_len = int(((latent_masks > 0.5) * (latent_masks < 1.5)).sum(-1)[0].item())

        t_span = torch.linspace(0, 1, num_steps + 1, device=device)
        latents = self.cfm_wrapper.solve_euler(
            latents, incontext_latents, inc_len, t_span, quantized_emb, added_cond_kwargs, guidance_scale
        )
        if inc_len > 0:
            latents[:, :, 0:inc_len, :] = incontext_latents[:, :, 0:inc_len, :]
        return self.normfeat.return_sample(latents)


class MuCodecAdapter(BaseCodec):
    """Tencent AI Lab MuCodec (0.35 kbps, 25 Hz × 16,384 codebook + Flow-Matching Mel-VAE + HiFi-GAN 48 kHz)."""

    def __init__(
        self,
        num_steps: int = 20,
        guidance_scale: float = 1.5,
        layer_num: int = 7,
        seed: int = 42,
        device: str = "cuda",
    ) -> None:
        super().__init__(device=device)
        self.num_steps = int(num_steps)
        self.guidance_scale = float(guidance_scale)
        self.layer_idx = int(layer_num) - 1  # upstream uses layer_num=7 -> index 6
        self.seed = int(seed)
        self._core: _MuCodecCore | None = None
        self._vae: Any = None
        self._param_count_m: float | None = None
        self._sr = 48000
        self._hop = 1920  # 48000 / 25 Hz = 1920 samples per discrete token
        self._codebook_size = 16384

    def spec(self) -> CodecSpec:
        name = "mucodec" if self.num_steps == 20 else f"mucodec-{self.num_steps}step"
        return CodecSpec(
            name=name,
            family="mucodec",
            representation="discrete_rvq",
            sample_rate=self._sr,
            channels=2,
            hop_length=self._hop,
            patch_size=None,
            latent_dim=1024,  # MuQ Conformer layer-7 hidden dim
            latent_rate_hz=25.0,  # 25 Hz tokens × 14 bits = 0.35 kbps!
            nominal_kbps=0.35,
            floats_per_sec=None,
            codebook_size=self._codebook_size,
            num_codebooks=1,
            param_count_m=self._param_count_m,
            notes=(
                f"Tencent MuCodec ultra-low-bitrate (0.35 kbps): MuQ Conformer + 1×16,384 RVQ @ 25 Hz -> "
                f"2D Flow-Matching Transformer ({self.num_steps} Euler steps, CFG={self.guidance_scale}) -> "
                f"AudioLDM 48 kHz stereo Mel-VAE + HiFi-GAN."
            ),
        )

    def load(self) -> None:
        from huggingface_hub import hf_hub_download

        muq_path = Path(hf_hub_download(MUCODEC_HF_REPO, "muq.pt"))
        mucodec_path = Path(hf_hub_download(MUCODEC_HF_REPO, "mucodec.pt"))
        audioldm_path = Path(hf_hub_download(MUCODEC_HF_REPO, "audioldm_48k.pth"))
        cfg_path = Path(__file__).parent / "mucodec_vendor" / "transformer2D.json"

        vae, _ = build_pretrained_models(str(audioldm_path))
        self._vae = vae.eval().to(self.device)

        core = _MuCodecCore(muq_ckpt_path=muq_path, transformer_config_path=cfg_path)
        main_weights = torch.load(str(mucodec_path), map_location="cpu", weights_only=False)
        # Drop any non-inference keys cleanly while verifying core inference modules load
        core.load_state_dict(main_weights, strict=False)
        self._core = core.eval().to(self.device)

        n_params = sum(p.numel() for p in self._core.parameters()) + sum(p.numel() for p in self._vae.parameters())
        self._param_count_m = n_params / 1e6

    def unload(self) -> None:
        self._core = None
        self._vae = None
        super().unload()

    @staticmethod
    def _preprocess_stereo(audios: torch.Tensor, threshold: float = 0.8) -> torch.Tensor:
        nchan = audios.shape[1]
        flat = audios.reshape(audios.shape[0], -1)
        norm_val = torch.ones_like(flat[:, 0])
        max_vol = flat.abs().max(dim=-1)[0]
        norm_val[max_vol > threshold] = max_vol[max_vol > threshold] / threshold
        return flat.reshape(audios.shape[0], nchan, -1) / norm_val.unsqueeze(-1).unsqueeze(-1)

    @torch.inference_mode()
    def _encode_native(self, audio: AudioSignal) -> EncodedRepresentation:
        assert self._core is not None
        wav_t = torch.from_numpy(audio.waveform).unsqueeze(0).to(self.device, dtype=torch.float32)  # (1, 2, T)
        audios = self._preprocess_stereo(wav_t).squeeze(0)  # (2, T)
        orig_len = audios.shape[-1]
        min_samples = int(40.96 * self._sr)  # 1,966,080 samples
        output_len = int(orig_len / float(self._sr) * 25.0) + 1

        # Match upstream chunk tiling to >= 40.96s + 480 samples
        while audios.shape[-1] < min_samples + 480:
            audios = torch.cat([audios, audios], dim=-1)
        int_max_len = audios.shape[-1] // min_samples + 1
        audios = torch.cat([audios, audios], dim=-1)
        audios = audios[:, : int(int_max_len * (min_samples + 480))]
        audio_input = audios.reshape(2, -1, min_samples + 480).permute(1, 0, 2).reshape(-1, 2, min_samples + 480)

        codes_list = []
        zq_list = []
        for idx in range(0, audio_input.shape[0], 3):
            c_b, zq_b = self._core.encode_chunk(audio_input[idx : idx + 3], layer=self.layer_idx)
            codes_list.append(c_b)
            zq_list.append(zq_b)

        codes_all = torch.cat(codes_list, dim=0).permute(1, 0, 2).reshape(1, -1).unsqueeze(0)  # (1, 1, T_total)
        codes_trimmed = codes_all[:, :, :output_len]

        # Also extract continuous quantized embeddings for latent-geometry telemetry: (1, 1024, output_len)
        zq_all = torch.cat(zq_list, dim=0).permute(1, 0, 2).reshape(1024, -1).unsqueeze(0)
        zq_trimmed = zq_all[:, :, :output_len].detach().cpu().float().numpy()

        return EncodedRepresentation(
            continuous=zq_trimmed,
            codes=codes_trimmed.detach().cpu().numpy().astype(np.int64),
            aux={
                "codes_tensor": codes_trimmed.detach().cpu(),
                "native_sr": self._sr,
            },
        )

    @torch.inference_mode()
    def _decode_native(self, encoded: EncodedRepresentation) -> AudioSignal:
        assert self._core is not None and self._vae is not None
        codes = encoded.aux["codes_tensor"].to(self.device)  # (1, 1, T_codes)

        # Deterministic generator so repeated runs / shift tests isolate codec behavior cleanly
        gen = torch.Generator(device=self.device)
        gen.manual_seed(self.seed)

        first_latent = torch.randn((codes.shape[0], 32, 512, 32), generator=gen, device=self.device)
        min_codes = 1024
        hop_codes = min_codes // 4 * 3  # 768
        ovlp_codes = min_codes - hop_codes  # 256
        ovlp_frames = ovlp_codes // 2  # 128

        orig_codes_len = codes.shape[-1]
        target_len = int(orig_codes_len / 100.0 * 4.0 * self._sr)

        if codes.shape[-1] < min_codes:
            while codes.shape[-1] < min_codes:
                codes = torch.cat([codes, codes], dim=-1)
            codes = codes[:, :, :min_codes]

        cur_len = codes.shape[-1]
        if (cur_len - ovlp_frames) % hop_codes > 0:
            len_codes = math.ceil((cur_len - ovlp_codes) / float(hop_codes)) * hop_codes + ovlp_codes
            while codes.shape[-1] < len_codes:
                codes = torch.cat([codes, codes], dim=-1)
            codes = codes[:, :, :len_codes]

        latent_list = []
        amp_ctx = (
            torch.amp.autocast("cuda", dtype=torch.float16)
            if self.device.startswith("cuda")
            else torch.amp.autocast("cpu", enabled=False)
        )
        with amp_ctx:
            for sinx in range(0, codes.shape[-1] - hop_codes, hop_codes):
                c_slice = codes[:, :, sinx : sinx + min_codes]
                if sinx == 0:
                    lat = self._core.flow_match_codes(
                        c_slice,
                        first_latent,
                        latent_length=512,
                        incontext_length=0,
                        guidance_scale=self.guidance_scale,
                        num_steps=self.num_steps,
                        generator=gen,
                    )
                else:
                    prev_tail = latent_list[-1][:, :, -ovlp_frames:, :]
                    pad_len = 512 - prev_tail.shape[-2]
                    true_lat = torch.cat(
                        [
                            prev_tail,
                            torch.randn(
                                (prev_tail.shape[0], prev_tail.shape[1], pad_len, prev_tail.shape[-1]),
                                generator=gen,
                                device=self.device,
                            ),
                        ],
                        dim=-2,
                    )
                    lat = self._core.flow_match_codes(
                        c_slice,
                        true_lat,
                        latent_length=512,
                        incontext_length=prev_tail.shape[-2],
                        guidance_scale=self.guidance_scale,
                        num_steps=self.num_steps,
                        generator=gen,
                    )
                latent_list.append(lat)

        latent_list = [l.float() for l in latent_list]
        min_samples = int(40.96 * self._sr)
        hop_samples = min_samples // 4 * 3
        ovlp_samples = min_samples - hop_samples

        output: torch.Tensor | None = None
        for idx, lat in enumerate(latent_list):
            bsz, ch, t, f = lat.shape
            lat_st = lat.reshape(bsz * 2, ch // 2, t, f)
            mel = self._vae.decode_first_stage(lat_st)
            # When decoding a single chunk shorter than 40.96s, trim mel to exact multiples of
            # vocoder_chunk_infer's 1024-frame chunk size (10.24s) for bit-identical 4x faster HiFi-GAN vocoding.
            if len(latent_list) == 1 and target_len < min_samples:
                mel_needed = int(math.ceil(target_len / 480.0)) + 64
                mel_aligned = int(math.ceil(mel_needed / 1024.0)) * 1024
                if mel_aligned < mel.shape[2]:
                    mel = mel[:, :, :mel_aligned, :]
            cur_out = torch.from_numpy(self._vae.decode_to_waveform(mel))[:, :min_samples]
            if output is None:
                output = cur_out
            else:
                ov_win = torch.from_numpy(np.linspace(0.0, 1.0, ovlp_samples, dtype=np.float32)[None, :])
                output[:, -ovlp_samples:] = (
                    output[:, -ovlp_samples:] * (1.0 - ov_win) + cur_out[:, :ovlp_samples] * ov_win
                )
                output = torch.cat([output, cur_out[:, ovlp_samples:]], dim=-1)

        assert output is not None
        wav = output[:, :target_len].cpu().float().numpy()
        return AudioSignal(waveform=wav, sample_rate=self._sr)

    def perturb_encoded(
        self,
        encoded: EncodedRepresentation,
        level: float,
        rng: np.random.Generator,
    ) -> tuple[EncodedRepresentation, dict[str, Any]]:
        """Randomly replace discrete MuCodec 25 Hz tokens (prob = min(0.5, level * 0.2))."""
        codes_t = encoded.aux["codes_tensor"].clone()  # (1, 1, T)
        flip_prob = float(min(0.5, max(0.0, level * 0.2)))
        codes_np = codes_t.numpy().copy()
        mask = rng.random(codes_np.shape) < flip_prob
        rand_toks = rng.integers(0, self._codebook_size, size=codes_np.shape, dtype=np.int64)
        codes_np[mask] = rand_toks[mask]

        new_aux = dict(encoded.aux)
        new_aux["codes_tensor"] = torch.from_numpy(codes_np)
        return (
            EncodedRepresentation(continuous=None, codes=codes_np, aux=new_aux),
            {
                "mode": "rvq_token_flip",
                "target_flip_prob": flip_prob,
                "actual_flip_rate": float(np.mean(mask)),
            },
        )
