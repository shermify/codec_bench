"""Tencent AI Lab LeVo 2 (SongGeneration 2) codec adapters:

1. `LeVo2VAEAdapter` (`levo2-vae`, `levo2-vae-sample`):
   48 kHz stereo 1920x Oobleck 1D VAE (`autoencoder_music_1320k.ckpt`, 25 Hz x 64d continuous).
2. `LeVo2MixedAdapter` (`levo2-mixed`, `levo2-mixed-10step`):
   Mixed tokenizer (`MusicFM` layer 6 -> 1x16,384 RVQ @ 25 Hz = 0.35 kbps) ->
   39L x 1200d ReFlow GPT-2 mixed decoder -> LeVo 2 Stereo VAE.
3. `LeVo2DualAdapter` (`levo2-dual`, `levo2-dual-10step`):
   HTDemucs vocal/bgm stem split -> Dual `MusicFM` tokenizer (vocal layer 7 + bgm layer 3,
   2x16,384 RVQ @ 25 Hz = 0.70 kbps) -> 16L x 2200d ReFlow GPT-2 joint decoder -> LeVo 2 Stereo VAE.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torchaudio
from diffusers import AutoencoderOobleck
from diffusers.utils.torch_utils import randn_tensor

from codec_bench.codecs.base import BaseCodec
from codec_bench.codecs.levo2_vendor.components import (
    Feature1DProcessor,
    HTDemucsSeparator,
    MusicFMBestRQEncoder,
    get_levo2_runtime_dir,
    load_levo2_oobleck_vae,
    load_safetensors_cpu,
)
from codec_bench.codecs.levo2_vendor.gpt2_reflow import ReflowGPT2Config, ReflowGPT2Model
from codec_bench.codecs.mucodec_vendor.descript_quantize3 import ResidualVectorQuantize
from codec_bench.types import AudioSignal, CodecSpec, EncodedRepresentation


def _preprocess_mono_channel(x: torch.Tensor, threshold: float = 0.9) -> torch.Tensor:
    norm_val = torch.ones_like(x[:, 0])
    max_vol = x.abs().max(dim=-1)[0]
    norm_val[max_vol > threshold] = max_vol[max_vol > threshold] / threshold
    return x / norm_val.unsqueeze(-1)


def _preprocess_stereo_peak(audios: torch.Tensor, threshold: float = 0.8) -> torch.Tensor:
    nchan = audios.shape[1]
    flat = audios.reshape(audios.shape[0], -1)
    norm_val = torch.ones_like(flat[:, 0])
    max_vol = flat.abs().max(dim=-1)[0]
    norm_val[max_vol > threshold] = max_vol[max_vol > threshold] / threshold
    return flat.reshape(audios.shape[0], nchan, -1) / norm_val.unsqueeze(-1).unsqueeze(-1)


def _solve_euler_reflow(
    estimator: ReflowGPT2Model,
    x: torch.Tensor,
    latent_mask_input: torch.Tensor,
    incontext_x: torch.Tensor,
    incontext_length: int,
    t_span: torch.Tensor,
    mu: torch.Tensor,
    attention_mask: torch.Tensor,
    guidance_scale: float,
    sigma_min: float = 1e-4,
) -> torch.Tensor:
    """Euler ODE solver matching `model_1rvq.py` / `model_septoken.py` BASECFM.solve_euler."""
    dt = t_span[1:] - t_span[:-1]
    t_vals = t_span[:-1]
    bsz = x.shape[0]
    attn_mask = torch.cat([attention_mask, attention_mask], dim=0) if guidance_scale > 1.0 else attention_mask

    x_next = x.clone()
    noise = x.clone()
    for i in range(len(dt)):
        ti = t_vals[i]
        if incontext_length > 0:
            x_next[:, :incontext_length] = (
                (1.0 - (1.0 - sigma_min) * ti) * noise[:, :incontext_length]
                + ti * incontext_x[:, :incontext_length]
            )

        if guidance_scale > 1.0:
            model_input = torch.cat(
                [
                    torch.cat([latent_mask_input, latent_mask_input], dim=0),
                    torch.cat([incontext_x, incontext_x], dim=0),
                    torch.cat([torch.zeros_like(mu), mu], dim=0),
                    torch.cat([x_next, x_next], dim=0),
                ],
                dim=2,
            )
            timestep = ti.expand(2 * bsz)
        else:
            model_input = torch.cat([latent_mask_input, incontext_x, mu, x_next], dim=2)
            timestep = ti.expand(bsz)

        v = estimator(inputs_embeds=model_input, time_step=timestep, attention_mask=attn_mask)
        v = v[..., -x.shape[2] :]

        if guidance_scale > 1.0:
            v_uncond, v_cond = v.chunk(2, dim=0)
            v = v_uncond + guidance_scale * (v_cond - v_uncond)

        x_next = x_next + dt[i] * v

    return x_next


# =============================================================================
# 1. LeVo 2 Stereo Oobleck VAE (encode -> decode)
# =============================================================================


class LeVo2VAEAdapter(BaseCodec):
    """LeVo 2 (SongGeneration 2) 48 kHz 1920x Stereo Oobleck 1D VAE (`autoencoder_music_1320k.ckpt`)."""

    def __init__(self, sample_posterior: bool = False, seed: int = 42, device: str = "cuda") -> None:
        super().__init__(device=device)
        self.sample_posterior = sample_posterior
        self.seed = int(seed)
        self._vae: AutoencoderOobleck | None = None
        self._param_count_m: float | None = None
        self._sr = 48000
        self._hop = 1920  # 2 * 4 * 4 * 6 * 10 -> 25.0 Hz
        self._latent_dim = 64

    def spec(self) -> CodecSpec:
        name = "levo2-vae-sample" if self.sample_posterior else "levo2-vae"
        rate_hz = self._sr / self._hop
        return CodecSpec(
            name=name,
            family="levo2",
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
                f"Tencent LeVo 2 (SongGeneration 2) 48 kHz stereo Oobleck 1D VAE "
                f"(`autoencoder_music_1320k.ckpt`, 1920x = 25 Hz x 64d, kl=1e-4, "
                f"{'posterior sample' if self.sample_posterior else 'posterior mode'})."
            ),
        )

    def load(self) -> None:
        runtime_dir = get_levo2_runtime_dir()
        self._vae = load_levo2_oobleck_vae(runtime_dir / "ckpt/vae/autoencoder_music_1320k.ckpt", device=self.device)
        self._param_count_m = sum(p.numel() for p in self._vae.parameters()) / 1e6

    def unload(self) -> None:
        self._vae = None
        super().unload()

    @torch.inference_mode()
    def _encode_native(self, audio: AudioSignal) -> EncodedRepresentation:
        assert self._vae is not None
        wav = audio.waveform  # (2, T)
        t_orig = wav.shape[-1]
        t_pad = int(math.ceil(t_orig / self._hop) * self._hop)
        wav_in = np.pad(wav, ((0, 0), (0, t_pad - t_orig)), mode="constant") if t_pad > t_orig else wav

        x = torch.from_numpy(wav_in).unsqueeze(0).to(self.device, dtype=torch.float32)
        dist = self._vae.encode(x, return_dict=True).latent_dist
        if self.sample_posterior:
            gen = torch.Generator(device=self.device).manual_seed(self.seed)
            z = dist.sample(generator=gen)
        else:
            z = dist.mode()
        post_std = float(dist.std.mean().item())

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
        assert self._vae is not None
        z = encoded.aux["latents_tensor"].to(self.device, dtype=torch.float32)
        out = self._vae.decode(z, return_dict=True).sample
        wav = out[0].detach().cpu().float().numpy()
        return AudioSignal(waveform=wav, sample_rate=encoded.aux["native_sr"])

    def perturb_encoded(
        self,
        encoded: EncodedRepresentation,
        level: float,
        rng: np.random.Generator,
    ) -> tuple[EncodedRepresentation, dict[str, Any]]:
        lat_t = encoded.aux["latents_tensor"]
        lat_np = lat_t.float().numpy()
        lat_std = float(np.std(lat_np))
        sigma = float(level * max(lat_std, 1e-6))
        pert_np = lat_np + rng.normal(0.0, sigma, size=lat_np.shape).astype(np.float32)
        new_aux = dict(encoded.aux)
        new_aux["latents_tensor"] = torch.from_numpy(pert_np).to(dtype=lat_t.dtype)
        return (
            EncodedRepresentation(continuous=pert_np, codes=None, aux=new_aux),
            {"mode": "gaussian_latent_noise", "level": level, "sigma": sigma, "latent_std": lat_std},
        )


# =============================================================================
# 2. LeVo 2 Mixed Tokenizer -> Mixed Flow-Matching Decoder -> Stereo VAE
# =============================================================================


class _LeVo2MixedCore(nn.Module):
    """Exact inference core for `Flow1dVAE1rvq` (`ckpt/model_1rvq/model_2_fixed.safetensors`)."""

    def __init__(self) -> None:
        super().__init__()
        self.normfeat = Feature1DProcessor(dim=64)
        self.rsq48tobestrq = torchaudio.transforms.Resample(48000, 24000)
        self.bestrq = MusicFMBestRQEncoder()
        self.rvq_bestrq_emb = ResidualVectorQuantize(
            input_dim=1024,
            n_codebooks=1,
            codebook_size=16_384,
            codebook_dim=32,
            quantizer_dropout=0.0,
            stale_tolerance=200,
        )
        self.zero_cond_embedding1 = nn.Parameter(torch.randn(1024))
        self.mask_emb = nn.Embedding(3, 48)
        self.estimator = ReflowGPT2Model(
            ReflowGPT2Config(n_positions=1000, n_layer=39, n_head=30, n_embd=1200, n_inner=4800)
        )

    def load_weights(self, raw_sd: dict[str, torch.Tensor]) -> None:
        self.bestrq.load_from_parent_state_dict(raw_sd, prefix="bestrq.model.")

        sub_sd: dict[str, torch.Tensor] = {}
        for k, v in raw_sd.items():
            if k.startswith(("normfeat.", "rvq_bestrq_emb.", "mask_emb.", "rsq48tobestrq.")) or k == "zero_cond_embedding1":
                sub_sd[k] = v
            elif k.startswith("cfm_wrapper.estimator."):
                sub_sd["estimator." + k[len("cfm_wrapper.estimator.") :]] = v

        # Load non-bestrq modules strictly
        target_keys = {k for k in self.state_dict().keys() if not k.startswith("bestrq.")}
        missing = sorted(target_keys - set(sub_sd.keys()))
        unexpected = sorted(set(sub_sd.keys()) - target_keys)
        if missing or unexpected:
            raise RuntimeError(f"LeVo2MixedCore weight mismatch: missing={missing[:10]}, unexpected={unexpected[:10]}")
        self.load_state_dict(sub_sd, strict=False)

    @torch.inference_mode()
    def encode_chunk(self, audio_batch: torch.Tensor, layer: int = 6) -> tuple[torch.Tensor, torch.Tensor]:
        """audio_batch: (B, 2, T_48k) -> (codes (B, 1, T_25hz), z_q (B, 1024, T_25hz))."""
        a0 = _preprocess_mono_channel(audio_batch[:, 0, :])
        a1 = _preprocess_mono_channel(audio_batch[:, 1, :])
        mono_24k = self.rsq48tobestrq(0.5 * (a0 + a1))
        layers = self.bestrq(mono_24k)
        emb = layers[layer].permute(0, 2, 1).contiguous().float()
        z_q, codes, *_ = self.rvq_bestrq_emb(emb)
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
        bsz = codes.shape[0]
        q_emb, _, _ = self.rvq_bestrq_emb.from_codes(codes)
        q_emb = q_emb.permute(0, 2, 1).contiguous()  # (B, L, 1024)
        num_frames = q_emb.shape[1]

        latents = randn_tensor((bsz, num_frames, 64), generator=generator, device=device, dtype=torch.float32)

        latent_masks = torch.zeros((bsz, num_frames), dtype=torch.int64, device=device)
        latent_masks[:, :latent_length] = 2
        if incontext_length > 0:
            latent_masks[:, :incontext_length] = 1

        q_emb = (latent_masks > 0.5).unsqueeze(-1) * q_emb + (latent_masks < 0.5).unsqueeze(-1) * (
            self.zero_cond_embedding1.reshape(1, 1, 1024)
        )

        # Project true_latents (B, L, 64) via Feature1DProcessor (B, 64, L)
        proj_true = self.normfeat.project_sample(true_latents.permute(0, 2, 1).contiguous()).permute(0, 2, 1).contiguous()
        incontext_latents = proj_true * ((latent_masks > 0.5) * (latent_masks < 1.5)).unsqueeze(-1).float()
        inc_len = int(((latent_masks > 0.5) * (latent_masks < 1.5)).sum(-1)[0].item())

        attn_1d = latent_masks > 0.5
        attention_mask = (attn_1d.view(bsz, 1, num_frames) * attn_1d.view(bsz, num_frames, 1)).unsqueeze(1)
        latent_mask_input = self.mask_emb(latent_masks)

        t_span = torch.linspace(0.0, 1.0, num_steps + 1, device=device)
        latents = _solve_euler_reflow(
            self.estimator,
            latents,
            latent_mask_input,
            incontext_latents,
            inc_len,
            t_span,
            q_emb,
            attention_mask,
            guidance_scale,
        )
        if inc_len > 0:
            latents[:, :inc_len, :] = incontext_latents[:, :inc_len, :]
        return self.normfeat.return_sample(latents.permute(0, 2, 1).contiguous())  # (B, 64, L)


class LeVo2MixedAdapter(BaseCodec):
    """LeVo 2 mixed-track 1-RVQ codec (0.35 kbps, 25 Hz x 16,384 -> 39L ReFlow GPT-2 -> 1920x Stereo VAE)."""

    def __init__(
        self,
        num_steps: int = 20,
        guidance_scale: float = 1.5,
        layer_num: int = 6,
        seed: int = 42,
        device: str = "cuda",
    ) -> None:
        super().__init__(device=device)
        self.num_steps = int(num_steps)
        self.guidance_scale = float(guidance_scale)
        self.layer_num = int(layer_num)
        self.seed = int(seed)
        self._core: _LeVo2MixedCore | None = None
        self._vae: AutoencoderOobleck | None = None
        self._param_count_m: float | None = None
        self._sr = 48000
        self._hop = 1920
        self._codebook_size = 16_384

    def spec(self) -> CodecSpec:
        name = "levo2-mixed" if self.num_steps == 20 else f"levo2-mixed-{self.num_steps}step"
        return CodecSpec(
            name=name,
            family="levo2",
            representation="discrete_rvq",
            sample_rate=self._sr,
            channels=2,
            hop_length=self._hop,
            patch_size=None,
            latent_dim=1024,
            latent_rate_hz=25.0,
            nominal_kbps=0.35,  # 25 Hz * 14 bits
            floats_per_sec=None,
            codebook_size=self._codebook_size,
            num_codebooks=1,
            param_count_m=self._param_count_m,
            notes=(
                f"Tencent LeVo 2 mixed codec (`Flow1dVAE1rvq`, 0.35 kbps): mono-avg MusicFM layer {self.layer_num} "
                f"+ 1x16,384 RVQ @ 25 Hz -> 39L x 1200d ReFlow GPT-2 ({self.num_steps} Euler steps, "
                f"CFG={self.guidance_scale}) -> 48 kHz 1920x Stereo Oobleck VAE."
            ),
        )

    def load(self) -> None:
        runtime_dir = get_levo2_runtime_dir()
        self._vae = load_levo2_oobleck_vae(runtime_dir / "ckpt/vae/autoencoder_music_1320k.ckpt", device=self.device)
        raw_sd = load_safetensors_cpu(runtime_dir / "ckpt/model_1rvq/model_2_fixed.safetensors")
        core = _LeVo2MixedCore()
        core.load_weights(raw_sd)
        del raw_sd
        self._core = core.eval().to(self.device)
        n_params = sum(p.numel() for p in self._core.parameters()) + sum(p.numel() for p in self._vae.parameters())
        self._param_count_m = n_params / 1e6

    def unload(self) -> None:
        self._core = None
        self._vae = None
        super().unload()

    @torch.inference_mode()
    def _encode_native(self, audio: AudioSignal) -> EncodedRepresentation:
        assert self._core is not None
        wav_t = torch.from_numpy(audio.waveform).unsqueeze(0).to(self.device, dtype=torch.float32)  # (1, 2, T)
        audios = _preprocess_stereo_peak(wav_t).squeeze(0)  # (2, T)
        orig_len = audios.shape[-1]
        min_samples = 40 * self._sr  # 1,920,000 samples (exact 40.00 s = 1000 frames)
        output_len = int(orig_len / float(self._sr) * 25.0) + 1

        while audios.shape[-1] < min_samples:
            audios = torch.cat([audios, audios], dim=-1)
        n_chunks = audios.shape[-1] // min_samples + 1
        audios = torch.cat([audios, audios], dim=-1)
        audios = audios[:, : int(n_chunks * min_samples)]
        audio_input = audios.reshape(2, -1, min_samples).permute(1, 0, 2).reshape(-1, 2, min_samples)

        codes_list = []
        zq_list = []
        for idx in range(0, audio_input.shape[0], 3):
            c_b, zq_b = self._core.encode_chunk(audio_input[idx : idx + 3], layer=self.layer_num)
            codes_list.append(c_b)
            zq_list.append(zq_b)

        codes_all = torch.cat(codes_list, dim=0).permute(1, 0, 2).reshape(1, -1).unsqueeze(0)
        codes_trimmed = codes_all[:, :, :output_len]

        zq_all = torch.cat(zq_list, dim=0).permute(1, 0, 2).reshape(1024, -1).unsqueeze(0)
        zq_trimmed = zq_all[:, :, :output_len].detach().cpu().float().numpy()

        return EncodedRepresentation(
            continuous=zq_trimmed,
            codes=codes_trimmed.detach().cpu().numpy().astype(np.int64),
            aux={"codes_tensor": codes_trimmed.detach().cpu(), "native_sr": self._sr},
        )

    @torch.inference_mode()
    def _decode_native(self, encoded: EncodedRepresentation) -> AudioSignal:
        assert self._core is not None and self._vae is not None
        codes = encoded.aux["codes_tensor"].to(self.device)  # (1, 1, T_codes)

        gen = torch.Generator(device=self.device).manual_seed(self.seed)
        min_codes = 1000  # 40 s * 25 Hz
        hop_codes = min_codes // 4 * 3  # 750
        ovlp_codes = min_codes - hop_codes  # 250

        orig_codes_len = codes.shape[-1]
        target_len = int(orig_codes_len / 100.0 * 4.0 * self._sr)

        if codes.shape[-1] < min_codes:
            while codes.shape[-1] < min_codes:
                codes = torch.cat([codes, codes], dim=-1)
            codes = codes[:, :, :min_codes]

        cur_len = codes.shape[-1]
        if (cur_len - ovlp_codes) % hop_codes > 0:
            len_codes = math.ceil((cur_len - ovlp_codes) / float(hop_codes)) * hop_codes + ovlp_codes
            while codes.shape[-1] < len_codes:
                codes = torch.cat([codes, codes], dim=-1)
            codes = codes[:, :, :len_codes]

        first_latent = torch.randn((codes.shape[0], min_codes, 64), generator=gen, device=self.device)
        latent_list: list[torch.Tensor] = []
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
                        latent_length=min_codes,
                        incontext_length=0,
                        guidance_scale=self.guidance_scale,
                        num_steps=self.num_steps,
                        generator=gen,
                    )
                else:
                    prev_tail = latent_list[-1][:, :, -ovlp_codes:].permute(0, 2, 1)
                    pad_len = min_codes - prev_tail.shape[1]
                    true_lat = torch.cat(
                        [
                            prev_tail,
                            torch.randn((prev_tail.shape[0], pad_len, 64), generator=gen, device=self.device),
                        ],
                        dim=1,
                    )
                    lat = self._core.flow_match_codes(
                        c_slice,
                        true_lat,
                        latent_length=min_codes,
                        incontext_length=prev_tail.shape[1],
                        guidance_scale=self.guidance_scale,
                        num_steps=self.num_steps,
                        generator=gen,
                    )
                latent_list.append(lat)

        latent_list = [l.float() for l in latent_list]
        ovlp_samples = ovlp_codes * self._hop

        output: torch.Tensor | None = None
        for lat in latent_list:
            cur_out = self._vae.decode(lat, return_dict=True).sample[0].detach().cpu()
            if output is None:
                output = cur_out
            else:
                ov_win = torch.from_numpy(np.linspace(0.0, 1.0, ovlp_samples, dtype=np.float32)[None, :])
                output[:, -ovlp_samples:] = (
                    output[:, -ovlp_samples:] * (1.0 - ov_win) + cur_out[:, :ovlp_samples] * ov_win
                )
                output = torch.cat([output, cur_out[:, ovlp_samples:]], dim=-1)

        assert output is not None
        wav = output[:, :target_len].float().numpy()
        return AudioSignal(waveform=wav, sample_rate=self._sr)

    def perturb_encoded(
        self,
        encoded: EncodedRepresentation,
        level: float,
        rng: np.random.Generator,
    ) -> tuple[EncodedRepresentation, dict[str, Any]]:
        codes_np = encoded.aux["codes_tensor"].numpy().copy()
        flip_prob = float(min(0.5, max(0.0, level * 0.2)))
        mask = rng.random(codes_np.shape) < flip_prob
        rand_toks = rng.integers(0, self._codebook_size, size=codes_np.shape, dtype=np.int64)
        codes_np[mask] = rand_toks[mask]
        new_aux = dict(encoded.aux)
        new_aux["codes_tensor"] = torch.from_numpy(codes_np)
        return (
            EncodedRepresentation(continuous=None, codes=codes_np, aux=new_aux),
            {"mode": "rvq_token_flip", "target_flip_prob": flip_prob, "actual_flip_rate": float(np.mean(mask))},
        )


# =============================================================================
# 3. LeVo 2 Demucs Stems -> Dual Encoder -> Joint Flow-Matching Decoder -> VAE
# =============================================================================


class _LeVo2DualCore(nn.Module):
    """Exact inference core for `Flow1dVAESeparate` (`ckpt/model_septoken/model_2.safetensors`)."""

    def __init__(self) -> None:
        super().__init__()
        self.normfeat = Feature1DProcessor(dim=64)
        self.rsq48tobestrq = torchaudio.transforms.Resample(48000, 24000)
        self.bestrq = MusicFMBestRQEncoder()
        self.rvq_bestrq_emb = ResidualVectorQuantize(
            input_dim=1024,
            n_codebooks=1,
            codebook_size=16_384,
            codebook_dim=32,
            quantizer_dropout=0.0,
            stale_tolerance=200,
        )
        self.rvq_bestrq_bgm_emb = ResidualVectorQuantize(
            input_dim=1024,
            n_codebooks=1,
            codebook_size=16_384,
            codebook_dim=32,
            quantizer_dropout=0.0,
            stale_tolerance=200,
        )
        self.zero_cond_embedding1 = nn.Parameter(torch.randn(1024))
        self.mask_emb = nn.Embedding(3, 24)
        self.estimator = ReflowGPT2Model(
            ReflowGPT2Config(n_positions=1000, n_layer=16, n_head=20, n_embd=2200, n_inner=4400)
        )

    def load_weights(self, raw_sd: dict[str, torch.Tensor]) -> None:
        self.bestrq.load_from_parent_state_dict(raw_sd, prefix="bestrq.model.")

        sub_sd: dict[str, torch.Tensor] = {}
        for k, v in raw_sd.items():
            if (
                k.startswith(("normfeat.", "rvq_bestrq_emb.", "rvq_bestrq_bgm_emb.", "mask_emb.", "rsq48tobestrq."))
                or k == "zero_cond_embedding1"
            ):
                sub_sd[k] = v
            elif k.startswith("cfm_wrapper.estimator."):
                sub_sd["estimator." + k[len("cfm_wrapper.estimator.") :]] = v

        target_keys = {k for k in self.state_dict().keys() if not k.startswith("bestrq.")}
        missing = sorted(target_keys - set(sub_sd.keys()))
        unexpected = sorted(set(sub_sd.keys()) - target_keys)
        if missing or unexpected:
            raise RuntimeError(f"LeVo2DualCore weight mismatch: missing={missing[:10]}, unexpected={unexpected[:10]}")
        self.load_state_dict(sub_sd, strict=False)

    @torch.inference_mode()
    def encode_chunk(
        self,
        vocal_batch: torch.Tensor,
        bgm_batch: torch.Tensor,
        layer_vocal: int = 7,
        layer_bgm: int = 3,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode paired `(vocal_batch, bgm_batch)` (B, 2, T_48k) -> codes & quantized embeddings."""
        v0 = _preprocess_mono_channel(vocal_batch[:, 0, :])
        v1 = _preprocess_mono_channel(vocal_batch[:, 1, :])
        b0 = _preprocess_mono_channel(bgm_batch[:, 0, :])
        b1 = _preprocess_mono_channel(bgm_batch[:, 1, :])

        v_emb = self.bestrq(self.rsq48tobestrq(0.5 * (v0 + v1)))[layer_vocal].permute(0, 2, 1).contiguous().float()
        b_emb = self.bestrq(self.rsq48tobestrq(0.5 * (b0 + b1)))[layer_bgm].permute(0, 2, 1).contiguous().float()

        zq_v, codes_v, *_ = self.rvq_bestrq_emb(v_emb)
        zq_b, codes_b, *_ = self.rvq_bestrq_bgm_emb(b_emb)
        return codes_v, codes_b, zq_v, zq_b

    @torch.inference_mode()
    def flow_match_codes(
        self,
        codes_vocal: torch.Tensor,
        codes_bgm: torch.Tensor,
        true_latents: torch.Tensor,
        latent_length: int,
        incontext_length: int,
        guidance_scale: float = 1.5,
        num_steps: int = 20,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        device = codes_vocal.device
        bsz = codes_vocal.shape[0]
        qv, _, _ = self.rvq_bestrq_emb.from_codes(codes_vocal)
        qb, _, _ = self.rvq_bestrq_bgm_emb.from_codes(codes_bgm)
        qv = qv.permute(0, 2, 1).contiguous()
        qb = qb.permute(0, 2, 1).contiguous()
        num_frames = qv.shape[1]

        latents = randn_tensor((bsz, num_frames, 64), generator=generator, device=device, dtype=torch.float32)

        latent_masks = torch.zeros((bsz, num_frames), dtype=torch.int64, device=device)
        latent_masks[:, :latent_length] = 2
        if incontext_length > 0:
            latent_masks[:, :incontext_length] = 1

        z_cond = self.zero_cond_embedding1.reshape(1, 1, 1024)
        qv = (latent_masks > 0.5).unsqueeze(-1) * qv + (latent_masks < 0.5).unsqueeze(-1) * z_cond
        qb = (latent_masks > 0.5).unsqueeze(-1) * qb + (latent_masks < 0.5).unsqueeze(-1) * z_cond

        proj_true = self.normfeat.project_sample(true_latents.permute(0, 2, 1).contiguous()).permute(0, 2, 1).contiguous()
        incontext_latents = proj_true * ((latent_masks > 0.5) * (latent_masks < 1.5)).unsqueeze(-1).float()
        inc_len = int(((latent_masks > 0.5) * (latent_masks < 1.5)).sum(-1)[0].item())

        attn_1d = latent_masks > 0.5
        attention_mask = (attn_1d.view(bsz, 1, num_frames) * attn_1d.view(bsz, num_frames, 1)).unsqueeze(1)
        latent_mask_input = self.mask_emb(latent_masks)
        mu = torch.cat([qv, qb], dim=2)  # (B, L, 2048)

        t_span = torch.linspace(0.0, 1.0, num_steps + 1, device=device)
        latents = _solve_euler_reflow(
            self.estimator,
            latents,
            latent_mask_input,
            incontext_latents,
            inc_len,
            t_span,
            mu,
            attention_mask,
            guidance_scale,
        )
        if inc_len > 0:
            latents[:, :inc_len, :] = incontext_latents[:, :inc_len, :]
        return self.normfeat.return_sample(latents.permute(0, 2, 1).contiguous())


class LeVo2DualAdapter(BaseCodec):
    """LeVo 2 Demucs stem split -> dual-track RVQ encoder (0.70 kbps) -> joint ReFlow decoder -> Stereo VAE."""

    def __init__(
        self,
        num_steps: int = 20,
        guidance_scale: float = 1.5,
        layer_vocal: int = 7,
        layer_bgm: int = 3,
        seed: int = 42,
        device: str = "cuda",
    ) -> None:
        super().__init__(device=device)
        self.num_steps = int(num_steps)
        self.guidance_scale = float(guidance_scale)
        self.layer_vocal = int(layer_vocal)
        self.layer_bgm = int(layer_bgm)
        self.seed = int(seed)
        self._sep: HTDemucsSeparator | None = None
        self._core: _LeVo2DualCore | None = None
        self._vae: AutoencoderOobleck | None = None
        self._param_count_m: float | None = None
        self._sr = 48000
        self._hop = 1920
        self._codebook_size = 16_384

    def spec(self) -> CodecSpec:
        name = "levo2-dual" if self.num_steps == 20 else f"levo2-dual-{self.num_steps}step"
        return CodecSpec(
            name=name,
            family="levo2",
            representation="discrete_rvq",
            sample_rate=self._sr,
            channels=2,
            hop_length=self._hop,
            patch_size=None,
            latent_dim=2048,  # 1024 vocal + 1024 bgm
            latent_rate_hz=25.0,
            nominal_kbps=0.70,  # 25 Hz * 2 * 14 bits
            floats_per_sec=None,
            codebook_size=self._codebook_size,
            num_codebooks=2,
            param_count_m=self._param_count_m,
            notes=(
                f"Tencent LeVo 2 dual-track codec (`HTDemucs` + `Flow1dVAESeparate`, 0.70 kbps): "
                f"HTDemucs vocal/bgm split -> dual mono-avg MusicFM (vocal L{self.layer_vocal} + bgm L{self.layer_bgm}) "
                f"+ 2x16,384 RVQ @ 25 Hz -> 16L x 2200d Joint ReFlow GPT-2 ({self.num_steps} Euler steps, "
                f"CFG={self.guidance_scale}) -> 48 kHz 1920x Stereo Oobleck VAE."
            ),
        )

    def load(self) -> None:
        runtime_dir = get_levo2_runtime_dir()
        self._sep = HTDemucsSeparator(runtime_dir=runtime_dir, device=self.device)
        self._sep.load()
        self._vae = load_levo2_oobleck_vae(runtime_dir / "ckpt/vae/autoencoder_music_1320k.ckpt", device=self.device)
        raw_sd = load_safetensors_cpu(runtime_dir / "ckpt/model_septoken/model_2.safetensors")
        core = _LeVo2DualCore()
        core.load_weights(raw_sd)
        del raw_sd
        self._core = core.eval().to(self.device)
        n_params = (
            self._sep.param_count
            + sum(p.numel() for p in self._core.parameters())
            + sum(p.numel() for p in self._vae.parameters())
        )
        self._param_count_m = n_params / 1e6

    def unload(self) -> None:
        self._sep = None
        self._core = None
        self._vae = None
        super().unload()

    @torch.inference_mode()
    def _encode_native(self, audio: AudioSignal) -> EncodedRepresentation:
        assert self._sep is not None and self._core is not None
        wav_t = torch.from_numpy(audio.waveform).to(self.device, dtype=torch.float32)  # (2, T)
        vocal_48, bgm_48 = self._sep.separate_48k(wav_t)

        av = _preprocess_stereo_peak(vocal_48.unsqueeze(0)).squeeze(0)
        ab = _preprocess_stereo_peak(bgm_48.unsqueeze(0)).squeeze(0)
        orig_len = min(av.shape[-1], ab.shape[-1])
        av, ab = av[:, :orig_len], ab[:, :orig_len]

        min_samples = 40 * self._sr
        output_len = int(orig_len / float(self._sr) * 25.0) + 1

        while av.shape[-1] < min_samples:
            av = torch.cat([av, av], dim=-1)
            ab = torch.cat([ab, ab], dim=-1)
        n_chunks = av.shape[-1] // min_samples + 1
        av = torch.cat([av, av], dim=-1)[:, : int(n_chunks * min_samples)]
        ab = torch.cat([ab, ab], dim=-1)[:, : int(n_chunks * min_samples)]

        v_in = av.reshape(2, -1, min_samples).permute(1, 0, 2).reshape(-1, 2, min_samples)
        b_in = ab.reshape(2, -1, min_samples).permute(1, 0, 2).reshape(-1, 2, min_samples)

        cv_list, cb_list, zqv_list, zqb_list = [], [], [], []
        for idx in range(0, v_in.shape[0], 3):
            cv, cb, zqv, zqb = self._core.encode_chunk(
                v_in[idx : idx + 3],
                b_in[idx : idx + 3],
                layer_vocal=self.layer_vocal,
                layer_bgm=self.layer_bgm,
            )
            cv_list.append(cv)
            cb_list.append(cb)
            zqv_list.append(zqv)
            zqb_list.append(zqb)

        codes_v = torch.cat(cv_list, dim=0).permute(1, 0, 2).reshape(1, -1).unsqueeze(0)[:, :, :output_len]
        codes_b = torch.cat(cb_list, dim=0).permute(1, 0, 2).reshape(1, -1).unsqueeze(0)[:, :, :output_len]
        codes_both = torch.cat([codes_v, codes_b], dim=1)  # (1, 2, output_len)

        zqv_all = torch.cat(zqv_list, dim=0).permute(1, 0, 2).reshape(1024, -1).unsqueeze(0)[:, :, :output_len]
        zqb_all = torch.cat(zqb_list, dim=0).permute(1, 0, 2).reshape(1024, -1).unsqueeze(0)[:, :, :output_len]
        zq_both = torch.cat([zqv_all, zqb_all], dim=1).detach().cpu().float().numpy()

        return EncodedRepresentation(
            continuous=zq_both,
            codes=codes_both.detach().cpu().numpy().astype(np.int64),
            aux={
                "codes_vocal_tensor": codes_v.detach().cpu(),
                "codes_bgm_tensor": codes_b.detach().cpu(),
                "native_sr": self._sr,
                "vocal_rms_db": float(20.0 * math.log10(float(vocal_48.pow(2).mean().sqrt().item()) + 1e-12)),
                "bgm_rms_db": float(20.0 * math.log10(float(bgm_48.pow(2).mean().sqrt().item()) + 1e-12)),
            },
        )

    @torch.inference_mode()
    def _decode_native(self, encoded: EncodedRepresentation) -> AudioSignal:
        assert self._core is not None and self._vae is not None
        codes_v = encoded.aux["codes_vocal_tensor"].to(self.device)
        codes_b = encoded.aux["codes_bgm_tensor"].to(self.device)

        gen = torch.Generator(device=self.device).manual_seed(self.seed)
        min_codes = 1000
        hop_codes = min_codes // 4 * 3  # 750
        ovlp_codes = min_codes - hop_codes  # 250

        orig_codes_len = codes_v.shape[-1]
        target_len = int(orig_codes_len / 100.0 * 4.0 * self._sr)

        if codes_v.shape[-1] < min_codes:
            while codes_v.shape[-1] < min_codes:
                codes_v = torch.cat([codes_v, codes_v], dim=-1)
                codes_b = torch.cat([codes_b, codes_b], dim=-1)
            codes_v = codes_v[:, :, :min_codes]
            codes_b = codes_b[:, :, :min_codes]

        cur_len = codes_v.shape[-1]
        if (cur_len - ovlp_codes) % hop_codes > 0:
            len_codes = math.ceil((cur_len - ovlp_codes) / float(hop_codes)) * hop_codes + ovlp_codes
            while codes_v.shape[-1] < len_codes:
                codes_v = torch.cat([codes_v, codes_v], dim=-1)
                codes_b = torch.cat([codes_b, codes_b], dim=-1)
            codes_v = codes_v[:, :, :len_codes]
            codes_b = codes_b[:, :, :len_codes]

        first_latent = torch.randn((codes_v.shape[0], min_codes, 64), generator=gen, device=self.device)
        latent_list: list[torch.Tensor] = []
        amp_ctx = (
            torch.amp.autocast("cuda", dtype=torch.float16)
            if self.device.startswith("cuda")
            else torch.amp.autocast("cpu", enabled=False)
        )
        with amp_ctx:
            for sinx in range(0, codes_v.shape[-1] - hop_codes, hop_codes):
                cv_slice = codes_v[:, :, sinx : sinx + min_codes]
                cb_slice = codes_b[:, :, sinx : sinx + min_codes]
                if sinx == 0:
                    lat = self._core.flow_match_codes(
                        cv_slice,
                        cb_slice,
                        first_latent,
                        latent_length=min_codes,
                        incontext_length=0,
                        guidance_scale=self.guidance_scale,
                        num_steps=self.num_steps,
                        generator=gen,
                    )
                else:
                    prev_tail = latent_list[-1][:, :, -ovlp_codes:].permute(0, 2, 1)
                    pad_len = min_codes - prev_tail.shape[1]
                    true_lat = torch.cat(
                        [
                            prev_tail,
                            torch.randn((prev_tail.shape[0], pad_len, 64), generator=gen, device=self.device),
                        ],
                        dim=1,
                    )
                    lat = self._core.flow_match_codes(
                        cv_slice,
                        cb_slice,
                        true_lat,
                        latent_length=min_codes,
                        incontext_length=prev_tail.shape[1],
                        guidance_scale=self.guidance_scale,
                        num_steps=self.num_steps,
                        generator=gen,
                    )
                latent_list.append(lat)

        latent_list = [l.float() for l in latent_list]
        ovlp_samples = ovlp_codes * self._hop

        output: torch.Tensor | None = None
        for lat in latent_list:
            cur_out = self._vae.decode(lat, return_dict=True).sample[0].detach().cpu()
            if output is None:
                output = cur_out
            else:
                ov_win = torch.from_numpy(np.linspace(0.0, 1.0, ovlp_samples, dtype=np.float32)[None, :])
                output[:, -ovlp_samples:] = (
                    output[:, -ovlp_samples:] * (1.0 - ov_win) + cur_out[:, :ovlp_samples] * ov_win
                )
                output = torch.cat([output, cur_out[:, ovlp_samples:]], dim=-1)

        assert output is not None
        wav = output[:, :target_len].float().numpy()
        return AudioSignal(waveform=wav, sample_rate=self._sr)

    def perturb_encoded(
        self,
        encoded: EncodedRepresentation,
        level: float,
        rng: np.random.Generator,
    ) -> tuple[EncodedRepresentation, dict[str, Any]]:
        cv_np = encoded.aux["codes_vocal_tensor"].numpy().copy()
        cb_np = encoded.aux["codes_bgm_tensor"].numpy().copy()
        flip_prob = float(min(0.5, max(0.0, level * 0.2)))
        mv = rng.random(cv_np.shape) < flip_prob
        mb = rng.random(cb_np.shape) < flip_prob
        cv_np[mv] = rng.integers(0, self._codebook_size, size=cv_np.shape, dtype=np.int64)[mv]
        cb_np[mb] = rng.integers(0, self._codebook_size, size=cb_np.shape, dtype=np.int64)[mb]
        codes_both = np.concatenate([cv_np, cb_np], axis=1)
        new_aux = dict(encoded.aux)
        new_aux["codes_vocal_tensor"] = torch.from_numpy(cv_np)
        new_aux["codes_bgm_tensor"] = torch.from_numpy(cb_np)
        return (
            EncodedRepresentation(continuous=None, codes=codes_both, aux=new_aux),
            {
                "mode": "rvq_token_flip",
                "target_flip_prob": flip_prob,
                "actual_flip_rate": float(0.5 * (np.mean(mv) + np.mean(mb))),
            },
        )
