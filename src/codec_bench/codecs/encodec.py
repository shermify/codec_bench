"""HuggingFace Transformers EnCodec adapter (48 kHz stereo & 24 kHz mono) with RVQ telemetry."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from codec_bench.codecs.base import BaseCodec
from codec_bench.types import AudioSignal, CodecSpec, EncodedRepresentation


class EnCodecAdapter(BaseCodec):
    """Meta EnCodec neural RVQ audio codec via transformers.EncodecModel."""

    def __init__(
        self,
        model_id: str = "facebook/encodec_48khz",
        bandwidth_kbps: float = 6.0,
        device: str = "cuda",
    ) -> None:
        super().__init__(device=device)
        self.model_id = model_id
        self.bandwidth_kbps = float(bandwidth_kbps)
        self._model: Any = None
        self._processor: Any = None
        self._param_count_m: float | None = None

        is_48k = "48" in model_id
        self._sr = 48000 if is_48k else 24000
        self._channels = 2 if is_48k else 1
        self._hop = 320  # 150 Hz @ 48 kHz, 75 Hz @ 24 kHz
        self._codebook_size = 1024
        # 10 bits per codebook entry; frame_rate = sr / hop
        frame_rate = self._sr / self._hop
        self._num_codebooks = max(1, int(round((self.bandwidth_kbps * 1000.0) / (frame_rate * 10.0))))

    def spec(self) -> CodecSpec:
        tag = "48k" if self._sr == 48000 else "24k"
        bw_str = f"{self.bandwidth_kbps:g}kbps"
        return CodecSpec(
            name=f"encodec-{tag}-{bw_str}",
            family="encodec",
            representation="discrete_rvq",
            sample_rate=self._sr,
            channels=self._channels,
            hop_length=self._hop,
            patch_size=None,
            latent_dim=128,  # SEANet encoder hidden dim
            latent_rate_hz=self._sr / self._hop,
            nominal_kbps=self.bandwidth_kbps,
            floats_per_sec=None,
            codebook_size=self._codebook_size,
            num_codebooks=self._num_codebooks,
            param_count_m=self._param_count_m,
            notes=(
                f"Meta EnCodec ({self.model_id}) convolutional SEANet + Residual Vector Quantization "
                f"({self._num_codebooks} codebooks × {self._codebook_size} entries @ {self._sr / self._hop:.0f} Hz)."
            ),
        )

    def load(self) -> None:
        from transformers import AutoProcessor, EncodecModel

        self._processor = AutoProcessor.from_pretrained(self.model_id)
        self._model = EncodecModel.from_pretrained(self.model_id).to(self.device)
        self._model.eval()
        self._param_count_m = sum(p.numel() for p in self._model.parameters()) / 1e6

    def unload(self) -> None:
        self._model = None
        self._processor = None
        super().unload()

    @torch.inference_mode()
    def _encode_native(self, audio: AudioSignal) -> EncodedRepresentation:
        # Prepare tensor (B=1, C, T)
        wav = audio.waveform  # (C, T)
        input_values = torch.from_numpy(wav).unsqueeze(0).to(self.device, dtype=torch.float32)
        padding_mask = torch.ones((1, wav.shape[-1]), dtype=torch.long, device=self.device)

        enc_out = self._model.encode(
            input_values,
            padding_mask=padding_mask,
            bandwidth=self.bandwidth_kbps,
            return_dict=True,
        )
        # audio_codes: (nb_chunks, B, K, T_chunk)
        audio_codes = enc_out.audio_codes
        audio_scales = enc_out.audio_scales
        last_frame_pad_length = getattr(enc_out, "last_frame_pad_length", 0)

        # Flatten chunks along time for unified RVQ inspection: (1, K, T_total)
        nb_chunks, bsz, n_q, t_chunk = audio_codes.shape
        codes_flat = audio_codes.permute(1, 2, 0, 3).reshape(bsz, n_q, nb_chunks * t_chunk)

        # Also extract continuous post-quantization latent embeddings (1, D, T_total)
        # quantizer.decode expects (n_q, B, T)
        try:
            q_in = codes_flat.permute(1, 0, 2).contiguous()  # (K, B, T)
            cont = self._model.quantizer.decode(q_in).detach().cpu().float().numpy()
        except Exception:
            cont = None

        return EncodedRepresentation(
            continuous=cont,
            codes=codes_flat.detach().cpu().numpy().astype(np.int64),
            aux={
                "raw_audio_codes": audio_codes.detach().cpu(),
                "raw_audio_scales": (
                    [s.detach().cpu() if s is not None else None for s in audio_scales]
                    if isinstance(audio_scales, (list, tuple))
                    else (audio_scales.detach().cpu() if audio_scales is not None else None)
                ),
                "padding_mask_len": wav.shape[-1],
                "last_frame_pad_length": last_frame_pad_length,
                "native_sr": audio.sample_rate,
            },
        )

    @torch.inference_mode()
    def _decode_native(self, encoded: EncodedRepresentation) -> AudioSignal:
        raw_codes = encoded.aux["raw_audio_codes"].to(self.device)
        raw_scales = encoded.aux["raw_audio_scales"]
        if isinstance(raw_scales, list):
            scales_dev = [s.to(self.device) if s is not None else None for s in raw_scales]
        elif raw_scales is not None:
            scales_dev = raw_scales.to(self.device)
        else:
            scales_dev = None

        padding_mask = torch.ones((1, encoded.aux["padding_mask_len"]), dtype=torch.long, device=self.device)
        decode_kwargs: dict[str, Any] = {"padding_mask": padding_mask, "return_dict": True}
        if encoded.aux.get("last_frame_pad_length") is not None:
            decode_kwargs["last_frame_pad_length"] = encoded.aux["last_frame_pad_length"]

        try:
            dec_out = self._model.decode(raw_codes, scales_dev, **decode_kwargs)
        except TypeError:
            decode_kwargs.pop("last_frame_pad_length", None)
            dec_out = self._model.decode(raw_codes, scales_dev, **decode_kwargs)

        wav = dec_out.audio_values[0].detach().cpu().float().numpy()  # (C, T)
        return AudioSignal(waveform=wav, sample_rate=encoded.aux["native_sr"])

    def perturb_encoded(
        self,
        encoded: EncodedRepresentation,
        level: float,
        rng: np.random.Generator,
    ) -> tuple[EncodedRepresentation, dict[str, Any]]:
        """Randomly replace a fraction of RVQ discrete tokens (prob = min(0.5, level * 0.2))."""
        raw_codes = encoded.aux["raw_audio_codes"].clone()  # (nb_chunks, B, K, T_chunk)
        flip_prob = float(min(0.5, max(0.0, level * 0.2)))
        shape = tuple(raw_codes.shape)
        mask = rng.random(shape) < flip_prob
        rand_tokens = rng.integers(0, self._codebook_size, size=shape, dtype=np.int64)
        codes_np = raw_codes.numpy().copy()
        codes_np[mask] = rand_tokens[mask]
        actual_flip_rate = float(np.mean(mask))

        new_raw = torch.from_numpy(codes_np)
        nb_chunks, bsz, n_q, t_chunk = new_raw.shape
        codes_flat = new_raw.permute(1, 2, 0, 3).reshape(bsz, n_q, nb_chunks * t_chunk).numpy()

        new_aux = dict(encoded.aux)
        new_aux["raw_audio_codes"] = new_raw
        return (
            EncodedRepresentation(
                continuous=None,
                codes=codes_flat,
                aux=new_aux,
            ),
            {"mode": "rvq_token_flip", "target_flip_prob": flip_prob, "actual_flip_rate": actual_flip_rate},
        )
