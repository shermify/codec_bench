"""Descript Audio Codec (DAC 44.1 kHz, 9-codebook RVQ + Snake activations) adapter via transformers.DacModel."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from codec_bench.codecs.base import BaseCodec
from codec_bench.types import AudioSignal, CodecSpec, EncodedRepresentation


class DACAdapter(BaseCodec):
    """Descript Audio Codec (descript/dac_44khz) via transformers.DacModel.

    DAC 44.1 kHz is natively single-channel; stereo audio is processed as a single batched
    dual-mono GPU pass (B=2, C=1, T) so L and R preserve full separation cleanly.
    """

    def __init__(
        self,
        model_id: str = "descript/dac_44khz",
        n_quantizers: int = 9,
        device: str = "cuda",
    ) -> None:
        super().__init__(device=device)
        self.model_id = model_id
        self.n_quantizers = int(n_quantizers)
        self._model: Any = None
        self._param_count_m: float | None = None
        self._sr = 44100
        self._hop = 512  # 86.1328 Hz frame rate
        self._codebook_size = 1024

    def spec(self) -> CodecSpec:
        rate_hz = self._sr / self._hop  # 86.1328 Hz
        # 10 bits/codebook * n_quantizers * rate_hz per channel * 2 channels (dual-mono stereo)
        stereo_kbps = (10.0 * self.n_quantizers * rate_hz * 2.0) / 1000.0
        name = "dac-44k" if self.n_quantizers == 9 else f"dac-44k-{self.n_quantizers}cb"
        return CodecSpec(
            name=name,
            family="dac",
            representation="discrete_rvq",
            sample_rate=self._sr,
            channels=2,
            hop_length=self._hop,
            patch_size=None,
            latent_dim=1024,
            latent_rate_hz=rate_hz,
            nominal_kbps=round(stereo_kbps, 2),
            floats_per_sec=None,
            codebook_size=self._codebook_size,
            num_codebooks=self.n_quantizers,
            param_count_m=self._param_count_m,
            notes=(
                f"Descript Audio Codec ({self.model_id}) 1D Conv + Snake activations + RVQ "
                f"({self.n_quantizers}×{self._codebook_size} @ {rate_hz:.2f} Hz, dual-mono stereo ≈ {stereo_kbps:.1f} kbps)."
            ),
        )

    def load(self) -> None:
        from transformers import DacModel

        self._model = DacModel.from_pretrained(self.model_id).to(self.device, dtype=torch.float32)
        self._model.eval()
        self._param_count_m = sum(p.numel() for p in self._model.parameters()) / 1e6

    def unload(self) -> None:
        self._model = None
        super().unload()

    @torch.inference_mode()
    def _encode_native(self, audio: AudioSignal) -> EncodedRepresentation:
        # Batch L and R as (2, 1, T) for parallel dual-mono stereo GPU encoding
        x = torch.from_numpy(audio.waveform).unsqueeze(1).to(self.device, dtype=torch.float32)  # (2, 1, T)
        enc_out = self._model.encode(x, n_quantizers=self.n_quantizers, return_dict=True)
        audio_codes = enc_out.audio_codes  # (2, K, T_lat)
        quant_rep = enc_out.quantized_representation  # (2, D=1024, T_lat)

        # Concatenate L & R time steps for unified RVQ telemetry: (1, K, 2*T_lat)
        codes_np = audio_codes.detach().cpu().numpy().astype(np.int64)
        codes_flat = np.concatenate([codes_np[0], codes_np[1]], axis=-1)[np.newaxis, :, :]
        # Mean L/R continuous latent (1, D, T_lat) for geometry stats
        cont_np = quant_rep.detach().cpu().float().mean(dim=0, keepdim=True).numpy()

        return EncodedRepresentation(
            continuous=cont_np,
            codes=codes_flat,
            aux={
                "audio_codes_tensor": audio_codes.detach().cpu(),
                "native_sr": self._sr,
            },
        )

    @torch.inference_mode()
    def _decode_native(self, encoded: EncodedRepresentation) -> AudioSignal:
        codes_t = encoded.aux["audio_codes_tensor"].to(self.device)  # (2, K, T_lat)
        dec_out = self._model.decode(audio_codes=codes_t, return_dict=True)
        wav = dec_out.audio_values  # (2, T_dec) or (2, 1, T_dec)
        if wav.dim() == 3:
            wav = wav.squeeze(1)
        return AudioSignal(waveform=wav.detach().cpu().float().numpy(), sample_rate=self._sr)

    def perturb_encoded(
        self,
        encoded: EncodedRepresentation,
        level: float,
        rng: np.random.Generator,
    ) -> tuple[EncodedRepresentation, dict[str, Any]]:
        """Randomly replace discrete RVQ tokens (prob = min(0.5, level * 0.2))."""
        codes_t = encoded.aux["audio_codes_tensor"].clone()  # (2, K, T_lat)
        flip_prob = float(min(0.5, max(0.0, level * 0.2)))
        codes_np = codes_t.numpy().copy()
        mask = rng.random(codes_np.shape) < flip_prob
        rand_toks = rng.integers(0, self._codebook_size, size=codes_np.shape, dtype=np.int64)
        codes_np[mask] = rand_toks[mask]

        new_aux = dict(encoded.aux)
        new_aux["audio_codes_tensor"] = torch.from_numpy(codes_np)
        codes_flat = np.concatenate([codes_np[0], codes_np[1]], axis=-1)[np.newaxis, :, :]
        return (
            EncodedRepresentation(continuous=None, codes=codes_flat, aux=new_aux),
            {
                "mode": "rvq_token_flip",
                "target_flip_prob": flip_prob,
                "actual_flip_rate": float(np.mean(mask)),
            },
        )
