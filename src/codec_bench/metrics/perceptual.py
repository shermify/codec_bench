"""Deep perceptual & musical semantic preservation via LAION-CLAP embeddings and CLAP-FAD."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import linalg

from codec_bench.audio import resample_array
from codec_bench.types import AudioSignal


class CLAPEvaluator:
    """Lazy-loaded LAION CLAP evaluator for pairwise semantic cosine similarity and Fréchet Audio Distance."""

    def __init__(
        self,
        model_id: str = "laion/larger_clap_music",
        device: str = "cuda",
    ) -> None:
        self.model_id = model_id
        self.device = device
        self._model: Any = None
        self._processor: Any = None
        self._sr = 48000

    def load(self) -> None:
        if self._model is not None:
            return
        from transformers import ClapModel, ClapProcessor

        self._processor = ClapProcessor.from_pretrained(self.model_id)
        self._model = ClapModel.from_pretrained(self.model_id).to(self.device)
        self._model.eval()

    def unload(self) -> None:
        self._model = None
        self._processor = None
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def embed(self, sig: AudioSignal) -> np.ndarray:
        """Compute L2-normalized 512-dim CLAP audio embedding for an AudioSignal."""
        import torch

        self.load()
        mono = sig.to_mono()
        if sig.sample_rate != self._sr:
            mono = resample_array(mono[np.newaxis, :], sig.sample_rate, self._sr)[0]
        # CLAP expects <= 10s chunks cleanly; for longer tracks average chunk embeddings
        chunk_len = self._sr * 10
        if len(mono) <= chunk_len:
            chunks = [mono]
        else:
            stride = self._sr * 8
            chunks = [mono[i : i + chunk_len] for i in range(0, len(mono) - self._sr, stride)]
            if not chunks:
                chunks = [mono[:chunk_len]]

        embs = []
        with torch.inference_mode():
            for ch in chunks:
                inputs = self._processor(audio=ch, sampling_rate=self._sr, return_tensors="pt")
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                out = self._model.get_audio_features(**inputs)
                # transformers 5.x may return BaseModelOutputWithPooling or a Tensor
                if not isinstance(out, torch.Tensor):
                    if hasattr(out, "pooler_output") and out.pooler_output is not None:
                        out = out.pooler_output
                    elif hasattr(out, "last_hidden_state"):
                        out = out.last_hidden_state.mean(dim=1)
                vec = out[0].detach().cpu().float().numpy()
                embs.append(vec)

        mean_emb = np.mean(embs, axis=0).astype(np.float64)
        norm = float(np.linalg.norm(mean_emb)) + 1e-12
        return (mean_emb / norm).astype(np.float32)

    @staticmethod
    def cosine_similarity(e1: np.ndarray, e2: np.ndarray) -> float:
        n1 = float(np.linalg.norm(e1)) + 1e-12
        n2 = float(np.linalg.norm(e2)) + 1e-12
        return float(np.dot(e1, e2) / (n1 * n2))

    @staticmethod
    def frechet_distance(embs_ref: np.ndarray, embs_est: np.ndarray, eps: float = 1e-6) -> float | None:
        """Compute Fréchet Audio Distance (FAD) between two sets of CLAP embeddings (N, D)."""
        if len(embs_ref) < 2 or len(embs_est) < 2:
            return None
        mu1 = np.mean(embs_ref, axis=0)
        mu2 = np.mean(embs_est, axis=0)
        sigma1 = np.cov(embs_ref, rowvar=False) + np.eye(embs_ref.shape[1]) * eps
        sigma2 = np.cov(embs_est, rowvar=False) + np.eye(embs_est.shape[1]) * eps

        diff = mu1 - mu2
        covmean = linalg.sqrtm(sigma1 @ sigma2)
        if np.iscomplexobj(covmean):
            covmean = covmean.real
        fad = float(diff @ diff + np.trace(sigma1 + sigma2 - 2.0 * covmean))
        return max(0.0, fad)
