"""Information bottleneck & latent-space geometry diagnostics (continuous AE & discrete RVQ)."""

from __future__ import annotations

import numpy as np
from scipy.stats import kurtosis

from codec_bench.types import CodecSpec, EncodedRepresentation


def latent_bottleneck_metrics(
    encoded: EncodedRepresentation,
    spec: CodecSpec,
) -> dict[str, float | None]:
    """Inspect latent dimensionality utilization, isotropy, Gaussianity, temporal smoothness, and RVQ entropy."""
    metrics: dict[str, float | None] = {}

    # 1. Continuous latent geometry (SAME-L/S native latents, or EnCodec post-VQ continuous embeddings)
    if encoded.continuous is not None:
        z = np.asarray(encoded.continuous, dtype=np.float64)
        # Expected shape: (B, D, T) -> squeeze batch
        if z.ndim == 3:
            z = z[0]
        if z.ndim == 2 and z.shape[1] >= 4:
            d, t = z.shape
            metrics["latent_frames"] = float(t)

            # Channel-wise statistics
            ch_std = np.std(z, axis=1)
            med_std = float(np.median(ch_std)) + 1e-12
            dead_pct = float(np.mean(ch_std < 0.01 * med_std) * 100.0)
            std_cv = float(np.std(ch_std) / (np.mean(ch_std) + 1e-12))

            # Effective rank / Participation Ratio via centered SVD
            z_centered = z - np.mean(z, axis=1, keepdims=True)
            try:
                svals = np.linalg.svd(z_centered, compute_uv=False)
                eigvals = svals**2
                sum_e = float(np.sum(eigvals))
                sum_e2 = float(np.sum(eigvals**2))
                eff_rank = (sum_e**2) / max(sum_e2, 1e-18)
                max_possible_rank = float(min(d, t))
                rank_ratio = eff_rank / max(max_possible_rank, 1.0)
            except Exception:
                eff_rank = None
                rank_ratio = None

            # Temporal smoothness: mean lag-1 cosine similarity between consecutive frames z[:, t], z[:, t+1]
            norms = np.linalg.norm(z, axis=0) + 1e-12
            z_unit = z / norms[np.newaxis, :]
            lag1_cos = float(np.mean(np.sum(z_unit[:, :-1] * z_unit[:, 1:], axis=0)))

            # Excess kurtosis (Gaussianity diagnostic — 0.0 = ideal Gaussian prior for diffusion/flow models)
            valid_ch = ch_std > 1e-8
            if np.any(valid_ch) and t >= 8:
                k_vals = kurtosis(z[valid_ch], axis=1, fisher=True, bias=False)
                med_kurt = float(np.nanmedian(k_vals))
            else:
                med_kurt = None

            metrics.update(
                {
                    "latent_effective_rank": float(eff_rank) if eff_rank is not None else None,
                    "latent_rank_ratio": float(rank_ratio) if rank_ratio is not None else None,
                    "latent_dead_dims_pct": dead_pct,
                    "latent_channel_std_cv": std_cv,
                    "latent_temporal_smoothness": lag1_cos,
                    "latent_excess_kurtosis": med_kurt,
                }
            )

    # 2. Discrete RVQ codebook diagnostics (EnCodec, DAC, etc.)
    if encoded.codes is not None and spec.codebook_size:
        codes = np.asarray(encoded.codes, dtype=np.int64)
        if codes.ndim == 3:
            codes = codes[0]  # (K, T)
        if codes.ndim == 2 and codes.shape[1] >= 2:
            k_layers, t_frames = codes.shape
            cb_size = int(spec.codebook_size)
            max_bits = float(np.log2(cb_size))

            util_list = []
            perp_list = []
            ent_eff_list = []
            for k in range(k_layers):
                vals, counts = np.unique(codes[k], return_counts=True)
                probs = counts.astype(np.float64) / float(t_frames)
                entropy_bits = float(-np.sum(probs * np.log2(probs + 1e-15)))
                perplexity = float(2.0**entropy_bits)
                util_list.append(100.0 * len(vals) / float(cb_size))
                perp_list.append(perplexity / float(cb_size))
                ent_eff_list.append(entropy_bits / max(max_bits, 1e-6))

            # Effective empirical bitrate based on observed Shannon entropy
            emp_bits_per_frame = float(np.sum([e * max_bits for e in ent_eff_list]))
            emp_kbps = (emp_bits_per_frame * spec.latent_rate_hz) / 1000.0

            metrics.update(
                {
                    "rvq_active_codebooks": float(k_layers),
                    "rvq_codebook_util_pct": float(np.mean(util_list)),
                    "rvq_norm_perplexity": float(np.mean(perp_list)),
                    "rvq_coarse_norm_perplexity": float(perp_list[0]),
                    "rvq_entropy_efficiency": float(np.mean(ent_eff_list)),
                    "rvq_empirical_kbps": emp_kbps,
                }
            )

    return metrics
