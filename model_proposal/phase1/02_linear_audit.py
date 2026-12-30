"""Phase 1 — Step 2: Eigenvalue audit & evaluation of linear splits (PCA & GPT's codicodec_split.py DSP-RRR).

Audits:
  1. ACE-Step 1.5 VAE (25 Hz x 64D): eigenvalue spectrum, effective rank, PCA truncation MSE on held-out val.
  2. CoDiCodec (1.46 Hz x 512D): eigenvalue spectrum, whitening amplification factors, and held-out val
     evaluation of GPT's codicodec_split.py in PCA mode vs DSP-supervised RRR across floor={1e-6, 1e-2, 5e-2}.
  3. Linear R^2 breakdown by DSP feature family (sub-bands, stereo S/M, onset flux, chroma) to test whether
     CoDiCodec encodes within-chunk phrasing/timing linearly or nonlinearly.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path("/home/daniel/Projects/codec_bench/model_proposal")))
import codicodec_split as cs  # noqa: E402

RUN_DIR = Path("/home/daniel/Projects/codec_bench/runs/phase1_bottleneck")
CACHE_DIR = RUN_DIR / "cache"
OUT_DIR = RUN_DIR / "linear_audit"


def effective_rank(eigvals: np.ndarray) -> float:
    e = np.maximum(eigvals, 0.0)
    s1 = float(np.sum(e))
    s2 = float(np.sum(e**2))
    return (s1**2) / max(s2, 1e-18)


def fit_pca_unwhitened(x_train: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (mean, eigvals_desc, eigvecs_desc) on [N, D] float64."""
    x = x_train.astype(np.float64)
    mean = x.mean(axis=0)
    xc = x - mean
    cov = (xc.T @ xc) / len(xc)
    eig, vec = np.linalg.eigh((cov + cov.T) * 0.5)
    return mean, eig[::-1], vec[:, ::-1]


def eval_linear_r2(c_tr: np.ndarray, y_tr: np.ndarray, c_va: np.ndarray, y_va: np.ndarray, ridge: float = 1e-3) -> dict[str, float]:
    """Fit ridge linear regression c_tr -> standardized y_tr and measure held-out R^2 on val by feature family."""
    y_mean = y_tr.mean(axis=0, keepdims=True)
    y_std = y_tr.std(axis=0, keepdims=True)
    y_std = np.where(y_std < 1e-6, 1.0, y_std)
    yt = (y_tr - y_mean) / y_std
    yv = (y_va - y_mean) / y_std

    c_mean = c_tr.mean(axis=0, keepdims=True)
    ct = c_tr - c_mean
    cv = c_va - c_mean

    d = ct.shape[1]
    a = ct.T @ ct + ridge * len(ct) * np.eye(d, dtype=np.float64)
    b = ct.T @ yt
    w = np.linalg.solve(a, b)
    pred = cv @ w  # [N_val, 320]

    # Per-feature R^2 on val: 1 - MSE / Var
    mse_f = np.mean((yv - pred) ** 2, axis=0)
    var_f = np.var(yv, axis=0)
    valid = var_f > 1e-6
    r2_f = np.zeros_like(mse_f)
    r2_f[valid] = 1.0 - mse_f[valid] / var_f[valid]

    # Reshape to [16 sub-bins, 20 features]
    r2_grid = r2_f.reshape(16, 20)
    return {
        "overall_r2": float(np.mean(r2_f[valid])),
        "log_bands_6_r2": float(np.mean(r2_grid[:, 0:6])),
        "low_bands_r2": float(np.mean(r2_grid[:, 0:2])),
        "mid_vocal_bands_r2": float(np.mean(r2_grid[:, 2:4])),
        "high_bands_r2": float(np.mean(r2_grid[:, 4:6])),
        "ms_stereo_r2": float(np.mean(r2_grid[:, 6:7])),
        "onset_flux_r2": float(np.mean(r2_grid[:, 7:8])),
        "chroma_12_r2": float(np.mean(r2_grid[:, 8:20])),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Loading cached latents...")
    ace_tr = np.load(CACHE_DIR / "acestep_train.npy").reshape(-1, 64)
    ace_va = np.load(CACHE_DIR / "acestep_val.npy").reshape(-1, 64)
    codi_tr = np.load(CACHE_DIR / "codicodec_train.npy").reshape(-1, 8, 64)
    codi_va = np.load(CACHE_DIR / "codicodec_val.npy").reshape(-1, 8, 64)
    dsp_tr = np.load(CACHE_DIR / "dsp_train.npy").reshape(-1, 320)
    dsp_va = np.load(CACHE_DIR / "dsp_val.npy").reshape(-1, 320)

    print(f"ACE-Step frames: train={ace_tr.shape}, val={ace_va.shape}")
    print(f"CoDiCodec chunks: train={codi_tr.shape}, val={codi_va.shape}, dsp={dsp_tr.shape}")

    # ------------------------------------------------------------------
    # 1. ACE-Step 25 Hz VAE PCA Audit
    # ------------------------------------------------------------------
    ace_mean, ace_eig, ace_vec = fit_pca_unwhitened(ace_tr)
    ace_cum = np.cumsum(np.maximum(ace_eig, 0.0)) / np.sum(np.maximum(ace_eig, 0.0))
    ace_eff_rank = effective_rank(ace_eig)
    ace_va_c = ace_va.astype(np.float64) - ace_mean
    ace_va_var = float(np.mean(np.sum(ace_va_c**2, axis=-1)))
    ace_va_proj = ace_va_c @ ace_vec

    ace_pca_curve = {}
    for k in (4, 8, 12, 16, 24, 32, 48, 64):
        rec = ace_va_proj[:, :k] @ ace_vec[:, :k].T + ace_mean
        mse = float(np.mean((ace_va - rec) ** 2))
        nmse = float(np.mean(np.sum((ace_va - rec) ** 2, axis=-1)) / ace_va_var)
        cos = float(
            np.mean(
                np.sum(ace_va * rec, axis=-1)
                / (np.linalg.norm(ace_va, axis=-1) * np.linalg.norm(rec, axis=-1) + 1e-8)
            )
        )
        ace_pca_curve[str(k)] = {
            "train_cum_var": float(ace_cum[k - 1]),
            "val_mse": mse,
            "val_rel_err": nmse,
            "val_r2_latent": 1.0 - nmse,
            "val_cos": cos,
        }

    np.savez(OUT_DIR / "acestep_pca.npz", mean=ace_mean, eigvals=ace_eig, eigvecs=ace_vec)
    print(
        f"\n[ACE-Step 64D] eff_rank={ace_eff_rank:.1f}/64 ({100*ace_eff_rank/64:.1f}%), "
        f"eig_max/eig_min={ace_eig[0]/max(ace_eig[-1], 1e-12):.1f}x"
    )
    for k in (4, 8, 12, 16, 24, 32, 48):
        r = ace_pca_curve[str(k)]
        print(f"  PCA k={k:2d}: val_R2={r['val_r2_latent']:.4f}, val_MSE={r['val_mse']:.4f}, cos={r['val_cos']:.4f}")

    # ------------------------------------------------------------------
    # 2. CoDiCodec 512D Eigenvalue Spectrum & Whitening Amplification Audit
    # ------------------------------------------------------------------
    codi_flat_tr = codi_tr.reshape(-1, 512)
    codi_flat_va = codi_va.reshape(-1, 512)
    codi_mean, codi_eig, codi_vec = fit_pca_unwhitened(codi_flat_tr)
    codi_cum = np.cumsum(np.maximum(codi_eig, 0.0)) / np.sum(np.maximum(codi_eig, 0.0))
    codi_eff_rank = effective_rank(codi_eig)
    codi_va_var = float(np.mean(np.sum((codi_flat_va.astype(np.float64) - codi_mean) ** 2, axis=-1)))

    # Whitening amplification factor relative to axis 0
    amp_ratio = np.sqrt(codi_eig[0] / np.maximum(codi_eig, 1e-6 * codi_eig[0]))
    print(
        f"\n[CoDiCodec 512D] eff_rank={codi_eff_rank:.1f}/512 ({100*codi_eff_rank/512:.1f}%), "
        f"eig[0]={codi_eig[0]:.3f}, eig[127]={codi_eig[127]:.3f}, eig[255]={codi_eig[255]:.3f}, eig[511]={codi_eig[511]:.4f}"
    )
    print(
        f"  Whitening amp (vs axis 0): @128={amp_ratio[127]:.2f}x, @256={amp_ratio[255]:.2f}x, "
        f"@384={amp_ratio[383]:.2f}x, @512={amp_ratio[511]:.2f}x"
    )
    print(
        f"  PCA cum_var: k=32:{codi_cum[31]:.3f}, k=64:{codi_cum[63]:.3f}, "
        f"k=128:{codi_cum[127]:.3f}, k=256:{codi_cum[255]:.3f}, k=384:{codi_cum[383]:.3f}"
    )

    np.savez(OUT_DIR / "codicodec_eig.npz", mean=codi_mean, eigvals=codi_eig, eigvecs=codi_vec)

    # ------------------------------------------------------------------
    # 3. Evaluate GPT's codicodec_split.py: PCA vs DSP-RRR across floors
    # ------------------------------------------------------------------
    codi_methods: dict[str, dict] = {}
    configs = [
        ("pca_floor1e-6", False, 1e-6),
        ("rrr_floor1e-6", True, 1e-6),
        ("rrr_floor1e-2", True, 1e-2),
        ("rrr_floor5e-2", True, 5e-2),
    ]
    for name, supervised, floor in configs:
        shards = [(codi_tr, dsp_tr)] if supervised else [codi_tr]
        basis = cs.fit(shards, floor=floor)
        if name in ("pca_floor1e-6", "rrr_floor1e-6", "rrr_floor1e-2"):
            basis.save(OUT_DIR / f"codicodec_{name}.npz")

        h_tr = (codi_flat_tr.astype(np.float64) - basis.mean) @ basis.analysis
        h_va = (codi_flat_va.astype(np.float64) - basis.mean) @ basis.analysis

        # Check whitening health on held-out val (ideally ~1.0; >>1 means overfitting!)
        va_std_coarse = float(np.mean(np.std(h_va[:, :128], axis=0)))
        va_std_fine = float(np.mean(np.std(h_va[:, 128:], axis=0)))
        va_std_max = float(np.max(np.std(h_va, axis=0)))

        by_k = {}
        for k in (32, 64, 128, 256, 384, 512):
            if k < 512:
                c_va, f_va = basis.split(codi_va, k=k)
                rec = basis.join(c_va, np.zeros_like(f_va)).reshape(-1, 512)
                c_tr_k = h_tr[:, :k]
                c_va_k = h_va[:, :k]
            else:
                rec = codi_flat_va
                c_tr_k = h_tr
                c_va_k = h_va

            mse = float(np.mean((codi_flat_va - rec) ** 2))
            nmse = float(np.mean(np.sum((codi_flat_va - rec) ** 2, axis=-1)) / codi_va_var)
            cos = float(
                np.mean(
                    np.sum(codi_flat_va * rec, axis=-1)
                    / (np.linalg.norm(codi_flat_va, axis=-1) * np.linalg.norm(rec, axis=-1) + 1e-8)
                )
            )
            dsp_r2 = eval_linear_r2(c_tr_k, dsp_tr.astype(np.float64), c_va_k, dsp_va.astype(np.float64))
            by_k[str(k)] = {
                "val_mse": mse,
                "val_r2_latent": 1.0 - nmse,
                "val_cos": cos,
                "dsp_r2": dsp_r2,
            }

        codi_methods[name] = {
            "supervised": supervised,
            "floor": floor,
            "val_h_std_coarse128": va_std_coarse,
            "val_h_std_fine384": va_std_fine,
            "val_h_std_max": va_std_max,
            "by_k": by_k,
        }

        r128 = by_k["128"]
        r512 = by_k["512"]
        print(
            f"\n[{name}] val_h_std(c/f/max)={va_std_coarse:.3f}/{va_std_fine:.3f}/{va_std_max:.3f}"
        )
        print(
            f"  k=128: latent_R2={r128['val_r2_latent']:.4f}, latent_MSE={r128['val_mse']:.4f} | "
            f"DSP R2: all={r128['dsp_r2']['overall_r2']:.3f}, bands={r128['dsp_r2']['log_bands_6_r2']:.3f}, "
            f"onset={r128['dsp_r2']['onset_flux_r2']:.3f}, chroma={r128['dsp_r2']['chroma_12_r2']:.3f}, "
            f"stereo={r128['dsp_r2']['ms_stereo_r2']:.3f}"
        )
        if name == "pca_floor1e-6":
            print(
                f"  k=512 (linear ceiling from full CoDiCodec): "
                f"all={r512['dsp_r2']['overall_r2']:.3f}, bands={r512['dsp_r2']['log_bands_6_r2']:.3f}, "
                f"onset={r512['dsp_r2']['onset_flux_r2']:.3f}, chroma={r512['dsp_r2']['chroma_12_r2']:.3f}, "
                f"stereo={r512['dsp_r2']['ms_stereo_r2']:.3f}"
            )

    summary = {
        "acestep": {
            "dim": 64,
            "effective_rank": ace_eff_rank,
            "effective_rank_pct": 100.0 * ace_eff_rank / 64.0,
            "eigvals": ace_eig.tolist(),
            "cum_var": ace_cum.tolist(),
            "pca_by_k": ace_pca_curve,
        },
        "codicodec": {
            "dim": 512,
            "effective_rank": codi_eff_rank,
            "effective_rank_pct": 100.0 * codi_eff_rank / 512.0,
            "eigvals": codi_eig.tolist(),
            "cum_var": codi_cum.tolist(),
            "whitening_amp_floor1e-6": amp_ratio.tolist(),
            "methods": codi_methods,
        },
    }
    (OUT_DIR / "linear_audit_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nSaved linear audit to {OUT_DIR / 'linear_audit_summary.json'}")


if __name__ == "__main__":
    main()
