"""Build paired coarse and fine targets for two flow models. NumPy only.

Run 'python codicodec_split.py' for a synthetic self-test. Import it to fit on
raw continuous CoDiCodec-Flow shards. Fit once on the training split. Use the
same basis and k throughout training and synthesis, including on held-out data.

    import torch
    from codicodec_split import fit, Split, semantic_overlap, teacher_mask

    def training_shards(paths):
        for p in paths:
            x = torch.load(p, map_location='cpu', weights_only=True)['latent']
            yield x.float().numpy()   # [n_chunks,8,64], no padding rows

    basis = fit(training_shards(train_paths))  # PCA
    basis.save('basis.npz')
    basis = Split.load('basis.npz')
    c, f = basis.split(z, k=128)    # z [B,T,8,64] -> [B,T,128], [B,T,384]
    z_rec = basis.join(c, f)         # [B,T,8,64]
    z_preview = basis.join(c, f*0)   # for diagnostics, may sound poor

Alternatively yield (z, y) pairs. Each row of y contains waveform features for
one matching chunk, e.g. 16 ordered time bins of log-band energies and onsets.
Flatten just the within-chunk feature axes. Calculate y at the exact offset of
each shard. The supervised rotation orders the whitened latent dimensions by
linear predictability of standardized features. No y is needed during inference.
Use many more training chunks than dimensions. Never include evaluation data.

For on-device PyTorch, convert mean, analysis, synthesis to float32 tensors
once. Under autocast disabled, compute h=(z.float().flatten(-2)-mean)@analysis.
Then split h on the last axis. Reconstruct with (h@synthesis+mean).unflatten(
-1,(8,64)). Use CPU or float32 matmuls at full precision when testing fidelity.
This module builds targets and masks only. It does not train a model.
"""
from dataclasses import dataclass
import numpy as np

HOP = 32768    # samples per CoDiCodec chunk in the 48 kHz Flow repo
SEM = 9600     # samples per 5 Hz interval at 48 kHz
DIM = 512


def _flat(z):
    z = np.asarray(z)
    if z.shape[-2:] != (8, 64):
        raise ValueError("Expected continuous latents with shape [...,8,64]")
    return z.reshape(*z.shape[:-2], DIM)


@dataclass
class Split:
    mean: np.ndarray
    analysis: np.ndarray
    synthesis: np.ndarray

    def split(self, z, k=128):
        if not 0 < k < DIM:
            raise ValueError("k must be between 1 and 511")
        h = (_flat(z) - self.mean) @ self.analysis
        return h[..., :k], h[..., k:]

    def join(self, c, f):
        h = np.concatenate((c, f), axis=-1)
        z = h @ self.synthesis + self.mean
        return z.reshape(*z.shape[:-1], 8, 64)

    def save(self, path):
        with open(path, "wb") as out:
            np.savez(out, mean=self.mean, analysis=self.analysis, synthesis=self.synthesis)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            return cls(data["mean"], data["analysis"], data["synthesis"])


def _descending(matrix):
    values, vectors = np.linalg.eigh((matrix + matrix.T) * 0.5)
    return values[::-1], vectors[:, ::-1]


def fit(shards, floor=1e-6):
    """One pass over z arrays or (z, y) pairs. Use float64 for accumulation.

    PCA gives a variance-ranked reversible baseline. With feature targets,
    rank directions by squared cross-covariance after PCA whitening. Where
    target rank runs out, rank the unused subspace by reconstruction variance.
    floor is a fraction of the maximum eigenvalue, limiting amplification of
    near-null axes. The scale cancels when the split is inverted.
    """
    if not 0 < floor <= 1:
        raise ValueError("Use 0 < floor <= 1")
    n = 0
    sx, xx = np.zeros(DIM), np.zeros((DIM, DIM))
    for shard in shards:
        z, features = shard if isinstance(shard, tuple) else (shard, None)
        x = _flat(z).astype(np.float64, copy=False)
        y = (np.zeros((*x.shape[:-1], 0)) if features is None
             else np.asarray(features, dtype=np.float64))
        if y.ndim != x.ndim or y.shape[:-1] != x.shape[:-1] or x.size == 0:
            raise ValueError("Expected nonempty z [...,8,64] and optional y [...,features]")
        x = x.reshape(-1, DIM)
        y = y.reshape(len(x), -1)
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("Non-finite training data")
        if n == 0:
            sy, yy = np.zeros(y.shape[1]), np.zeros(y.shape[1])
            xy = np.zeros((DIM, y.shape[1]))
        if y.shape[1] != len(sy):
            raise ValueError("Feature count changed between shards")
        sx += x.sum(axis=0)
        xx += x.T @ x
        sy += y.sum(axis=0)
        yy += np.einsum("ij,ij->j", y, y)
        xy += x.T @ y
        n += len(x)
    if n <= DIM:
        raise ValueError("Need more than 512 training chunks")
    mean = sx / n
    eig, u = _descending(xx / n - np.outer(mean, mean))
    if eig[0] <= 0:
        raise ValueError("Degenerate training data")
    scale = np.sqrt(np.maximum(eig, floor * eig[0]))
    a, b = u / scale, scale[:, None] * u.T
    if len(sy):
        # Rank linear predictors of the supplied DSP targets. For exactly
        # whitened X, the first k directions solve reduced-rank regression.
        var = yy / n - (sy / n)**2
        valid = var > max(0.0, var.max()) * 1e-12
        if not valid.any():
            raise ValueError("All supplied features are constant")
        cov = xy / n - np.outer(mean, sy / n)
        cross = (a.T @ cov[:, valid]) / np.sqrt(var[valid])
        score, q = _descending(cross @ cross.T)
        rank = int((score > max(0.0, score[0]) * 1e-10).sum())
        if rank < DIM:
            rest = q[:, rank:]
            _, rot = _descending(rest.T @ (scale[:, None]**2 * rest))
            q[:, rank:] = rest @ rot
        a, b = a @ q, q.T @ b
    return Split(mean, a, b)


def semantic_overlap(n_chunks, start_sample=0):
    """Return first semantic index and [n_chunks,M] fractional overlaps.

    Assumes both streams start at sample zero, after any encoder delay
    compensation. Index the complete 5 Hz stream from first to first+M.
    Weights can pool embedded vectors, never raw token IDs. They can also
    identify keys for local cross-attention. Pad/mask the last crop if needed.
    """
    if n_chunks <= 0 or start_sample < 0:
        raise ValueError("Expected n_chunks > 0 and start_sample >= 0")
    first = start_sample // SEM
    end = (start_sample + n_chunks * HOP + SEM - 1) // SEM
    left = start_sample + HOP * np.arange(n_chunks)[:, None]
    right = SEM * np.arange(first, end)[None, :]
    overlap = np.minimum(left + HOP, right + SEM) - np.maximum(left, right)
    return first, np.maximum(overlap, 0) / HOP


def teacher_mask(n_blocks, slots_per_block=10):
    """Boolean SDPA mask for [clean, noisy] coarse slots. True means allowed.

    A block may include several codec chunks, e.g. 5 chunks x 2 slots.
    Use identical positions for the two copies. Semantic cross-attention
    is separate. This mask assumes complete unpadded example sequences.
    """
    if n_blocks < 1 or slots_per_block < 1:
        raise ValueError("Expected positive dimensions")
    i = np.repeat(np.arange(n_blocks), slots_per_block)
    q, k = i[:, None], i[None, :]
    return np.block([[k <= q, np.zeros((len(i), len(i)), dtype=bool)],
                     [k < q, k == q]])


def _test():
    import tempfile
    from pathlib import Path
    rng = np.random.default_rng(7)
    x = rng.normal(size=(2400, DIM)) * np.geomspace(4.0, 0.1, DIM)
    z = x.reshape(-1, 8, 64)
    y = x[:, -8:]  # low-variance directions deliberately relevant to the task
    val = rng.normal(size=(2, 75, 8, 64))
    for supervised in (False, True):
        shards = [(z[:700], y[:700]), (z[700:], y[700:])] if supervised else [z[:700], z[700:]]
        basis = fit(shards)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "basis.npz"
            basis.save(path)
            basis = Split.load(path)
        for k in (64, 128, 256):
            c, f = basis.split(val, k)
            np.testing.assert_allclose(basis.join(c, f), val, atol=1e-10)
            other = basis.join(c, rng.normal(size=f.shape))
            np.testing.assert_allclose(basis.split(other, k)[0], c, atol=1e-10)
        if supervised:
            c, f = basis.split(val, 8)
            rec = _flat(basis.join(c, f*0))
            np.testing.assert_allclose(rec[..., -8:], _flat(val)[..., -8:], atol=1e-9)
    first, weights = semantic_overlap(75)
    assert first == 0 and weights.shape == (75, 256)
    np.testing.assert_allclose(weights.sum(1), 1)
    np.testing.assert_allclose(weights.sum(0) * HOP, SEM)
    first, weights = semantic_overlap(75, HOP)
    assert first == 3 and weights.shape == (75, 257)
    np.testing.assert_allclose(weights.sum(1), 1)
    mask = teacher_mask(15)
    assert mask.shape == (300, 300) and not mask[:150, 150:].any()
    for i in range(15):
        row = mask[150 + 10*i]
        assert row[:150].sum() == i*10 and row[150:].sum() == 10
        assert row[:10*i].all() and row[150+10*i:160+10*i].all()
    print("Passed synthetic round-trip, fixed coarse coordinates, feature ordering, alignment and mask tests.")


if __name__ == "__main__":
    _test()
