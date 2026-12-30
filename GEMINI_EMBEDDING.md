Restricting `gemini-embedding-2` to your ~1,200–1,500 open-vocabulary tag bank on windowed audio crops—while pulling genre from curated metadata and deterministic attributes from DSP—is generally the highest-leverage split for generative conditioning.

Public open-vocabulary music datasets tend to fail for two structural reasons: legacy social-tag corpora (such as Last.fm/MSD, MagnaTagATune, and MTG-Jamendo) suffer from severe **track-level scope bleed** (applying a 6-second bridge tag to an entire 4-minute song) and uploader spam, while newer synthetic caption sets like `LP-MusicCaps` feed those sparse, noisy multi-label tags into text-only LLMs without audio access, amplifying creative false-positive hallucinations. In downstream training, **false positives are far more destructive than false negatives**: under conditioning dropout, an omitted true tag looks just like intentional dropout, whereas an incorrect tag actively degrades conditional mutual information and teaches a model to ignore subtle modifiers.

---

## 1. Three Zero-Shot Traps in `gemini-embedding-2` (Even Without Genre Tags)

Removing explicit genre labels from your vocabulary does not remove genre geometry from the audio embeddings. How strongly the model's non-semantic components distort zero-shot `Text ↔ Audio` scoring typically depends on mix density, vocal presence, and tag specificity:

| Failure Mode | Geometric Cause in `gemini-embedding-2` | Typical Open-Vocab False Positive |
| --- | --- | --- |
| **Implicit Genre-Proxy & Hubness Pull** | Perceptual co-occurrence ($\mathbf{p}_{\text{perceptual}}$) + modality cone gap ($\boldsymbol{\mu}_{\text{modality}}$) | `"cathedral reverb"` or `"tape hiss"` firing on a dry indie-folk vocal simply because acoustic folk instrumentation clusters near lo-fi/ambient room recordings; broad tags (`"warm analog saturation"`) acting as universal hubs that score high on most tracks. |
| **Sung-Lyric Semantic Leakage** | Native raw-audio encoding with heavy speech-text alignment (`MSEB` mrr@10 of 73.9) | A bone-dry hip-hop or pop vocal singing the words *"standing in a choir"* or *"echoes in the cathedral"* pulling the audio vector toward `"anthemic choir harmonies"` or `"cathedral reverb"`. |
| **Prefix & Pooling Asymmetry** | Inline text task prefixes (`task: ...`) vs. unprefixed raw audio bytes + full-clip mean pooling | Wrapping text tags in document-search prefixes shifts the text cone toward RAG queries rather than acoustic descriptors, while embedding long 80–180 s clips dilutes localized 8-bar arrangement tags into the song's dominant average energy. |

---

## 2. Architecture for High-Precision, Abstention-First Zero-Shot Labeling

To turn `gemini-embedding-2` into a conservative labeler that prefers **abstaining** over stamping a wrong tag, you want to cancel out the modality offset, hubness, and co-occurrence priors before thresholding.

### A. Acoustic Prompt Ensembling (One Item per Request)

`gemini-embedding-2` ignores the legacy `task_type` API field and conditions text through inline prompt prefixes (such as `task: classification | query: {content}`), while auto-normalizing 3,072-, 1,536-, or 768-dimensional outputs to unit length. Because raw audio `Part.from_bytes` inputs carry no text prefix, test bare acoustic phrases against `task: classification | query: ...` on a small audit set first—RAG-style `task: search result` prefixes often bias toward topical text retrieval rather than sonic texture.

For each open-vocabulary tag $c$, embed **3 to 5 uniform acoustic carrier templates** separately and L2-normalize their mean vector $\mathbf{t}_c$ (prompt ensembling reliably outperforms single-phrase prototypes in zero-shot audio spaces by averaging out syntax priors $\boldsymbol{\nu}_{\text{surface}}$):

* `"music audio clip featuring {tag}"`
* `"sound recording characterized by {tag}"`
* `"musical mix and arrangement with {tag}"`

*(Note on batching: passing multiple parts in a single `embed_content` call produces one aggregated multimodal vector rather than separate embeddings, so submit one clip or template per item via the Batch API.)*

### B. Windowed & Stem-Routed Audio Queries

Instead of feeding full tracks up to the 80–180 s MP3/WAV limit, embed **10–15 s structural crops** and route open-vocabulary categories to separated stems whenever stems and DSP guards are available:

* **Instrumental / Accompaniment Stem $\rightarrow$ `[production]`, `[spatial]`, `[instrumentation]` tags:** Stripping the lead vocal removes sung words, largely preventing speech-semantic lyric leakage from triggering tags like `"cathedral reverb"`, `"vinyl crackle"`, or `"orchestral brass swell"`.
* **Vocal Stem (or VAD-Gated Mix) $\rightarrow$ `[vocal]` tags:** Hard-gate with a deterministic vocal-activity / RMS check first so instrumental crops cannot receive `"breathy falsetto"` or `"anthemic choir harmonies"`, then score vocal delivery and harmony tags without drum/synth masking.
* **Mix Bus $\rightarrow$ `[mood]` & glue/mastering tags:** Holistic mix descriptors (`"heavily compressed pumping mix"`, `"melancholic build"`) depend on stem interaction and belong on the full crop.

### C. Corpus-Calibrated Hubness Suppression (Centered CSLS + Per-Tag Z-Score)

Raw cosine scores $\mathbf{a}_i^\top \mathbf{t}_c$ cannot share a single global cutoff across 1,200+ tags. Over a stratified background pool of unlabeled audio windows (e.g., 20k–50k crops):

1. **Modality Centering:** Subtract the empirical audio centroid $\bar{\mathbf{a}}$ from all audio embeddings and the tag-bank centroid $\bar{\mathbf{t}}$ from all tag prototypes, then L2-renormalize both sets.
2. **Cross-Domain Similarity Local Scaling (CSLS):** Penalize "hub" tags that sit near the cone apex and absorb queries across the modality gap (the same hub-redistribution principle behind Inverted Softmax corrections in zero-shot contrastive spaces):

$$\text{CSLS}(\mathbf{a}_i, \mathbf{t}_c) = 2\,\mathbf{a}_i^\top \mathbf{t}_c - \frac{1}{K}\sum_{\mathbf{t} \in \mathcal{N}_K(\mathbf{a}_i)} \mathbf{a}_i^\top \mathbf{t} - \frac{1}{K}\sum_{\mathbf{a} \in \mathcal{N}_K(\mathbf{t}_c)} \mathbf{a}^\top \mathbf{t}_c$$



with neighborhood size $K$ typically around $10\text{–}20$.
3. **Per-Tag Z-Standardization:** Normalize each tag column across the background audio pool so scores represent standard deviations above that specific tag's background floor:

$$z_{i,c} = \frac{\text{CSLS}(\mathbf{a}_i, \mathbf{t}_c) - \mu_c}{\sigma_c}$$



### D. Contrastive Foil Margins (Canceling Co-occurrence Bias)

Avoid running a single softmax across all 1,200+ tags—open-vocabulary attributes are non-exclusive (`"cathedral reverb"` and `"anthemic choir harmonies"` genuinely co-occur), and forcing every window to pick top-$k$ winners manufactures noise on plain mixes.

Instead, attach **2 to 4 explicit acoustic foils** $F(c)$ to each tag (or mutually exclusive micro-group) that share the musical domain context while negating the target acoustic trait:

* **Target:** `"cathedral reverb"` $\leftrightarrow$ **Foils:** `{"dry close-mic studio recording with no reverb", "tight dead room acoustics"}`
* **Target:** `"anthemic choir harmonies"` $\leftrightarrow$ **Foils:** `{"single solo lead vocal with no backing harmonies", "intimate dry solo vocal"}`

Accept tag $c$ on window $i$ only when **both** the corpus-calibrated rarity threshold and the local contrastive foil margin hold:

$$z_{i,c} \ge \tau_z \quad \text{and} \quad \Big(\mathbf{a}_i^\top \mathbf{t}_c - \max_{f \in F(c)} \mathbf{a}_i^\top \mathbf{t}_f\Big) \ge \delta_c$$

Because both the target and its dry/solo foil share nearly identical genre and instrumentation co-occurrence priors ($\mathbf{p}_{\text{co-occur}}$), subtracting the hardest foil cancels out the shared background association. If an acoustic folk song has no actual reverb, both `"cathedral reverb"` and `"dry close-mic recording"` get pulled roughly equally—collapsing the margin near zero and rejecting the false positive.

---

## 3. Vectorized Calibration & Foil-Gate Reference

Once embeddings are stored offline, the entire calibration and abstention pass over hundreds of thousands of windows runs in seconds on GPU or CPU:

```python
import numpy as np

def score_and_gate_tags(
    A_raw: np.ndarray,       # (N_windows, D) unit audio embeddings
    T_raw: np.ndarray,       # (N_tags, D) unit ensembled tag embeddings
    F_raw: np.ndarray,       # (N_foils, D) unit foil embeddings
    tag_to_foils: list[list[int]],
    k_csls: int = 15,
    z_thresh: float = 2.8,   # ~99.7th percentile under Gaussian background; tune on 100-clip audit
    margin_thresh: float = 0.04,
) -> np.ndarray:
    eps = 1e-8

    # 1. Separate modality mean-centering + L2 renormalization
    a_mean = A_raw.mean(axis=0, keepdims=True)
    tf_mean = np.concatenate([T_raw, F_raw], axis=0).mean(axis=0, keepdims=True)

    A = A_raw - a_mean
    A /= np.linalg.norm(A, axis=1, keepdims=True) + eps

    T = T_raw - tf_mean
    T /= np.linalg.norm(T, axis=1, keepdims=True) + eps

    F = F_raw - tf_mean
    F /= np.linalg.norm(F, axis=1, keepdims=True) + eps

    # 2.Centered similarity + CSLS hubness penalty
    S = A @ T.T  # (N_windows, N_tags)
    r_A = np.partition(S, -k_csls, axis=1)[:, -k_csls:].mean(axis=1, keepdims=True)
    r_T = np.partition(S, -k_csls, axis=0)[-k_csls:, :].mean(axis=0, keepdims=True)
    csls = 2.0 * S - r_A - r_T

    # 3. Per-tag corpus Z-score
    mu_c = csls.mean(axis=0, keepdims=True)
    std_c = csls.std(axis=0, keepdims=True) + eps
    Z = (csls - mu_c) / std_c

    # 4. Contrastive foil margin gate
    S_foils = A @ F.T  # (N_windows, N_foils)
    foil_max = np.column_stack([
        S_foils[:, foil_ids].max(axis=1) for foil_ids in tag_to_foils
    ])
    margins = S - foil_max

    # Boolean multi-label assignment (naturally abstains when nothing clears both gates)
    return (Z >= z_thresh) & (margins >= margin_thresh)

```

With $\tau_z$ tuned around $2.5\text{–}3.5$, a typical 10–15 s window might receive anywhere from **0 to 5 high-confidence open-vocabulary tags**—leaving ambiguous windows cleanly untagged rather than polluting your training manifest.
