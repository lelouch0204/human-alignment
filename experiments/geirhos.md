# Geirhos `model-vs-human` core evaluation

## Scope

Evaluates the six official TensorFlow SavedModel exports—**DINOv2-B** (`dino`) and **SigLIP-B** (`siglip`), each in **Base** (`base_model`), **UnAligNet** (`untransformed`, teacher-distilled control), and **AligNet** (`alignet`, human-aligned)—on the core shape–texture and shape-only datasets from `bethgelab/model-vs-human`.

- **Representations:** `pre_logits` (`768`-d, primary) and `triplet_logits` (`1024`-d, secondary; Base's triplet projection is reported untrained by the publisher).
- **Preprocessing:** `224×224` RGB direct bicubic resize (`cv2.INTER_CUBIC`) scaled to `[0, 1]` `float32`, via `human_alignment.models.load_images`. SigLIP's released configuration matches this recipe; DINOv2's original training preprocessing provenance remains an open caveat when comparing across families.

---

## Datasets & Pinned Provenance

All preparation is handled by `src/human_alignment/geirhos_prepare.py` into ignored `outputs/geirhos/data/`:

1. **Core `model-vs-human` test sets** (`bethgelab/model-vs-human` release `v0.1`):
   - `cue-conflict`: `1,280` images (`1,200` incongruent shape≠texture trials + `80` congruent shape=texture trials across 16 entry-level categories).
   - `silhouette`: `160` black-on-white silhouettes.
   - `edge`: `160` edge-extracted line drawings.
   - `sketch`: `800` human-drawn sketches (extracted from `dnn/session-1/` and joined to human trials by canonical filename after stripping the `####_ske_dnn_0_<cat>_00_` prefix).
2. **Human observer responses** (`bethgelab/model-vs-human` commit `79ed7cd1d9ac3a114e71b6638f0a98bdd627316c`, `raw-data/`):
   - `10` subjects each for `cue-conflict`, `silhouette`, and `edge`; `7` subjects for `sketch`.
   - Timeout / missing `"na"` responses are excluded per observer-trial.
3. **Disjoint clean 16-class set** (`vaishaal/ImageNetV2`, `matched-frequency` + `top-images` splits):
   - Mapped to the 16 `model-vs-human` entry-level categories (`airplane`, `bear`, `bicycle`, `bird`, `boat`, `bottle`, `car`, `cat`, `chair`, `clock`, `dog`, `elephant`, `keyboard`, `knife`, `oven`, `truck`) using the exact `0..999` ImageNet class index lists from `modelvshuman/helper/human_categories.py` at commit `79ed7cd1d9ac3a114e71b6638f0a98bdd627316c`.
   - Deduplicated by SHA-256 and round-robin sampled across synsets up to `50` images per category (`656` total; minimum `17` in `oven`, `19` in `knife`, `20` in `airplane`).
   - Verified zero SHA-256 byte overlap with all `model-vs-human` test images.

---

## Evaluation Lenses

Implemented in `src/human_alignment/geirhos.py` (`validate`, `embed`, `analyze`):

1. **Readout-free cue-conflict RSA (`compute_cue_conflict_rsa`):**
   - Computes pairwise cosine similarities across the `1,200` incongruent `cue-conflict` trials for `all_pairs` and `cross_source` (excluding pairs sharing `shape_source_id` or `texture_source_id`).
   - Reports `same_shape_diff_texture`, `diff_shape_same_texture`, `diff_shape_diff_texture` baseline, `shape_effect`, `texture_effect`, and `shape_minus_texture`.
   - Correlates the `16×16` shape-category similarity matrix (upper triangle, off-diagonal) against the symmetrized `16×16` human confusion matrix via Spearman $\rho$.
2. **`nearest_centroid` (zero-parameter cosine prototype):**
   - Averages **raw** clean `ImageNetV2` embeddings per category, then L2-normalizes each prototype.
   - Evaluates clean accuracy via 5-fold stratified cross-validation; fits full clean prototypes to predict on `cue-conflict`, `silhouette`, `edge`, and `sketch`.
3. **`linear_probe` (L2-regularized multinomial logistic regression):**
   - Pure-NumPy two-loop L-BFGS on L2-normalized features with class-balanced sample weights $w_i = 1 / (C \cdot n_{y_i})$.
   - Evaluates clean accuracy via nested 5-fold stratified CV over $\alpha \in \{10^{-4}, 10^{-3}, 10^{-2}, 10^{-1}, 1, 10, 100\}$; selects the full-clean CV `best_alpha` and fits the probe on all clean embeddings for zero-shot evaluation on the 4 core test sets.

---

## Metrics & Uncertainty

- **`cue-conflict`:** Reports **shape rate**, **texture rate**, and **other rate** separately on incongruent trials alongside Geirhos **shape bias** $= S / (S + T)$ and congruent accuracy.
- **`silhouette`, `edge`, `sketch`:** Macro-average 16-way accuracy and drop relative to clean CV accuracy.
- **Human trial-level agreement:** Mean binary error consistency ($\kappa_{\text{bin}}$) and 16-way choice Cohen's $\kappa$ ($\kappa_{16}$) across human observers, alongside human–human pairwise ceilings.
- **Contrasts & CIs:** Paired `AligNet − UnAligNet` (alignment effect) and `UnAligNet − Base` (distillation control) within each model family, with `2,000`-draw source-clustered bootstrap 95% percentile intervals (`shape_source_id` stratified by `shape_category` for `cue-conflict`; `source_id` stratified by `category` for `silhouette`, `edge`, and `sketch`).

---

## Reproduction Commands

```bash
# 1. Download and audit data + manifest
.venv/bin/python -m human_alignment.geirhos_prepare

# 2. Validate manifest, hashes, and clean/test disjointness
.venv/bin/python -m human_alignment.geirhos validate \
  --manifest outputs/geirhos/data/manifest.json

# 3. Extract embeddings for all 6 cached models + run CPU analysis via Slurm
mkdir -p outputs/geirhos/logs
sbatch --partition=coe-gpu --gres=gpu:h100:1 run_geirhos.sbatch

# 4. Run offline CPU unit tests
.venv/bin/python -m unittest tests/test_geirhos.py -v
```

---

## Caveats

- DINOv2 original training preprocessing provenance is unresolved relative to SigLIP's `[0, 1]` bicubic config; interpret cross-family gaps accordingly.
- `ImageNetV2` class counts are uneven across the 16 entry-level categories (single-synset classes `oven`, `knife`, `airplane` have `17–20` images vs. `50` in multi-synset classes); mitigated by capping at `50/class` and class-balanced probe weights.
- `cue-conflict` bootstrap intervals cluster by `shape_source_id` within `shape_category`, while `texture_source_id` crosses shape strata; all 95% CIs are exploratory without multiplicity correction.
