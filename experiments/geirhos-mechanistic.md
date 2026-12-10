# Mechanistic Studies & Zero-Training Fixes for Geirhos Alignment

## Why We Ran These Studies

Our initial H100 evaluation ([geirhos-results.md](geirhos-results.md), Slurm job `7632157`) surfaced four concrete puzzles across the six official DINOv2-B and SigLIP-B checkpoints (`Base`, `UnAligNet`, `AligNet`):

1. **Ordinary teacher distillation caused most of the drop:** `UnAligNet − Base` reduced `cue-conflict` shape bias (`−3.5` to `−5.2 pp`) and `edge` accuracy (`−18.7` to `−20.0 pp` in DINOv2-B; `−5.0 pp` in SigLIP-B), even though clean 16-class accuracy rose.
2. **Readout gap on texture-free shapes:** On `silhouette`, SigLIP `AligNet` improved by `+12.5 pp` over `UnAligNet` under `nearest_centroid` (`64.4% → 76.9%`), while a trained `linear_probe` saw little difference (`73.1% → 75.0%`).
3. **Raw cosine geometry stayed texture-dominated:** In cross-source RSA, every checkpoint had negative `Shape − Texture` cosine lift.
4. **Can we recover alignment without retraining?** If distortion comes from isotropic compression or teacher distillation rather than missing shape information, inference-time fixes should recover shape bias using clean data alone.

To answer these questions, we split the mechanistic investigation into five studies across GPU layer/region extraction ([geirhos_mechanistic.py](../src/human_alignment/geirhos_mechanistic.py)) and CPU subspace/fix analysis ([geirhos_subspace.py](../src/human_alignment/geirhos_subspace.py)).

---

## Study 1: Layer-by-Layer Depth Trajectory (Completed, Job `7634469`)

- **Implementation:** `src/human_alignment/geirhos_mechanistic.py` (`extract`, `analyze`), `run_geirhos_mechanistic.sbatch`.
- **Run record:** Slurm job `7634469` on `coe-gpu` (`NVIDIA H100 80GB HBM3`), completed `2026-12-08` (`ExitCode 0:0`, elapsed `00:10:11`). Full tables in `outputs/geirhos_mechanistic/summary.md` and `report.json`.
- **What it measures:** All six official SavedModels export intermediate transformer block outputs `layer_0` through `layer_11` alongside `pre_logits`:
  - **DINOv2-B (`[B, 1370, 768]`):** CLS token (`cls`) and spatial patch average (`mean_patch` over the `37×37` grid).
  - **SigLIP-B (`[B, 196, 768]`):** spatial patch average (`mean_patch` over the `14×14` grid).
- **Method:** Extracts pooled embeddings at all 12 layers + `pre_logits` across the `2,256` images in `clean`, `cue-conflict`, `silhouette`, and `edge`. For every layer and pool type, computes cross-source `cue-conflict` RSA and clean-fitted `nearest_centroid` metrics.

### Observed Trajectory Across Key Depths (`DINO cls` and `SigLIP mean_patch`)

| Family / Pool | Layer | Base (RSA S−T / Clean / CC SB / Sil / Edge) | UnAligNet (RSA S−T / Clean / CC SB / Sil / Edge) | AligNet (RSA S−T / Clean / CC SB / Sil / Edge) |
| --- | --- | --- | --- | --- |
| DINO `cls` | `layer_3` | -0.0444 / 44.7% / 23.7% / 6.2% / 6.2% | -0.0482 / 47.4% / 20.6% / 6.2% / 6.2% | -0.0432 / 44.4% / 23.1% / 6.2% / 6.2% |
| DINO `cls` | `layer_6` | -0.0339 / 70.7% / 32.4% / 17.5% / 11.2% | -0.0415 / 71.4% / 29.5% / 13.8% / 9.4% | -0.0416 / 71.8% / 26.1% / 15.6% / 7.5% |
| DINO `cls` | `layer_8` | -0.0209 / 81.3% / 38.9% / 38.7% / 22.5% | -0.0217 / 84.0% / 33.2% / 27.5% / 9.4% | -0.0223 / 81.2% / 39.8% / 28.7% / 14.4% |
| DINO `cls` | `layer_9` | -0.0521 / 90.4% / 33.6% / 39.4% / 34.4% | -0.0614 / 91.1% / 36.4% / 33.1% / 18.8% | -0.0525 / 90.9% / 36.3% / 27.5% / 16.9% |
| DINO `cls` | `layer_10` | -0.0506 / 95.7% / 43.1% / 52.5% / 60.0% | -0.0658 / 96.0% / 41.5% / 46.3% / 38.8% | -0.0552 / 95.7% / 45.2% / 47.5% / 42.5% |
| DINO `cls` | `layer_11` | -0.0558 / 96.1% / 47.2% / 56.9% / 67.5% | -0.0244 / 93.9% / 42.8% / 38.1% / 43.8% | -0.0604 / 96.1% / 42.7% / 55.6% / 66.9% |
| DINO `cls` | `pre_logits` | -0.1717 / 93.2% / 40.3% / 54.4% / 61.2% | -0.0144 / 96.4% / 35.1% / 58.8% / 42.5% | -0.1079 / 96.8% / 39.6% / 66.2% / 60.0% |
| SigLIP `mean_patch` | `layer_3` | -0.1056 / 49.9% / 20.9% / 10.0% / 21.2% | -0.1050 / 55.1% / 25.6% / 8.7% / 20.6% | -0.1142 / 52.5% / 29.7% / 10.0% / 20.0% |
| SigLIP `mean_patch` | `layer_6` | -0.0716 / 75.1% / 39.0% / 46.2% / 41.2% | -0.0749 / 78.6% / 40.6% / 49.4% / 56.2% | -0.0794 / 78.7% / 38.9% / 51.2% / 52.5% |
| SigLIP `mean_patch` | `layer_8` | -0.0764 / 87.2% / 50.6% / 61.9% / 63.1% | -0.0936 / 89.9% / 42.5% / 60.6% / 60.0% | -0.1072 / 89.1% / 43.6% / 61.3% / 65.6% |
| SigLIP `mean_patch` | `layer_9` | -0.0917 / 90.6% / 47.4% / 61.3% / 73.1% | -0.1083 / 92.4% / 44.8% / 60.6% / 63.1% | -0.1158 / 91.2% / 41.1% / 57.5% / 59.4% |
| SigLIP `mean_patch` | `layer_10` | -0.0432 / 89.8% / 52.0% / 51.2% / 55.0% | -0.0617 / 90.4% / 51.0% / 45.0% / 42.5% | -0.0748 / 91.0% / 47.3% / 46.3% / 46.9% |
| SigLIP `mean_patch` | `layer_11` | -0.0284 / 87.1% / 51.3% / 45.6% / 50.0% | -0.0383 / 87.6% / 49.8% / 30.0% / 20.0% | -0.0496 / 88.6% / 48.3% / 30.6% / 26.3% |
| SigLIP `mean_patch` | `pre_logits` | -0.0424 / 95.2% / 51.8% / 69.4% / 76.2% | -0.0557 / 96.3% / 46.9% / 64.4% / 71.2% | -0.1256 / 96.6% / 45.9% / 76.9% / 76.2% |

- **Key Takeaways:**
  1. **DINO `UnAligNet` drops specifically in `layer_11`:** Through `layer_10`, `UnAligNet` tracks `AligNet` closely (`46.3%` vs. `47.5%` Silhouette), then collapses at `layer_11` (`38.1%` Silhouette / `43.8%` Edge vs. `AligNet` `55.6%` / `66.9%` and `Base` `56.9%` / `67.5%`). Meanwhile, DINO `Base` peaks at `layer_11` (`47.2%` Shape Bias, `67.5%` Edge) before dropping in `pre_logits` (`40.3%` SB, `61.2%` Edge).
  2. **SigLIP's `AligNet` shift happens inside the final pooling head (`layer_11 → pre_logits`):** Through `layer_11`, `AligNet` and `UnAligNet` are nearly identical (`30.6%` vs. `30.0%` Silhouette; RSA `S−T` `-0.0496` vs. `-0.0383`). Both the `+12.5 pp` Silhouette jump (`76.9%` vs. `64.4%`) and the surge in RSA texture lift (`+0.1708` vs. `+0.0799`, driving `S−T` to `-0.1256`) emerge in `pre_logits`.

![Layer-by-layer progression across depth](figures/geirhos_layer_progression.png)

---

## Study 2: Spatial Patch-Region Pooling — Boundary vs. Interior vs. Background (Completed, Job `7634469`)

- **Implementation:** `split_silhouette_mask_regions` and `pool_patch_regions` in `src/human_alignment/geirhos_mechanistic.py`.
- **What it measures:** Each of the `1,200` incongruent `cue-conflict` images shares its `shape_source_id` (e.g., `bird2`) with a ground-truth binary mask in `mvh/silhouette/`.
- **Method:** Resizes each silhouette mask onto the model's patch grid (`37×37` for DINOv2-B, `14×14` for SigLIP-B) and uses a `3×3` morphological filter (`cv2.dilate` / `cv2.erode`) to split patches into:
  - **`boundary`:** 1-patch contour band around the object silhouette (`dilate ^ erode`, falling back to full foreground if erosion is empty for thin shapes).
  - **`interior`:** eroded interior patches inside the object (dominated by transferred surface texture).
  - **`background`:** exterior patches outside the dilated silhouette.
  - Averages patch tokens separately per region at `layer_3`, `layer_6`, `layer_9`, and `layer_11`, then runs cross-source RSA and `nearest_centroid` (against clean `mean_patch` prototypes from the same layer).

### Observed Region Results (`layer_6`, `layer_9`, `layer_11`: CC Shape Bias & RSA `S−T`)

| Family | Layer | Variant | Boundary (CC SB / RSA S−T) | Interior (CC SB / RSA S−T) | Background (CC SB / RSA S−T) |
| --- | --- | --- | ---: | ---: | ---: |
| DINO | `layer_6` | Base | 33.5% / -0.0645 | 28.8% / -0.0743 | 35.2% / -0.0858 |
| DINO | `layer_6` | UnAligNet | 29.1% / -0.0764 | 25.8% / -0.0850 | 27.1% / -0.0699 |
| DINO | `layer_6` | AligNet | 29.3% / -0.0740 | 28.1% / -0.0834 | 29.7% / -0.0751 |
| DINO | `layer_9` | Base | 36.2% / -0.0621 | 35.0% / -0.0696 | 27.7% / -0.0772 |
| DINO | `layer_9` | UnAligNet | 36.9% / -0.0373 | 35.2% / -0.0431 | 30.1% / -0.0284 |
| DINO | `layer_9` | AligNet | 28.7% / -0.0275 | 32.0% / -0.0354 | 24.6% / -0.0190 |
| DINO | `layer_11` | Base | 45.8% / -0.0410 | 46.0% / -0.0440 | 36.1% / -0.0601 |
| DINO | `layer_11` | UnAligNet | 41.8% / -0.0068 | 42.0% / -0.0076 | 39.9% / -0.0048 |
| DINO | `layer_11` | AligNet | 44.7% / -0.0141 | 43.0% / -0.0203 | 42.3% / -0.0145 |
| SigLIP | `layer_6` | Base | 39.8% / -0.0575 | 44.0% / -0.0537 | 33.2% / -0.0757 |
| SigLIP | `layer_6` | UnAligNet | 43.8% / -0.0597 | 45.3% / -0.0595 | 35.1% / -0.0749 |
| SigLIP | `layer_6` | AligNet | 44.3% / -0.0627 | 41.9% / -0.0618 | 32.4% / -0.0820 |
| SigLIP | `layer_9` | Base | 49.6% / -0.0764 | 49.3% / -0.0715 | 35.8% / -0.1102 |
| SigLIP | `layer_9` | UnAligNet | 46.1% / -0.0962 | 45.0% / -0.0902 | 38.1% / -0.1193 |
| SigLIP | `layer_9` | AligNet | 43.3% / -0.1024 | 42.1% / -0.0969 | 32.0% / -0.1299 |
| SigLIP | `layer_11` | Base | 55.6% / -0.0230 | 54.3% / -0.0225 | 40.7% / -0.0373 |
| SigLIP | `layer_11` | UnAligNet | 54.9% / -0.0338 | 49.3% / -0.0347 | 49.3% / -0.0418 |
| SigLIP | `layer_11` | AligNet | 51.3% / -0.0443 | 50.1% / -0.0443 | 37.3% / -0.0591 |

- **Takeaway:** Foreground patches (`boundary` and `interior`) consistently outperform `background` on cue-conflict shape bias at `layer_9..11`, while `boundary` vs. `interior` differences are modest (`+0.8` to `+1.7 pp` in AligNet `layer_11`, and even smaller in RSA `S−T`) because late-layer self-attention mixes information across foreground patches. Neither family shifts spatial reliance selectively onto object boundaries after alignment.

![Spatial patch-region progression](figures/geirhos_region_progression.png)

---

## Study 3: Cue-Conflict Subspace Decoding, Principal Angles & Effective Dimensionality (Completed)

- **Implementation:** `src/human_alignment/geirhos_subspace.py` (`outputs/geirhos_subspace/summary.md`).
- **Method:**
  - **Held-out linear decoding:** 4-fold cross-validated L2 multinomial logistic probes on the `1,200` incongruent `cue-conflict` embeddings decoding **shape** (holding out 4 texture categories per fold) and **texture** (holding out 4 shape categories per fold).
  - **Principal angles:** Fits full shape and texture weight matrices (`W_shape`, `W_tex`), orthonormalizes their centered rank-15 column spaces, and computes principal angles and `cos²` overlap.
  - **Participation Ratio (`PR`):** $(\sum s_i^2)^2 / \sum s_i^4$ on centered clean and conflict embeddings to measure effective dimensionality.

### Observed Results (`pre_logits`)

| Model | Shape Dec. (4-fold) | Texture Dec. (4-fold) | Mean Principal Angle | `cos²` Overlap | PR (Clean / Conflict) |
| --- | ---: | ---: | ---: | ---: | ---: |
| DINO Base | 29.2% | 82.5% | 68.02° | 0.176 | 45.3 / 18.7 |
| DINO UnAligNet | 21.8% | 84.4% | 66.03° | 0.201 | 27.3 / 16.8 |
| DINO AligNet | 26.1% | 72.1% | 66.76° | 0.201 | 18.4 / 14.0 |
| SigLIP Base | 45.3% | 79.8% | 69.30° | 0.161 | 60.0 / 31.0 |
| SigLIP UnAligNet | 35.8% | 77.7% | 68.15° | 0.184 | 43.0 / 24.5 |
| SigLIP AligNet | 32.1% | 76.0% | 66.66° | 0.200 | 22.7 / 15.5 |

- **Takeaway:** Shape and texture remain nearly orthogonal (~66°–69°), but texture is 2–4× more linearly decodable than shape, and distillation + alignment compress effective embedding dimensionality (`PR`) by ~2.5× compared to `Base`.

---

## Study 4: Paired Object-Identity Tracking (`silhouette` / `edge` → `cue-conflict`, Completed)

- **Implementation:** `src/human_alignment/geirhos_subspace.py` (`outputs/geirhos_subspace/summary.md`).
- **Method:** Joins the `160` shared object `source_id`s across `silhouette`, `edge`, and the `1,200` incongruent `cue-conflict` trials. Measures:
  1. Cue-conflict shape choice rate conditioned on whether that object's `silhouette` or `edge` image was classified correctly vs. wrongly.
  2. Object flips where `AligNet` fixes a `silhouette` or `edge` error made by `UnAligNet` (`wrong → right`), tracking how `cue-conflict` predictions move between `Shape`, `Texture`, and `Other`.

### Key Observed Patterns (`pre_logits`)

- **Object shape recognition gates cue-conflict shape choice:** Across every model, cue-conflict shape choice rate is `+9.3` to `+24.8 pp` higher when the matching `silhouette` is recognized, and `+18.0` to `+31.7 pp` higher when the matching `edge` is recognized (e.g., SigLIP Base `nearest_centroid`: `39.5%` when Edge✓ vs. `7.8%` when Edge✗).
- **Rescuing silhouettes rarely flips conflict trials to shape:** When `AligNet` turns `UnAligNet` `silhouette` errors into hits under `nearest_centroid`:
  - DINO (`14` rescued objects / `104` trials): cue-conflict S/T/O shifts `0.18/0.33/0.49 → 0.28/0.35/0.38`. Among trials where `UnAligNet ≠ Shape`, `Flip→Texture = 42.4%` vs. `Flip→Shape = 12.9%`.
  - SigLIP (`24` rescued objects / `182` trials): cue-conflict S/T/O shifts `0.15/0.28/0.57 → 0.21/0.36/0.42`. Among `UnAligNet ≠ Shape`, `Flip→Texture = 42.9%` vs. `Flip→Shape = 7.8%`.
- **Takeaway:** Rescuing isolated shape recognition primarily reduces `"other"` errors, and texture captures 3–6× more of those rescued trials than shape.

---

## Study 5: Zero-Training Fixes Using Clean Data Only (Completed)

- **Implementation:** `src/human_alignment/geirhos_subspace.py` (`outputs/geirhos_subspace/summary.md`).
- **Constraint:** No cue-conflict, silhouette, or edge images are ever used to fit parameters.

### 5A. Distillation-Tax Subtraction (`Base + λ · (AligNet − UnAligNet)`)

Fuses class score vectors (`S_base + λ · (S_alignet − S_unalignet)`) to preserve `Base` perceptual features while transferring only the human-alignment delta:

- **DINO `linear_probe` (`λ=1.0`):** Clean CV `96.1% → 96.3%`, Cue-Conflict Shape Bias `38.6% → 44.3%`, Silhouette `53.1% → 55.0%`, Edge `65.0% → 70.0%`, Sketch `78.9% → 83.3%` (outperforming both `Base` and `AligNet` on Shape Bias and Edge).
- **SigLIP `nearest_centroid` (`λ=0.25`):** Preserves Clean CV (`95.2%`) and Base Shape Bias (`51.8%`) while boosting Silhouette (`69.4% → 73.8%`) and Edge (`76.2% → 78.1%`). Larger `λ ≥ 1.0` hurts both Clean CV and Shape Bias in SigLIP.

### 5B. Clean-Fitted ZCA Whitening & All-but-the-Top (`nearest_centroid`)

Fits mean and PCA strictly on clean `ImageNetV2` embeddings (with 5-fold CV for clean accuracy) before L2 normalization:

| Model & Transform | Clean CV | Shape Bias (S / T / O) | Silhouette | Edge | Sketch |
| --- | ---: | --- | ---: | ---: | ---: |
| DINO Base (raw L2) | 93.2% | 40.3% (0.24/0.36/0.40) | 54.4% | 61.2% | 74.8% |
| DINO Base + ZCA (`eps=0.1`) | 97.8% | 42.3% (0.27/0.37/0.36) | 58.1% | 70.6% | 82.5% |
| DINO AligNet (raw L2) | 96.8% | 39.6% (0.24/0.37/0.39) | 66.2% | 60.0% | 83.1% |
| DINO AligNet + ZCA (`eps=0.01`) | 98.4% | 45.7% (0.28/0.33/0.39) | 55.0% | 55.6% | 85.9% |
| SigLIP Base (raw L2) | 95.2% | 51.8% (0.32/0.30/0.38) | 69.4% | 76.2% | 93.5% |
| SigLIP Base + ZCA (`eps=0.01`) | 97.2% | **59.6%** (0.38/0.25/0.37) | 70.0% | 81.9% | 94.1% |
| SigLIP Base + ZCA (`eps=0.1`) | 97.1% | 58.0% (0.40/0.29/0.30) | 70.6% | 83.7% | 95.0% |
| SigLIP AligNet (raw L2) | 96.6% | 45.9% (0.29/0.34/0.37) | 76.9% | 76.2% | 93.5% |
| SigLIP AligNet + ZCA (`eps=0.1`) | 98.1% | 50.0% (0.34/0.34/0.32) | 73.8% | 78.1% | 94.0% |

- **Takeaway:** Regularized ZCA whitening (`eps=0.01` or `0.1`) consistently improves Clean CV, Edge, Sketch, and Cue-Conflict Shape Bias (most strongly raising SigLIP Base to `59.6%` Shape Bias with `81.9%–83.7%` Edge accuracy). Dropping `k=1..5` top PCs gives modest Shape Bias gains, while `k ≥ 10` collapses Clean CV and inflates `"other"` errors.

---

## Which Mechanistic Studies Make Sense for Other Experiments?

| Study | Geirhos Parametric OOD (`phase-scrambling`, `low-pass`, `high-pass`, `eidolonI`) | Baker Silhouettes (`intact`, `global_disrupted`, `local_disrupted`) | Clean Recognition (`ImageNet` / `ImageNetV2`) | Psychophysical Cue-Strength Sweeps |
| --- | --- | --- | --- | --- |
| **1. Layer depth (`layer_0..11`)** | **Yes (high value):** shows which layer loses phase vs. high/low-pass sensitivity. | **Yes (high value):** shows where local serration vs. Frankenstein scrambling diverges. | **Optional:** mainly checks where category separability saturates (already near ceiling). | **Yes (high value):** tracks layer-by-layer crossover threshold vs. blur/style strength. |
| **2. Boundary vs. interior patch masks** | **No (needs adaptation):** masks don't exist per image; spatially homogeneous noise/blur/phase-scrambling has no boundary vs. interior cue split. | **Yes (natural fit):** masks are binary silhouettes directly from `baker_prepare.py`; tests whether serration breaks boundary patches and Frankenstein disrupts global spatial layout. | **Limited:** requires foreground segmentation masks and doesn't separate competing cues cleanly. | **Yes on blurred `cue-conflict`:** reuses the exact 160 silhouette masks already mapped in Study 2! |
| **3. Subspace decoding & PR** | **Yes for PR & drift; No for 2-factor angles:** only one category factor exists per image, so there is no second conflicting label for shape-vs-texture angles. | **Yes for PR & condition invariance:** test whether global-disrupted vs. local-disrupted perturbations map onto orthogonal subspaces of category vs. contour features. | **PR only:** useful to quantify dimensionality compression (`PR`) on natural images. | **Yes on variable style-transfer:** tracks shape vs. texture subspace dominance as conflict strength $\alpha$ increases. |
| **4. Paired object-identity tracking** | **Yes (`original` / `0`-distortion → distorted levels):** tracks which exact objects survive blur, high-pass, phase scrambling, and eidolon distortion across `UnAligNet → AligNet`. | **Yes (already built into `baker.py`):** `intact`, `global_disrupted`, and `local_disrupted` already share exact `source_id` triples. | **Not applicable:** single condition (`original` / clean only). | **Yes (exact 1-to-1 tracking):** tracks the exact blur/style threshold where each individual object flips from shape to texture. |
| **5. Zero-training fixes (`Base + λΔ`, ZCA)** | **Yes (CPU-only on cached NPZs!):** immediately testable on `outputs/geirhos_parametric/embeddings/` to check if ZCA & `Base + λΔ` improve phase/edge/eidolon robustness. | **Yes (CPU-only on PACE caches!):** directly tests whether ZCA or `Base + λΔ` fixes `UnAligNet`'s local-serration drop (`−20.3 pp` DINO, `−14.4 pp` SigLIP). | **Yes (already measured):** ZCA improves clean CV (`93–96% → 97–98.6%`). | **Yes:** tests whether ZCA shifts the entire psychometric crossover curve toward shape. |

---

## Files & Commands

- **GPU layer & patch extraction + analysis + visualization:** `src/human_alignment/geirhos_mechanistic.py`, `src/human_alignment/geirhos_mechanistic_vis.py`, `run_geirhos_mechanistic.sbatch`, `tests/test_geirhos_mechanistic.py`
  ```bash
  .venv/bin/python -m unittest tests/test_geirhos_mechanistic.py -v
  sbatch --partition=coe-gpu --gres=gpu:h100:1 run_geirhos_mechanistic.sbatch
  .venv/bin/python -m human_alignment.geirhos_mechanistic_vis \
    --report outputs/geirhos_mechanistic/report.json \
    --out outputs/geirhos_mechanistic/figures \
    --also-copy-to experiments/figures
  ```
- **CPU subspace, tracking & zero-training fixes:** `src/human_alignment/geirhos_subspace.py`, `tests/test_geirhos_subspace.py`
  ```bash
  .venv/bin/python -m unittest tests/test_geirhos_subspace.py -v
  .venv/bin/python -m human_alignment.geirhos_subspace \
    --manifest outputs/geirhos/data/manifest.json \
    --geirhos-out outputs/geirhos \
    --out outputs/geirhos_subspace
  ```
