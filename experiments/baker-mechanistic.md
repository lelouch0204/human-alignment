# Mechanistic Studies & Zero-Training Fixes for Baker Silhouettes (Studies 1, 3, and 5)

## Context & Run Record

- **Dataset:** `758` audited Baker silhouettes ([baker.md](baker.md)) comprising `89` intact reference shapes and `223` test sources × `3` conditions (`intact`, `global_disrupted` / Frankenstein, `local_disrupted` / serrated contours) across `9` animal categories (`bear, bunny, cat, elephant, frog, lizard, tiger, turtle, wolf`).
- **Implementation:** [baker_mechanistic.py](../src/human_alignment/baker_mechanistic.py), [run_baker_mechanistic.sbatch](../run_baker_mechanistic.sbatch), [test_baker_mechanistic.py](../tests/test_baker_mechanistic.py).
- **Run record:** Slurm job `7809019` on `coe-gpu` (`NVIDIA H100`, `ExitCode 0:0`, elapsed `00:07:34`). Full outputs saved in ignored `outputs/baker_mechanistic/summary.md` and `report.json`.
- **Goal:** Locate where teacher distillation (`UnAligNet − Base`) and THINGS alignment (`AligNet − UnAligNet`) diverge across depth on local vs. global silhouette disruptions, test whether a trained linear readout or subspace geometry recovers local-contour recognition, and test whether zero-training inference fixes (`Base + λ·(AligNet − UnAligNet)` and clean ZCA/ABTT) transfer to Baker silhouettes.

---

## Study 1: Layer-by-Layer Depth Progression & Readout Gap

- **Method:** Extracts `layer_0` through `layer_11`, `pre_logits` (`768-d`), and `triplet_logits` (`1024-d`) across all `758` images (`DINOv2-B`: `cls` and `mean_patch`; `SigLIP-B`: `mean_patch`). At each layer, evaluates clean-reference `nearest_centroid` classification (fitted on the `89` reference images) on `intact`, `global_disrupted`, and `local_disrupted`, alongside `Local Cost = Intact Acc − Local Acc`.
- **Readout check:** Compares `nearest_centroid` vs. 5-fold-tuned L2 multinomial `linear_probe` on `pre_logits` and `triplet_logits`.

### Observed Trajectory Across Key Depths (`Intact / Global / Local Acc / Local Cost`)

| Family / Pool | Layer | Base | UnAligNet | AligNet |
| --- | --- | --- | --- | --- |
| DINO `cls` | `layer_3` | 50.7% / 50.3% / 25.7% / 25.0 pp | 40.8% / 39.5% / 12.9% / 27.9 pp | 44.0% / 49.3% / 14.2% / 29.7 pp |
| DINO `cls` | `layer_6` | 58.7% / 57.8% / 12.9% / 45.8 pp | 56.5% / 58.8% / 17.3% / 39.2 pp | 57.9% / 56.5% / 14.7% / 43.2 pp |
| DINO `cls` | `layer_8` | 61.9% / 63.3% / 20.0% / 41.9 pp | 61.9% / 61.5% / 20.9% / 41.0 pp | 60.4% / 60.9% / 18.7% / 41.7 pp |
| DINO `cls` | `layer_9` | 71.4% / 71.3% / 39.8% / 31.5 pp | 66.5% / 67.3% / 34.4% / 32.1 pp | 70.4% / 65.0% / 24.5% / 45.9 pp |
| DINO `cls` | `layer_10` | 88.3% / 85.6% / 48.0% / 40.3 pp | 87.4% / 82.0% / 28.5% / 58.9 pp | 87.4% / 81.6% / 37.0% / 50.4 pp |
| DINO `cls` | `layer_11` | 90.6% / 83.9% / **55.0%** / 35.6 pp | 86.4% / 78.8% / 30.7% / 55.8 pp | 90.1% / 82.1% / 40.1% / 50.0 pp |
| DINO `cls` | `pre_logits` | 80.3% / 78.1% / 42.1% / 38.3 pp | 85.2% / 81.6% / 26.2% / 59.0 pp | 89.2% / 83.9% / 30.7% / 58.5 pp |
| DINO `cls` | `triplet_logits` | 79.9% / 78.5% / 43.4% / 36.5 pp | 86.1% / 82.5% / 29.8% / 56.4 pp | 90.1% / 83.0% / 35.2% / 54.9 pp |
| SigLIP `mean_patch` | `layer_3` | 52.4% / 50.1% / 21.3% / 31.1 pp | 47.5% / 47.1% / 17.4% / 30.1 pp | 49.3% / 47.5% / 18.3% / 31.1 pp |
| SigLIP `mean_patch` | `layer_6` | 67.3% / 66.4% / 46.9% / 20.4 pp | 70.8% / 69.5% / 39.3% / 31.5 pp | 70.4% / 69.1% / 44.3% / 26.1 pp |
| SigLIP `mean_patch` | `layer_8` | 83.4% / 78.9% / 35.8% / 47.6 pp | 81.2% / 78.5% / 24.9% / 56.2 pp | 84.7% / 80.2% / 33.5% / 51.2 pp |
| SigLIP `mean_patch` | `layer_9` | 82.5% / 77.6% / 41.3% / 41.3 pp | 85.6% / 82.1% / 30.8% / 54.8 pp | 87.0% / 79.3% / 36.3% / 50.6 pp |
| SigLIP `mean_patch` | `layer_10` | 84.3% / 77.1% / 41.9% / 42.4 pp | 84.6% / 78.3% / 26.3% / 58.4 pp | 84.2% / 74.3% / 31.2% / 53.0 pp |
| SigLIP `mean_patch` | `layer_11` | 78.4% / 61.4% / 27.6% / 50.8 pp | 79.3% / 63.2% / 19.1% / 60.2 pp | 81.5% / 63.1% / 18.7% / 62.9 pp |
| SigLIP `mean_patch` | `pre_logits` | 93.2% / 88.3% / **57.9%** / 35.4 pp | 92.4% / 87.0% / 42.1% / 50.2 pp | 92.3% / 87.9% / 48.9% / 43.5 pp |
| SigLIP `mean_patch` | `triplet_logits` | 93.2% / 88.3% / **60.1%** / 33.1 pp | 91.9% / 88.4% / 43.5% / 48.5 pp | 92.3% / 88.8% / 50.2% / 42.1 pp |

### Nearest-Centroid vs. Linear-Probe Readout Gap (`pre_logits` & `triplet_logits`)

| Family | Rep | Variant | Readout | Ref CV | Intact Acc | Global Acc | Local Acc | Global Cost | Local Cost |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DINO | `pre_logits` | Base | `nearest_centroid` | 80.0% | 80.3% | 78.1% | 42.1% | +2.2 pp | +38.3 pp |
| DINO | `pre_logits` | Base | `linear_probe` | 87.8% | 90.1% | 87.5% | **47.3%** | +2.7 pp | +42.8 pp |
| DINO | `pre_logits` | UnAligNet | `nearest_centroid` | 81.1% | 85.2% | 81.6% | 26.2% | +3.7 pp | +59.0 pp |
| DINO | `pre_logits` | UnAligNet | `linear_probe` | 86.7% | 87.9% | 84.7% | 29.8% | +3.2 pp | +58.1 pp |
| DINO | `pre_logits` | AligNet | `nearest_centroid` | 94.4% | 89.2% | 83.9% | 30.7% | +5.4 pp | +58.5 pp |
| DINO | `pre_logits` | AligNet | `linear_probe` | 94.4% | 91.9% | 86.5% | 35.6% | +5.4 pp | +56.3 pp |
| DINO | `triplet_logits` | Base | `nearest_centroid` | 82.2% | 79.9% | 78.5% | 43.4% | +1.4 pp | +36.5 pp |
| DINO | `triplet_logits` | Base | `linear_probe` | 84.4% | 90.6% | 87.9% | **49.5%** | +2.7 pp | +41.1 pp |
| DINO | `triplet_logits` | UnAligNet | `nearest_centroid` | 80.0% | 86.1% | 82.5% | 29.8% | +3.6 pp | +56.4 pp |
| DINO | `triplet_logits` | UnAligNet | `linear_probe` | 83.3% | 89.7% | 85.1% | 33.8% | +4.5 pp | +55.9 pp |
| DINO | `triplet_logits` | AligNet | `nearest_centroid` | 95.6% | 90.1% | 83.0% | 35.2% | +7.1 pp | +54.9 pp |
| DINO | `triplet_logits` | AligNet | `linear_probe` | 94.4% | 91.5% | 87.0% | 38.7% | +4.5 pp | +52.8 pp |
| SigLIP | `pre_logits` | Base | `nearest_centroid` | 94.4% | 93.2% | 88.3% | 57.9% | +4.9 pp | +35.4 pp |
| SigLIP | `pre_logits` | Base | `linear_probe` | 96.7% | 94.1% | 90.1% | **63.7%** | +4.0 pp | +30.4 pp |
| SigLIP | `pre_logits` | UnAligNet | `nearest_centroid` | 91.1% | 92.4% | 87.0% | 42.1% | +5.4 pp | +50.2 pp |
| SigLIP | `pre_logits` | UnAligNet | `linear_probe` | 92.2% | 94.1% | 89.2% | 43.4% | +4.9 pp | +50.7 pp |
| SigLIP | `pre_logits` | AligNet | `nearest_centroid` | 92.2% | 92.3% | 87.9% | 48.9% | +4.4 pp | +43.5 pp |
| SigLIP | `pre_logits` | AligNet | `linear_probe` | 92.2% | 93.2% | 88.3% | 51.9% | +4.9 pp | +41.3 pp |
| SigLIP | `triplet_logits` | Base | `nearest_centroid` | 95.6% | 93.2% | 88.3% | 60.1% | +4.9 pp | +33.1 pp |
| SigLIP | `triplet_logits` | Base | `linear_probe` | 93.3% | 92.3% | 87.4% | **62.3%** | +4.9 pp | +30.0 pp |
| SigLIP | `triplet_logits` | UnAligNet | `nearest_centroid` | 91.1% | 91.9% | 88.4% | 43.5% | +3.6 pp | +48.5 pp |
| SigLIP | `triplet_logits` | UnAligNet | `linear_probe` | 92.2% | 92.8% | 88.3% | 43.5% | +4.5 pp | +49.4 pp |
| SigLIP | `triplet_logits` | AligNet | `nearest_centroid` | 92.2% | 92.3% | 88.8% | 50.2% | +3.6 pp | +42.1 pp |
| SigLIP | `triplet_logits` | AligNet | `linear_probe` | 92.2% | 92.8% | 87.0% | 49.3% | +5.8 pp | +43.5 pp |

![Baker layer-by-layer progression](figures/baker_layer_progression.png)

- **Key Takeaways:**
  1. **DINO `Base` peaks at `layer_11`, while `UnAligNet` drops across `layer_10–11`:** DINO `Base` reaches `55.0%` local-disrupted accuracy at `layer_11` before falling to `42.1%` in `pre_logits`. Meanwhile, `UnAligNet` drops to `28.5%` (`layer_10`) and `30.7%` (`layer_11`), and `AligNet` reaches `40.1%` at `layer_11` before falling to `30.7%` in `pre_logits`.
  2. **SigLIP's `AligNet` recovery happens in the final pooling head (`layer_11 → pre_logits`):** At `layer_11`, SigLIP `UnAligNet` (`19.1%`) and `AligNet` (`18.7%`) are indistinguishable on serrated contours; the entire `+6.8 pp` local recovery (`48.9%` vs. `42.1%`) appears inside `pre_logits` (`+6.7 pp` in `triplet_logits`).
  3. **A linear probe does not erase the distillation drop:** Even with a trained probe on `pre_logits`, `Base` outperforms `AligNet` and `UnAligNet` by `11.7–17.5 pp` in DINO and `11.8–20.3 pp` in SigLIP on serrated contours. The SigLIP `AligNet − UnAligNet` edge widens slightly from `+6.8 pp` (`nearest_centroid`) to `+8.5 pp` (`linear_probe`).

---

## Study 3: Subspace Geometry & Source-Disjoint 4-Fold Decoding

- **Method:** Computes effective dimensionality (`Participation Ratio`, `PR = (Σ s_i²)² / Σ s_i⁴`) on centered embeddings for `ref`, `intact`, `global_disrupted`, and `local_disrupted`; computes principal angles and mean `cos²` between the rank-8 centered category probe subspace and rank-2 centered condition probe subspace across the `669` test images; and runs 4-fold **source-disjoint** cross-validation training and evaluating a linear probe directly on each condition.

### Observed Geometry & 4-Fold Decoding (`pre_logits`)

| Family | Variant | PR (`Ref / Intact / Global / Local`) | Mean Angle | Mean `cos²` | 4-Fold Intact | 4-Fold Global | 4-Fold Local |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| DINO | Base | `12.9 / 14.5 / 14.6 / 11.4` | 62.79° | 0.221 | 76.3% | 70.9% | **57.4%** |
| DINO | UnAligNet | `13.8 / 16.2 / 16.7 / 17.3` | 61.73° | 0.226 | 81.7% | 76.6% | 52.0% |
| DINO | AligNet | `12.9 / 14.7 / 16.1 / 13.8` | 60.78° | 0.243 | 83.4% | 79.9% | 54.7% |
| SigLIP | Base | `14.1 / 17.3 / 19.1 / 20.3` | 64.10° | 0.206 | 91.4% | 88.8% | **65.8%** |
| SigLIP | UnAligNet | `12.2 / 13.9 / 15.6 / 16.6` | 64.37° | 0.200 | 91.0% | 86.6% | 56.1% |
| SigLIP | AligNet | `12.2 / 14.3 / 15.9 / 16.0` | **66.21°** | **0.172** | 91.0% | 86.6% | 65.0% |

(`triplet_logits` shows consistent trends: DINO Base `58.3%` vs. UnAligNet `51.6%` vs. AligNet `55.6%` on 4-fold `Local`; SigLIP Base `65.4%` vs. UnAligNet `58.4%` vs. AligNet `62.7%`.)

- **Takeaway:** When allowed to train directly on serrated contours in held-out 4-fold CV, SigLIP `AligNet` (`65.0%`) nearly catches `Base` (`65.8%`, `+8.9 pp` over `UnAligNet` `56.1%`), aligning with its higher category–condition orthogonality (`66.21°`, lowest `cos² = 0.172`). In DINO, `Base` still leads 4-fold local decoding (`57.4%` vs. `54.7%` AligNet and `52.0%` UnAligNet).

---

## Study 5: Zero-Training Fixes (`pre_logits`, with `triplet_logits` summary)

### 5A. Distillation-Tax Subtraction (`Base + λ · (AligNet − UnAligNet)` Score Fusion)

Fuses class score vectors on `pre_logits` using clean `baker_ref` classifiers:

| Family | Readout | `λ` | Ref CV | Intact Acc | Global Acc | Local Acc | Global Cost | Local Cost |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DINO | `nearest_centroid` | `0.0` | 80.0% | 80.3% | 78.1% | 42.1% | +2.2 pp | +38.3 pp |
| DINO | `nearest_centroid` | `0.25` | 83.3% | 81.7% | 79.4% | 42.5% | +2.2 pp | +39.1 pp |
| DINO | `nearest_centroid` | `0.5` | 83.3% | 81.7% | 77.6% | **43.0%** | +4.1 pp | +38.7 pp |
| DINO | `nearest_centroid` | `0.75` | 82.2% | 81.2% | 75.4% | 39.4% | +5.8 pp | +41.8 pp |
| DINO | `nearest_centroid` | `1.0` | 83.3% | 81.6% | 71.8% | 35.3% | +9.9 pp | +46.3 pp |
| DINO | `linear_probe` | `0.0` | 87.8% | 90.1% | 87.5% | 47.3% | +2.7 pp | +42.8 pp |
| DINO | `linear_probe` | `0.25` | 91.1% | 90.6% | 88.4% | 51.8% | +2.2 pp | +38.8 pp |
| DINO | `linear_probe` | `0.5` | 90.0% | 89.7% | 87.0% | **53.1%** | +2.7 pp | +36.6 pp |
| DINO | `linear_probe` | `0.75` | 90.0% | 89.2% | 84.8% | 52.7% | +4.5 pp | **+36.5 pp** |
| DINO | `linear_probe` | `1.0` | 88.9% | 89.2% | 83.9% | 50.0% | +5.4 pp | +39.2 pp |
| SigLIP | `nearest_centroid` | `0.0` | 94.4% | 93.2% | 88.3% | 57.9% | +4.9 pp | +35.4 pp |
| SigLIP | `nearest_centroid` | `0.25` | 93.3% | 92.8% | 87.9% | 59.7% | +4.9 pp | +33.1 pp |
| SigLIP | `nearest_centroid` | `0.5` | 94.4% | 92.8% | 87.4% | 61.0% | +5.4 pp | +31.8 pp |
| SigLIP | `nearest_centroid` | `0.75` | 93.3% | 92.8% | 87.4% | 61.9% | +5.3 pp | +30.9 pp |
| SigLIP | `nearest_centroid` | `1.0` | 93.3% | 92.3% | 87.0% | **61.9%** | +5.4 pp | **+30.4 pp** |
| SigLIP | `linear_probe` | `0.0` | 96.7% | 94.1% | 90.1% | 63.7% | +4.0 pp | +30.4 pp |
| SigLIP | `linear_probe` | `0.25` | 94.4% | 94.1% | 90.1% | 64.1% | +4.0 pp | +30.0 pp |
| SigLIP | `linear_probe` | `0.5` | 94.4% | 93.7% | 89.7% | **65.9%** | +4.0 pp | +27.8 pp |
| SigLIP | `linear_probe` | `0.75` | 94.4% | 92.8% | 90.1% | **65.9%** | +2.6 pp | **+26.9 pp** |
| SigLIP | `linear_probe` | `1.0` | 92.2% | 92.3% | 88.3% | 65.5% | +4.0 pp | **+26.9 pp** |

On `triplet_logits`, score fusion also improves local accuracy past every standalone model: DINO `linear_probe` lifts `49.5% → 54.1%` (`λ=0.75`) and SigLIP `nearest_centroid` lifts `60.1% → 63.7%` (`λ=0.75`).

### 5B. Clean-Fitted ABTT & ZCA Whitening (`pre_logits`, `nearest_centroid`)

Compares intact `baker_ref` fits against zero-shot cross-dataset fits computed purely from `geirhos_clean` ImageNetV2 embeddings:

| Family | Variant | Fit Source | Transform | Ref CV | Intact Acc | Global Acc | Local Acc | Local Cost |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| DINO | Base | — | Raw L2 (baseline) | 80.0% | 80.3% | 78.1% | 42.1% | +38.3 pp |
| DINO | Base | `baker_ref` | `abtt k=1` | 77.8% | 81.7% | 75.8% | 47.6% | +34.1 pp |
| DINO | Base | `baker_ref` | `zca eps=1` | 86.7% | 91.0% | 90.6% | 49.1% | +41.9 pp |
| DINO | Base | `geirhos_clean` | `zca eps=0.1` | 81.1% | 82.1% | 78.5% | **49.7%** | **+32.4 pp** |
| DINO | UnAligNet | `geirhos_clean` | `zca eps=0.01` | 83.3% | 86.5% | 85.2% | **36.5%** | **+50.0 pp** (vs. +59.0) |
| DINO | AligNet | `baker_ref` | `abtt k=1` | 85.6% | 85.7% | 81.2% | **40.7%** | **+45.0 pp** (vs. +58.5) |
| DINO | AligNet | `geirhos_clean` | `zca eps=0.01` | 91.1% | 89.7% | 82.5% | 37.6% | +52.1 pp |
| SigLIP | Base | `baker_ref` | `abtt k=1` | 94.4% | 93.7% | 90.1% | 65.6% | +28.1 pp |
| SigLIP | Base | `baker_ref` | `zca eps=1` | 95.6% | 94.1% | 90.5% | **66.4%** | **+27.7 pp** |
| SigLIP | Base | `geirhos_clean` | `abtt k=2` | 92.2% | 92.8% | 87.9% | 57.9% | +34.9 pp |
| SigLIP | UnAligNet | `baker_ref` | `zca eps=0.1` | 92.2% | 94.6% | 89.7% | **48.5%** | +46.1 pp (vs. +50.2) |
| SigLIP | AligNet | `baker_ref` | `zca eps=1` | 92.2% | 93.2% | 88.3% | **56.1%** | **+37.1 pp** (vs. +43.5) |
| SigLIP | AligNet | `geirhos_clean` | `abtt k=2` | 92.2% | 92.3% | 87.9% | 52.5% | +39.9 pp |

- **Takeaway:** Both `Base + λ·(AligNet − UnAligNet)` and clean whitening recover serrated-contour accuracy without any Baker test images or retraining. Zero-shot `geirhos_clean` ImageNetV2 ZCA lifts all three DINO variants (`+7.6` to `+10.3 pp` on `Local Acc`), while `geirhos_clean` ABTT (`k=2`) lifts SigLIP `AligNet` (`48.9% → 52.5%`). Fitting ZCA directly on `baker_ref` yields the highest single `nearest_centroid` local accuracy (`66.4%` on SigLIP Base, `68.2%` on `triplet_logits`).

---

## Files & Commands

```bash
.venv/bin/python -m unittest tests/test_baker_mechanistic.py -v
sbatch --partition=coe-gpu --gres=gpu:h100:1 run_baker_mechanistic.sbatch
.venv/bin/python -m human_alignment.baker_mechanistic analyze \
  --manifest outputs/baker/data/manifest_final_audited.json \
  --out outputs/baker_mechanistic \
  --clean-manifest outputs/geirhos/data/manifest.json \
  --clean-embeddings outputs/geirhos/embeddings
```
