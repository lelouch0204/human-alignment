# Geirhos `model-vs-human` core results (PACE H100 run)

## Run Record

- **Job:** Slurm `7632157` (`run_geirhos.sbatch`) on `coe-gpu` (`NVIDIA H100 80GB HBM3`, node `atl1-1-03-011-28-0`).
- **Completed:** `2026-12-08` (`ExitCode 0:0`, elapsed `00:12:02`).
- **Manifest:** `outputs/geirhos/data/manifest.json` (`sha256` prefix `a5df7a832ca0`, `3,056` images: `1,280` `cue-conflict`, `160` `silhouette`, `160` `edge`, `800` `sketch`, `656` clean `ImageNetV2`).
- **Ignored local artifacts:** embeddings in `outputs/geirhos/embeddings/*.npz`; full reports (`report_pre_logits.json`, `report_triplet_logits.json`), summaries, and `predictions_*.csv` in `outputs/geirhos/analysis/`.
- **Offline tests:** `.venv/bin/python -m unittest tests/test_geirhos.py -v` passed `10/10` tests.

---

## 1. Accuracy & Cue-Conflict Choices (`pre_logits` — Nearest Centroid)

| Model | Clean (CV) | Congruent | Cue-Conflict: Shape | Cue-Conflict: Texture | Cue-Conflict: Other | Shape Bias `S/(S+T)` | Silhouette | Edge | Sketch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Humans** | — | 87.7% | **77.7%** | 3.4% | 19.0% | **95.8%** | 76.3% | 88.8% | 92.3% |
| DINO Base | 93.2% | 81.2% | 24.3% | 36.0% | 39.7% | 40.3% | 54.4% | 61.2% | 74.8% |
| DINO UnAligNet | 96.4% | 67.5% | 18.6% | 34.2% | 47.2% | 35.2% | 58.8% | 42.5% | 76.4% |
| DINO AligNet | 96.8% | 82.5% | 24.2% | 36.9% | 38.9% | 39.6% | 66.2% | 60.0% | 83.1% |
| SigLIP Base | 95.2% | 80.0% | 32.0% | 29.8% | 38.2% | 51.8% | 69.4% | 76.2% | 93.5% |
| SigLIP UnAligNet | 96.3% | 82.5% | 25.2% | 28.5% | 46.3% | 46.9% | 64.4% | 71.2% | 91.5% |
| SigLIP AligNet | 96.6% | 87.5% | 28.8% | 34.0% | 37.2% | 45.9% | 76.9% | 76.2% | 93.5% |

---

## 2. Accuracy & Cue-Conflict Choices (`pre_logits` — Linear Probe)

| Model | Clean (CV) | Congruent | Cue-Conflict: Shape | Cue-Conflict: Texture | Cue-Conflict: Other | Shape Bias `S/(S+T)` | Silhouette | Edge | Sketch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Humans** | — | 87.7% | **77.7%** | 3.4% | 19.0% | **95.8%** | 76.3% | 88.8% | 92.3% |
| DINO Base | 96.1% | 87.5% | 24.3% | 38.8% | 36.9% | 38.6% | 53.1% | 65.0% | 78.9% |
| DINO UnAligNet | 97.9% | 75.0% | 18.9% | 37.3% | 43.8% | 33.6% | 59.4% | 45.0% | 79.4% |
| DINO AligNet | 97.7% | 80.0% | 24.8% | 36.6% | 38.7% | 40.4% | 61.9% | 58.1% | 85.0% |
| SigLIP Base | 96.3% | 83.8% | 35.5% | 30.5% | 34.0% | 53.8% | 75.0% | 82.5% | 94.8% |
| SigLIP UnAligNet | 97.4% | 82.5% | 28.9% | 28.6% | 42.5% | 50.3% | 73.1% | 77.5% | 92.9% |
| SigLIP AligNet | 97.6% | 86.2% | 30.0% | 31.6% | 38.4% | 48.7% | 75.0% | 77.5% | 94.0% |

---

## 3. Paired Contrasts in Percentage Points (`pre_logits`, 95% Bootstrap CI)

| Family | Readout | Contrast | CC Shape Bias | CC Shape Rate | CC Texture Rate | Silhouette | Edge | Sketch |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DINO | Nearest Centroid | `AligNet − UnAligNet` | **+4.4** [+1.9, +7.0] | **+5.6** [+3.7, +7.5] | **+2.7** [+0.8, +4.5] | **+7.5** [+3.1, +11.9] | **+17.5** [+11.9, +23.1] | **+6.8** [+5.1, +8.6] |
| DINO | Nearest Centroid | `UnAligNet − Base` | **−5.2** [−7.9, −2.7] | **−5.8** [−7.8, −3.9] | −1.7 [−3.7, +0.4] | +4.4 [−0.6, +9.4] | **−18.7** [−24.4, −12.5] | +1.6 [−0.6, +4.0] |
| DINO | Linear Probe | `AligNet − UnAligNet` | **+6.7** [+4.4, +9.1] | **+5.8** [+4.1, +7.6] | −0.8 [−2.6, +1.1] | +2.5 [−2.5, +7.5] | **+13.1** [+8.1, +18.1] | **+5.6** [+3.9, +7.5] |
| DINO | Linear Probe | `UnAligNet − Base` | **−4.9** [−7.4, −2.4] | **−5.4** [−7.4, −3.6] | −1.4 [−3.6, +0.8] | **+6.2** [+1.3, +11.2] | **−20.0** [−26.2, −13.7] | +0.5 [−1.4, +2.5] |
| SigLIP | Nearest Centroid | `AligNet − UnAligNet` | −1.0 [−3.5, +1.3] | **+3.7** [+2.1, +5.3] | **+5.5** [+3.7, +7.4] | **+12.5** [+7.5, +17.5] | **+5.0** [+1.2, +9.4] | **+2.0** [+0.4, +3.5] |
| SigLIP | Nearest Centroid | `UnAligNet − Base` | **−4.9** [−7.3, −2.5] | **−6.8** [−8.7, −5.0] | −1.3 [−3.1, +0.4] | −5.0 [−10.6, +0.6] | **−5.0** [−9.4, −0.6] | **−2.0** [−3.5, −0.5] |
| SigLIP | Linear Probe | `AligNet − UnAligNet` | −1.6 [−3.9, +0.6] | +1.1 [−0.5, +2.7] | **+3.0** [+1.3, +4.6] | +1.9 [−2.5, +6.2] | +0.0 [−4.4, +4.4] | +1.1 [−0.1, +2.4] |
| SigLIP | Linear Probe | `UnAligNet − Base` | **−3.5** [−6.3, −0.7] | **−6.6** [−8.7, −4.5] | −1.9 [−4.1, +0.2] | −1.9 [−6.3, +3.1] | **−5.0** [−9.4, −0.6] | **−1.9** [−3.4, −0.4] |

---

## 4. Trial-Level Agreement with Humans (Cohen's $\kappa$, `pre_logits`)

| Model | Cue-Conflict (binary $\kappa$) | Cue-Conflict (16-way $\kappa$) | Silhouette ($\kappa$) | Edge ($\kappa$) | Sketch ($\kappa$) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Human–Human Ceiling** | **0.346** | **0.666** | **0.485** | **0.335** | **0.399** |
| **Nearest Centroid** | | | | | |
| DINO Base | 0.098 | 0.196 | 0.433 | 0.254 | 0.208 |
| DINO UnAligNet | 0.081 | 0.142 | 0.445 | 0.136 | 0.207 |
| DINO AligNet | 0.102 | 0.197 | 0.454 | 0.229 | 0.257 |
| SigLIP Base | 0.162 | 0.279 | 0.425 | 0.323 | 0.399 |
| SigLIP UnAligNet | 0.120 | 0.204 | 0.485 | 0.288 | 0.349 |
| SigLIP AligNet | 0.138 | 0.243 | 0.431 | 0.300 | 0.283 |
| **Linear Probe** | | | | | |
| DINO Base | 0.099 | 0.195 | 0.425 | 0.290 | 0.254 |
| DINO UnAligNet | 0.078 | 0.146 | 0.468 | 0.151 | 0.228 |
| DINO AligNet | 0.108 | 0.206 | 0.415 | 0.211 | 0.272 |
| SigLIP Base | 0.184 | 0.316 | 0.466 | 0.349 | 0.364 |
| SigLIP UnAligNet | 0.143 | 0.240 | 0.559 | 0.306 | 0.347 |
| SigLIP AligNet | 0.143 | 0.253 | 0.497 | 0.332 | 0.344 |

---

## 5. Readout-Free Embedding Geometry (`pre_logits`, Cue-Conflict `cross_source`)

| Model | Same-Shape Lift | Same-Texture Lift | Shape − Texture | Human Confusion $\rho$ |
| --- | ---: | ---: | ---: | ---: |
| DINO Base | +0.0314 | +0.2032 | −0.1717 | 0.560 |
| DINO UnAligNet | +0.0020 | +0.0164 | −0.0144 | 0.256 |
| DINO AligNet | +0.0265 | +0.1344 | −0.1079 | 0.434 |
| SigLIP Base | +0.0268 | +0.0692 | −0.0424 | 0.634 |
| SigLIP UnAligNet | +0.0242 | +0.0799 | −0.0557 | 0.435 |
| SigLIP AligNet | +0.0452 | +0.1708 | −0.1256 | 0.502 |

---

## 6. Secondary Representation (`triplet_logits` — Nearest Centroid / Linear Probe)

| Model | Clean CV (NC / LP) | Shape Bias (NC / LP) | Silhouette (NC / LP) | Edge (NC / LP) | Sketch (NC / LP) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Humans** | — | **95.8%** | **76.3%** | **88.8%** | **92.3%** |
| DINO Base | 92.3% / 95.9% | 39.6% / 38.4% | 54.4% / 49.4% | 62.5% / 61.3% | 74.1% / 75.5% |
| DINO UnAligNet | 97.1% / 97.9% | 35.2% / 34.5% | 56.9% / 60.6% | 41.9% / 45.6% | 76.9% / 79.6% |
| DINO AligNet | 96.2% / 97.7% | 39.4% / 41.0% | 62.5% / 61.2% | 59.4% / 59.4% | 82.6% / 85.2% |
| SigLIP Base | 94.4% / 95.9% | 50.6% / 53.9% | 65.6% / 71.9% | 73.8% / 79.4% | 92.1% / 94.1% |
| SigLIP UnAligNet | 96.3% / 97.6% | 46.6% / 50.4% | 69.4% / 74.4% | 71.2% / 75.6% | 91.4% / 93.2% |
| SigLIP AligNet | 95.6% / 97.6% | 44.7% / 49.0% | 78.1% / 75.6% | 75.6% / 76.2% | 92.2% / 93.5% |

Paired `AligNet − UnAligNet` contrasts on `triplet_logits` (percentage points, 95% CI):
- **DINO NC:** CC shape bias `+4.2` [+1.8, +6.8], silhouette `+5.6` [+1.2, +10.6], edge `+17.5` [+11.3, +23.8], sketch `+5.7` [+4.0, +7.6].
- **DINO LP:** CC shape bias `+6.5` [+4.3, +8.7], silhouette `+0.6` [−3.8, +5.0], edge `+13.8` [+8.1, +19.4], sketch `+5.6` [+4.0, +7.4].
- **SigLIP NC:** CC shape bias `−1.9` [−4.2, +0.5], silhouette `+8.8` [+3.7, +13.8], edge `+4.4` [−0.6, +9.4], sketch `+0.9` [−0.6, +2.4].
- **SigLIP LP:** CC shape bias `−1.4` [−3.5, +0.7], silhouette `+1.3` [−3.1, +5.6], edge `+0.6` [−3.7, +5.0], sketch `+0.3` [−1.0, +1.5].

---

## Main Observations

1. **Ordinary distillation (`UnAligNet − Base`) reduces cue-conflict shape bias and edge accuracy** across both model families and both readouts, even though clean 16-class CV accuracy increases.
2. **Human alignment (`AligNet − UnAligNet`) has family-specific effects:**
   - **DINOv2-B:** AligNet consistently recovers over UnAligNet on cue-conflict shape bias, `edge`, and `sketch`, and outperforms Base on `silhouette` and `sketch`, while returning cue-conflict shape bias roughly to Base levels (`~40%` vs. human `95.8%`).
   - **SigLIP-B:** AligNet does not increase cue-conflict shape bias over UnAligNet (it lowers `"other"` errors by raising both shape and texture choices), and remains below Base.
3. **Readout dependence on texture-free recognition (SigLIP):** Under `nearest_centroid`, SigLIP AligNet improves strongly over UnAligNet on `silhouette` (`+12.5 pp`), `edge` (`+5.0 pp`), and `sketch` (`+2.0 pp`), whereas a trained `linear_probe` erases most of those gaps (`+1.9`, `+0.0`, `+1.1 pp`), pointing to cleaner isotropic cluster geometry rather than higher linear separability.
4. **Trial-level human agreement & raw RSA:** All six checkpoints remain texture-dominated in raw `cue-conflict` cosine geometry, and Base models retain the highest `cue-conflict` human confusion $\rho$ and human binary error consistency $\kappa$.
