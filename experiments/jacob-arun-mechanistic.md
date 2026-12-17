# Mechanistic Studies & Zero-Training Fixes for Jacob & Arun Hierarchical Shapes (Studies 1, 3, and 5)

## Context & Run Record

- **Dataset:** `49` hierarchical shapes (`7 global × 7 local`) generating `1,176` unordered stimulus pairs (`147` global-only changes, `147` local-only changes, `882` both-changed). Human visual search baseline comes from `L2_VSmain.mat` (SHA-256 `2c4b72f6fe9f37c1848bb1023c67d2b27e0a275171784cd884cd91f7349f86c7`): mean **Global/Local distance ratio = `1.216`** (humans weight global shape more than local shape), mean leave-one-out human Spearman correlation **$\rho = 0.593$**.
- **Implementation:** [jacob_arun_mechanistic.py](../src/human_alignment/jacob_arun_mechanistic.py), [run_jacob_arun_mechanistic.sbatch](../run_jacob_arun_mechanistic.sbatch), [test_jacob_arun_mechanistic.py](../tests/test_jacob_arun_mechanistic.py).
- **Run record:** Slurm job `7809000` on `coe-gpu` (`NVIDIA H100`, `ExitCode 0:0`, elapsed `00:06:40`). Full tables in ignored `outputs/jacob_arun_mechanistic/summary.md` and `report.json`.
- **Goal:** Determine at which depth DINOv2-B and SigLIP-B represent global vs. local hierarchical shape parts, measure whether conceptual alignment shifts models toward human global dominance or held-out global shape invariance, and test zero-training fixes (`Base + λ·(AligNet − UnAligNet)` and zero-shot clean ImageNetV2 ABTT/ZCA) with zero human-RT fitting.

---

## Study 1: Layer-by-Layer Depth Progression (`L0..L11 → pre_logits` & `triplet_logits`)

- **Method:** Extracts `layer_0` through `layer_11`, `pre_logits` (`768-d`), and `triplet_logits` (`1024-d`) across all `49` stimuli (`DINOv2-B`: `cls` and `mean_patch`; `SigLIP-B`: `mean_patch`). At every layer, computes unit-normalized Euclidean pairwise distances (`1,176` pairs), Spearman correlation with mean human dissimilarity across `All`, `Global`, `Local`, and `Both` pair strata, the `Global/Local` mean distance ratio (`G/L Ratio`), and unit-embedding Participation Ratio (`PR`).

### Observed Trajectory Across Key Depths (`DINO cls` and `SigLIP mean_patch`)

Entries show `ρ(All) / ρ(Global) / ρ(Local) / G/L Ratio / PR (unit)`:

| Family / Pool | Layer | Base | UnAligNet | AligNet |
| --- | --- | --- | --- | --- |
| DINO `cls` | `layer_0` | 0.332 / 0.454 / 0.327 / 0.483 / 2.60 | 0.329 / 0.415 / 0.338 / 0.471 / 2.80 | 0.342 / 0.436 / 0.342 / 0.478 / 2.81 |
| DINO `cls` | `layer_3` | 0.189 / 0.511 / 0.101 / 0.282 / 2.00 | 0.105 / 0.486 / 0.033 / 0.454 / 3.36 | 0.144 / 0.583 / 0.006 / 0.341 / 2.51 |
| DINO `cls` | `layer_6` | 0.292 / 0.482 / 0.388 / 0.220 / 3.42 | 0.279 / 0.390 / 0.363 / 0.336 / 4.60 | 0.274 / 0.500 / 0.309 / 0.251 / 3.29 |
| DINO `cls` | `layer_8` | 0.338 / 0.508 / 0.540 / 0.266 / 3.88 | 0.302 / 0.507 / 0.394 / 0.360 / 5.07 | 0.309 / 0.617 / 0.471 / 0.274 / 4.90 |
| DINO `cls` | `layer_9` | 0.337 / 0.499 / 0.482 / 0.369 / 4.37 | 0.371 / 0.502 / 0.545 / 0.429 / 5.67 | 0.311 / 0.514 / 0.529 / 0.325 / 5.19 |
| DINO `cls` | `layer_10` | 0.357 / 0.647 / 0.437 / 0.374 / 4.39 | 0.324 / 0.524 / 0.380 / 0.381 / 5.35 | 0.330 / 0.591 / 0.448 / 0.295 / 5.13 |
| DINO `cls` | `layer_11` | 0.338 / 0.636 / 0.388 / 0.393 / 4.36 | 0.266 / **0.260** / 0.355 / 0.418 / 5.15 | 0.307 / 0.558 / 0.400 / 0.337 / 4.44 |
| DINO `cls` | `pre_logits` | **0.442** / **0.747** / 0.438 / **0.570** / 4.81 | 0.330 / 0.435 / 0.413 / 0.436 / 5.43 | 0.328 / 0.592 / 0.411 / 0.374 / 4.58 |
| DINO `cls` | `triplet_logits` | **0.446** / **0.746** / 0.445 / **0.580** / 4.82 | 0.330 / 0.453 / 0.419 / 0.435 / 5.40 | 0.342 / 0.600 / 0.445 / 0.370 / 4.55 |
| SigLIP `mean_patch` | `layer_0` | 0.284 / 0.590 / -0.020 / 0.695 / 3.40 | 0.353 / 0.587 / 0.064 / 0.791 / 4.52 | 0.362 / 0.595 / 0.069 / 0.803 / 4.80 |
| SigLIP `mean_patch` | `layer_3` | 0.304 / 0.621 / 0.428 / 0.373 / 4.83 | 0.324 / 0.606 / 0.440 / 0.392 / 5.02 | 0.334 / 0.670 / 0.450 / 0.389 / 5.05 |
| SigLIP `mean_patch` | `layer_6` | **0.444** / 0.735 / **0.564** / 0.429 / 5.71 | 0.415 / 0.724 / 0.493 / 0.440 / 5.97 | 0.435 / 0.716 / 0.562 / 0.458 / 6.11 |
| SigLIP `mean_patch` | `layer_8` | 0.197 / 0.768 / 0.117 / 0.312 / 4.63 | 0.232 / 0.717 / 0.231 / 0.297 / 4.58 | 0.267 / 0.766 / 0.316 / 0.338 / 4.91 |
| SigLIP `mean_patch` | `layer_9` | 0.307 / 0.750 / 0.310 / 0.437 / 5.65 | 0.308 / 0.746 / 0.306 / 0.434 / 5.73 | 0.356 / 0.790 / 0.482 / 0.441 / 5.87 |
| SigLIP `mean_patch` | `layer_10` | 0.295 / 0.776 / 0.241 / 0.441 / 6.13 | 0.305 / 0.703 / 0.362 / 0.414 / 6.06 | 0.284 / 0.737 / 0.416 / 0.377 / 5.44 |
| SigLIP `mean_patch` | `layer_11` | 0.277 / 0.668 / 0.268 / 0.465 / 6.12 | 0.321 / 0.651 / 0.371 / 0.485 / 6.49 | 0.290 / 0.747 / 0.412 / 0.382 / 5.74 |
| SigLIP `mean_patch` | `pre_logits` | 0.310 / 0.744 / 0.167 / 0.503 / 6.91 | 0.419 / 0.702 / 0.258 / 0.521 / 7.08 | **0.451** / 0.766 / **0.526** / 0.454 / 6.68 |
| SigLIP `mean_patch` | `triplet_logits` | 0.316 / 0.743 / 0.140 / 0.516 / 7.17 | 0.421 / 0.702 / 0.223 / 0.529 / 7.15 | **0.478** / 0.768 / **0.522** / 0.467 / 6.72 |

![Jacob & Arun layer-by-layer progression](figures/jacob_arun_layer_progression.png)

- **Key Takeaways:**
  1. **Every checkpoint is local-dominated at every depth:** `G/L Ratio` remains `0.205–0.580` across all DINO layers/heads and `0.297–0.803` in SigLIP (`0.377–0.529` from `layer_10` through the heads), roughly `2–3×` below the human baseline (`1.216`), with negative `RSA G − L` throughout.
  2. **DINO `UnAligNet` collapses at `layer_11`:** `ρ(Global)` plunges from `0.524` (`layer_10`) to `0.260` (`layer_11`, vs. `0.558` AligNet and `0.636` Base), recovering only partially to `0.435` in `pre_logits`. Overall, DINO `Base` leads DINO on every human-correlation and `G/L` metric (`0.442` / `0.570` on `pre_logits`; `0.446` / `0.580` on `triplet_logits`).
  3. **SigLIP's jump happens inside `layer_11 → pre_logits` / `triplet_logits` and is driven by local pairs:** Through `layer_11`, all three SigLIP models score low (`ρ(All) = 0.277–0.321` after an earlier `layer_6` peak of `0.415–0.444`). Inside the final pooling head, **`SigLIP AligNet` surges to the highest human-RT correlation of any model (`0.451` `pre_logits`, `0.478` `triplet_logits`)** because `ρ(Local)` jumps (`0.167 Base / 0.258 UnAligNet → 0.526 AligNet`), even though `G/L Ratio` drops (`0.503 Base → 0.454 AligNet`).

---

## Study 3: 7-Fold Context-Disjoint Linear Decoding, Principal Angles & Participation Ratio

- **Method:** Across the `7 × 7` factorial grid, runs 7-fold cross-validation holding out one full local shape when decoding the `7` global shapes (`Global Acc`), and holding out one full global shape when decoding the `7` local shapes (`Local Acc`). Also measures rank-6 Global-vs-Local subspace principal angles and `PR` on the `49` stimuli.

| Family | Rep | Variant | Global Acc (7-fold) | Local Acc (7-fold) | Mean Angle | Mean `cos²` | PR (centered) | PR (unit) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DINO | `pre_logits` | Base | **67.3%** | 93.9% | 72.16° | 0.1217 | 4.82 | 4.81 |
| DINO | `pre_logits` | UnAligNet | 55.1% | 100.0% | 73.17° | 0.1275 | 5.44 | 5.43 |
| DINO | `pre_logits` | AligNet | 38.8% | 100.0% | 71.60° | 0.1338 | 4.56 | 4.58 |
| DINO | `triplet_logits` | Base | **65.3%** | 89.8% | 71.67° | 0.1284 | 4.82 | 4.82 |
| DINO | `triplet_logits` | UnAligNet | 59.2% | 100.0% | 73.77° | 0.1226 | 5.40 | 5.40 |
| DINO | `triplet_logits` | AligNet | 36.7% | 100.0% | 71.02° | 0.1379 | 4.55 | 4.55 |
| SigLIP | `pre_logits` | Base | **71.4%** | 100.0% | 77.77° | 0.0560 | 6.95 | 6.91 |
| SigLIP | `pre_logits` | UnAligNet | 65.3% | 100.0% | 77.25° | 0.0615 | 7.08 | 7.08 |
| SigLIP | `pre_logits` | AligNet | 53.1% | 100.0% | 74.96° | 0.0844 | 6.72 | 6.68 |
| SigLIP | `triplet_logits` | Base | **71.4%** | 100.0% | 76.90° | 0.0632 | 7.23 | 7.17 |
| SigLIP | `triplet_logits` | UnAligNet | 61.2% | 100.0% | 78.03° | 0.0549 | 7.20 | 7.15 |
| SigLIP | `triplet_logits` | AligNet | 51.0% | 100.0% | 74.83° | 0.0889 | 6.76 | 6.72 |

- **Takeaway:** Local identity is linearly decodable at `93.9%–100.0%` (`pre_logits`) and Global vs. Local subspaces are nearly orthogonal (`71.0°–78.0°`), yet **both teacher distillation and conceptual alignment reduce held-out global shape decoding in both families** (`Base > UnAligNet > AligNet`: `67.3% → 55.1% → 38.8%` in DINO; `71.4% → 65.3% → 53.1%` in SigLIP).

---

## Study 5: Zero-Training Fixes (Zero Human-RT Fitting)

### 5A. Distance Fusion (`Base + λ · (AligNet − UnAligNet)`)

Combines pairwise unit-embedding distances as `D = clip(D_base + λ · (D_alignet − D_unalignet), 0)`:

| Family | Rep | `λ` | `ρ(All)` | `ρ(Global)` | `ρ(Local)` | `ρ(Both)` | `G/L Ratio` | `NonPos` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DINO | `pre_logits` | `0.0` | **0.442** | 0.747 | 0.438 | 0.340 | 0.570 | 0 |
| DINO | `pre_logits` | `0.25` | 0.428 | 0.746 | 0.419 | 0.327 | 0.553 | 0 |
| DINO | `pre_logits` | `0.5` | 0.410 | 0.728 | 0.401 | 0.308 | 0.536 | 0 |
| DINO | `pre_logits` | `1.0` | 0.363 | 0.644 | 0.345 | 0.258 | 0.502 | 0 |
| DINO | `pre_logits` | `1.5` | 0.315 | 0.556 | 0.271 | 0.209 | 0.469 | 9 |
| DINO | `triplet_logits` | `0.0` | **0.446** | 0.746 | 0.445 | 0.340 | 0.580 | 0 |
| DINO | `triplet_logits` | `0.25` | 0.431 | 0.752 | 0.427 | 0.328 | 0.561 | 0 |
| DINO | `triplet_logits` | `0.5` | 0.411 | 0.734 | 0.409 | 0.308 | 0.543 | 0 |
| DINO | `triplet_logits` | `1.0` | 0.366 | 0.656 | 0.344 | 0.264 | 0.507 | 0 |
| DINO | `triplet_logits` | `1.5` | 0.320 | 0.570 | 0.279 | 0.217 | 0.471 | 11 |
| SigLIP | `pre_logits` | `0.0` | 0.310 | 0.744 | 0.167 | 0.171 | 0.503 | 0 |
| SigLIP | `pre_logits` | `0.25` | 0.320 | 0.756 | 0.218 | 0.183 | 0.486 | 0 |
| SigLIP | `pre_logits` | `0.5` | 0.330 | 0.758 | 0.268 | 0.197 | 0.470 | 0 |
| SigLIP | `pre_logits` | `1.0` | **0.345** | 0.727 | 0.382 | 0.217 | 0.437 | 0 |
| SigLIP | `pre_logits` | `1.5` | 0.343 | 0.661 | 0.462 | 0.216 | 0.405 | 0 |
| SigLIP | `triplet_logits` | `0.0` | 0.316 | 0.743 | 0.140 | 0.176 | 0.516 | 0 |
| SigLIP | `triplet_logits` | `0.25` | 0.330 | 0.755 | 0.194 | 0.195 | 0.500 | 0 |
| SigLIP | `triplet_logits` | `0.5` | 0.344 | 0.758 | 0.251 | 0.213 | 0.485 | 0 |
| SigLIP | `triplet_logits` | `1.0` | 0.363 | 0.739 | 0.362 | 0.239 | 0.455 | 0 |
| SigLIP | `triplet_logits` | `1.5` | **0.367** | 0.681 | 0.450 | 0.247 | 0.426 | 0 |

Distance fusion decreases DINO correlation monotonically, while lifting SigLIP `Base` (`0.310 → 0.345` `pre_logits`, `0.316 → 0.367` `triplet_logits`), though remaining below standalone `SigLIP AligNet`.

### 5B. Zero-Shot Clean-ImageNetV2 ABTT & ZCA Whitening

Fits mean and PCA purely on `geirhos_clean` ImageNetV2 embeddings and transfers zero-shot to the `49` hierarchical shapes (`Local Acc` stays `100.0%` for all distilled models and `93.9%` / `89.8%` for DINO Base `pre_logits` / `triplet_logits`):

| Family | Rep | Variant | Transform | `ρ(All)` | `ρ(Global)` | `ρ(Local)` | `G/L Ratio` | Global Acc (7-fold) |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| DINO | `pre_logits` | Base | `abtt k=0` (mean-centered) | 0.443 | 0.747 | 0.439 | 0.571 | 67.3% |
| DINO | `pre_logits` | Base | `zca eps=0.01` | 0.436 | 0.728 | 0.460 | 0.561 | **71.4%** |
| DINO | `pre_logits` | Base | `zca eps=1` | 0.446 | 0.739 | 0.447 | 0.571 | **71.4%** |
| DINO | `pre_logits` | UnAligNet | `abtt k=0` | 0.334 | 0.457 | 0.411 | 0.435 | 55.1% |
| DINO | `pre_logits` | UnAligNet | `zca eps=0.01` | 0.335 | 0.452 | 0.412 | 0.435 | **65.3%** |
| DINO | `pre_logits` | AligNet | `abtt k=0` | 0.329 | 0.601 | 0.409 | 0.373 | 38.8% |
| DINO | `pre_logits` | AligNet | `zca eps=0.1` | 0.338 | 0.594 | 0.431 | 0.381 | **42.9%** |
| SigLIP | `pre_logits` | Base | `abtt k=0` | 0.339 | 0.748 | 0.197 | 0.506 | **73.5%** |
| SigLIP | `pre_logits` | Base | `abtt k=2` | 0.345 | 0.749 | 0.201 | 0.505 | 71.4% |
| SigLIP | `pre_logits` | UnAligNet | `abtt k=0` | 0.425 | 0.700 | 0.273 | 0.521 | 63.3% |
| SigLIP | `pre_logits` | UnAligNet | `zca eps=0.01` | 0.371 | 0.702 | 0.221 | 0.513 | **73.5%** |
| SigLIP | `pre_logits` | AligNet | `abtt k=0` | 0.461 | 0.767 | 0.536 | 0.454 | 53.1% |
| SigLIP | `pre_logits` | AligNet | `abtt k=2` | **0.476** | 0.768 | 0.543 | 0.454 | 51.0% |
| SigLIP | `pre_logits` | AligNet | `zca eps=0.01` | 0.389 | 0.752 | 0.354 | 0.439 | **57.1%** |
| SigLIP | `triplet_logits` | Base | `abtt k=2` | **0.366** | 0.748 | 0.199 | 0.520 | 73.5% |
| SigLIP | `triplet_logits` | AligNet | `abtt k=0` | 0.485 | 0.769 | 0.520 | 0.469 | 51.0% |
| SigLIP | `triplet_logits` | AligNet | `abtt k=2` | **0.501** | 0.770 | 0.534 | 0.468 | **57.1%** |

- **Takeaway:** Removing the top-2 common ImageNetV2 directions (`abtt k=2`) pushes `SigLIP AligNet` (`triplet_logits`) to **$\rho(\text{All}) = 0.501$** (`0.476` on `pre_logits`), approaching the `0.593` leave-one-out human ceiling without seeing any Jacob & Arun data. Zero-shot ZCA (`eps=0.01–0.1`) consistently raises held-out **Global Acc** across distilled checkpoints (`DINO UnAligNet 55.1% → 65.3%`, `SigLIP UnAligNet 65.3% → 73.5%`, `SigLIP AligNet 53.1% → 57.1%` on `pre_logits`).

---

## Cross-Benchmark Mechanistic Synthesis (Geirhos, Baker, Jacob & Arun)

1. **Shared architectural pinch points:** Across all three benchmarks, DINO `UnAligNet` loses fine/global structural sensitivity in `layer_10–11`, while SigLIP's `AligNet − UnAligNet` shifts appear inside the final `layer_11 → pre_logits` pooling head rather than inside the transformer trunk.
2. **Conceptual alignment does not establish human global shape dominance:** On Baker, `Base` stays highest on serrated local contours; on Jacob & Arun, both distillation and THINGS alignment lower held-out global shape decoding (`Base > UnAligNet > AligNet`), and `SigLIP AligNet`'s high human-RT $\rho$ arises from local-pair similarity (`0.526`) rather than matching human global weighting (`G/L = 0.45` vs. human `1.22`).
3. **Zero-training geometry fixes transfer across datasets:** `Base + λ·(AligNet − UnAligNet)` beats every individual checkpoint on Baker serrated contours (mirroring Geirhos `cue-conflict` and `edge`), and clean ImageNetV2 ABTT/ZCA improves Baker DINO local accuracy, Jacob & Arun held-out global decoding, and pushes `SigLIP AligNet` (`triplet_logits`) to $\rho = 0.501$.

---

## Files & Commands

```bash
.venv/bin/python -m unittest tests/test_jacob_arun_mechanistic.py -v
sbatch --partition=coe-gpu --gres=gpu:h100:1 run_jacob_arun_mechanistic.sbatch
.venv/bin/python -m human_alignment.jacob_arun_mechanistic analyze \
  --manifest outputs/jacob_arun_mechanistic/data/manifest.json \
  --out outputs/jacob_arun_mechanistic \
  --clean-manifest outputs/geirhos/data/manifest.json \
  --clean-embeddings outputs/geirhos/embeddings
```
