# Baker global/local object-shape extension

## Status

Evaluation pipeline prepared from `h/navon-experiment` at `2ff305c`.
PACE preparation and a gated Base-model pilot were submitted on 2026-12-01. See baker-pace-run.md for run status; no final results are claimed here.
This is a Baker-inspired extension, not a replication of the 2018 classifiers.

## Relation to the Navon branch

The branch reports stronger local-versus-global cosine-distance imbalance in
AligNet than UnAligNet for both families. Global letters remain decodable, and
ridge results depend on tuning. The next question is whether this pattern
extends to familiar object structure. Treat the direction as open.
Read `navon-followup-results.md` and `navon-transfer-results.md`; their stored
results were inspected, not independently reproduced for this extension.

## Design

Use official DINOv2-B and SigLIP-B Base, UnAligNet and AligNet exports.
Primary representation: pre_logits. triplet_logits is a separate secondary
analysis; Base's projection is reported untrained. Keep preprocessing identical
within family; inherited DINO provenance uncertainty remains unresolved.

Each test source has exactly three images: intact silhouette, global arrangement
disrupted with local contours largely preserved, and local contours perturbed
with recognizable global structure preserved. Use one frozen severity per
manifest for the initial pilot. Separate severity analyses reuse source identities
and are not independent replications.

Use independent clean reference images for category prototypes: mean raw
embeddings, then cosine normalization, matching clean_recognition.py. Never put
test source images or derivatives in the references. Report exact score ties as
incorrect. All variants use the same reference identities and test images.

Primary measurements are intact/global/local accuracy, global cost (intact minus
global accuracy), local cost (intact minus local accuracy), and global-minus-local
cost. A shift toward global use predicts larger global cost AND smaller local
cost for AligNet versus UnAligNet. Inspect both components and baseline accuracy;
a positive interaction alone is insufficient. Original-category retention after
scrambling is a diagnostic response, not necessarily successful recognition of
a coherent object.

Secondary measurements are cosine distances from intact to each manipulation,
and their difference. Inspect components because embedding geometry can change
scale across variants. Geometry and classification need not agree.

Average sources within category, then categories equally. Paired source bootstrap
within category preserves all three images and all variants (5,000 draws, seed
2026). Intervals condition on fixed references, categories, and checkpoints; they
do not quantify human agreement or variation across model training runs.

## Stimulus work remaining

Baker et al. 2018 Experiment 5 motivates both manipulations:
https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1006613

MindSet revision `2dfe5d753d61ae51f7569043d74459a848558248` contains
`mindset/assets/global_change/{original,fragmented,frankenstein}` with 360 files
per condition across nine categories. Its generator identifies this as the later
Baker–Elder 2022 design. These files DO NOT supply the 2018 local-contour condition:
https://github.com/mindset-vision/mindset-vision/tree/2dfe5d753d61ae51f7569043d74459a848558248/mindset/assets/global_change

Audit image identity pairing, reuse terms, and source provenance before adopting
those assets. A larger extension needs a documented local-contour manipulation
and visual inspection of both conditions after actual model preprocessing. Do not
relabel Frankenstein/fragmented images as local-contour perturbations. Do not use
uncurated grid scrambling as an exact reproduction of the 2018 part rearrangement.

Pilot on separate objects with Base models only. Check clipping, foreground area,
bounding boxes, seams, contour visibility after resizing, and category readability.
Freeze the protocol before inspecting alignment differences. The previously
suggested 100-object pilot is a feasibility target, not a power calculation.

## Input manifest

Paths are relative to the manifest. Every file is SHA-256 checked. Required shape:

```json
{
  "schema_version": 1,
  "dataset_provenance": "Source URL, revision, and reuse terms",
  "source_audit": "How source identities and reference/test separation were checked",
  "manipulation_protocol": "Parameters, seeds, severity, and visual audit record",
  "images": [
    {
      "image_id": "bear001-intact",
      "source_id": "bear001",
      "category": "bear",
      "split": "test",
      "condition": "intact",
      "path": "images/bear001-intact.png",
      "sha256": "actual SHA-256",
      "provenance": "Original asset and transformation record"
    }
  ]
}
```

This example illustrates one row and is intentionally not a runnable dataset.
Every test source needs intact, global_disrupted, local_disrupted rows. References
use split=reference and condition=reference with distinct source IDs. At least two
categories must occur in both splits. Duplicate bytes, incomplete triples and
cross-split source reuse fail validation. Hashes cannot detect undeclared source
reuse or validate semantic preservation; those require the documented audit.

## PACE-ICE execution

Reuse the branch's locked Python 3.12 environment and cached official checkpoints.
No personal storage paths or account names are copied from the Navon scripts.
Choose the GPU partition/account allowed by your current allocation; the branch's
coe-gpu setting is not assumed valid for every user. Resource requests below are
initial estimates, not measured requirements.

Before submission (from the repository root):

```bash
uv sync --locked
mkdir -p outputs/baker/logs
export BAKER_MANIFEST=/absolute/path/to/audited/manifest.json
uv run --locked --no-sync python -m human_alignment.baker validate --manifest "$BAKER_MANIFEST"
# Inspect available partitions/account access on ICE before selecting one:
sinfo -o '%P %G %l'
sbatch --partition=YOUR_GPU_PARTITION run_baker.sbatch
# Add --account=YOUR_ACCOUNT when required by your allocation.
```

Cache checkpoints using the existing setup workflow before submission. The batch
job performs no downloads or dependency installation. It requires a visible GPU,
starts a fresh process for each checkpoint, and analyzes pre_logits after all six
embeddings complete. Logs' parent directory must exist BEFORE sbatch opens it.
Set BAKER_MODELS, BAKER_PYTHON, BAKER_BATCH_SIZE or BAKER_OUT if needed.

Output: six NPZ caches plus checkpoint metadata, then analysis_pre_logits with
trial predictions, source-level measurements, and report.json containing paired
contrasts, confidence intervals, and input/code hashes. Existing caches and
analysis directories are not overwritten. For a partial run, run only missing
family/variant embed commands into the existing output directory, then analyze.

CPU analysis can also run separately:

```bash
uv run --locked --no-sync python -m human_alignment.baker analyze \
  --manifest "$BAKER_MANIFEST" --out outputs/baker/run-JOB_ID
```

The script is ready for input validation and embedding once audited stimuli exist.
Runtime compatibility and resource needs must be confirmed with an ICE pilot.

## Implemented preparation

The baker_prepare module uses pinned MindSet original/Frankenstein images. Exact cropped-mask duplicates are removed before splitting; conflicting-category duplicates are excluded. Seed 2026 assigns 10 independent intact silhouette references, 5 pilot sources, and the remaining unique sources to final evaluation per category. References are silhouettes, not photographs.

The new local condition offsets external contours with a triangular wave along contour normals: amplitude 2.5 pixels and wavelength approximately 8 pixels at 224-pixel scale. Internal holes are preserved. Both supplied conditions share one pixel scale per source pair. Preparation renders at 896 pixels, saves at 448, and produces audit sheets after 224-pixel cubic resizing. See preparation.json for source hashes, exclusions, and parameters.

This is a Baker-inspired extension using the later published global manipulation and a new local manipulation, without matched human responses. Image inspection and a Base-only pilot gate final inference.
