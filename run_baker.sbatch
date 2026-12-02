#!/bin/bash
#SBATCH --job-name=baker-align
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=outputs/baker/logs/slurm-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
: "${BAKER_MANIFEST:?Set BAKER_MANIFEST to the audited manifest path}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export XLA_FLAGS="${XLA_FLAGS:---xla_gpu_strict_conv_algorithm_picker=false}"
# Install the locked environment and cache models before submitting.
python="${BAKER_PYTHON:-.venv/bin/python}"
out="${BAKER_OUT:-outputs/baker/run-${SLURM_JOB_ID}}"
run=("$python" -m human_alignment.baker)
"${run[@]}" validate --manifest "$BAKER_MANIFEST"
# Optional gate for an independently completed Base-only pilot.
if [[ -n "${BAKER_PILOT_REPORT:-}" ]]; then
    "$python" - "$BAKER_PILOT_REPORT" <<'PYGATE'
import json, sys
report = json.load(open(sys.argv[1]))
for family in ('dino', 'siglip'):
    assert report[family]['intact_accuracy'] > 1/9, f'{family}: intact recognition at/below chance; inspect pilot'
print('Base-pilot recognition gate passed')
PYGATE
fi
nvidia-smi
"$python" -c 'import tensorflow as tf; assert tf.config.list_physical_devices("GPU"), "TensorFlow cannot see the allocated GPU"'
for family in dino siglip; do
    for variant in base unalignet alignet; do
        "${run[@]}" embed --manifest "$BAKER_MANIFEST" --out "$out" \
            --family "$family" --variant "$variant" \
            --models "${BAKER_MODELS:-models}" --batch-size "${BAKER_BATCH_SIZE:-16}"
    done
done
"${run[@]}" analyze --manifest "$BAKER_MANIFEST" --out "$out" --representation pre_logits
