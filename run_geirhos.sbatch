#!/bin/bash
#SBATCH --job-name=geirhos-align
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=outputs/geirhos/logs/slurm-%j.out

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"

python="${GEIRHOS_PYTHON:-.venv/bin/python}"
data_dir="${GEIRHOS_DATA:-outputs/geirhos/data}"
manifest="${data_dir}/manifest.json"
out_dir="${GEIRHOS_OUT:-outputs/geirhos}"
models_dir="${GEIRHOS_MODELS:-models}"
batch_size="${GEIRHOS_BATCH_SIZE:-32}"
allow_cpu="${GEIRHOS_ALLOW_CPU:-0}"

mkdir -p "${out_dir}/logs"

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export XLA_FLAGS="${XLA_FLAGS:---xla_gpu_strict_conv_algorithm_picker=false}"

echo "Node: $(hostname) | Job: ${SLURM_JOB_ID:-local}"
nvidia-smi || true

run=("$python" -m human_alignment.geirhos)
"${run[@]}" validate --manifest "$manifest"

if [[ "$allow_cpu" != "1" ]]; then
    "$python" -c 'import tensorflow as tf; assert tf.config.list_physical_devices("GPU"), "TensorFlow cannot see the allocated GPU (set GEIRHOS_ALLOW_CPU=1 to override)"'
fi

for family in dino siglip; do
    for variant in base unalignet alignet; do
        "${run[@]}" embed \
            --manifest "$manifest" \
            --out "$out_dir" \
            --family "$family" \
            --variant "$variant" \
            --models "$models_dir" \
            --batch-size "$batch_size"
    done
done

"${run[@]}" analyze \
    --manifest "$manifest" \
    --out "$out_dir" \
    --representations pre_logits triplet_logits
