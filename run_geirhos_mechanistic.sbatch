#!/bin/bash
#SBATCH --job-name=geirhos-mech
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=outputs/geirhos_mechanistic/logs/slurm-%j.out

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"

python="${GEIRHOS_PYTHON:-.venv/bin/python}"
manifest="${GEIRHOS_MANIFEST:-outputs/geirhos/data/manifest.json}"
out_dir="${GEIRHOS_MECH_OUT:-outputs/geirhos_mechanistic}"
models_dir="${GEIRHOS_MODELS:-models}"
batch_size="${GEIRHOS_MECH_BATCH_SIZE:-16}"
allow_cpu="${GEIRHOS_ALLOW_CPU:-0}"

mkdir -p "${out_dir}/logs"

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export XLA_FLAGS="${XLA_FLAGS:---xla_gpu_strict_conv_algorithm_picker=false}"

echo "Node: $(hostname) | Job: ${SLURM_JOB_ID:-local}"
nvidia-smi || true

if [[ "$allow_cpu" != "1" ]]; then
    "$python" -c 'import tensorflow as tf; assert tf.config.list_physical_devices("GPU"), "TensorFlow cannot see the allocated GPU (set GEIRHOS_ALLOW_CPU=1 to override)"'
fi

run=("$python" -m human_alignment.geirhos_mechanistic)

for family in dino siglip; do
    for variant in base unalignet alignet; do
        "${run[@]}" extract \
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
    --out "$out_dir"
