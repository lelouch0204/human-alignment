#!/bin/bash
#SBATCH --job-name=ja-mech
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=outputs/jacob_arun_mechanistic/logs/slurm-%j.out

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"

python="${JA_PYTHON:-.venv/bin/python}"
out_dir="${JA_MECH_OUT:-outputs/jacob_arun_mechanistic}"
manifest="${JA_MANIFEST:-${out_dir}/data/manifest.json}"
models_dir="${JA_MODELS:-models}"
clean_manifest="${JA_CLEAN_MANIFEST:-outputs/geirhos/data/manifest.json}"
clean_embeddings="${JA_CLEAN_EMBEDDINGS:-outputs/geirhos/embeddings}"
batch_size="${JA_MECH_BATCH_SIZE:-16}"
allow_cpu="${JA_ALLOW_CPU:-0}"

mkdir -p "${out_dir}/logs"

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export XLA_FLAGS="${XLA_FLAGS:---xla_gpu_strict_conv_algorithm_picker=false}"

echo "Node: $(hostname) | Job: ${SLURM_JOB_ID:-local}"
nvidia-smi || true

if [[ "$allow_cpu" != "1" ]]; then
    "$python" -c 'import tensorflow as tf; assert tf.config.list_physical_devices("GPU"), "TensorFlow cannot see the allocated GPU (set JA_ALLOW_CPU=1 to override)"'
fi

run=("$python" -m human_alignment.jacob_arun_mechanistic)

"${run[@]}" prepare --out "${out_dir}/data"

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
    --out "$out_dir" \
    --clean-manifest "$clean_manifest" \
    --clean-embeddings "$clean_embeddings"
