#!/bin/bash
#SBATCH --job-name=baker-mech
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=outputs/baker_mechanistic/logs/slurm-%j.out

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"

python="${BAKER_PYTHON:-.venv/bin/python}"
manifest="${BAKER_MANIFEST:-outputs/baker/data/manifest_final_audited.json}"
out_dir="${BAKER_MECH_OUT:-outputs/baker_mechanistic}"
models_dir="${BAKER_MODELS:-models}"
batch_size="${BAKER_MECH_BATCH_SIZE:-16}"
clean_manifest="${GEIRHOS_MANIFEST:-outputs/geirhos/data/manifest.json}"
clean_embeddings="${GEIRHOS_EMBEDDINGS:-outputs/geirhos/embeddings}"
allow_cpu="${BAKER_ALLOW_CPU:-0}"

mkdir -p "${out_dir}/logs"

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export XLA_FLAGS="${XLA_FLAGS:---xla_gpu_strict_conv_algorithm_picker=false}"

echo "Node: $(hostname) | Job: ${SLURM_JOB_ID:-local}"
nvidia-smi || true

if [[ "$allow_cpu" != "1" ]]; then
    "$python" -c 'import tensorflow as tf; assert tf.config.list_physical_devices("GPU"), "TensorFlow cannot see the allocated GPU (set BAKER_ALLOW_CPU=1 to override)"'
fi

run=("$python" -m human_alignment.baker_mechanistic)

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
