#!/bin/bash
#SBATCH --job-name=baker-pilot
#SBATCH --partition=coc-gpu
#SBATCH --account=coc
#SBATCH --qos=coc-ice
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=outputs/baker/logs/pilot-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export XLA_FLAGS=--xla_gpu_strict_conv_algorithm_picker=false
nvidia-smi
.venv/bin/python -c 'import tensorflow as tf; assert tf.config.list_physical_devices("GPU"), "No TF GPU"'
.venv/bin/python -m unittest discover -s tests -p 'test_baker*.py' -v
for family in dino siglip; do
  .venv/bin/python -u -m human_alignment.baker embed --manifest outputs/baker/data/manifest_pilot_audited.json --out outputs/baker/pilot_audited --family "$family" --variant base --batch-size 16
done
.venv/bin/python - <<'PY'
import json
from pathlib import Path
import numpy as np
from human_alignment.baker import validate_manifest,evaluate,METRICS
rows=validate_manifest('outputs/baker/data/manifest_pilot_audited.json')
report={}
for family in ('dino','siglip'):
    with np.load(f'outputs/baker/pilot_audited/{family}_base.npz') as saved:
        _,_,values,_=evaluate(saved['pre_logits'],rows)
    report[family]=dict(zip(METRICS,values.mean(axis=0).tolist()))
Path('outputs/baker/pilot_audited/report.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
PY
