#!/bin/bash
#SBATCH --job-name=baker-prepare
#SBATCH --partition=coc-cpu
#SBATCH --account=coc
#SBATCH --qos=coc-ice
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=outputs/baker/logs/prepare-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=4
.venv/bin/python -u -m human_alignment.baker_prepare
.venv/bin/python -m human_alignment.baker validate --manifest outputs/baker/data/manifest_pilot.json
.venv/bin/python -m human_alignment.baker validate --manifest outputs/baker/data/manifest_final.json
.venv/bin/python -u - <<'PY'
from concurrent.futures import ThreadPoolExecutor
from human_alignment.models import ensure_checkpoint
pairs=[(f,v) for f in ('dino','siglip') for v in ('base','unalignet','alignet')]
def get(pair):
    path=ensure_checkpoint(*pair, cache_dir='models', download=True)
    print('READY',pair,path,flush=True)
with ThreadPoolExecutor(max_workers=2) as pool:
    list(pool.map(get,pairs))
PY
