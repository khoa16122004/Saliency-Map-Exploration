#!/bin/bash
#SBATCH --job-name=EVAL
#SBATCH --output=logs/evaluate_%j.out
#SBATCH --error=logs/evaluate_%j.err
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --qos=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=72:00:00

set -euo pipefail

source /datastore/khangtd/miniconda3/etc/profile.d/conda.sh
conda activate Sparse_Attack

ROOT_DIR="${SLURM_SUBMIT_DIR:-/datastore/khangtd/Saliency-Map-Exploration}"
if [[ ! -f "$ROOT_DIR/evaluate_results.py" ]]; then
    ROOT_DIR="/datastore/khangtd/Saliency-Map-Exploration"
fi
cd "$ROOT_DIR"

mkdir -p logs

MODELS="${MODELS:-resnet18}"
SEEDS="${SEEDS:-22520691}"
RESULTS_ROOT="${RESULTS_ROOT:-outputs/server_run}"
OUTPUT_DIR="${OUTPUT_DIR:-evaluation}"

echo "[EVALUATE] models=$MODELS seeds=$SEEDS root=$RESULTS_ROOT"
python evaluate_results.py \
    --models $MODELS \
    --seeds $SEEDS \
    --results-root "$RESULTS_ROOT" \
    --output-dir "$OUTPUT_DIR"
