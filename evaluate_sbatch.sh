#!/bin/bash
#SBATCH --job-name=QD
#SBATCH --output=logs/eval_%j.out
#SBATCH --error=logs/eval_%j.err
#SBATCH --account=uit
#SBATCH --partition=small
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=4G
#SBATCH --time=72:00:00
#SBATCH --gres=gpu:2g.35gb:1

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
