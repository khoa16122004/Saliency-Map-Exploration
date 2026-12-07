#!/bin/bash
#SBATCH --job-name=EVAL-HARD
#SBATCH --output=logs/evaluate_hard_%j.out
#SBATCH --error=logs/evaluate_hard_%j.err
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --qos=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:30:00

set -euo pipefail

source /datastore/khangtd/miniconda3/etc/profile.d/conda.sh
conda activate Sparse_Attack

ROOT_DIR="${SLURM_SUBMIT_DIR:-/datastore/khangtd/Saliency-Map-Exploration}"
if [[ ! -f "$ROOT_DIR/evaluate_hard_samples.py" ]]; then
    ROOT_DIR="/datastore/khangtd/Saliency-Map-Exploration"
fi
cd "$ROOT_DIR"

mkdir -p logs

MODELS="${MODELS:-resnet18}"
SEEDS="${SEEDS:-22520691}"
RESULTS_ROOT="${RESULTS_ROOT:-outputs/server_run}"
OUTPUT_DIR="${OUTPUT_DIR:-evaluation_hard}"
TOP_SAMPLES="${TOP_SAMPLES:-50}"
BASELINE="${BASELINE:-ga_lambda_1}"
OURS="${OURS:-qd}"

echo "[EVALUATE HARD] models=$MODELS seeds=$SEEDS root=$RESULTS_ROOT top=$TOP_SAMPLES"
python evaluate_hard_samples.py \
    --models $MODELS \
    --seeds $SEEDS \
    --top-samples "$TOP_SAMPLES" \
    --baseline "$BASELINE" \
    --ours "$OURS" \
    --results-root "$RESULTS_ROOT" \
    --output-dir "$OUTPUT_DIR"
