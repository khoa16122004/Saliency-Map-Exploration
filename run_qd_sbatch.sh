#!/bin/bash
#SBATCH --job-name=QD
#SBATCH --output=logs/run_qd_%j.out
#SBATCH --error=logs/run_qd_%j.err
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=4G
#SBATCH --time=72:00:00
#SBATCH --gres=gpu:2g.35gb:1

set -euo pipefail

nvidia-smi -L

source /datastore/khangtd/miniconda3/etc/profile.d/conda.sh
conda activate Sparse_Attack

ROOT_DIR="${SLURM_SUBMIT_DIR:-/datastore/khangtd/Saliency-Map-Exploration}"
if [[ ! -f "$ROOT_DIR/run_qd.sh" ]]; then
    ROOT_DIR="/datastore/khangtd/Saliency-Map-Exploration"
fi
cd "$ROOT_DIR"

export SSL_CERT_FILE="$(python -c 'import certifi; print(certifi.where())')"
export REQUESTS_CA_BUNDLE="$SSL_CERT_FILE"

MODELS="${MODELS:-resnet18 vgg16}"
EXPLAIN_METHODS="${EXPLAIN_METHODS:-simple_gradient integrated_gradients input_gradient grad_cam xgrad_cam}"
SEEDS="${SEEDS:-22520691 22520692 22520693 22520694 22520695}"
OUTPUT_BASE="${OUTPUT_BASE:-outputs/server_run/QD}"

for SEED_VALUE in $SEEDS; do
    for MODEL_VALUE in $MODELS; do
        for EXPLAIN_VALUE in $EXPLAIN_METHODS; do
            echo "[RUN QD] seed=$SEED_VALUE model=$MODEL_VALUE explainer=$EXPLAIN_VALUE"
            MODEL_NAME="$MODEL_VALUE" \
            EXPLAIN_METHOD="$EXPLAIN_VALUE" \
            SEED="$SEED_VALUE" \
            OUTPUT_ROOT="$OUTPUT_BASE/seed_$SEED_VALUE" \
            bash run_qd.sh
        done
    done
done
