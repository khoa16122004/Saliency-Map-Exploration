#!/usr/bin/env bash
set -euo pipefail

# ============================================================
# GA BASELINES ONLY (batch mode)
# Edit these values, then run: bash run_ga.sh
# Results: OUTPUT_ROOT/<model>/<explain_method>/<class>/<image>/ga_lambda_*/
# ============================================================

PYTHON_BIN="python"

MODEL_NAME="resnet18"
SELECTION_FILE=""      # Example: model_evaluation_results/resnet18_selection.json
NUM_SAMPLE=10          # Empty means run every entry: NUM_SAMPLE=""
REPLACE_FROM_ROOT="/datastore/elo/quanphm/dataset/ImageNet1K/val/"
IMAGENET_VAL_ROOT="/Data/khoatn/Adversarial-Robustness-Grad-Eclip/imagenetval_1k"

OUTPUT_ROOT="outputs/qd_comparison"
EXPLAIN_METHOD="simple_gradient"
LABEL=""               # Empty uses the model's clean top-1 label.
DEVICE="cuda"
SEED=0

POP_SIZE=50
EVAL_BATCH_SIZE=50
ITERATIONS=200
EPS=100
P_SIZE=1.0
PC=0.4
PM=0.1
ZERO_PROBABILITY=0.3

# One independent GA run per lambda.
# Objective = lambda * jaccard_similarity + (1 - lambda) * (1 - confidence)
GA_LAMBDAS="1.0,0.5,0.0"
QD_GRID="10,10"        # Used only for binning GA results onto the elite map.

REPLACE_EXISTING=false
VERBOSE=false

# ============================================================
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

args=(
  "--model-name" "$MODEL_NAME"
  "--imagenet-val-root" "$IMAGENET_VAL_ROOT"
  "--replace-from-root" "$REPLACE_FROM_ROOT"
  "--output-root" "$OUTPUT_ROOT"
  "--explain-method" "$EXPLAIN_METHOD"
  "--pop-size" "$POP_SIZE"
  "--eval-batch-size" "$EVAL_BATCH_SIZE"
  "--iterations" "$ITERATIONS"
  "--eps" "$EPS"
  "--p-size" "$P_SIZE"
  "--pc" "$PC"
  "--pm" "$PM"
  "--zero-probability" "$ZERO_PROBABILITY"
  "--ga-lambdas" "$GA_LAMBDAS"
  "--qd-grid" "$QD_GRID"
  "--device" "$DEVICE"
  "--seed" "$SEED"
  "--skip-qd"
)
if [[ -n "$SELECTION_FILE" ]]; then args+=("--selection-file" "$SELECTION_FILE"); fi
if [[ -n "$NUM_SAMPLE" ]]; then args+=("--num-sample" "$NUM_SAMPLE"); fi
if [[ -n "$LABEL" ]]; then args+=("--label" "$LABEL"); fi
if [[ "$REPLACE_EXISTING" == true ]]; then args+=("--replace"); fi
if [[ "$VERBOSE" == true ]]; then args+=("--verbose"); fi

"$PYTHON_BIN" run_batch.py "${args[@]}"
