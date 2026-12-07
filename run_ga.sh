#!/usr/bin/env bash
set -euo pipefail

# ============================================================
# GA BASELINES ONLY (batch mode)
# Edit these values, then run: bash run_ga.sh
# Results: OUTPUT_ROOT/<model>/<explain_method>/<class>/<image>/ga_lambda_*/
# ============================================================

PYTHON_BIN="${PYTHON_BIN:-python}"

MODEL_NAME="${MODEL_NAME:-resnet18}"
SELECTION_FILE="${SELECTION_FILE:-}"      # Example: model_evaluation_results/resnet18_selection.json
NUM_SAMPLE="${NUM_SAMPLE:-100}"           # Empty means run every entry: NUM_SAMPLE=""
REPLACE_FROM_ROOT="${REPLACE_FROM_ROOT:-/datastore/elo/quanphm/dataset/ImageNet1K/val/}"
IMAGENET_VAL_ROOT="${IMAGENET_VAL_ROOT:-/datastore/quanphm/datasets/ImageNet/val}"

OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/qd_comparison}"
EXPLAIN_METHOD="${EXPLAIN_METHOD:-simple_gradient}"
LABEL="${LABEL:-}"               # Empty uses the model's clean top-1 label.
DEVICE="${DEVICE:-cuda}"
SEED="${SEED:-0}"

POP_SIZE="${POP_SIZE:-50}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-50}"
ITERATIONS="${ITERATIONS:-200}"
EPS="${EPS:-100}"
P_SIZE="${P_SIZE:-1.0}"
PC="${PC:-0.4}"
PM="${PM:-0.1}"
ZERO_PROBABILITY="${ZERO_PROBABILITY:-0.3}"

# One independent GA run per lambda.
# Objective = lambda * jaccard_similarity + (1 - lambda) * (1 - confidence)
GA_LAMBDAS="${GA_LAMBDAS:-1.0}"
QD_GRID="${QD_GRID:-10,10}"        # Used only for binning GA results onto the elite map.

REPLACE_EXISTING="${REPLACE_EXISTING:-false}"
VERBOSE="${VERBOSE:-false}"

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
