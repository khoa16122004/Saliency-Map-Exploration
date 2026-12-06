#!/usr/bin/env bash
set -euo pipefail

# ============================================================
# CONFIGURATION
# Edit these values, then run: bash run_experiment.sh
# ============================================================

# "sample" runs one or more explicit images.
# "batch" uses a *_selection.json file or --model-name.
MODE="sample"
PYTHON_BIN="python"

MODEL="resnet18"
DEVICE="cuda"          # cpu | cuda
SEED=0

# Sample mode. Add more space-separated paths for a few-sample comparison.
IMAGES=("pytorch-grad-cam/examples/cat.jpg")

# Batch mode.
MODEL_NAME="resnet18"
SELECTION_FILE=""      # Example: model_evaluation_results/resnet18_selection.json
NUM_SAMPLE=10          # Empty means run every entry: NUM_SAMPLE=""
IMAGENET_VAL_ROOT="/datastore/quanphm/datasets/ImageNet/val"
REPLACE_FROM_ROOT="/datastore/elo/quanphm/dataset/ImageNet1K/val"

OUTPUT_ROOT="outputs/qd_comparison"
EXPLAIN_METHOD="simple_gradient"
LABEL=""               # Empty uses the model's clean top-1 label.

# Search parameters.
POP_SIZE=20
EVAL_BATCH_SIZE=8      # Candidates inferred together; lower this if CUDA OOM.
ITERATIONS=50
EPS=50                 # Number of selected pixels.
P_SIZE=1.0
PC=0.4
PM=0.1
ZERO_PROBABILITY=0.3

# GA baselines: one run per lambda.
# Objective = lambda * jaccard_similarity + (1 - lambda) * (1 - confidence)
GA_LAMBDAS="0.0,0.5,1.0"

# MAP-Elites descriptors are faithfulness x target-class confidence.
QD_GRID="10,10"
FAITHFULNESS_FRACTIONS="0.2,0.4,0.6,0.8,1.0"  # 5 masked images/candidate.
SKIP_QD=false
REPLACE_EXISTING=false
VERBOSE=true           # Print per-candidate scores every generation.

# ============================================================
# SCRIPT
# ============================================================

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

common_args=(
  "--model" "$MODEL"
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
  "--faithfulness-fractions" "$FAITHFULNESS_FRACTIONS"
  "--device" "$DEVICE"
  "--seed" "$SEED"
)

if [[ -n "$LABEL" ]]; then
  common_args+=("--label" "$LABEL")
fi
if [[ "$SKIP_QD" == true ]]; then
  common_args+=("--skip-qd")
fi
if [[ "$VERBOSE" == true ]]; then
  common_args+=("--verbose")
fi

case "$MODE" in
  sample)
    if (( ${#IMAGES[@]} == 0 )); then
      echo "IMAGES must contain at least one path in sample mode." >&2
      exit 2
    fi
    for image in "${IMAGES[@]}"; do
      if [[ ! -f "$image" ]]; then
        echo "Image not found: $image" >&2
        exit 2
      fi
    done
    "$PYTHON_BIN" run_sample.py \
      --image "${IMAGES[@]}" \
      --output-root "$OUTPUT_ROOT" \
      "${common_args[@]}"
    ;;
  batch)
    batch_args=(
      "--model-name" "$MODEL_NAME"
      "--imagenet-val-root" "$IMAGENET_VAL_ROOT"
      "--replace-from-root" "$REPLACE_FROM_ROOT"
      "--output-root" "$OUTPUT_ROOT"
    )
    if [[ -n "$SELECTION_FILE" ]]; then
      batch_args+=("--selection-file" "$SELECTION_FILE")
    fi
    if [[ -n "$NUM_SAMPLE" ]]; then
      batch_args+=("--num-sample" "$NUM_SAMPLE")
    fi
    if [[ "$REPLACE_EXISTING" == true ]]; then
      batch_args+=("--replace")
    fi
    # Batch runner names this option --model-name rather than --model.
    batch_common=(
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
      "--faithfulness-fractions" "$FAITHFULNESS_FRACTIONS"
      "--device" "$DEVICE"
      "--seed" "$SEED"
    )
    if [[ -n "$LABEL" ]]; then
      batch_common+=("--label" "$LABEL")
    fi
    if [[ "$SKIP_QD" == true ]]; then
      batch_common+=("--skip-qd")
    fi
    if [[ "$VERBOSE" == true ]]; then
      batch_common+=("--verbose")
    fi
    "$PYTHON_BIN" run_batch.py "${batch_args[@]}" "${batch_common[@]}"
    ;;
  *)
    echo "Unsupported MODE: $MODE (use sample or batch)." >&2
    exit 2
    ;;
esac
