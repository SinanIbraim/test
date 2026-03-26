#!/bin/bash

# This script finds the most recently trained model and runs an evaluation on it.
# It accepts an optional first argument for the timeout in seconds.
# All other arguments are passed directly to the evaluation script.

# Use the first argument as timeout, or default to 30.0 seconds if not provided.
TIMEOUT=${1:-30.0}
# Shift away the first argument, so $@ contains the rest.
shift

echo "🔍 Finding the latest trained model..."

# Find all model.pt files, sort them by modification time (newest first), and get the top one.
LATEST_MODEL=$(find run/map_runs -name "model.pt" -print0 | xargs -0 ls -t | head -n 1)

if [ -z "$LATEST_MODEL" ]; then
    echo "❌ No model.pt file found in run/map_runs."
    exit 1
fi

echo "✅ Found latest model: $LATEST_MODEL"
echo "🚀 Starting evaluation with a ${TIMEOUT}-second timeout and a 15x15 grid..."
echo "Extra args: $@"

# Run the evaluation script with the found model path and the specified timeout.
# Setting grid to 15x15.
uv run -- python run/eval_td3_batch.py \
    --model-path "$LATEST_MODEL" \
    --timeout "$TIMEOUT" \
    --grid-nx 15 \
    --grid-ny 15 \
    "$@"

echo "🎉 Evaluation finished."
