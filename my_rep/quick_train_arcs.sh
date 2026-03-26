#!/bin/bash

# This script runs a quick training session for TD3 with arcs,
# using a smaller number of steps and repeats for faster testing.

echo "🚀 Starting quick training for TD3 with Arcs..."

uv run -- python run/train_td3_arcs.py \
    --save-model \
    --env-id "UnderwaterDrone-v0" \
    --learning-starts 1000 \
    --max-episode-steps 1000 \
    --ro 5.0 \
    --arc-repeats 5 \
    --full-cycle-repeats 2 \
    --eval-every 50000 \
    --no-with-circle-obstacle

echo "✅ Quick training finished."
