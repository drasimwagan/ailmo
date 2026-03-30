#!/bin/bash
# ailmo — Evaluation launcher
#
# Usage:
#   ./evaluate.sh                                             # latest checkpoint, default tasks
#   ./evaluate.sh --checkpoint checkpoints/step_5000.pt       # specific checkpoint
#   ./evaluate.sh --tasks hellaswag,arc_easy,lambada_openai   # custom tasks
#   ./evaluate.sh --batch-size 32 --num-fewshot 5             # custom settings
#
# All args are forwarded to evaluate.py.

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

if [ ! -d ".venv" ]; then
    echo "Error: .venv not found. Run ./setup.sh first."
    exit 1
fi
source .venv/bin/activate

# If no --checkpoint specified, find the latest one
if [[ ! "$*" == *"--checkpoint"* ]]; then
    CKPT_DIR="checkpoints"
    if [ ! -d "$CKPT_DIR" ]; then
        echo "Error: No checkpoints directory found. Train a model first."
        exit 1
    fi

    # Find latest checkpoint (prefer final.pt, then highest step)
    if [ -f "$CKPT_DIR/final.pt" ]; then
        LATEST="$CKPT_DIR/final.pt"
    else
        LATEST=$(ls -1 "$CKPT_DIR"/step_*.pt 2>/dev/null | sort -t_ -k2 -n | tail -1)
    fi

    if [ -z "$LATEST" ]; then
        echo "Error: No checkpoints found in $CKPT_DIR/. Train a model first."
        exit 1
    fi

    echo "Using latest checkpoint: $LATEST"
    EXTRA_ARGS="--checkpoint $LATEST"
else
    EXTRA_ARGS=""
fi

echo ""
echo "============================================"
echo "  ailmo — Model Evaluation"
echo "============================================"
echo ""

python3 evaluate.py $EXTRA_ARGS "$@"
