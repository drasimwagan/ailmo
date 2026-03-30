#!/bin/bash
# ailmo — Unattended training launcher
#
# Usage:
#   ./train_full.sh                                  # defaults (TinyShakespeare, 5k steps)
#   ./train_full.sh --max-steps 50000                # longer training
#   ./train_full.sh --data-dir data/fineweb/         # use FineWeb-Edu data
#   ./train_full.sh --lr 1e-3 --batch-size 64        # custom hyperparams
#
# Auto-resumes from latest checkpoint. Ctrl+C saves and exits gracefully.
# All args are forwarded to train_full.py.

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

if [ ! -d ".venv" ]; then
    echo "Error: .venv not found. Run ./setup.sh first."
    exit 1
fi
source .venv/bin/activate

# Create results directory
mkdir -p results

# Prepare default data if no custom data-dir specified and no data exists
if [[ ! "$*" == *"--data-dir"* ]] && [ ! -f "data/train.bin" ]; then
    echo "Preparing default dataset (TinyShakespeare)..."
    python3 data.py
fi

echo ""
echo "============================================"
echo "  ailmo — Unattended Training"
echo "  Ctrl+C to save checkpoint and exit"
echo "  Re-run to auto-resume from checkpoint"
echo "============================================"
echo ""

# Run training, tee output to log file
python3 train_full.py "$@" 2>&1 | tee -a results/train.log
