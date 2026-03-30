#!/bin/bash
# ailmo environment setup
# Run once: ./setup.sh

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

echo "=== ailmo Setup ==="

# Create venv
if [ ! -d ".venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv .venv
fi
source .venv/bin/activate

echo "Upgrading pip..."
pip install --upgrade pip setuptools wheel -q

echo "Installing PyTorch (CUDA 13.0)..."
pip install torch --index-url https://download.pytorch.org/whl/cu130 -q

echo "Installing dependencies..."
pip install tiktoken numpy gradio pandas datasets -q

echo "Installing evaluation framework..."
pip install lm-eval -q

echo "Verifying GPU..."
python3 -c "
import torch
assert torch.cuda.is_available(), 'CUDA not available!'
print(f'  PyTorch {torch.__version__}')
print(f'  GPU: {torch.cuda.get_device_name(0)}')
print(f'  Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.0f} GB')
print(f'  bf16: {torch.cuda.is_bf16_supported()}')
"

echo "Preparing dataset..."
python3 data.py

echo ""
echo "=== Setup complete! ==="
echo ""
echo "Quick start:"
echo "  ./start.sh                 # Launch Gradio dashboard"
echo "  ./train_full.sh            # Unattended training"
echo "  ./evaluate.sh              # Run benchmarks"
echo "  ./prepare_data.sh --dataset fineweb-edu  # Download real data"
