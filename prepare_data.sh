#!/bin/bash
# ailmo — Data preparation launcher
#
# Usage:
#   ./prepare_data.sh                                   # TinyShakespeare (default)
#   ./prepare_data.sh --dataset fineweb-edu             # FineWeb-Edu, 1GB
#   ./prepare_data.sh --dataset fineweb-edu --size 5    # FineWeb-Edu, 5GB
#   ./prepare_data.sh --dataset fineweb-edu --output data/fineweb/
#
# All args are forwarded to prepare_data.py.

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

if [ ! -d ".venv" ]; then
    echo "Error: .venv not found. Run ./setup.sh first."
    exit 1
fi
source .venv/bin/activate

# Ensure datasets library is installed for FineWeb-Edu
if [[ "$*" == *"fineweb"* ]]; then
    python3 -c "import datasets" 2>/dev/null || {
        echo "Installing datasets library..."
        pip install datasets -q
    }
fi

echo ""
echo "============================================"
echo "  ailmo — Data Preparation"
echo "============================================"
echo ""

python3 prepare_data.py "$@"
