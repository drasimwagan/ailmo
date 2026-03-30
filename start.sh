#!/bin/bash
# ailmo Training Dashboard launcher
# Usage: ./start.sh [--port PORT]

PORT=7860

while [[ $# -gt 0 ]]; do
    case $1 in
        --port) PORT="$2"; shift 2 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

# Activate venv
if [ ! -d ".venv" ]; then
    echo "Error: .venv not found. Run setup.sh first."
    exit 1
fi
source .venv/bin/activate

# Prepare data if needed
if [ ! -f "data/train.bin" ]; then
    echo "Preparing dataset..."
    python3 data.py
fi

echo ""
echo "============================================"
echo "  ailmo Training Dashboard"
echo "  http://localhost:$PORT"
echo "============================================"
echo ""

python3 -c "
import sys
sys.argv = ['dashboard', '--port', '$PORT']
from dashboard import build_ui
demo = build_ui()
demo.launch(server_name='0.0.0.0', server_port=$PORT, share=False)
"
