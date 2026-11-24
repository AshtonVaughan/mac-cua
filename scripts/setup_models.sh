#!/bin/bash
# Download OmniParser/SigLIP2 weights and build CoreML models into models/.
# The daemon runs without them (AX+OCR only), but icon detection/classification
# and custom icon teaching need these .mlmodelc bundles.
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PYTHON:-python3}"
VENV=".venv-models"

if ! "$PY" -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)"; then
    PY="$(command -v python3.12 || command -v python3.11 || command -v python3.10 || true)"
    [ -n "$PY" ] || { echo "setup_models: need Python >= 3.10"; exit 1; }
fi

if [ ! -x "$VENV/bin/python" ]; then
    "$PY" -m venv "$VENV"
fi
VPY="$VENV/bin/python"

"$VPY" -m pip install --quiet --upgrade pip
"$VPY" -m pip install --quiet \
    "torch>=2.6" "coremltools>=9" "transformers>=4.49" \
    "ultralytics>=8.3" "huggingface_hub" "numpy" "safetensors"

"$VPY" models/export_detector.py --out-dir models
"$VPY" models/export_siglip.py --out-dir models

echo "==> Models ready:"
ls -1 models/*.mlmodelc | sed 's/^/    /'
