#!/bin/bash

set -e

echo "========================================"
echo "Running multimodal clinical ML experiments"
echo "========================================"

PROJECT_ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$PROJECT_ROOT"

# ----------------------------------------
# Config paths
# ----------------------------------------
IMAGE_CONFIG="configs/image_only.yaml"
TABULAR_CONFIG="configs/tabular_only.yaml"
MULTIMODAL_CONFIG="configs/multimodal.yaml"

# ----------------------------------------
# Image-only experiment
# ----------------------------------------
echo "Running image-only experiment..."
python -m src.cli train --config $IMAGE_CONFIG
python -m src.cli evaluate --config $IMAGE_CONFIG

# ----------------------------------------
# Tabular-only experiment
# ----------------------------------------
echo "Running tabular-only experiment..."
python -m src.cli train --config $TABULAR_CONFIG
python -m src.cli evaluate --config $TABULAR_CONFIG

# ----------------------------------------
# Multimodal experiment
# ----------------------------------------
echo "Running multimodal experiment..."
python -m src.cli train --config $MULTIMODAL_CONFIG
python -m src.cli evaluate --config $MULTIMODAL_CONFIG

echo "========================================"
echo "All experiments completed successfully."
echo "Results saved in reports/ directory."
