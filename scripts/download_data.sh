#!/bin/bash

set -e

echo "========================================"
echo "Downloading and preparing medical dataset"
echo "========================================"

# Project root (run script from anywhere)
PROJECT_ROOT=$(cd "$(dirname "$0")/.." && pwd)
DATA_DIR="$PROJECT_ROOT/data"
RAW_DIR="$DATA_DIR/raw"
PROCESSED_DIR="$DATA_DIR/processed"

mkdir -p "$RAW_DIR"
mkdir -p "$PROCESSED_DIR"

# ----------------------------------------
# Kaggle dataset configuration
# ----------------------------------------
# Example: NIH Chest X-ray dataset
DATASET_NAME="nih-chest-xrays"
KAGGLE_DATASET="nih-chest-xrays/data"

echo "Downloading dataset from Kaggle..."
cd "$RAW_DIR"

kaggle datasets download -d $KAGGLE_DATASET -p "$RAW_DIR"

echo "Extracting dataset..."
unzip -q *.zip -d "$RAW_DIR"
rm *.zip

echo "Dataset downloaded and extracted successfully."

echo "Raw data directory:"
echo "$RAW_DIR"

echo "========================================"
echo "Done."
