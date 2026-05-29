#!/bin/bash

# =========================
# Create folders
# =========================

mkdir -p part1_transfer_learning/data/raw
mkdir -p part1_transfer_learning/data/splits

mkdir -p part1_transfer_learning/checkpoints

mkdir -p part1_transfer_learning/outputs/plots
mkdir -p part1_transfer_learning/outputs/metrics

# =========================
# Create files
# =========================

touch part1_transfer_learning/create_splits.py
touch part1_transfer_learning/config.py
touch part1_transfer_learning/models.py
touch part1_transfer_learning/dataset.py
touch part1_transfer_learning/train.py
touch part1_transfer_learning/evaluate.py
touch part1_transfer_learning/experiments.py
touch part1_transfer_learning/requirements.txt

echo "Part 1 project structure created successfully."
