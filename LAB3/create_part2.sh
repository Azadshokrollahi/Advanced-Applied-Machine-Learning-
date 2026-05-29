#!/bin/bash

mkdir -p part2_lsgan/data

mkdir -p part2_lsgan/checkpoints

mkdir -p part2_lsgan/outputs/samples
mkdir -p part2_lsgan/outputs/plots
mkdir -p part2_lsgan/outputs/grids
mkdir -p part2_lsgan/outputs/fid

touch part2_lsgan/config.py
touch part2_lsgan/dataset.py
touch part2_lsgan/models.py
touch part2_lsgan/train.py
touch part2_lsgan/generate.py
touch part2_lsgan/evaluate_fid.py
touch part2_lsgan/requirements.txt
touch part2_lsgan/README.md

echo "Part 2 LSGAN project structure created successfully."
