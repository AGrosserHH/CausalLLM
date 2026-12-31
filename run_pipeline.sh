#!/usr/bin/env bash
# CausalFM end-to-end: sanity checks -> pretraining on synthetic SCMs -> benchmarks
set -euo pipefail

# 0. Look at what the prior generates (seconds)
python prior.py

# 1. Smoke test: tiny model, 300 steps. Both losses must go down, edge AUROC should rise above 0.5.
python train.py --preset smoke --steps 300 --out runs/smoke

# 2. Main run (~13M params, 100k steps). Prints datasets/s and ETA. Resume with --resume.
python train.py --preset base --out runs/base

# 3. Real-data benchmarks
python download_benchmarks.py
python evaluate.py synthetic --ckpt runs/base/final.pt
python evaluate.py ihdp      --ckpt runs/base/final.pt
python evaluate.py sachs     --ckpt runs/base/final.pt --pc

# 4. Your own data
# python predict.py --ckpt runs/base/final.pt --csv my_data.csv --treatment T --outcome Y
