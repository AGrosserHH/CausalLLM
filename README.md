# CausalFM

CausalFM is an experimental, prior-data fitted transformer for **causal discovery** and **treatment-effect estimation**. It is trained on synthetic structural causal models generated during training; benchmark data is only needed for evaluation.

## Setup

Use Python with PyTorch installed for your platform. For an NVIDIA RTX 50-series GPU, install a CUDA 12.8 build of PyTorch:

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

CPU training is supported but may be slow. The smoke preset is a small pipeline check:

```bash
python train.py --preset smoke --steps 300 --out runs/smoke
```

Train the default model and resume an interrupted run with:

```bash
python train.py --preset base --out runs/base
python train.py --preset base --out runs/base --resume
```

Training generates its own synthetic data. The default run is 100,000 steps; use `--steps` to change it. If GPU memory runs short, lower `--cell-budget` (for example, `--cell-budget 60000`) or enable `--grad-ckpt`.

## Evaluate

Download the IHDP and Sachs evaluation datasets, then run:

```bash
python download_benchmarks.py
python evaluate.py synthetic --ckpt runs/base/final.pt
python evaluate.py ihdp --ckpt runs/base/final.pt
python evaluate.py sachs --ckpt runs/base/final.pt --pc
```

The optional Sachs PC baseline requires `causal-learn`, included in `requirements.txt`.

## Use your data

Input CSV columns must be numeric; treatment must be coded `0`/`1`. By default, all numeric columns are used. Select columns explicitly when needed:

```bash
python predict.py --ckpt runs/base/final.pt --csv my_data.csv \
  --treatment treatment --outcome outcome --columns age,bmi,treatment,outcome
```

The command saves `results/edges.csv` with directed edge probabilities and `results/cate.csv` with per-row estimated treatment effects. Omit `--treatment` and `--outcome` to run discovery only. The model supports up to 30 columns.

## Important limitations

- Results depend on how well the synthetic training prior represents your data; treat real-world estimates as exploratory and validate them independently.
- For a total treatment effect, include only covariates measured before treatment. Including mediators changes the quantity being estimated.
- Observational discovery cannot generally identify edge direction without additional assumptions. Predicted edge probabilities are not guaranteed to form a DAG.
