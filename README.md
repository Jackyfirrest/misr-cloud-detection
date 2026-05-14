# MISR Cloud Detection Pipeline

This repository contains a public-facing version of a satellite cloud-detection project built on Multi-angle Imaging SpectroRadiometer (MISR) imagery. The goal is to classify Arctic pixels as cloud or not-cloud using multi-angle radiance measurements, handcrafted scattering features, and autoencoder-based spatial embeddings.

## Overview

Cloud detection over Arctic ice and snow is difficult because both clouds and surface ice can appear bright in standard imagery. This project uses MISR's multi-angle observations to exploit a more informative signal: clouds and snow/ice scatter light differently across viewing angles.

The pipeline combines:

- exploratory data analysis on labeled MISR pixels
- handcrafted angular and texture-based features
- patch-based autoencoder embeddings for local spatial context
- downstream classification with logistic regression, SVM, and ensemble models

## What The Pipeline Does

At a high level, the workflow is:

1. load raw MISR `.npz` image files
2. compute engineered features from radiance angles
3. train an autoencoder on image patches
4. extract latent embeddings for labeled pixels
5. assemble final feature tables
6. train and evaluate classical ML models on the resulting dataset

The default configuration uses:

- `patch_size = 9`
- `n_per_image = 5000` sampled patches per image for autoencoder training
- `embedding_size = 32`
- a temporal holdout image `O013490` for testing

The final feature tables include:

- original MISR radiance features: `DF`, `CF`, `BF`, `AF`, `AN`
- handcrafted features such as `SD`, `CORR`, and `NDAI_DF_AF`
- PCA-derived feature `PC1`
- 32 autoencoder embedding features `ae*`

## Repository Layout

- `code/`: reusable scripts, configs, and model implementations
- `code/configs/`: configuration files for training and feature generation
- `code/models/`: downstream modeling code for ensemble, logistic regression, and SVM models
- `code/utils/`: helper utilities
- `code/notebooks/`: notebook versions of core workflow stages
- `eda/`: exploratory analysis notebooks
- `feature_eng/`: feature engineering and autoencoder experiment notebooks
- `report/`: report source and selected exported figures

## Data Format

Raw `.npz` files are not included in this public repo.

Expected local layout:

```text
lab2/
  data/
    O012791.npz
    O013257.npz
    O013490.npz
    ...
```

Most scripts assume raw data is available at `../data` relative to files inside `code/`.

For labeled images, the project expects per-pixel arrays with columns:

```text
y, x, NDAI, SD, CORR, DF, CF, BF, AF, AN, label
```

Unlabeled arrays may omit the `label` column.

## Environment Setup

Create the conda environment with:

```bash
conda env create -f code/environment.yaml
conda activate misr-cloud-detection
```

If you prefer a different environment name, the shell scripts also support:

```bash
ENV_NAME=my-env bash code/run.sh
```

## Reproducing The Workflow

### 1. Train the autoencoder and build final feature tables

```bash
cd code
bash run.sh
```

This script runs:

- `run_autoencoder.py`
- `get_embedding.py`
- `feature_engineering_autoencoder.py`

Expected outputs:

- `results/checkpoints/ae_opt-best.ckpt`
- `results/stats/ae_opt_stats.npz`
- `results/stats/ae_opt_loss_history.csv`
- `results/autoencoder_opt.pt`
- `feature_eng_dataset/train_features_opt.csv`
- `feature_eng_dataset/test_features_opt.csv`
- per-image embedding files such as `*_ae_opt.csv`

### 2. Run logistic regression and SVM models

```bash
cd code
bash run_logreg_svm.sh
```

This consumes the generated feature tables and runs:

- `models/logreg_svm.py`
- `models/logreg_svm_stability.py`

### 3. Run the ensemble model

```bash
cd code
bash run_ensemble.sh
```

This runs:

- `models/ensemble.py`

### 4. Run the full pipeline

```bash
cd code
bash run_all_models.sh
```

By default, `run_all_models.sh` skips stage 1 if the feature tables already exist. You can override that behavior if needed.

## Core Files

If you want the fastest orientation through the repo, start with:

- `code/run.sh`: main end-to-end feature pipeline
- `code/run_autoencoder.py`: autoencoder training
- `code/get_embedding.py`: embedding extraction
- `code/feature_engineering_autoencoder.py`: final dataset assembly
- `code/models/ensemble.py`: tree-based modeling
- `code/models/logreg_svm.py`: linear and kernel baselines
- `code/data.py`: raw MISR patch construction and normalization

## Notes On Modeling Choices

- The project uses a temporal holdout split rather than a random pixel split, which better reflects deployment on future satellite overpasses.
- The autoencoder is trained on local spatial patches to capture texture and neighborhood information that scalar radiance features miss.
- The final tabular dataset is designed to support both classical interpretable baselines and stronger nonlinear ensemble models.

## Limitations

- Raw data is not distributed in this repository.
- Some notebooks are retained as research artifacts and may contain historical local or HPC execution output.
- The current public version prioritizes reproducible scripts over polished notebook presentation.

## Public Repo Notes

- raw data, generated datasets, checkpoints, and experiment logs are intentionally ignored
- private collaboration records are excluded from the public version
- some report assets remain from the original research workflow and may be further trimmed for a portfolio-focused release
