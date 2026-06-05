# Hyperspectral Crop Stress Classification Platform

Deep learning pipeline for hyperspectral crop stress analysis with spectral-spatial preprocessing, augmentation, benchmark-style evaluation, ablation tracking, visualization, and explainability outputs.

## Comparable GitHub Projects

- KGPML/Hyperspectral: hyperspectral land-cover classification using neural networks.
- hyperspectral image classification repositories built around Indian Pines, Pavia, and Salinas benchmark datasets.

This repository is an original portfolio implementation inspired by that project category.

## Features

- Spectral normalization, PCA-style band compression, and spatial patch extraction.
- Synthetic hyperspectral cube fallback for local demos.
- Baseline spectral MLP and spectral-spatial CNN-style feature pipeline.
- Augmentation hooks for spectral jitter and spatial flips.
- Evaluation report with accuracy, macro F1, confusion matrix, and ablation notes.
- Explainability-ready saliency placeholders for band importance and stress maps.

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m src.pipeline --config configs/default.yaml
```

Outputs are written to `reports/`.

## Structure

```text
configs/        experiment settings
data/sample/    optional small data inputs
notebooks/      analysis notebooks
reports/        generated metrics and visual summaries
src/            preprocessing, modeling, evaluation pipeline
tests/          smoke tests
```

## Dataset Notes

For a real benchmark run, connect Indian Pines, Pavia University, Salinas, or crop stress field data in `data/`. The demo uses synthetic spectral cubes so the pipeline remains runnable.

