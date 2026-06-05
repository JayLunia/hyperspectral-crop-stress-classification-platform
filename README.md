# Hyperspectral Crop Stress Classification Platform

## Project Overview

I built this project as a deep learning and machine learning pipeline for hyperspectral crop stress classification. The goal was to show how spectral data from plants can be processed, modeled, evaluated, and explained in a way that is useful for agriculture, remote sensing, and research-driven AI applications.

Hyperspectral data contains many wavelength bands, so the project focuses on both spectral patterns and spatial-style analysis workflows. The current version includes a runnable synthetic-data demo, but the structure is designed so real benchmark datasets such as Indian Pines, Pavia University, Salinas, or crop stress field data can be connected later.

## Motivation

My motivation for this project was to explore how AI can support early crop stress detection before visible damage becomes obvious. In agriculture, early stress signals can help with irrigation decisions, disease monitoring, nutrient management, and yield protection. I wanted to build a project that connects machine learning with a practical real-world problem instead of only training a generic classifier.

## What This Project Does

- Generates a synthetic hyperspectral dataset for local testing.
- Applies spectral normalization and augmentation.
- Trains a spectral classification baseline.
- Evaluates the model using accuracy, macro F1, and a confusion matrix.
- Produces band-importance outputs to support explainability.
- Saves benchmark-style reports in `reports/`.

## What I Did Differently

The main thing I added was a complete project workflow instead of only a model script. I designed the repository around experiment configuration, preprocessing, augmentation, evaluation, and explainability outputs. This makes the project easier to extend into ablation studies and benchmark comparisons.

I also made the demo runnable without large external datasets by using a synthetic hyperspectral generator. That allows the full pipeline to be tested first, then replaced with real hyperspectral cubes later.

## Most Challenging Part

The most challenging part was representing hyperspectral behavior in a small runnable project. Real hyperspectral datasets are large and have many sensor-specific details. I had to design the pipeline so it still demonstrates the important machine learning steps while staying lightweight enough to run locally.

## Tech Stack

- Python
- NumPy
- Pandas
- scikit-learn
- PyYAML
- Matplotlib

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m src.pipeline --config configs/default.yaml
```

## Project Structure

```text
configs/        experiment settings
data/sample/    optional sample inputs
notebooks/      analysis notebooks
reports/        generated metrics and visual summaries
src/            preprocessing, modeling, and evaluation pipeline
tests/          smoke tests
```

## Future Improvements

- Add real hyperspectral benchmark datasets.
- Add spectral-spatial CNN or transformer models.
- Add Grad-CAM-style stress map visualization.
- Add ablation studies for augmentation and band selection.
- Build a Streamlit dashboard for crop stress inspection.

