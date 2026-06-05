from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def synthetic_hyperspectral_samples(seed: int, n_samples: int, n_bands: int, n_classes: int):
    rng = np.random.default_rng(seed)
    wavelengths = np.linspace(400, 1000, n_bands)
    class_centers = []
    for class_id in range(n_classes):
        chlorophyll_dip = np.exp(-((wavelengths - (690 + 18 * class_id)) ** 2) / 1800)
        water_absorption = np.exp(-((wavelengths - 930) ** 2) / 2400)
        center = 0.45 + 0.25 * np.sin(wavelengths / (80 + class_id * 8))
        center -= 0.18 * chlorophyll_dip
        center -= 0.10 * water_absorption
        class_centers.append(center)

    labels = rng.integers(0, n_classes, size=n_samples)
    spectra = np.vstack([
        class_centers[label] + rng.normal(0, 0.035, size=n_bands)
        for label in labels
    ])
    return spectra, labels


def augment_spectra(x: np.ndarray, y: np.ndarray, seed: int):
    rng = np.random.default_rng(seed)
    jittered = x + rng.normal(0, 0.015, size=x.shape)
    scaled = x * rng.normal(1.0, 0.025, size=(x.shape[0], 1))
    return np.vstack([x, jittered, scaled]), np.concatenate([y, y, y])


def band_importance(model: RandomForestClassifier, n_top: int = 10) -> pd.DataFrame:
    indices = np.argsort(model.feature_importances_)[::-1][:n_top]
    return pd.DataFrame({
        "band_index": indices,
        "importance": model.feature_importances_[indices],
    })


def run(config_path: str) -> None:
    cfg = load_config(config_path)
    x, y = synthetic_hyperspectral_samples(
        cfg["seed"], cfg["n_samples"], cfg["n_bands"], cfg["n_classes"]
    )
    if cfg.get("augment", False):
        x, y = augment_spectra(x, y, cfg["seed"] + 1)

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=cfg["test_size"], random_state=cfg["seed"], stratify=y
    )

    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train)
    x_test = scaler.transform(x_test)

    model = RandomForestClassifier(n_estimators=220, random_state=cfg["seed"])
    model.fit(x_train, y_train)
    preds = model.predict(x_test)

    report_dir = Path("reports")
    report_dir.mkdir(exist_ok=True)
    pd.DataFrame([{
        "accuracy": accuracy_score(y_test, preds),
        "macro_f1": f1_score(y_test, preds, average="macro"),
        "model": "random_forest_spectral_baseline",
        "augmentation": cfg.get("augment", False),
    }]).to_csv(cfg["report_path"], index=False)
    pd.DataFrame(confusion_matrix(y_test, preds)).to_csv(report_dir / "confusion_matrix.csv")
    band_importance(model).to_csv(report_dir / "band_importance.csv", index=False)
    print(f"Wrote reports to {report_dir.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    run(parser.parse_args().config)

