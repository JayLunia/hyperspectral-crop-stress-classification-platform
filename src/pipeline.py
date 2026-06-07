from __future__ import annotations

import argparse
import json
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


CLASS_NAMES = {
    0: "healthy",
    1: "water_stress",
    2: "nitrogen_stress",
    3: "disease_stress",
}


@dataclass(frozen=True)
class ModelResult:
    model: str
    accuracy: float
    macro_f1: float
    precision_macro: float
    recall_macro: float
    augmentation: bool
    spectral_spatial_features: bool


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def stress_center(wavelengths: np.ndarray, class_id: int) -> np.ndarray:
    red_edge = 1 / (1 + np.exp(-(wavelengths - 705) / 18))
    chlorophyll_absorption = np.exp(-((wavelengths - 680) ** 2) / 900)
    water_absorption = np.exp(-((wavelengths - 940) ** 2) / 1400)
    nitrogen_region = np.exp(-((wavelengths - 550) ** 2) / 2200)
    disease_region = np.exp(-((wavelengths - 760) ** 2) / 1800)
    base = 0.18 + 0.44 * red_edge - 0.16 * chlorophyll_absorption - 0.10 * water_absorption
    if class_id == 1:
        base -= 0.12 * water_absorption
        base += 0.04 * red_edge
    elif class_id == 2:
        base -= 0.10 * nitrogen_region
        base -= 0.06 * chlorophyll_absorption
    elif class_id == 3:
        base -= 0.09 * disease_region
        base += 0.05 * np.sin(wavelengths / 34)
    return np.clip(base, 0.01, 0.95)


def make_field_cube(seed: int, height: int, width: int, n_bands: int, label_noise: float = 0.06) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    wavelengths = np.linspace(400, 1000, n_bands)
    yy, xx = np.mgrid[0:height, 0:width]
    labels = np.zeros((height, width), dtype=int)
    labels[((xx - width * 0.70) ** 2) / (width * 0.18) ** 2 + ((yy - height * 0.36) ** 2) / (height * 0.20) ** 2 < 1] = 1
    labels[((xx - width * 0.30) ** 2) / (width * 0.22) ** 2 + ((yy - height * 0.68) ** 2) / (height * 0.16) ** 2 < 1] = 2
    labels[((xx - width * 0.55) ** 2) / (width * 0.15) ** 2 + ((yy - height * 0.78) ** 2) / (height * 0.13) ** 2 < 1] = 3
    noisy_pixels = rng.random(size=labels.shape) < label_noise
    labels[noisy_pixels] = rng.integers(0, len(CLASS_NAMES), size=int(noisy_pixels.sum()))
    row_gradient = (yy / max(height - 1, 1))[..., None] * 0.025
    col_gradient = (xx / max(width - 1, 1))[..., None] * 0.015
    cube = np.zeros((height, width, n_bands), dtype=float)
    for class_id in CLASS_NAMES:
        mask = labels == class_id
        spectra = stress_center(wavelengths, class_id)
        stress_strength = rng.normal(1.0, 0.16, size=(mask.sum(), 1))
        soil_background = rng.normal(0, 0.026, size=(mask.sum(), 1))
        noise = rng.normal(0, 0.052 + class_id * 0.004, size=(mask.sum(), n_bands))
        cube[mask] = 0.70 * spectra + 0.30 * stress_strength * spectra + noise + soil_background + row_gradient[mask] - col_gradient[mask]
    return np.clip(cube, 0.0, 1.0), labels, wavelengths


def spectral_indices(cube: np.ndarray, wavelengths: np.ndarray) -> np.ndarray:
    def band_at(target: float) -> np.ndarray:
        return cube[..., int(np.argmin(np.abs(wavelengths - target)))]

    red = band_at(680)
    green = band_at(550)
    nir = band_at(850)
    water = band_at(940)
    ndvi = (nir - red) / (nir + red + 1e-9)
    pri = (green - red) / (green + red + 1e-9)
    water_index = (nir - water) / (nir + water + 1e-9)
    return np.stack([ndvi, pri, water_index], axis=-1)


def spatial_context_features(cube: np.ndarray) -> np.ndarray:
    padded = np.pad(cube, ((1, 1), (1, 1), (0, 0)), mode="edge")
    neighbors = [
        padded[0:-2, 1:-1],
        padded[2:, 1:-1],
        padded[1:-1, 0:-2],
        padded[1:-1, 2:],
    ]
    return np.mean(neighbors, axis=0) - cube


def build_feature_table(cube: np.ndarray, labels: np.ndarray, wavelengths: np.ndarray, include_spatial: bool) -> tuple[pd.DataFrame, pd.Series]:
    height, width, n_bands = cube.shape
    band_features = cube.reshape(height * width, n_bands)
    columns = [f"band_{int(round(wave))}nm" for wave in wavelengths]
    extra = spectral_indices(cube, wavelengths).reshape(height * width, 3)
    feature_blocks = [band_features, extra]
    feature_columns = [*columns, "ndvi", "pri", "water_stress_index"]
    if include_spatial:
        spatial = spatial_context_features(cube).reshape(height * width, n_bands)
        feature_blocks.append(spatial)
        feature_columns.extend([f"spatial_delta_{int(round(wave))}nm" for wave in wavelengths])
    x = pd.DataFrame(np.hstack(feature_blocks), columns=feature_columns)
    y = pd.Series(labels.reshape(-1), name="stress_class")
    return x, y


def augment_spectra(x: pd.DataFrame, y: pd.Series, seed: int, multiplier: int) -> tuple[pd.DataFrame, pd.Series]:
    if multiplier <= 1:
        return x, y
    rng = np.random.default_rng(seed)
    augmented = [x]
    labels = [y]
    for _ in range(multiplier - 1):
        jitter = rng.normal(0, 0.012, size=x.shape)
        scale = rng.normal(1.0, 0.018, size=(x.shape[0], 1))
        augmented.append(pd.DataFrame(x.to_numpy() * scale + jitter, columns=x.columns))
        labels.append(y.copy())
    return pd.concat(augmented, ignore_index=True), pd.concat(labels, ignore_index=True)


def candidate_models(seed: int) -> dict[str, Pipeline]:
    return {
        "random_forest": Pipeline([
            ("scaler", StandardScaler()),
            ("model", RandomForestClassifier(n_estimators=260, min_samples_leaf=2, random_state=seed, n_jobs=-1)),
        ]),
        "extra_trees": Pipeline([
            ("scaler", StandardScaler()),
            ("model", ExtraTreesClassifier(n_estimators=320, min_samples_leaf=2, random_state=seed, n_jobs=-1)),
        ]),
        "rbf_svm": Pipeline([
            ("scaler", StandardScaler()),
            ("model", SVC(C=8.0, gamma="scale", probability=True, random_state=seed)),
        ]),
        "mlp_spectral": Pipeline([
            ("scaler", StandardScaler()),
            ("model", MLPClassifier(hidden_layer_sizes=(96, 32), alpha=0.0008, max_iter=450, random_state=seed)),
        ]),
    }


def evaluate_models(
    x_train: pd.DataFrame,
    x_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    seed: int,
    augmentation: bool,
    spatial: bool,
) -> tuple[pd.DataFrame, dict[str, Pipeline], np.ndarray]:
    results = []
    fitted = {}
    predictions = {}
    for name, model in candidate_models(seed).items():
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=RuntimeWarning)
            model.fit(x_train, y_train)
            preds = model.predict(x_test)
        fitted[name] = model
        predictions[name] = preds
        results.append(ModelResult(
            model=name,
            accuracy=float(accuracy_score(y_test, preds)),
            macro_f1=float(f1_score(y_test, preds, average="macro")),
            precision_macro=float(precision_score(y_test, preds, average="macro", zero_division=0)),
            recall_macro=float(recall_score(y_test, preds, average="macro", zero_division=0)),
            augmentation=augmentation,
            spectral_spatial_features=spatial,
        ).__dict__)
    metrics = pd.DataFrame(results).sort_values("macro_f1", ascending=False)
    best_predictions = predictions[str(metrics.iloc[0]["model"])]
    return metrics, fitted, best_predictions


def band_importance(model: Pipeline, x_test: pd.DataFrame, y_test: pd.Series, seed: int, top_n: int) -> pd.DataFrame:
    estimator = model.named_steps["model"]
    if hasattr(estimator, "feature_importances_"):
        values = estimator.feature_importances_
        importance = pd.DataFrame({"feature": x_test.columns, "importance": values})
    else:
        result = permutation_importance(model, x_test, y_test, n_repeats=4, random_state=seed, n_jobs=-1)
        importance = pd.DataFrame({"feature": x_test.columns, "importance": result.importances_mean})
    importance["wavelength_nm"] = importance["feature"].str.extract(r"(\d+)nm").astype(float)
    return importance.sort_values("importance", ascending=False).head(top_n).reset_index(drop=True)


def spectral_signature_report(cube: np.ndarray, labels: np.ndarray, wavelengths: np.ndarray) -> pd.DataFrame:
    rows = []
    for class_id, name in CLASS_NAMES.items():
        mean_signature = cube[labels == class_id].mean(axis=0)
        for wavelength, reflectance in zip(wavelengths, mean_signature):
            rows.append({"class_id": class_id, "class_name": name, "wavelength_nm": wavelength, "mean_reflectance": reflectance})
    return pd.DataFrame(rows)


def stress_map_summary(labels: np.ndarray, predictions: np.ndarray, test_indices: np.ndarray, height: int, width: int) -> pd.DataFrame:
    pred_map = np.full(height * width, -1, dtype=int)
    pred_map[test_indices] = predictions
    pred_map = pred_map.reshape(height, width)
    rows = []
    for class_id, name in CLASS_NAMES.items():
        mask = pred_map == class_id
        rows.append({
            "class_id": class_id,
            "class_name": name,
            "test_pixels_predicted": int(mask.sum()),
            "field_share_predicted": float(mask.sum() / pred_map.size),
            "true_field_share": float((labels == class_id).mean()),
        })
    return pd.DataFrame(rows)


def pca_projection(cube: np.ndarray, labels: np.ndarray) -> pd.DataFrame:
    height, width, bands = cube.shape
    coords_y, coords_x = np.mgrid[0:height, 0:width]
    pca = PCA(n_components=3, random_state=0)
    flattened = StandardScaler().fit_transform(cube.reshape(-1, bands))
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        projected = pca.fit_transform(flattened)
    return pd.DataFrame({
        "x": coords_x.reshape(-1),
        "y": coords_y.reshape(-1),
        "pc1": projected[:, 0],
        "pc2": projected[:, 1],
        "pc3": projected[:, 2],
        "class_id": labels.reshape(-1),
        "class_name": [CLASS_NAMES[int(item)] for item in labels.reshape(-1)],
    })


def write_markdown_report(report_dir: Path, metrics: pd.DataFrame, ablation: pd.DataFrame, importance: pd.DataFrame) -> None:
    lines = [
        "# Hyperspectral Crop Stress Classification Report",
        "",
        f"Best model: `{metrics.iloc[0]['model']}`",
        f"Best macro F1: `{metrics.iloc[0]['macro_f1']:.3f}`",
        "",
        "## Model Comparison",
        "",
        metrics.to_markdown(index=False),
        "",
        "## Ablation Study",
        "",
        ablation.to_markdown(index=False),
        "",
        "## Top Spectral Drivers",
        "",
        importance.head(15).to_markdown(index=False),
        "",
        "## Engineering Notes",
        "",
        "- Built a crop-field cube with class-specific spectral signatures and spatial stress regions.",
        "- Compared tree, kernel, and neural baselines instead of relying on one classifier.",
        "- Added spectral-spatial deltas, vegetation indices, augmentation, PCA map exports, and explainability reports.",
        "- Public hyperspectral repositories were used as design inspiration only; this implementation is original and lightweight.",
    ]
    (report_dir / "analysis_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(config_path: str) -> None:
    cfg = load_config(config_path)
    report_dir = Path(cfg["report_dir"])
    report_dir.mkdir(parents=True, exist_ok=True)
    cube, labels, wavelengths = make_field_cube(
        cfg["seed"], cfg["height"], cfg["width"], cfg["n_bands"], cfg.get("label_noise", 0.06)
    )
    x, y = build_feature_table(cube, labels, wavelengths, include_spatial=cfg["include_spatial_features"])
    indices = np.arange(len(y))
    x_train, x_test, y_train, y_test, idx_train, idx_test = train_test_split(
        x, y, indices, test_size=cfg["test_size"], random_state=cfg["seed"], stratify=y
    )
    if cfg["augment"]:
        x_train, y_train = augment_spectra(x_train.reset_index(drop=True), y_train.reset_index(drop=True), cfg["seed"] + 11, cfg["augmentation_multiplier"])

    metrics, fitted, best_predictions = evaluate_models(
        x_train, x_test, y_train, y_test, cfg["seed"], cfg["augment"], cfg["include_spatial_features"]
    )
    best_model = fitted[str(metrics.iloc[0]["model"])]
    importance = band_importance(best_model, x_test, y_test, cfg["seed"], cfg["top_n_bands"])
    ablation_rows = []
    for spatial in [False, True]:
        ab_x, ab_y = build_feature_table(cube, labels, wavelengths, include_spatial=spatial)
        ab_train, ab_test, ab_y_train, ab_y_test = train_test_split(
            ab_x, ab_y, test_size=cfg["test_size"], random_state=cfg["seed"], stratify=ab_y
        )
        model = candidate_models(cfg["seed"])["extra_trees"]
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=RuntimeWarning)
            model.fit(ab_train, ab_y_train)
            preds = model.predict(ab_test)
        ablation_rows.append({
            "experiment": "spectral_spatial" if spatial else "spectral_only",
            "macro_f1": f1_score(ab_y_test, preds, average="macro"),
            "accuracy": accuracy_score(ab_y_test, preds),
        })
    ablation = pd.DataFrame(ablation_rows)
    confusion = pd.DataFrame(
        confusion_matrix(y_test, best_predictions, labels=list(CLASS_NAMES)),
        index=[CLASS_NAMES[i] for i in CLASS_NAMES],
        columns=[CLASS_NAMES[i] for i in CLASS_NAMES],
    )

    metrics.to_csv(report_dir / "model_summary.csv", index=False)
    metrics.head(1).to_csv(cfg["report_path"], index=False)
    confusion.to_csv(report_dir / "confusion_matrix.csv")
    importance.to_csv(report_dir / "band_importance.csv", index=False)
    ablation.to_csv(report_dir / "ablation_study.csv", index=False)
    spectral_signature_report(cube, labels, wavelengths).to_csv(report_dir / "spectral_signatures.csv", index=False)
    stress_map_summary(labels, best_predictions, idx_test, cfg["height"], cfg["width"]).to_csv(report_dir / "stress_map_summary.csv", index=False)
    pca_projection(cube, labels).to_csv(report_dir / "pca_field_map.csv", index=False)
    write_markdown_report(report_dir, metrics, ablation, importance)
    print(json.dumps({"best_model": str(metrics.iloc[0]["model"]), "macro_f1": float(metrics.iloc[0]["macro_f1"]), "reports": str(report_dir)}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    run(parser.parse_args().config)
