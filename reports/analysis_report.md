# Hyperspectral Crop Stress Classification Report

Best model: `rbf_svm`
Best macro F1: `0.988`

## Model Comparison

| model         |   accuracy |   macro_f1 |   precision_macro |   recall_macro | augmentation   | spectral_spatial_features   |
|:--------------|-----------:|-----------:|------------------:|---------------:|:---------------|:----------------------------|
| rbf_svm       |   0.991379 |   0.98817  |          0.992813 |       0.983701 | True           | True                        |
| mlp_spectral  |   0.989224 |   0.986379 |          0.99016  |       0.982687 | True           | True                        |
| random_forest |   0.908405 |   0.859104 |          0.967581 |       0.788111 | True           | True                        |
| extra_trees   |   0.827586 |   0.69459  |          0.949875 |       0.598421 | True           | True                        |

## Ablation Study

| experiment       |   macro_f1 |   accuracy |
|:-----------------|-----------:|-----------:|
| spectral_only    |   0.81886  |   0.884698 |
| spectral_spatial |   0.697445 |   0.828664 |

## Top Spectral Drivers

| feature            |   importance |   wavelength_nm |
|:-------------------|-------------:|----------------:|
| band_951nm         |   0.00484914 |             951 |
| band_930nm         |   0.00484914 |             930 |
| band_946nm         |   0.00457974 |             946 |
| band_935nm         |   0.00457974 |             935 |
| band_919nm         |   0.00431034 |             919 |
| band_924nm         |   0.00377155 |             924 |
| band_454nm         |   0.00296336 |             454 |
| water_stress_index |   0.00269397 |             nan |
| band_551nm         |   0.00269397 |             551 |
| band_962nm         |   0.00242457 |             962 |
| band_957nm         |   0.00215517 |             957 |
| band_941nm         |   0.00188578 |             941 |
| band_568nm         |   0.00188578 |             568 |
| band_578nm         |   0.00161638 |             578 |
| band_519nm         |   0.00161638 |             519 |

## Engineering Notes

- Built a crop-field cube with class-specific spectral signatures and spatial stress regions.
- Compared tree, kernel, and neural baselines instead of relying on one classifier.
- Added spectral-spatial deltas, vegetation indices, augmentation, PCA map exports, and explainability reports.
- Public hyperspectral repositories were used as design inspiration only; this implementation is original and lightweight.
