from pathlib import Path

from src.pipeline import build_feature_table, make_field_cube, run


def test_field_cube_and_feature_table_shape():
    cube, labels, wavelengths = make_field_cube(seed=1, height=12, width=10, n_bands=16)
    x, y = build_feature_table(cube, labels, wavelengths, include_spatial=True)
    assert cube.shape == (12, 10, 16)
    assert x.shape[0] == 120
    assert y.shape == (120,)
    assert "ndvi" in x.columns


def test_pipeline_writes_reports():
    run("configs/default.yaml")
    for file_name in [
        "metrics.csv",
        "model_summary.csv",
        "confusion_matrix.csv",
        "band_importance.csv",
        "ablation_study.csv",
        "spectral_signatures.csv",
        "stress_map_summary.csv",
        "pca_field_map.csv",
        "analysis_report.md",
    ]:
        assert Path("reports", file_name).exists()
