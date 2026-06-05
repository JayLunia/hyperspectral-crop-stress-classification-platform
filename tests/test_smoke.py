from src.pipeline import synthetic_hyperspectral_samples


def test_synthetic_hyperspectral_shape():
    x, y = synthetic_hyperspectral_samples(seed=1, n_samples=12, n_bands=8, n_classes=3)
    assert x.shape == (12, 8)
    assert y.shape == (12,)

