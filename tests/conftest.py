import numpy as np
import pytest


@pytest.fixture
def synthetic_data():
    """20 patients with 2-5 tiny slices each; fully synthetic, no download."""
    rng = np.random.default_rng(0)
    patients = np.concatenate([[f"P{i:02d}"] * (2 + i % 4) for i in range(20)])
    n = len(patients)
    images = rng.integers(0, 256, size=(n, 3, 16, 16), dtype=np.uint8)
    masks = (rng.random((n, 16, 16)) > 0.9).astype(np.uint8)
    return images, masks, patients
