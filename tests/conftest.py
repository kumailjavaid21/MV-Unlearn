import numpy as np
import pytest

@pytest.fixture
def toy():
    rng = np.random.default_rng(12)
    labels = np.repeat(np.arange(3), 24)
    return [rng.normal(size=(72, d)) * .18 + labels[:, None] * 4 for d in (4, 6)]
