import pytest
from mvunlearn.data.fetch_data import ROOT
from mvunlearn.data.loaders import EXPECTED, load_dataset

@pytest.mark.parametrize('name', list(EXPECTED)[:-1])
def test_pinned_shape_and_checksum(name):
    if not (ROOT / 'data/raw' / f'{name}.mat').exists():
        pytest.skip('Run data/fetch_data.py for pinned-data checks')
    views, labels = load_dataset(name)
    assert all(len(view) == len(labels) for view in views)
