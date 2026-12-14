import h5py
import numpy as np
import pytest
from scipy.io import savemat
from mvunlearn.data.loaders import load_dataset, Preprocessor
from mvunlearn.data.fetch_data import verify

@pytest.mark.parametrize('key', ['y', 'Y', 'gnd'])
def test_orientation(tmp_path, key):
    cells = np.empty((1, 2), object)
    cells[0, 0], cells[0, 1] = np.arange(15).reshape(3, 5), np.ones((5, 2))
    savemat(tmp_path / 'toy.mat', {'X': cells, key: np.arange(5)})
    xs, y = load_dataset('toy', tmp_path)
    assert [x.shape for x in xs] == [(5, 3), (5, 2)]
    np.testing.assert_array_equal(y, np.arange(5))

def test_hdf5(tmp_path):
    with h5py.File(tmp_path / 'toy.mat', 'w') as f:
        a = f.create_dataset('a', data=np.arange(15).reshape(3, 5))
        x = f.create_dataset('X', (1, 1), dtype=h5py.ref_dtype)
        x[0, 0] = a.ref
        f['Y'] = np.arange(5).reshape(1, 5)
    xs, _ = load_dataset('toy', tmp_path)
    assert xs[0].shape == (5, 3)

def test_checksum_failure(tmp_path):
    path = tmp_path / 'bad.mat'
    path.write_bytes(b'not a dataset')
    with pytest.raises(RuntimeError, match='SHA-256 mismatch'):
        verify(path, '0' * 64)

def test_preprocessing(toy):
    z = Preprocessor().fit(toy).transform(toy)
    for x in z:
        np.testing.assert_allclose(x.mean(0), 0, atol=1e-12)
        np.testing.assert_allclose(x.std(0), 1, atol=1e-12)
    text = Preprocessor(text=True).fit([np.abs(toy[0])]).transform([np.abs(toy[0])])[0]
    np.testing.assert_allclose(np.linalg.norm(text, axis=1), 1)
