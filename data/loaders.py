"""MATLAB cell-array loaders and training-only view preprocessing."""
from dataclasses import dataclass
from pathlib import Path
import h5py
import numpy as np
from scipy import sparse
from scipy.io import loadmat
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.preprocessing import StandardScaler
from .fetch_data import CHECKSUMS, ROOT, verify

EXPECTED = {
    'Handwritten': (2000, [216, 76, 64, 6, 240, 47], 10),
    'BBCSport': (544, [3183, 3203], 5),
    'Caltech101-7': (1474, [48, 40, 254, 1984, 512, 928], 7),
    'OutdoorScene': (2688, [512, 432, 256, 48], 8),
    'Scene15': (4485, None, 15),
}

def _h5read(node, file):
    if isinstance(node, h5py.Group):
        if {'ir', 'jc', 'data'} <= set(node):
            nrows = int(np.asarray(node.attrs['MATLAB_sparse']).ravel()[0])
            return sparse.csc_matrix((node['data'][()].ravel(), node['ir'][()].ravel(),
                                      node['jc'][()].ravel()), shape=(nrows, len(node['jc']) - 1))
        raise ValueError(f'Unsupported MATLAB group: {node.name}')
    values = node[()]
    if h5py.check_dtype(ref=values.dtype) is not None:
        return [_h5read(file[ref], file) for ref in values.ravel()]
    return values.T  # MATLAB v7.3 stores numeric dimensions reversed.

def read_mat(path):
    if h5py.is_hdf5(path):
        with h5py.File(path, 'r') as file:
            return {k: _h5read(file[k], file) for k in ('X', 'y', 'Y', 'gnd') if k in file}
    return loadmat(path)

def load_dataset(name, raw_dir=None, check=True):
    path = Path(raw_dir or ROOT / 'data/raw') / f'{name}.mat'
    if check and path.name in CHECKSUMS:
        verify(path, CHECKSUMS[path.name])
    data = read_mat(path)
    key = next((key for key in ('y', 'Y', 'gnd') if key in data), None)
    if key is None or 'X' not in data:
        raise ValueError(f'{path}: expected X and one of y/Y/gnd')
    labels = np.asarray(data[key]).ravel()
    cells = data['X']
    cells = cells if isinstance(cells, list) else cells.ravel()
    views = []
    for cell in cells:
        x = cell.astype(np.float64) if sparse.issparse(cell) else np.asarray(cell, dtype=np.float64)
        if x.ndim != 2:
            raise ValueError('Each view must be a two-dimensional matrix')
        if x.shape[0] != len(labels) and x.shape[1] == len(labels):
            x = x.T
        if x.shape[0] != len(labels):
            raise ValueError(f'View shape {x.shape} does not match {len(labels)} labels')
        if not np.isfinite(x.data if sparse.issparse(x) else x).all():
            raise ValueError('Nonfinite features')
        views.append(x)
    if name in EXPECTED:
        n, dims, c = EXPECTED[name]
        assert len(labels) == n, (name, len(labels), n)
        assert len(np.unique(labels)) == c, (name, 'class count')
        assert [x.shape[1] for x in views] == dims if dims else len(views) == 3
    return views, np.unique(labels, return_inverse=True)[1]

@dataclass
class Preprocessor:
    text: bool = False

    def fit(self, views):
        self.transforms = []
        for x in views:
            t = TfidfTransformer(norm='l2') if self.text else StandardScaler()
            t.fit(sparse.csr_matrix(x) if self.text else (x.toarray() if sparse.issparse(x) else x))
            self.transforms.append(t)
        return self

    def transform(self, views):
        result = []
        for t, x in zip(self.transforms, views):
            x = sparse.csr_matrix(x) if self.text else (x.toarray() if sparse.issparse(x) else x)
            z = t.transform(x)
            result.append(np.ascontiguousarray(z.toarray() if sparse.issparse(z) else z, dtype=np.float64))
        return result

def available(raw_dir=None):
    names = list(EXPECTED)[:-1]
    if (Path(raw_dir or ROOT / 'data/raw') / 'Scene15.mat').exists():
        names.append('Scene15')
    else:
        print('Scene15.mat absent: optional dataset skipped.', flush=True)
    return names
