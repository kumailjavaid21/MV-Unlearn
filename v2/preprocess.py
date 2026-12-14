import numpy as np
from scipy import sparse
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.preprocessing import StandardScaler

class Preprocessor:
    def __init__(self, seed, text=False):
        self.seed, self.text = seed, text

    def fit(self, views):
        self.transforms_ = []
        for v, x in enumerate(views):
            if self.text:
                primary = TfidfTransformer(norm='l2').fit(sparse.csr_matrix(x))
                z = primary.transform(sparse.csr_matrix(x))
                reducer = TruncatedSVD(min(50, z.shape[1] - 1, z.shape[0] - 1), n_iter=7,
                                       random_state=self.seed + v).fit(z)
            else:
                x = x.toarray() if sparse.issparse(x) else x
                primary = StandardScaler().fit(x)
                z = primary.transform(x)
                reducer = PCA(min(50, len(z) - 1), svd_solver='randomized', iterated_power=7,
                              random_state=self.seed + v).fit(z) if z.shape[1] > 50 else None
            self.transforms_.append((primary, reducer))
        return self

    def transform(self, views):
        result = []
        for x, (primary, reducer) in zip(views, self.transforms_):
            x = sparse.csr_matrix(x) if self.text else (x.toarray() if sparse.issparse(x) else x)
            z = primary.transform(x)
            z = reducer.transform(z) if reducer else z
            result.append(np.ascontiguousarray(z, dtype=float))
        return result
