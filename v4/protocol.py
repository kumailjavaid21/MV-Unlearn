from pathlib import Path
import json
import pickle
import time
import hashlib
import numpy as np
from scipy import sparse
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.decomposition import PCA,TruncatedSVD
from ..data.fetch_data import ROOT,sha256
from ..data.loaders import read_mat
from ..v3.protocol import load as load_pinned,SPECS as OLD_SPECS,clip
from ..v3.anchors import public_seed

OUTPUT=ROOT/'results/v4'
MAIN=['Caltech101-7','Handwritten','OutdoorScene','NUS-WIDE','MNIST-10k','ALOI']
LARGE=['NUS-WIDE-26K','Reuters','MNIST-10k','ALOI']
EXTERNAL={'Reuters':(18758,5,6),'NUS-WIDE-26K':(26315,5,31)}
SPECS={name:OLD_SPECS[name] for name in MAIN}|EXTERNAL

def read_external(path,name):
    data=read_mat(path)
    label=next((k for k in ('Y','y','gnd') if k in data),None)
    if label is None or 'X' not in data:raise ValueError('Expected X and Y')
    y=np.asarray(data[label]).ravel(); cells=data['X']
    if not np.isfinite(y).all():raise ValueError('Nonfinite label')
    cells=cells if isinstance(cells,list) else cells.ravel()
    views=[]
    for value in cells:
        x=value.astype(float) if sparse.issparse(value) else np.asarray(value,float)
        if x.ndim!=2:raise ValueError('Each view must be a matrix')
        if x.shape[0]!=len(y) and x.shape[1]==len(y):x=x.T
        if x.shape[0]!=len(y):raise ValueError('Feature/sample mismatch')
        if not np.isfinite(x.data if sparse.issparse(x) else x).all():raise ValueError('Nonfinite feature')
        views.append(x)
    n,v,c=EXTERNAL[name]
    if (len(y),len(views),len(np.unique(y)))!=(n,v,c):
        raise ValueError(f'Expected N/V/classes={n}/{v}/{c}; got {len(y)}/{len(views)}/{len(np.unique(y))}')
    if name=='NUS-WIDE-26K' and [x.shape[1] for x in views]!=[65,226,145,74,129]:
        raise ValueError('NUS-WIDE-OBJ feature dimensions do not match CH/CM/CORR/EDH/WT')
    return views,np.unique(y,return_inverse=True)[1]

def discover():
    directory=ROOT/'data/raw/yeqinglee';directory.mkdir(parents=True,exist_ok=True)
    records=[];paths={};checksums=directory/'CHECKSUMS.txt'
    recorded=checksums.read_text(encoding='utf-8') if checksums.exists() else ''
    for name in EXTERNAL:
        candidates=[p for p in directory.glob('*.mat') if ('reuter' in p.stem.lower() if name=='Reuters' else 'nus' in p.stem.lower())]
        if not candidates:records.append(dict(dataset=name,status='missing',reason='No matching user-supplied .mat file',path='',sha256=''));continue
        for path in sorted(candidates):
            digest=sha256(path);line=f'{digest}  {path.name}'
            if line not in recorded:
                with checksums.open('a',encoding='utf-8') as f:f.write(line+'\n')
                recorded+=line+'\n'
            try:
                views,y=read_external(path,name)
                records.append(dict(dataset=name,status='valid',reason='',path=str(path),sha256=digest,dims=json.dumps([x.shape[1] for x in views])))
                paths[name]=str(path);break
            except Exception as exc:records.append(dict(dataset=name,status='skipped_invalid',reason=str(exc),path=str(path),sha256=digest))
    OUTPUT.mkdir(parents=True,exist_ok=True)
    (OUTPUT/'external_datasets.json').write_text(json.dumps(dict(paths=paths,records=records),indent=2),encoding='utf-8')
    return paths,records

def load(name):
    if name in MAIN:return load_pinned(name)
    info=json.loads((OUTPUT/'external_datasets.json').read_text())
    path=Path(info['paths'][name]);return read_external(path,name)

def split(y,seed,p=.2,shift=False):
    n=len(y);order=np.random.default_rng(seed).permutation(n)
    n_never=n-int(.2*n)-int(.6*n);pool=order[:n-n_never];never=order[n-n_never:]
    n_public=max(2,int(p*n));classes=[]
    if shift:
        c=len(np.unique(y));count=max(1,min(c-1,round(.7*c)))
        classes=np.random.default_rng(public_seed(seed,'public_shift_classes')).permutation(c)[:count].tolist()
        eligible=pool[np.isin(y[pool],classes)]
        if len(eligible)<n_public:raise ValueError('Too few eligible class-shift PUBLIC samples for requested fraction')
        public=eligible[:n_public]
    else:public=pool[:n_public]
    train=pool[~np.isin(pool,public)]
    return public,train,never,classes

class Preprocessor:
    def __init__(self,seed,dim=50,text=False):self.seed,self.dim,self.text=seed,dim,text
    def fit(self,public):
        self.transforms=[];self.n_fit_rows_=public[0].shape[0]
        for v,x in enumerate(public):
            if self.text:
                first=TfidfTransformer(norm='l2').fit(sparse.csr_matrix(x));z=first.transform(sparse.csr_matrix(x))
                reducer=TruncatedSVD(min(self.dim,z.shape[0]-1,z.shape[1]-1),n_iter=7,random_state=public_seed(self.seed,'svd',v)).fit(z)
            else:
                x=x.toarray() if sparse.issparse(x) else x
                first=StandardScaler().fit(x);z=first.transform(x)
                reducer=PCA(min(self.dim,z.shape[0]-1),svd_solver='randomized',iterated_power=7,
                            random_state=public_seed(self.seed,'pca',v)).fit(z) if z.shape[1]>self.dim else None
            self.transforms.append((first,reducer))
        z=self.raw_transform(public);self.radii=np.array([np.percentile(np.linalg.norm(x,axis=1),90) for x in z])
        return self
    def raw_transform(self,views):
        result=[]
        for x,(first,reducer) in zip(views,self.transforms):
            x=sparse.csr_matrix(x) if self.text else x.toarray() if sparse.issparse(x) else x
            z=first.transform(x);z=reducer.transform(z) if reducer is not None else z
            result.append(np.ascontiguousarray(z,float))
        return result
    def transform(self,views):return clip(self.raw_transform(views),self.radii)

def context_id(name,seed,dim=50,p=.2,shift=False):return f'{name}_d{dim}_p{p:g}_s{int(shift)}_k{seed}'

def prepare(name,seed,dim=50,p=.2,shift=False):
    from .cache import cache_lock
    path=OUTPUT/'jobs'/context_id(name,seed,dim,p,shift)/'context.pkl'
    with cache_lock(path):return _prepare(name,seed,dim,p,shift)

def _prepare(name,seed,dim=50,p=.2,shift=False):
    identifier=context_id(name,seed,dim,p,shift);directory=OUTPUT/'jobs'/identifier;directory.mkdir(parents=True,exist_ok=True)
    cache=directory/'context.pkl'
    if cache.exists():
        with cache.open('rb') as f:return pickle.load(f)
    t=time.perf_counter();xs,y=load(name);public_ids,train_ids,never_ids,classes=split(y,seed,p,shift)
    prep=Preprocessor(seed,dim,text=name=='Reuters').fit([x[public_ids] for x in xs])
    public=prep.raw_transform([x[public_ids] for x in xs]);train=prep.transform([x[train_ids] for x in xs]);never=prep.transform([x[never_ids] for x in xs])
    c=SPECS[name][2];nominal=min(5*c,len(train_ids)//5)
    result=dict(dataset=name,seed=seed,dim=dim,public_fraction=p,shift=bool(shift),identifier=identifier,directory=str(directory),
        public=public,train=train,never=never,truth=y[train_ids],radii=prep.radii,n_clusters=c,nominal_m=nominal,
        public_ids=public_ids,train_ids=train_ids,never_ids=never_ids,public_classes=classes,
        n_init=3 if SPECS[name][0]>=10000 else 10,n_shadows=8 if SPECS[name][0]>=10000 else 16,
        actual_dims=[x.shape[1] for x in train],preprocessing_seconds=time.perf_counter()-t)
    with cache.open('wb') as f:pickle.dump(result,f,protocol=5)
    return result

def anchor_count(ctx,strategy):
    n=min(5*ctx['n_clusters'],len(ctx['train'][0])//5)
    if strategy in ('PUBLIC','DP-REFINE'):
        cap=len(ctx['public'][0])//2
        if cap<n:return cap,'public_floor_n_over_2'
    return n,'5c' if n==5*ctx['n_clusters'] else 'train_floor_n_over_5'

def seeds(name):return range(3 if SPECS[name][0]>=10000 else 5)

def preservation():
    from ..data.fetch_data import sha256
    expected=json.loads((OUTPUT/'preservation.json').read_text())
    for name,digest in expected.items():
        if sha256(ROOT/name)!=digest:raise AssertionError(f'Protected v1-v3 file changed: {name}')
    return len(expected)

def snapshot():
    path=OUTPUT/'preservation.json'
    if path.exists():return preservation()
    # Protect all pre-v4 sources, supplied data and results, excluding transient caches.
    records={}
    for item in ROOT.rglob('*'):
        relative=item.relative_to(ROOT)
        if not item.is_file() or any(p in ('__pycache__','.pytest_cache','.git','third_party') for p in relative.parts):continue
        if relative.parts[0]=='v4' or relative.parts[:2]==('results','v4') or item.name.startswith('test_v4') or item.name=='run_pilot_v4.py':continue
        if relative.as_posix()=='data/raw/yeqinglee/CHECKSUMS.txt':continue
        records[relative.as_posix()]=sha256(item)
    path.write_text(json.dumps(records,indent=2),encoding='utf-8');return len(records)
