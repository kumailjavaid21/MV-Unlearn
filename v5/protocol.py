from pathlib import Path
import json,pickle,time,hashlib
import numpy as np
from scipy import sparse
from ..data.fetch_data import ROOT,sha256
from ..data.loaders import read_mat
from ..v3.protocol import load as pinned_load,SPECS as PREVIOUS
from ..v3.anchors import public_seed
from ..v4.protocol import Preprocessor,split,read_external
from ..v4.cache import cache_lock

OUTPUT=ROOT/'results/v5'
MAIN=['Caltech101-7','Handwritten','OutdoorScene','NUS-WIDE','MNIST-10k','ALOI','Reuters','NUS-WIDE-OBJ']
LARGE=['NUS-WIDE-OBJ','Reuters','MNIST-10k','ALOI']
SPECS={n:PREVIOUS[n] for n in MAIN[:6]}|{'Reuters':(18758,5,6),'NUS-WIDE-OBJ':(30000,5,31)}
CHECKSUMS={'Reuters':'2d162578af29b0506bcc23999cb37e2dfd04fe7fd2815ab4ceaa99f696c63aff',
           'NUS-WIDE-OBJ':'b26af5c76f42df42bc45a8b7f7f4387f73f7ce4a8349ead80427b05a3ee9ac88'}

def load(name):
    if name in MAIN[:6]:
        if not (ROOT/'data/raw'/f'{name}.mat').exists():raise FileNotFoundError(f'{name} absent; v5 never accesses the network')
        return pinned_load(name)
    path=ROOT/'data/raw/yeqinglee'/('Reuters.mat' if name=='Reuters' else 'NUSWIDEOBJ.mat')
    if not path.exists():raise FileNotFoundError(f'Required supplied dataset absent: {path}; no network is permitted')
    if sha256(path)!=CHECKSUMS[name]:raise ValueError(f'Checksum mismatch: {name}')
    if name=='Reuters':return read_external(path,name)
    data=read_mat(path);y=np.asarray(data['Y']).ravel();cells=data['X'];cells=cells if isinstance(cells,list) else cells.ravel()
    xs=[np.asarray(x,float) for x in cells]
    if len(y)!=30000 or len(xs)!=5 or len(np.unique(y))!=31 or [x.shape for x in xs]!=[(30000,d) for d in (65,226,145,74,129)]:raise ValueError('NUS-WIDE-OBJ shape/class mismatch')
    if not np.isfinite(y).all() or not all(np.isfinite(x).all() for x in xs):raise ValueError('Nonfinite supplied data')
    return xs,np.unique(y,return_inverse=True)[1]

class DIPrep:
    def __init__(self,dataset,text=False):self.dataset,self.text=dataset,text
    def fit(self,views):
        self.projections=[];self.seeds=[]
        for v,x in enumerate(views):
            seed=public_seed(0,'v5_DI_projection',self.dataset,v);self.seeds.append(seed)
            self.projections.append(np.random.default_rng(seed).normal(0,1/np.sqrt(50),size=(x.shape[1],50)) if x.shape[1]>50 else None)
        return self
    def transform(self,views):
        result=[]
        for x,p in zip(views,self.projections):
            if self.text:
                z=sparse.csr_matrix(x,copy=True)
                # The supplied Reuters matrices contain signed features rather
                # than raw counts. This extension equals log1p for counts and
                # applies the specified signed numeric map without fitting.
                z.data=np.sign(z.data)*np.log1p(abs(z.data));norm=np.sqrt(np.asarray(z.multiply(z).sum(1)).ravel())
                z=z.multiply((1/np.maximum(norm,1e-300))[:,None]).tocsr()
                z=np.asarray(z@p) if p is not None else z.toarray()
            else:
                x=x.toarray() if sparse.issparse(x) else np.asarray(x,float)
                z=np.sign(x)*np.log1p(abs(x));z/=np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-300)
                if p is not None:z=np.einsum('nd,df->nf',z,p,optimize=False)
            z/=np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-300);result.append(np.ascontiguousarray(z))
        return result

def prepare(name,seed,prep='PUBLIC'):
    directory=OUTPUT/'jobs'/f'{name}_{prep}_{seed}';directory.mkdir(parents=True,exist_ok=True);path=directory/'context.pkl'
    with cache_lock(path):
        if path.exists():
            with path.open('rb') as f:return pickle.load(f)
        t=time.perf_counter();xs,y=load(name);pub,train,never,_=split(y,seed)
        if prep=='DI':
            transform=DIPrep(name,text=name=='Reuters').fit(xs);views=transform.transform(xs);radii=np.ones(len(xs));projection_seeds=transform.seeds
            public=[x[pub] for x in views];training=[x[train] for x in views];controls=[x[never] for x in views]
        else:
            transform=Preprocessor(seed,50,text=name=='Reuters').fit([x[pub] for x in xs]);radii=transform.radii;projection_seeds=[]
            public=transform.raw_transform([x[pub] for x in xs]);training=transform.transform([x[train] for x in xs]);controls=transform.transform([x[never] for x in xs])
        ctx=dict(dataset=name,seed=seed,prep=prep,identifier=directory.name,directory=str(directory),public=public,train=training,never=controls,
            truth=y[train],n_clusters=SPECS[name][2],radii=radii,n_init=3 if name in LARGE else 10,n_shadows=8 if name in LARGE else 16,
            public_ids=pub,train_ids=train,never_ids=never,projection_seeds=projection_seeds,actual_dims=[x.shape[1] for x in training],preprocessing_seconds=time.perf_counter()-t)
        with path.open('wb') as f:pickle.dump(ctx,f,protocol=5)
        return ctx

def seeds(name):return range(3 if name in LARGE else 5)

def preservation():
    expected=json.loads((OUTPUT/'preservation.json').read_text())
    for name,digest in expected.items():
        if not (ROOT/name).exists() or sha256(ROOT/name)!=digest:raise AssertionError(f'Protected v1-v4 file changed: {name}')
    return len(expected)

def snapshot():
    OUTPUT.mkdir(parents=True,exist_ok=True);path=OUTPUT/'preservation.json'
    if path.exists():return len(json.loads(path.read_text()))
    records={}
    for item in ROOT.rglob('*'):
        relative=item.relative_to(ROOT)
        if not item.is_file() or any(p in ('__pycache__','.pytest_cache','.git','third_party') for p in relative.parts):continue
        if relative.parts[0]=='v5' or relative.parts[:2]==('results','v5') or item.name.startswith('test_v5') or item.name=='run_pilot_v5.py':continue
        records[relative.as_posix()]=sha256(item)
    path.write_text(json.dumps(records,indent=2),encoding='utf-8');return len(records)
