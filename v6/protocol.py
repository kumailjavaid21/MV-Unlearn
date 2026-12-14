from pathlib import Path
import hashlib,json,pickle,time,subprocess,gzip
import numpy as np
from scipy import sparse
from ..v5.protocol import ROOT,MAIN,LARGE,SPECS,load
from ..v5.protocol import DIPrep as PreviousDI
from ..v4.protocol import Preprocessor,split
from ..v4.cache import cache_lock
from ..v3.anchors import public_seed

OUTPUT=ROOT/'results/v6'
ALPHAS=(.001,.01,.1,1.,10.,100.,1000.)
LSC_DATA=['Handwritten','OutdoorScene','MNIST-10k','Reuters','NUS-WIDE-OBJ']

def seeds(name):return range(5 if name in LARGE else 10)

class DIPrep(PreviousDI):
    def __init__(self,dataset,text=False,dim=50):super().__init__(dataset,text);self.dim=dim
    def fit(self,views):
        self.projections=[];self.seeds=[]
        for v,x in enumerate(views):
            seed=public_seed(0,'v5_DI_projection',self.dataset,v);self.seeds.append(seed)
            self.projections.append(np.random.default_rng(seed).normal(0,1/np.sqrt(self.dim),size=(x.shape[1],self.dim)) if x.shape[1]>self.dim else None)
        return self

def prepare(name,seed,prep='PUBLIC',dim=50):
    directory=OUTPUT/'jobs'/f'{name}_{prep}_{dim}_{seed}';directory.mkdir(parents=True,exist_ok=True);path=directory/'context.pkl'
    with cache_lock(path):
        if path.exists():
            with path.open('rb') as f:compressed=f.read(2)==b'\x1f\x8b'
            with (gzip.open(path,'rb') if compressed else path.open('rb')) as f:return pickle.load(f)
        t=time.perf_counter();xs,y=load(name);pub,train,never,_=split(y,seed)
        if prep=='DI':
            transform=DIPrep(name,text=name=='Reuters',dim=dim).fit(xs);views=transform.transform(xs)
            public=[x[pub] for x in views];training=[x[train] for x in views];controls=[x[never] for x in views];projection_seeds=transform.seeds
        else:
            transform=Preprocessor(seed,50,text=name=='Reuters').fit([x[pub] for x in xs])
            public=transform.raw_transform([x[pub] for x in xs]);training=transform.transform([x[train] for x in xs]);controls=transform.transform([x[never] for x in xs]);projection_seeds=[]
        ctx=dict(dataset=name,seed=seed,prep=prep,dim=dim,identifier=directory.name,directory=str(directory),public=public,train=training,never=controls,
            truth=y[train],public_truth=y[pub],n_clusters=SPECS[name][2],n_init=3 if name in LARGE else 10,n_shadows=8 if name in LARGE else 16,
            public_ids=pub,train_ids=train,never_ids=never,projection_seeds=projection_seeds,actual_dims=[x.shape[1] for x in training],preprocessing_seconds=time.perf_counter()-t)
        with gzip.open(path,'wb',compresslevel=2) as f:pickle.dump(ctx,f,protocol=5)
        return ctx

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def snapshot():
    OUTPUT.mkdir(parents=True,exist_ok=True);p=OUTPUT/'preservation.json'
    if p.exists():return len(json.loads(p.read_text()))
    records={}
    for item in ROOT.rglob('*'):
        rel=item.relative_to(ROOT)
        if not item.is_file() or any(x in ('__pycache__','.pytest_cache','.git') for x in rel.parts):continue
        if rel.parts[0]=='v6' or rel.parts[:2]==('results','v6') or rel.parts[:2]==('third_party','LMVSC') or item.name.startswith('test_v6') or item.name.startswith('run_v6') or item.name=='run_pilot_v6.py':continue
        records[rel.as_posix()]=digest(item)
    p.write_text(json.dumps(records,indent=2),encoding='utf-8');return len(records)

def preservation():
    records=json.loads((OUTPUT/'preservation.json').read_text())
    for name,h in records.items():
        p=ROOT/name
        if not p.exists() or digest(p)!=h:raise AssertionError(f'Protected file changed: {name}')
    return len(records)

def provenance():
    path=ROOT/'third_party/LMVSC';commit=subprocess.check_output(['git','-C',str(path),'rev-parse','HEAD'],text=True).strip()
    subprocess.run(['git','-C',str(path),'diff','--exit-code','HEAD'],check=True,stdout=subprocess.DEVNULL)
    license_files=[str(p.relative_to(path)) for p in path.iterdir() if p.name.lower().startswith(('license','copying'))]
    record=dict(repository='https://github.com/sckangz/LMVSC',commit=commit,license_files=license_files,license='No license file or grant supplied by upstream' if not license_files else 'See upstream license files',files={p.relative_to(path).as_posix():digest(p) for p in path.rglob('*') if p.is_file() and '.git' not in p.parts})
    (OUTPUT/'lmvsc_provenance.json').write_text(json.dumps(record,indent=2));return record
