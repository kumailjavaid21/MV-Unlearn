from pathlib import Path
import hashlib
import json
import numpy as np
from ..data.fetch_data import ROOT, CHECKSUMS, COMMIT, URL, verify
from ..data.loaders import load_dataset
from ..v2.preprocess import Preprocessor

OUTPUT=ROOT/'results/v3'
SMALL=['Handwritten','BBCSport','Caltech101-7','OutdoorScene','NUS-WIDE']
SPECS={'Handwritten':(2000,6,10),'BBCSport':(544,2,5),'Caltech101-7':(1474,6,7),
       'OutdoorScene':(2688,4,8),'NUS-WIDE':(2400,5,12),'MNIST-10k':(10000,3,10),'ALOI':(10800,4,100)}
EXTRA={'NUS-WIDE.mat':'f1171f38374ea3645975de25ebc4b71f077a4365270906d6aadfc76118b7cf84',
       'MNIST-10k.mat':'57b9fc39779df618a62ad0d0000c765630a9a655d97bc54ac91624e3108fa177',
       'ALOI.mat':'881eadc282966c16bb3b6b4cd795f851301fe78d5a8cda16d72e0808703ea105'}

def split(n,seed):
    ids=np.random.default_rng(seed).permutation(n)
    p=n//5; t=int(.6*n)
    return ids[:p],ids[p:p+t],ids[p+t:]

def clip(views,radii):
    return [np.ascontiguousarray(x*np.minimum(1,r/np.maximum(np.linalg.norm(x,axis=1),1e-300))[:,None])
            for x,r in zip(views,radii)]

class PublicPreprocessor:
    def __init__(self,seed,text=False): self.seed,self.text=seed,text
    def fit(self,public):
        self.transformer_=Preprocessor(self.seed,self.text).fit(public)
        self.n_fit_rows_=len(public[0])
        z=self.transformer_.transform(public)
        self.radii_=np.array([np.percentile(np.linalg.norm(x,axis=1),90) for x in z])
        return self
    def transform(self,views): return clip(self.transformer_.transform(views),self.radii_)

def fetch_one(name):
    import subprocess,shutil
    filename=name+'.mat'; path=ROOT/'data/raw'/filename
    checksum={**CHECKSUMS,**EXTRA}[filename]
    if not path.exists():
        repo=ROOT/'third_party/mvdatasets'
        if not repo.exists(): raise RuntimeError('Pinned dataset clone is absent; no other source will be used')
        if subprocess.check_output(['git','-C',str(repo),'remote','get-url','origin'],text=True).strip()!=URL:
            raise RuntimeError('Unexpected dataset origin')
        checkout=['git','-C',str(repo),'checkout',COMMIT,'--',filename]
        if subprocess.run(checkout).returncode:
            blob=subprocess.check_output(['git','-C',str(repo),'rev-parse',f'{COMMIT}:{filename}'],text=True).strip()
            subprocess.run(['git','-C',str(repo),'fetch','--no-tags','origin',blob],check=True)
            subprocess.run(checkout,check=True)
        verify(repo/filename,checksum); shutil.copyfile(repo/filename,path)
    verify(path,checksum)
    return path

def load(name):
    fetch_one(name)
    xs,y=load_dataset(name,check=False)
    n,v,c=SPECS[name]
    assert len(y)==n and len(xs)==v and len(np.unique(y))==c,(name,'shape/class mismatch')
    return xs,y

def prepare(name,seed,output=OUTPUT):
    import pickle,time
    directory=Path(output)/'jobs'/f'{name}_{seed}'; directory.mkdir(parents=True,exist_ok=True)
    path=directory/'context.pkl'
    if path.exists():
        with path.open('rb') as f: return pickle.load(f)
    started=time.perf_counter(); xs,y=load(name)
    public_ids,train_ids,never_ids=split(len(y),seed)
    prep=PublicPreprocessor(seed,text=name=='BBCSport').fit([x[public_ids] for x in xs])
    public=prep.transformer_.transform([x[public_ids] for x in xs]); train=prep.transform([x[train_ids] for x in xs]); never=prep.transform([x[never_ids] for x in xs])
    c=SPECS[name][2]; m=min(5*c,len(train_ids)//5)
    context=dict(dataset=name,seed=seed,public=public,train=train,never=never,truth=y[train_ids],never_truth=y[never_ids],
                 public_ids=public_ids,train_ids=train_ids,never_ids=never_ids,radii=prep.radii_,n_clusters=c,n_anchors=m,
                 n_init=3 if name in ('MNIST-10k','ALOI') else 10,n_shadows=8 if name in ('MNIST-10k','ALOI') else 16,
                 preprocessing_seconds=time.perf_counter()-started)
    with path.open('wb') as f: pickle.dump(context,f,protocol=5)
    return context

def preservation(output=OUTPUT):
    expected=json.loads((Path(output)/'preservation.json').read_text())
    for name,digest in expected.items():
        path=ROOT/name
        if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
            raise AssertionError(f'Protected v1/v2 file changed: {name}')
    return len(expected)

def snapshot(output=OUTPUT):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    destination=output/'preservation.json'
    if destination.exists():return preservation(output)
    records={};excluded={'__pycache__','.pytest_cache','.git','third_party','v3'}
    for path in ROOT.rglob('*'):
        if not path.is_file() or excluded.intersection(path.relative_to(ROOT).parts):continue
        if path.name.startswith('test_v3') or path.name=='run_pilot_v3.py':continue
        records[str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
    destination.write_text(json.dumps(records,indent=2),encoding='utf-8')
    return len(records)
