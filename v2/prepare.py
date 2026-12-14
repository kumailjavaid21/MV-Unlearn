"""Prepare and print every base-model health result before any deletion run."""
import os
for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import argparse
import json
import pickle
import time
import numpy as np
import pandas as pd
from scipy.io import savemat
from ..data.fetch_data import ROOT, fetch
from ..data.loaders import load_dataset, available
from ..eval.metrics import quality
from .preprocess import Preprocessor
from .fuzzy import select_fuzzifier, health
from .anchor import MVAnchor

OUTPUT = ROOT / 'results/v2'

def fit_info(model, role, **extra):
    return dict(role=role, model=type(model).__name__, seed=model.seed,
                converged=bool(model.converged_), iterations=int(model.n_iter_), final_objective=float(model.objective_),
                chosen_m=getattr(model, 'm', np.nan), anchor_objective=getattr(model, 'anchor_objective_', np.nan),
                anchor_iterations=json.dumps(getattr(model, 'anchor_iterations_', [])),
                fusion_iterations=getattr(model, 'fusion_iterations_', 0), **extra)

def health_table(frame):
    columns = ['dataset','model','acc','nmi','ari','chosen_m','effective_clusters','max_membership','converged']
    return frame[columns].groupby(['dataset','model'], dropna=False).agg(
        acc=('acc','mean'), nmi=('nmi','mean'), ari=('ari','mean'), chosen_m=('chosen_m',lambda s: ','.join(f'{v:g}' for v in sorted(s.dropna().unique()))),
        effective_clusters=('effective_clusters','mean'), max_membership=('max_membership','mean'), converged=('converged','all')).reset_index()

def prepare(datasets=None, seeds=range(5), output=OUTPUT):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    checksums = fetch()
    datasets = datasets or available()
    health_rows, candidate_rows = [], []
    started = time.perf_counter()
    for dataset in datasets:
        raw, y = load_dataset(dataset)
        c = len(np.unique(y))
        for seed in seeds:
            directory = output / 'jobs' / f'{dataset}_{seed}'
            directory.mkdir(parents=True, exist_ok=True)
            cache = directory / 'context.pkl'
            if cache.exists():
                with cache.open('rb') as f:
                    context = pickle.load(f)
                health_rows.extend(context['health']); candidate_rows.extend(context['candidates'])
                continue
            order = np.random.default_rng(seed).permutation(len(y))
            train_ids, never_ids = order[:int(.8*len(y))], order[int(.8*len(y)):]
            prep = Preprocessor(seed, text=dataset == 'BBCSport').fit([x[train_ids] for x in raw])
            train = prep.transform([x[train_ids] for x in raw])
            never = prep.transform([x[never_ids] for x in raw])
            diagnostics = []
            def record(model, role, m):
                diagnostics.append(fit_info(model, role, candidate_m=m))
            t = time.perf_counter()
            fuzzy, candidates, qualified = select_fuzzifier(train, c, seed, record)
            selection_seconds = time.perf_counter() - t
            t = time.perf_counter()
            # Refit selected settings so original fit timing excludes model selection.
            from .fuzzy import MVFCM
            fuzzy = MVFCM(c, seed, m=fuzzy.m).fit(train)
            fuzzy_seconds = time.perf_counter() - t
            diagnostics.append(fit_info(fuzzy, 'original', seconds=fuzzy_seconds))
            t = time.perf_counter()
            anchor = MVAnchor(c, seed).fit(train)
            anchor_seconds = time.perf_counter() - t
            diagnostics.append(fit_info(anchor, 'original', seconds=anchor_seconds))
            health_here = []
            for model_name, model, seconds in [('MVFCM',fuzzy,fuzzy_seconds),('MVAG',anchor,anchor_seconds)]:
                effective, confidence = health(model)
                health_here.append(dict(dataset=dataset, seed=seed, model=model_name, **quality(model.labels_,y[train_ids]),
                                        chosen_m=getattr(model,'m',np.nan), effective_clusters=effective, max_membership=confidence,
                                        converged=model.converged_, iterations=model.n_iter_, final_objective=model.objective_,
                                        seconds=seconds, n_train=len(train_ids), reduced_dims=json.dumps([x.shape[1] for x in train]),
                                        fuzzifier_qualified=qualified if model_name=='MVFCM' else True,
                                        view_weights=json.dumps(model.weights_.tolist())))
            candidates = [dict(dataset=dataset, seed=seed, **row) for row in candidates]
            context = dict(dataset=dataset, seed=seed, train=train, never=never, truth=y[train_ids], n_clusters=c,
                           train_ids=train_ids, never_ids=never_ids, fuzzy=fuzzy, anchor=anchor,
                           health=health_here, candidates=candidates, diagnostics=diagnostics,
                           selection_seconds=selection_seconds)
            with cache.open('wb') as f:
                pickle.dump(context,f,protocol=5)
            cells = np.empty((len(train),1),object)
            for v,x in enumerate(train): cells[v,0] = x
            savemat(directory/'preprocessed.mat',dict(X=cells,Y=y[train_ids]+1,train_indices=train_ids+1,never_indices=never_ids+1))
            pd.DataFrame(diagnostics).to_csv(directory/'base_fit_diagnostics.csv',index=False)
            health_rows.extend(health_here); candidate_rows.extend(candidates)
            pd.DataFrame(health_rows).to_csv(output/'base_health.csv',index=False)
            pd.DataFrame(candidate_rows).to_csv(output/'fuzzifier_search.csv',index=False)
            print(f'Health {dataset} seed={seed}: m={fuzzy.m:g}, fuzzy converged={fuzzy.converged_}, anchor converged={anchor.converged_}',flush=True)
    frame = pd.DataFrame(health_rows)
    frame.to_csv(output/'base_health.csv',index=False)
    pd.DataFrame(candidate_rows).to_csv(output/'fuzzifier_search.csv',index=False)
    table = health_table(frame)
    table.to_csv(output/'base_health_summary.csv',index=False)
    print('\nBASE HEALTH (before deletion experiments):\n'+table.to_string(index=False),flush=True)
    previous=json.loads((output/'health_manifest.json').read_text()) if (output/'health_manifest.json').exists() else {}
    (output/'health_manifest.json').write_text(json.dumps(dict(datasets=datasets,seeds=list(seeds),checksums=checksums,
        wall_seconds=previous.get('wall_seconds',0)+time.perf_counter()-started,python=sys.executable,threads=1),indent=2),encoding='utf-8')
    return frame

if __name__ == '__main__':
    p=argparse.ArgumentParser(); p.add_argument('--datasets',nargs='+'); p.add_argument('--seeds',nargs='+',type=int,default=list(range(5)))
    args=p.parse_args(); prepare(args.datasets,args.seeds)
