"""E4 on a verified, locally staged academic multi-view dataset."""
from copy import copy
import json
from pathlib import Path
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.io import loadmat

from ..eval.metrics import quality
from ..v3.anchors import public_anchors, public_seed
from ..v4.protocol import Preprocessor, split
from ..v6 import factory
from ..v6.factory import Spec, anchor_count, build
from ..v6.graph import GraphModel
from ..v6.protocol import DIPrep
from ..v6_1.statistics import hodges_lehmann
from ..v7 import reservoir
from ..v7.references import Reference
from ..v7.reservoir import Reservoir, alignment
from .audit import E1, observe_solver, test_case, write_json
from .budget import check, deadline
from .compact_graph import CompactGraph
from .efficiency import timed
from .ginart_adapters_fast import read_only_bank
from .models import StreamModel
from .protection import OUTPUT, ROOT, digest


NAME = 'YouTubeFace_sel_fea'
PROPOSED = [('PUBLIC','PUBLIC'),('RANDOM','DI'),('RANDOM','PUBLIC'),
            ('RESERVOIR','DI'),('RESERVOIR','PUBLIC')]


def validated_data(path):
    import h5py
    if h5py.is_hdf5(path):
        with h5py.File(path, 'r') as container:
            labels = container['Y'][()]
            arrays = [container[ref][()] for ref in container['X'][()].flat]
    else:
        content = {key.lower(): value for key, value in loadmat(path).items() if not key.startswith('__')}
        labels = next((content[key] for key in ('y', 'gt', 'labels', 'label', 'truth') if key in content), None)
        cell = next((content[key] for key in ('x', 'fea', 'features', 'views', 'data') if key in content), None)
        if labels is None or cell is None or cell.dtype.kind != 'O':
            raise ValueError('Expected a MATLAB cell array of views and a label vector')
        arrays = list(cell.flat)
    labels = np.asarray(labels).squeeze()
    if labels.ndim != 1 or len(labels) < 100_000 or not np.isfinite(labels).all():
        raise ValueError(f'Invalid large-dataset label shape {labels.shape}')
    classes, labels = np.unique(labels, return_inverse=True)
    features = []
    for field in arrays:
        if field.ndim != 2 or len(labels) not in field.shape:
            raise ValueError(f'Invalid view shape {field.shape}')
        value = field if field.shape[0] == len(labels) else field.T
        if not np.isfinite(value).all():
            raise ValueError('Non-finite features in the large dataset')
        features.append(value)
    return features, labels, dict(n=len(labels), view_count=len(features), view_dims=[x.shape[1] for x in features],
        classes=len(classes), bytes=path.stat().st_size, sha256=digest(path), path=path.relative_to(ROOT).as_posix())


def context_for(features, truth, seed, prep):
    public, train, never, _ = split(truth, seed)
    if prep == 'DI':
        transform = DIPrep(NAME).fit(features)
        result = transform.transform(features)
        views = dict(public=[x[public] for x in result], train=[x[train] for x in result], never=[x[never] for x in result])
    else:
        transform = Preprocessor(seed, 50).fit([x[public] for x in features])
        views = dict(public=transform.raw_transform([x[public] for x in features]),
                     train=transform.transform([x[train] for x in features]),
                     never=transform.transform([x[never] for x in features]))
    return dict(dataset=NAME, seed=seed, prep=prep, identifier=f'{NAME}_{prep}_50_{seed}',
                directory=str(OUTPUT / 'E4'), truth=truth[train], public_truth=truth[public],
                n_clusters=len(np.unique(truth)), n_init=3, n_shadows=0, train_ids=train, public_ids=public,
                never_ids=never, population=len(truth), **views)


def initial(context, name, m=None, scope='target'):
    prep, seed = context['prep'], context['seed']
    spec = Spec('RANDOM' if name == 'RESERVOIR' else name, prep, 20)
    if m is None:
        m = anchor_count(context, spec)[0]
    if name == 'RESERVOIR':
        bank = read_only_bank((NAME, seed, scope), context['population'])
        return Reservoir(context, context['train'], context['train_ids'], m, 5, scope, bank).fit()
    if name == 'PUBLIC':
        anchors = public_anchors(context['public'], m, seed, context['n_init'])
        perms = alignment(context['public'], anchors)
        graph = GraphModel(context['n_clusters'], public_seed(seed, 'spectral'), anchors, permutations=perms).fit(context['train'])
        graph.spec_, graph.fit_seed_, graph.anchor_state_, graph.m_cap_reason_ = spec, seed, None, 'large fixed public'
    else:
        graph = build(context, context['train'], spec, scope, m=m)
    model = object.__new__(Reference)
    model.ctx_, model.prep = context, prep
    model.views_, model.ids_, model.deleted_ = context['train'], context['train_ids'], set()
    model.graph_, model.m, model.seed = graph, m, graph.seed
    model.requests_, model.hit_, model.path_ = 0, False, 'initial'
    model.method = {'PUBLIC':'ROW-DELETE','RANDOM':'R-DELETE','NONPRIVATE':'MATCHED-RETRAIN'}[name]
    model.origin_ = SimpleNamespace(anchor_state_=graph.anchor_state_, fit_seed_=graph.fit_seed_, n_anchors=m, spec_=graph.spec_)
    return model


def audit_large(context, name, model):
    n = len(context['train_ids'])
    seed = context['seed']
    order = np.random.default_rng(public_seed(seed, 'deletion')).permutation(n)
    priority = np.random.default_rng(public_seed(seed, 'v8_E1_train_probes')).permutation(n)
    never = np.random.default_rng(public_seed(seed, 'v8_E1_never_probes')).permutation(len(context['never_ids']))
    if name == 'PUBLIC':
        requests = [('single_1', order[:1]), ('single_2', order[1:2])]
    else:
        members = model.reservoir_set_ if name == 'RESERVOIR' else model.graph_.anchor_slots_
        requests = [('single_hit', [next(int(i) for i in order if i in members)]),
                    ('single_miss', [next(int(i) for i in order if i not in members)])]
    requests += [('batch_1pct', order[:round(n*.01)]), ('batch_5pct', order[:round(n*.05)]),
                 ('batch_10pct', order[:round(n*.10)])]
    rows = []
    with observe_solver() as solver:
        for case, deleted in requests:
            check()
            updated = StreamModel(model, name, context).delete(deleted)
            changed = updated
            if name == 'RESERVOIR':
                changed = updated.reservoir_state
                changed.path_ = updated.path_
            rows.extend(test_case(context, name, model, changed, case, deleted, solver[-1], solver, priority, never, True))
    return rows


def measure(context, name, model, matched_times):
    seed, n = context['seed'], len(context['truth'])
    singles = np.random.default_rng(public_seed(seed, 'v6_main_singles')).choice(n, 50, replace=False)
    batches = np.random.default_rng(public_seed(seed, 'deletion')).permutation(n)
    queries = np.random.default_rng(public_seed(seed, 'v8_label_one')).permutation(n)
    requests = [('single', j, [int(i)]) for j, i in enumerate(singles, 1)]
    requests += [(f'batch_{pct}pct', 1, batches[:round(n*pct/100)]) for pct in (1, 5)]
    for kind, request, deleted in requests:
        new = StreamModel(model, name, context)
        _, update_seconds = timed(lambda: new.delete(deleted))
        query = next(int(i) for i in queries if i not in new.deleted_)
        _, one_seconds = timed(lambda: new.label_one(query))
        _, all_seconds = timed(new.label)
        # Same architecture, using the frozen or post-deletion anchors/keys.
        _, own_seconds = timed(new.reservoir_rebuild if name == 'RESERVOIR' else new.graph_.rebuild)
        matched, fresh = matched_times.get((kind, request), (None, None))
        yield dict(dataset=NAME, seed=seed, method=name, prep=context['prep'], n_train=n, n_anchors=model.m,
            request_type=kind, request=request, hit=new.hit_, n_deleted=len(deleted), update_seconds=update_seconds,
            label_one_seconds=one_seconds, label_all_seconds=all_seconds, own_refit_seconds=own_seconds,
            matched_seconds=matched, fresh_seconds=fresh)


def optional_ginart(features, truth, destination):
    from ..v7 import ginart_adapters
    from . import oracle
    from .ginart_adapters_fast import adapter_scope
    fast_valid = json.loads((OUTPUT/'E2/E2a_validation.json').read_text(encoding='utf-8'))['fast_validated']
    if not fast_valid or deadline() - time.monotonic() < 2 * 3600:
        write_json(destination / 'ginart_status.json', dict(status='skipped',
            reason='Less than two hours of compute remained or the fast variant did not pass validation.'))
        return False
    rows = []
    specs = {**ginart_adapters.SPECS, NAME: (len(truth),)}
    with adapter_scope(), patch.object(ginart_adapters, 'SPECS', specs):
        for seed in range(3):
            context = context_for(features, truth, seed, 'PUBLIC')
            n = len(context['truth'])
            singles = np.random.default_rng(public_seed(seed, 'v6_main_singles')).choice(n, 50, replace=False)[:10]
            for method in ('Q','DC'):
                model, fit_time = timed(lambda: ginart_adapters.GinartPipeline(context, method))
                ties = oracle.boundary_ties(model.graph_)
                for number, row_id in enumerate(singles, 1):
                    request = np.array([int(row_id)])
                    changed, seconds = timed(lambda: model.delete(request))
                    (_, slots, affected), lower_bound = timed(lambda: oracle.update(
                        model.graph_, changed.graph_.anchors_, changed.graph_.permutations_, request, ties))
                    rows.append(dict(dataset=NAME, seed=seed, prep='PUBLIC', method=method, request=number,
                        update_seconds=seconds, oracle_seconds=lower_bound, train_seconds=fit_time,
                        changed_slots=slots, affected_rows=affected, m=model.m, n_train=n, retrain=changed.hit_))
                    pd.DataFrame(rows).to_csv(destination / 'ginart.csv', index=False)
    write_json(destination / 'ginart_status.json', dict(status='complete', rows=len(rows)))
    return True


def run(path):
    if json.loads((E1 / 'status.json').read_text(encoding='utf-8'))['status'] != 'pass':
        raise RuntimeError('E4 requires a passing E1 audit')
    with patch(__name__+'.GraphModel', CompactGraph), patch.object(factory, 'GraphModel', CompactGraph), \
         patch.object(reservoir, 'GraphModel', CompactGraph):
        return large_experiment(path)


def large_experiment(path):
    destination = OUTPUT / 'E4'
    destination.mkdir(exist_ok=True)
    started = time.perf_counter()
    features, truth, provenance = validated_data(Path(path))
    found = destination / 'acquisition.json'
    if found.is_file():
        acquisition = json.loads(found.read_text(encoding='utf-8'))
        provenance['url'] = acquisition.get('url')
    public_ids, train_ids, never_ids, _ = split(truth, 0)
    provenance.update(n_public=len(public_ids), n_train=len(train_ids), n_never=len(never_ids))
    write_json(destination / 'data_validation.json', provenance)
    scores, timings, audits, scaling, summaries, retraining = [], [], [], [], [], []
    contexts_by_seed = {}
    fitted = {}
    for seed in range(5):
        check()
        print(f'E4 preparing seed {seed}', flush=True)
        contexts = {prep: context_for(features, truth, seed, prep) for prep in ('DI','PUBLIC')}
        contexts_by_seed[seed] = contexts
        for name, prep in [('NONPRIVATE','PUBLIC'),('NONPRIVATE','DI'),*PROPOSED]:
            context = contexts[prep]
            model, _ = timed(lambda: initial(context, name))
            scores.append(dict(dataset=NAME, seed=seed, method=name, prep=prep, n_train=len(context['truth']),
                               n_anchors=model.m, **quality(model.label(), context['truth'])))
            if (name, prep) != ('NONPRIVATE','DI'):
                fitted[(seed,name,prep)] = model
            pd.DataFrame(scores).to_csv(destination / 'utility_seeds.csv', index=False)
            print(f'E4 seed {seed} {name}+{prep}: utility recorded', flush=True)

    frame = pd.DataFrame(scores)
    ref = frame.query('method=="NONPRIVATE" and prep=="PUBLIC"').set_index('seed')
    for (name, prep), group in frame.groupby(['method', 'prep']):
        for metric in ('acc','nmi','ari'):
            sample = group.set_index('seed')[metric]
            summaries.append(dict(dataset=NAME, study='utility', method=name, prep=prep, metric=metric, n=len(sample),
                                  mean=sample.mean(), sd=sample.std(ddof=1), inference='descriptive paired HL at n=5',
                                  reference_method='NONPRIVATE', reference_prep='PUBLIC',
                                  **hodges_lehmann((sample-ref[metric]).to_numpy())))
    pd.DataFrame(summaries).to_csv(destination / 'summary.csv', index=False)

    for name, prep in (('PUBLIC','PUBLIC'),('RANDOM','DI'),('RESERVOIR','DI')):
        audits.extend(audit_large(contexts_by_seed[0][prep], name, fitted[(0,name,prep)]))
        pd.DataFrame(audits).to_csv(destination / 'exactness.csv', index=False)
        print(f'E4 {name}+{prep}: five audit cases recorded', flush=True)

    for seed, contexts in contexts_by_seed.items():
        control = fitted.pop((seed,'NONPRIVATE','PUBLIC'))
        n = len(contexts['PUBLIC']['truth'])
        singles = np.random.default_rng(public_seed(seed, 'v6_main_singles')).choice(n, 50, replace=False)
        fresh = copy(control)
        fresh.method = 'FRESH-RETRAIN'
        refits = {}
        for request, record in enumerate(singles, 1):
            if request % 10 == 0:
                _, matched_seconds = timed(lambda: control.delete([int(record)]))
                _, fresh_seconds = timed(lambda: fresh.delete([int(record)]))
                refits[('single', request)] = matched_seconds, fresh_seconds
                retraining.append(dict(dataset=NAME, seed=seed, method='NONPRIVATE', prep='PUBLIC',
                    n_train=n, n_anchors=control.m, request_type='single', request=request, n_deleted=1,
                    matched_seconds=matched_seconds, fresh_seconds=fresh_seconds))
                pd.DataFrame(retraining).to_csv(destination / 'retraining.csv', index=False)
                print(f'E4 seed {seed} NONPRIVATE reference request {request}: both refits recorded', flush=True)
        for name, prep in PROPOSED:
            context = contexts[prep]
            model = fitted.pop((seed,name,prep))
            for record in measure(context, name, model, refits):
                timings.append(record)
                pd.DataFrame([record]).to_csv(destination / 'efficiency.csv', mode='a', header=len(timings) == 1, index=False)
                if record['request_type'] == 'single' and record['request'] % 10 == 0:
                    print(f'E4 seed {seed} {name}+{prep}: {record["request"]}/50 single-request timings', flush=True)

    fixed_m = int(frame.n_anchors.iloc[0])
    for seed in range(3):
        contexts = contexts_by_seed[seed]
        n = len(contexts['PUBLIC']['truth'])
        order = np.random.default_rng(public_seed(seed, 'v5_scaling_nested')).permutation(n)
        for name, prep in PROPOSED:
            context = contexts[prep]
            for size in (7500, 15000, 30000, n):
                indices = order[:size]
                sub = dict(context, train=[view[indices] for view in context['train']], train_ids=context['train_ids'][indices],
                           truth=context['truth'][indices])
                fit, _ = timed(lambda: initial(sub, name, fixed_m, 'scaling'))
                selected = np.random.default_rng(public_seed(seed, 'v5_scaling_single', size)).choice(size, 50, replace=False)
                for request, index in enumerate(selected):
                    trial = StreamModel(fit, name, sub)
                    changed, seconds = timed(lambda: trial.delete([int(index)]))
                    record = dict(dataset=NAME, seed=seed, prep=prep, method=name, n_train=size, n_anchors=fit.m, request=request,
                        request_type='single', update_seconds=seconds, hit=changed.hit_, r_fraction=5*fit.m/size if name=='RESERVOIR' else None)
                    scaling.append(record)
                    pd.DataFrame([record]).to_csv(destination / 'scaling.csv', mode='a', header=len(scaling) == 1, index=False)
                print(f'E4 seed {seed} {name}+{prep}: 50 scaling requests at {size:,}', flush=True)
    scaling_frame = pd.DataFrame(scaling)
    summary = scaling_frame.groupby(['dataset','method','prep','n_train','n_anchors'], as_index=False).agg(
        mean_update_seconds=('update_seconds','mean'), hit_fraction=('hit','mean'), r_fraction=('r_fraction','first'),
        n_seeds=('seed','nunique'), n_requests=('request','size'))
    summary.to_csv(destination/'scaling_summary.csv', index=False)
    run_ginart = optional_ginart(features, truth, destination)
    from .memory import run_large
    complete_memory = run_large(deadline(), run_ginart)
    write_json(destination / 'status.json', dict(status='complete', elapsed_seconds=time.perf_counter()-started,
        utility_rows=len(scores), timing_rows=len(timings), scaling_rows=len(scaling), audit_rows=len(audits),
        audit_failures=sum(not row['equal'] for row in audits), ginart_run=run_ginart, complete_memory=complete_memory))
