"""Time representative cells and print a per-package estimate (single process, nothing else running)."""
import json
import time

import numpy as np

from . import core, pkg_d
from .common import cold, make, matched_reference, singles, timed

OUT = core.OUTPUT


def probe(dataset):
    out = {}
    seed = 0
    for method, r in (('KEYED-RANDOM+DI', 0), ('RESERVOIR+DI', 5), ('RESERVOIR+SELF', 5), ('RESERVOIR+SELF', 10), ('PUBLIC', 0)):
        model, fit = timed(lambda: make(method, dataset, seed, multiple=r or 5))
        ctx = model.ctx
        member = set(map(int, model.graph_.anchor_ids_)) if method.startswith('KEYED') else set(getattr(model, 'reservoir_set_', ()))
        miss = next((int(i) for i in singles(ctx) if int(i) not in member), int(singles(ctx)[0]))
        _, miss_s = timed(lambda: model.update([miss]))
        key = f'{method} r={r}'
        out[key] = dict(fit_s=fit, miss_update_s=miss_s,
                        r_over_n=(len(model.reservoir_) / len(ctx['train_ids'])) if r else None, m=model.graph_.n_anchors)
    for s in (5, 10):
        ctx = core.context(dataset, seed, 'PUBLIC')
        try:
            model, fit = timed(lambda: pkg_d.Sisa(ctx, 'PUBLIC', s))
            _, single = timed(lambda: model.delete([int(singles(ctx)[0])]))
            out[f'SISA s={s}'] = dict(fit_s=fit, single_s=single)
        except pkg_d.Infeasible as error:
            out[f'SISA s={s}'] = dict(infeasible=str(error))
    if dataset in ('Handwritten', 'MNIST-10k', 'Reuters', 'NUS-WIDE-OBJ', core.YTF):
        reference, ctx = matched_reference(dataset, seed)
        _, matched = timed(lambda: reference.delete([int(singles(ctx)[4])]))
        out['matched_retrain_s'] = matched
    return out


def main(datasets=None):
    core.warm_graph()
    path = OUT / 'estimate_probe.json'
    results = json.loads(path.read_text()) if path.is_file() else {}
    for dataset in datasets or core.DATASETS:
        started = time.perf_counter()
        results[dataset] = probe(dataset)
        results[dataset]['probe_seconds'] = time.perf_counter() - started
        print(dataset, json.dumps(results[dataset], default=float), flush=True)
        (OUT / 'estimate_probe.json').write_text(json.dumps(results, indent=2, default=float))


if __name__ == '__main__':
    import sys
    main(sys.argv[1:] or None)
