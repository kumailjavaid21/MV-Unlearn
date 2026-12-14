"""Compact the owned RANDOM row cache when predicted excess reads pay for it."""
from dataclasses import dataclass
from functools import lru_cache
import time

import numpy as np

from diagnose import read
from protection import OUTPUT
from mvunlearn.v8.compact_graph import CompactGraph, RowCache
from mvunlearn.v8.history import fit_stream_start
from mvunlearn.v8.models import StreamModel


@dataclass(frozen=True)
class Costs:
    extra_gather_ms_per_retained_row_view_level: float
    compact_ms_per_original_row_view: float
    compact_ms_per_original_row_view_level: float


@lru_cache(maxsize=1)
def costs():
    return {row['dataset']: Costs(*(float(row[field]) for field in Costs.__dataclass_fields__))
            for row in read(OUTPUT/'rental_calibration.csv')}


def layers(cache):
    depth = 0
    while cache.parent is not None:
        depth += bool(cache.overrides)
        cache = cache.parent
    return depth


class RentalGraph(CompactGraph):
    def depths(self):
        return tuple(layers(cache) for cache in self.caches_)

    def row_delete_owned(self, requests, rng=None, mode='auto'):
        began = time.perf_counter()
        hit = any(i in self.anchor_slots_ for i in requests)
        before = sum(self.depths()) if hit else 0
        result = super().row_delete_owned(requests, rng=rng, mode=mode)
        try:
            result.__class__ = RentalGraph
            result.costs_ = self.costs_
            if result.dispatcher_path_ == 'rebuild' or result.compacted_views_:
                result.rent_ms_ = 0.
            elif hit:
                rates = result.costs_
                active = result.n_original_ - len(result.deleted_)
                result.rent_ms_ += rates.extra_gather_ms_per_retained_row_view_level*active*before
                price = result.n_original_ * (rates.compact_ms_per_original_row_view*len(result.caches_)
                         + rates.compact_ms_per_original_row_view_level*sum(result.depths()))
                if result.rent_ms_ >= price:
                    started = time.perf_counter()
                    ids = np.arange(result.n_original_)
                    result.caches_ = [RowCache(*cache.gather(ids)) for cache in result.caches_]
                    result.compacted_views_ = len(result.caches_)
                    result.compaction_seconds_ = time.perf_counter()-started
                    result.rent_ms_ = 0.
        except BaseException:
            self.deleted_.difference_update(map(int, requests))
            raise
        result.actual_update_seconds_ = time.perf_counter()-began
        return result


def attach(model, name, context):
    if name == 'RANDOM':
        model.graph_.__class__ = RentalGraph
        tables = costs()
        model.graph_.costs_ = tables.get(context['dataset'], tables['pooled'])
        model.graph_.rent_ms_ = 0.
    return model


def fixed_model(original, name, context):
    return attach(StreamModel(original, name, context), name, context)


def fit_fixed(context, name, original):
    model, elapsed = fit_stream_start(context, name, original, 'v8')
    return attach(model, name, context), elapsed
