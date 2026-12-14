"""Profile selected UPDATE calls while logging state sizes and discrete operations."""
from contextlib import ExitStack, contextmanager
import cProfile
import csv
import gc
from pathlib import Path
import pstats
import sys
import time
from unittest.mock import patch

import numpy as np
from sklearn.cluster import _kmeans

from mvunlearn.v5 import graph as spectral
from mvunlearn.v5.graph import RowCache
from mvunlearn.v6 import graph as old_graph
from mvunlearn.v8 import compact_graph as new_graph


def output_rows(path, rows):
    if rows:
        with path.open('x', newline='', encoding='utf-8') as stream:
            out = csv.DictWriter(stream, fieldnames=list(rows[0]))
            out.writeheader()
            out.writerows(rows)


def cache_sizes(graph):
    depths, patches, entries, roots = [], [], [], []
    for cache in graph.caches_:
        depth = patch_depth = count = 0
        while cache.parent is not None:
            depth += 1
            patch_depth += bool(cache.overrides)
            count += len(cache.overrides)
            cache = cache.parent
        depths.append(depth)
        patches.append(patch_depth)
        entries.append(count)
        roots.append(len(cache.order))
    return dict(overlay_depth=max(depths), patch_depth=max(patches), patch_entries=sum(entries),
                base_rows_per_view=min(roots), n_views=len(roots))


class CountingRng:
    def __init__(self, rng, meter):
        self.rng = rng
        self.meter = meter

    def integers(self, *args, **kwargs):
        self.meter.draws += 1
        return self.rng.integers(*args, **kwargs)


class Meter:
    def __init__(self, dataset, method, version, frozen, prefix):
        self.identity = dict(dataset=dataset, method=method, implementation=version, seed=0)
        hits = [i for i in sorted(frozen) if frozen[i]['hit']=='True']
        self.hits = set(hits)
        self.early_hits, self.late_hits = set(hits[:10]), set(hits[-10:])
        self.prefix = prefix
        self.active = False
        self.profiles = {}
        self.events = []
        self.sizes = []
        self.compactions = []
        self.ambient = []
        self.probe = np.ones((620,620)) if method=='PUBLIC' else None
        self.probe_result = np.empty_like(self.probe) if self.probe is not None else None
        self.gc_time = 0.
        self.gc_started = None

    def group(self, position):
        if position in self.early_hits:
            return 'first_10_hits'
        if position in self.late_hits:
            return 'last_10_hits'
        if position in self.hits:
            return ''
        if position <= 200:
            return 'miss_positions_1_to_200'
        if position > 1800:
            return 'miss_positions_1801_to_2000'
        return ''

    def gc_event(self, phase, info):
        if self.active:
            if phase == 'start':
                self.gc_started = time.perf_counter()
            elif self.gc_started is not None:
                self.gc_time += time.perf_counter()-self.gc_started
                self.gc_started = None
                self.gc_runs[info['generation']] += 1
                self.gc_collected += info['collected']

    def gather(self, original):
        meter = self

        def capture(cache, ids):
            if not meter.active:
                return original(cache, ids)
            start = time.perf_counter()
            result = original(cache, ids)
            meter.gather_time += time.perf_counter()-start
            meter.gather_calls += 1
            meter.gather_rows += len(ids)
            return result

        return capture

    def sampler(self, original):
        def capture(n, anchors, deleted, count, rng):
            start = time.perf_counter()
            result = original(n, anchors, deleted, count, CountingRng(rng, self))
            self.sampler_time += time.perf_counter()-start
            return result

        return capture

    def camera(self, key, original):
        def capture(*args, **kwargs):
            start = time.perf_counter()
            result = original(*args, **kwargs)
            if self.active:
                self.operation_time[key] += time.perf_counter()-start
            return result

        return capture

    def eigen(self, original):
        def capture(*args, **kwargs):
            if self.active:
                self.eigen_drivers.append(kwargs.get('driver') or 'evr')
            return original(*args, **kwargs)

        return capture

    def lloyd(self, original):
        def capture(*args, **kwargs):
            result = original(*args, **kwargs)
            if self.active:
                self.lloyd_iterations.append(result[3])
            return result

        return capture

    def dispatcher_read(self, original):
        def capture(path, *args, **kwargs):
            if not self.active or path.name != 'dispatcher.json':
                return original(path, *args, **kwargs)
            start = time.perf_counter()
            result = original(path, *args, **kwargs)
            self.dispatcher_io += time.perf_counter()-start
            self.dispatcher_reads += 1
            return result

        return capture

    def update(self, model, index, position, n):
        before_graph = model.graph_
        before = cache_sizes(before_graph)
        counts = gc.get_count()
        key = self.group(position)
        profile = self.profiles.get(key)
        if key and profile is None:
            profile = self.profiles[key] = cProfile.Profile()
        self.gather_time = self.sampler_time = self.gc_time = 0.
        self.gather_calls = self.gather_rows = self.draws = self.gc_collected = 0
        self.gc_runs = [0, 0, 0]
        self.dispatcher_io = 0.
        self.dispatcher_reads = 0
        self.eigen_drivers = []
        self.lloyd_iterations = []
        self.operation_time = dict(fork=0., dispatcher_features=0., compaction_check=0.)
        if profile is not None:
            profile.enable()
        self.active = True
        cpu = time.process_time()
        start = time.perf_counter()
        try:
            output = model.delete([index])
        finally:
            elapsed = time.perf_counter()-start
            cpu = time.process_time()-cpu
            self.active = False
            if profile is not None:
                profile.disable()
        graph = output.graph_
        after = cache_sizes(graph)
        compaction = getattr(graph, 'compaction_seconds_', 0.)
        self.events.append(dict(**self.identity, position=position, n_retained=n-position, hit=output.hit_, path=output.path_,
             utc_epoch_seconds=time.time(),
             profile_window=key, update_ms=1000*elapsed, cpu_ms=1000*cpu,
             overlay_depth_before=before['overlay_depth'], patch_depth_before=before['patch_depth'],
             overlay_depth_after=after['overlay_depth'], patch_depth_after=after['patch_depth'],
             affected_rows=graph.rows_recomputed_, view_rows_recomputed=graph.view_rows_recomputed_,
             gather_ms=1000*self.gather_time, gather_calls=self.gather_calls, gather_rows=self.gather_rows,
             sampler_draws=self.draws, sampler_ms=1000*self.sampler_time,
             fork_ms=1000*self.operation_time['fork'], dispatcher_features_ms=1000*self.operation_time['dispatcher_features'],
             dispatcher_file_read_ms=1000*self.dispatcher_io, dispatcher_file_reads=self.dispatcher_reads,
             compaction_check_ms=1000*self.operation_time['compaction_check'], compaction_ms=1000*compaction,
             compaction_views=getattr(graph, 'compacted_views_', 0),
             fusion_iterations=graph.profile_['fusion_iterations'], fusion_ms=1000*graph.profile_['fusion_seconds'],
             no_separate_polish=True, eigen_calls=len(self.eigen_drivers), eigen_driver=';'.join(self.eigen_drivers),
             eigen_iterations='not exposed',
             eigen_start_vector='no explicit start vector accepted by scipy.linalg.eigh',
             eigen_ms=1000*graph.profile_['eigen_seconds'],
             spectral_kmeans_iterations=int(graph.n_iter_-graph.anchor_iterations_-graph.profile_['fusion_iterations']),
             lloyd_iterations_all_starts=';'.join(map(str,self.lloyd_iterations)),
             lloyd_iterations_total=sum(self.lloyd_iterations),
             spectral_kmeans_ms=1000*graph.profile_['spectral_kmeans_seconds'],
             gc_count_before=';'.join(map(str, counts)), gc_count_after=';'.join(map(str, gc.get_count())),
             gc_collections_gen0=self.gc_runs[0], gc_collections_gen1=self.gc_runs[1], gc_collections_gen2=self.gc_runs[2],
             gc_objects_collected=self.gc_collected, gc_ms=1000*self.gc_time))
        if key or position % 50 == 0 or compaction:
            self.sizes.append(dict(**self.identity, position=position, hit=output.hit_, profile_window=key,
                                   n_retained=n-position, **after, deleted_ids=len(graph.deleted_),
                                   graph_deleted_set_bytes=sys.getsizeof(graph.deleted_),
                                   reference_deleted_set_shared=output.deleted_ is graph.deleted_,
                                   reference_deleted_set_bytes=0 if output.deleted_ is graph.deleted_ else sys.getsizeof(output.deleted_),
                                   anchor_slots=len(graph.anchor_slots_), anchor_ids=0 if graph.anchor_ids_ is None else len(graph.anchor_ids_),
                                   persistent_masks=0, anchor_history_entries=0, dispatcher_log_entries=0,
                                   event_log_entries=len(graph.events_), allowed_read_ids=len(graph.allowed_reads_),
                                   request_counter=getattr(output, 'requests', getattr(output, 'requests_', None)),
                                   graph_bookkeeping_bytes=sys.getsizeof(vars(graph)),
                                   model_bookkeeping_bytes=sys.getsizeof(vars(output)),
                                   copied_cross_statistics_bytes=sum(graph.cross_[i][j].nbytes for i in range(len(graph.cross_))
                                       for j in range(i,len(graph.cross_))),
                                   compaction_bookkeeping_fields=2 if self.identity['implementation']=='v8' else 0))
        if self.probe is not None and key and position % 20 == 0:
            t = time.perf_counter()
            for _ in range(8):
                np.add(self.probe, self.probe, out=self.probe_result)
            array_ms = (time.perf_counter()-t)*1000
            t = time.perf_counter()
            sum(range(65536))
            self.ambient.append(dict(**self.identity, position=position, window=key, array_probe_ms=array_ms,
                                     integer_probe_ms=(time.perf_counter()-t)*1000))
        return output, elapsed

    def compaction_samples(self, model, position, n):
        if self.identity['method'] != 'RANDOM' or position not in (50,250,500,750,1000,1250,1500,1750,2000):
            return
        graph = model.graph_
        active = graph.active_ids()
        size = cache_sizes(graph)
        for variant, ids in [('all_stable_rows', np.arange(n)), ('retained_rows', active)]:
            start = time.perf_counter()
            materialized = [RowCache(*cache.gather(ids)) for cache in graph.caches_]
            elapsed = time.perf_counter()-start
            self.compactions.append(dict(**self.identity, position=position, selection=variant, rows=len(ids),
                                         materialized_bytes=sum(c.order.nbytes+c.distances.nbytes for c in materialized),
                                         **size, compaction_ms=1000*elapsed))

    def export(self):
        rows = []
        for window, profile in self.profiles.items():
            count = sum(r['profile_window']==window for r in self.events)
            for (file, line, function), (primitive, total, internal, cumulative, _) in pstats.Stats(profile).stats.items():
                rows.append(dict(**self.identity, window=window, n_requests=count, file=file, line=line, function=function,
                                 primitive_calls=primitive, calls=total, self_ms=1000*internal, cumulative_ms=1000*cumulative,
                                 cumulative_ms_per_request=1000*cumulative/count))
        for suffix, values in (('profile',rows), ('containers',self.sizes), ('requests',self.events),
                               ('compactions',self.compactions), ('ambient',self.ambient)):
            output_rows(self.prefix.with_name(self.prefix.name+f'_{suffix}.csv'), values)


@contextmanager
def instrumentation(dataset, method, version, frozen, prefix):
    meter = Meter(dataset, method, version, frozen, prefix)
    with ExitStack() as stack:
        stack.enter_context(patch.object(RowCache, 'gather', meter.gather(RowCache.gather)))
        stack.enter_context(patch.object(old_graph, 'joint_replacements', meter.sampler(old_graph.joint_replacements)))
        stack.enter_context(patch.object(new_graph, 'replacements', meter.sampler(new_graph.replacements)))
        stack.enter_context(patch.object(old_graph.GraphModel, 'cost_features', meter.camera('dispatcher_features', old_graph.GraphModel.cost_features)))
        stack.enter_context(patch.object(old_graph.GraphModel, 'fork', meter.camera('fork', old_graph.GraphModel.fork)))
        stack.enter_context(patch.object(new_graph.CompactGraph, 'fork_owned', meter.camera('fork', new_graph.CompactGraph.fork_owned)))
        stack.enter_context(patch.object(new_graph, 'cache_depth', meter.camera('compaction_check', new_graph.cache_depth)))
        stack.enter_context(patch.object(spectral, 'eigh', meter.eigen(spectral.eigh)))
        stack.enter_context(patch.object(_kmeans, '_kmeans_single_lloyd', meter.lloyd(_kmeans._kmeans_single_lloyd)))
        stack.enter_context(patch.object(Path, 'read_text', meter.dispatcher_read(Path.read_text)))
        gc.callbacks.append(meter.gc_event)
        stack.callback(gc.callbacks.remove, meter.gc_event)
        yield meter
    meter.export()
