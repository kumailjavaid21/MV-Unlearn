"""Selective downstream oracle given the already fitted post-deletion anchors."""
import numpy as np
from scipy.spatial.distance import cdist

from ..v5.graph import RowCache
from ..v6.graph import nearest, rows


def boundary_ties(graph):
    """Original-fit metadata for stable raw slot ordering at equal distances."""
    ties = []
    for view, anchors in zip(graph.views_, graph.anchors_):
        width = min(graph.k + 1, len(anchors))
        if width == len(anchors):
            ties.append(np.zeros(len(view), dtype=bool))
            continue
        top = np.partition(cdist(view, anchors, 'sqeuclidean'), (width - 1, width), axis=1)
        ties.append(top[:, width - 1] == top[:, width])
    return ties


def update(original, changed_anchors, changed_permutations, requests, original_boundary_ties):
    """Apply the exact selective update in the new model's raw slot ordering.

    The fitted anchors and aligned permutations are inputs supplied by the
    oracle. Their optimization is deliberately outside this timing boundary.
    """
    if all(np.array_equal(a, b) for a, b in zip(original.anchors_, changed_anchors)):
        # Dynamic alignment still recomputes its overlap after the removals as
        # in the exact row-delete route. No retained row needs recomputation.
        result = original.row_delete(requests, mode='incremental')
        aligned_changes = np.zeros(original.n_anchors, dtype=bool)
        for view, anchors in enumerate(changed_anchors):
            aligned_changes |= np.any(anchors[original.permutations_[view]] != anchors[changed_permutations[view]], axis=1)
        return result, int(aligned_changes.sum()), 0
    result = original.fork()
    result.anchors_ = changed_anchors
    result.permutations_ = changed_permutations
    result.dynamic_alignment = False
    result.deleted_.update(map(int, requests))
    active = result.active_ids()
    kept_affected = np.zeros(original.n_original_, dtype=bool)
    changed_slots = np.zeros(original.n_anchors, dtype=bool)
    old_orders, old_distances, view_affected = [], [], []
    permutations = list(zip(original.permutations_, changed_permutations))
    for view, (before_perm, after_perm) in enumerate(permutations):
        before = original.anchors_[view][before_perm]
        after = changed_anchors[view][after_perm]
        moved = np.any(before != after, axis=1)
        changed_slots |= moved
        moved_raw = after_perm[moved]

        # Translate OLD raw slot IDs, through alignment, to NEW raw IDs.
        old_to_new = np.empty_like(before_perm)
        old_to_new[before_perm] = after_perm
        new_to_old = np.argsort(old_to_new)
        for j in range(view, len(permutations)):
            other_before, other_after = permutations[j]
            other_mapping = np.empty_like(other_before)
            other_mapping[other_before] = other_after
            converted = original.cross_[view][j][np.ix_(new_to_old, np.argsort(other_mapping))]
            result.cross_[view][j] = converted
            result.cross_[j][view] = converted.T

        all_ids = np.arange(original.n_original_)
        order, distance = original.caches_[view].gather(all_ids)
        order = old_to_new[order]
        order_by_distance_and_id = np.lexsort((order, distance), axis=1)
        order = np.take_along_axis(order, order_by_distance_and_id, axis=1)
        distance = np.take_along_axis(distance, order_by_distance_and_id, axis=1)
        old_orders.append(order)
        old_distances.append(distance)
        # Lemma 2, extended to the stable raw-index tie rule. A tied
        # outsider can enter the top k+1 when alignment reorders raw IDs.
        affected = np.isin(order[active], moved_raw).any(axis=1)
        if len(moved_raw):
            new_distance = cdist(original.views_[view][active], changed_anchors[view][moved_raw], 'sqeuclidean')
            cutoff = distance[active, -1, None]
            affected |= np.any((new_distance < cutoff) | ((new_distance == cutoff) &
                               (moved_raw[None, :] < order[active, -1, None])), axis=1)
        if not np.array_equal(old_to_new, all_ids[:original.n_anchors]):
            affected |= original_boundary_ties[view][active]
            affected |= np.any(distance[active, 1:] == distance[active, :-1], axis=1)
        indices = active[affected]
        kept_affected[indices] = True
        view_affected.append(indices)

    affected = np.flatnonzero(kept_affected)
    combined = np.r_[requests, affected]
    # Convert OLD inputs without reordering ties before their subtraction.
    # The old weight assignment (including stable tie order) is already
    # represented by the cached nearest sequence in the old raw index space.
    before_rows = []
    for view, (before_perm, after_perm) in enumerate(permutations):
        a, d = original.caches_[view].gather(combined)
        old_to_new = np.empty_like(before_perm)
        old_to_new[before_perm] = after_perm
        before_rows.append(rows(old_to_new[a], d, original.n_anchors))
    result._statistics(before_rows, -1)
    result.caches_ = []
    for view, indices in enumerate(view_affected):
        if len(indices):
            old_orders[view][indices], old_distances[view][indices] = nearest(original.views_[view][indices],
                                                                           changed_anchors[view], original.k)
        result.caches_.append(RowCache(old_orders[view], old_distances[view]))
    result._statistics([rows(order[affected], distance[affected], original.n_anchors)
                        for order, distance in zip(old_orders, old_distances)], 1)
    result.downstream()
    return result, int(changed_slots.sum()), len(affected)
