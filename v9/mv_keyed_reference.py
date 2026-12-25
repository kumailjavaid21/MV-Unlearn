"""Reference for KEYED-RANDOM (canonical, fully dynamic record anchors). Tested; port the logic, not the speed.
State = function of (retained records, record ids, secret key) only.  Z: list of V arrays, rows = records."""
import hashlib, hmac
import numpy as np
from scipy.spatial.distance import cdist
Q = 1e13

def priorities(ids, key):                     # 64-bit PRF value of the record id, never of its position or of n
    return np.array([int.from_bytes(hmac.new(key, str(int(i)).encode(), hashlib.sha256).digest()[:8], 'big')
                     for i in ids], dtype=np.uint64)

def priority_order(ids, key):                 # largest priority first, ties to the smaller id
    return np.lexsort((ids, ~priorities(ids, key)))

def nearest(x, a, k=5):                       # a must be given in RANK order: distance ties go to the smaller rank
    d = cdist(x, a, 'sqeuclidean'); o = np.argsort(d, axis=1, kind='stable')[:, :k+1]
    return o, np.take_along_axis(d, o, axis=1)

def weights(o, d):                            # Eq. (1); (k+1)-th neighbour only sets the cutoff
    k = o.shape[1]-1; u = np.maximum(d[:, [k]]-d[:, :k], 0); s = u.sum(1, keepdims=True)
    return o[:, :k], np.divide(u, s, out=np.full_like(u, 1/k), where=s > 1e-24)

def cross(rows, m):                           # integer blocks C[v,u], v<=u
    C = {}
    for i in range(len(rows)):
        for j in range(i, len(rows)):
            (oi, wi), (oj, wj) = rows[i], rows[j]
            p = np.rint(wi[:, :, None]*wj[:, None, :]*Q).astype(np.int64); M = np.zeros((m, m), np.int64)
            np.add.at(M, (np.broadcast_to(oi[:, :, None], p.shape), np.broadcast_to(oj[:, None, :], p.shape)), p); C[i, j] = M
    return C

class KeyedAnchors:
    """Physical slots are stable storage; `rank` is the canonical slot order used for ties, Psi, votes and release."""
    def __init__(s, Z, ids, key, m, live=None, k=5):
        s.Z, s.ids, s.m, s.V, s.k = Z, np.asarray(ids), m, len(Z), k
        n = len(s.ids); s.live = np.ones(n, bool) if live is None else live.copy()
        s.order = priority_order(s.ids, key); s.pos = np.empty(n, int); s.pos[s.order] = np.arange(n)
        s.slot = s.order[s.live[s.order]][:m].copy(); s._rank(); L = np.flatnonzero(s.live)
        s.nn = [[np.zeros((n, k+1), int), np.zeros((n, k+1))] for _ in Z]
        for v in range(s.V): s.nn[v][0][L], s.nn[v][1][L] = s._near(v, L)
        s.C = cross(s._rows(L), m)
    def _rank(s):
        s.phys = np.argsort(s.pos[s.slot]); s.rank = np.empty(s.m, int); s.rank[s.phys] = np.arange(s.m)
    def _near(s, v, idx):
        o, d = nearest(s.Z[v][idx], s.Z[v][s.slot[s.phys]], s.k); return s.phys[o], d
    def _rows(s, idx): return [weights(o[idx], d[idx]) for o, d in s.nn]
    def _add(s, idx, sign):
        if len(idx):
            for q, M in cross(s._rows(idx), s.m).items(): s.C[q] += sign*M
    def update(s, delete=(), insert=()):
        S, T = np.asarray(delete, int), np.asarray(insert, int)      # positions
        assert s.live[S].all() and not s.live[T].any() and s.live.sum()-len(S)+len(T) >= s.m
        s._add(S, -1); s.live[S] = False; R = np.flatnonzero(s.live)  # R: rows already counted in s.C
        s.live[T] = True; top = s.order[s.live[s.order]][:s.m]
        J = np.flatnonzero(~np.isin(s.slot, top))                    # changed physical slots
        if len(J):
            s.slot[J] = top[~np.isin(top, s.slot)]; s._rank(); hit = np.zeros(len(R), bool)
            for v in range(s.V):
                o, d = s.nn[v][0][R], s.nn[v][1][R]; hit |= np.isin(o, J).any(1)
                hit |= (cdist(s.Z[v][R], s.Z[v][s.slot[J]], 'sqeuclidean') <= d[:, [-1]]).any(1)   # <= keeps every tie
            B = R[hit]; s._add(B, -1)
            for v in range(s.V): s.nn[v][0][B], s.nn[v][1][B] = s._near(v, B)
            s._add(B, 1)
        for v in range(s.V):
            if len(T): s.nn[v][0][T], s.nn[v][1][T] = s._near(v, T)
        s._add(T, 1); return len(J)
    def canonical(s):                         # what Psi, the vote and the audit must see
        p = s.phys; L = np.flatnonzero(s.live)
        return dict(anchor_ids=s.ids[s.slot[p]], C={q: M[np.ix_(p, p)] for q, M in s.C.items()},
                    rows=[(s.rank[o], w) for o, w in s._rows(L)])

def equal(a, b):
    return (np.array_equal(a['anchor_ids'], b['anchor_ids']) and all(np.array_equal(a['C'][q], b['C'][q]) for q in a['C'])
            and all(np.array_equal(x[0], y[0]) and np.array_equal(x[1], y[1]) for x, y in zip(a['rows'], b['rows'])))

if __name__ == '__main__':                    # self-test, with many duplicated records so that distance ties occur
    ok = tot = hits = ties = 0
    for t in range(30):
        g = np.random.default_rng(t); n, m = 400, 40; dup = g.integers(0, n//2, n) if t % 2 else np.arange(n)
        Z = [np.round(g.normal(size=(n, d)), 1)[dup] for d in (3, 8)]; ids = np.sort(g.choice(10**6, n, replace=False)); key = b'%d' % t
        live = g.random(n) < .8; a = KeyedAnchors(Z, ids, key, m, live)
        for _ in range(8):
            L, D = np.flatnonzero(a.live), np.flatnonzero(~a.live)
            hits += a.update(g.choice(L, g.integers(0, 12), replace=False), g.choice(D, min(len(D), g.integers(0, 12)), replace=False)) > 0
            R = np.flatnonzero(a.live); b = KeyedAnchors([z[R] for z in Z], ids[R], key, m)      # cold: sees retained data only
            ok += equal(a.canonical(), b.canonical()); tot += 1
            ties += sum(int((np.diff(d[R], axis=1) == 0).any(1).sum()) for _, d in a.nn)
    print(f'{ok}/{tot} states equal to a cold fit; {hits} updates changed anchors; {ties} rows had exact distance ties')
