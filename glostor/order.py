"""5-6 Tracks and section order.
A track is one glomerulus followed through the sections of a stack: every section's outlines are moved straight into the
frame of the stack's best-connected section (one registration each) and linked in a chain at IoU >= 0.3; tracks on >= 3
sections are kept. Its size on a section = radius of the outline's own (unwarped) area, with each stain's median offset
removed. The order of a stack is the one in which every track is closest to rising then falling in size (sum over tracks
of the squared misfit of the best unimodal fit to radius / track mean); orders are equal up to reversal."""
import os, sys, itertools
import numpy as np
from .fine import to_ref
import config as C


def tracks_for(out, polys, order, case):
    """polys: section -> (image, [Polygon]). Greedy link in order, each object to the track whose last outline overlaps best."""
    ref = polys[order[len(order) // 2]][0]
    T = []
    for s in order:
        im, ps = polys[s]
        W = [to_ref(out, p, case, im, ref) for p in ps]
        cand = []
        for j, w in enumerate(W):
            if w is None or w.is_empty: continue
            for k, t in enumerate(T):
                g = t[-1][2]
                if t[-1][0] == s or not g.intersects(w): continue
                inter = g.intersection(w).area; iou = inter / (g.area + w.area - inter)
                if iou >= C.TRACK_IOU: cand.append((iou, j, k))
        used_j, used_k = set(), set()
        for iou, j, k in sorted(cand, reverse=True):
            if j in used_j or k in used_k: continue
            used_j.add(j); used_k.add(k); T[k].append((s, j, W[j], ps[j].area))
        for j, w in enumerate(W):
            if j not in used_j and w is not None and not w.is_empty: T.append([(s, j, w, ps[j].area)])
    return T, ref


def iso(y):
    v, w = [], []
    for x in y:
        v.append(float(x)); w.append(1.0)
        while len(v) > 1 and v[-2] > v[-1]:
            v[-2] = (v[-2] * w[-2] + v[-1] * w[-1]) / (w[-2] + w[-1]); w[-2] += w[-1]; v.pop(); w.pop()
    return np.repeat(v, np.array(w, int))


def unimodal_sse(y):
    y = np.asarray(y, float); best = np.inf
    for k in range(len(y)):
        up = iso(y[:k + 1]); down = iso(y[k + 1:][::-1])[::-1] if k + 1 < len(y) else np.array([])
        if k + 1 < len(y) and down[0] > up[-1]: continue
        best = min(best, ((y - np.concatenate([up, down])) ** 2).sum())
    return best


def canon(secs): return [p for p in itertools.permutations(secs) if p[0] < p[-1]]


def induce(order, secs):
    p = [s for s in order if s in secs]
    return tuple(p if p[0] < p[-1] else p[::-1])


def order_cost(T, order):
    c = 0.0
    for t in T:
        y = [t[s] for s in order if s in t]
        if len(y) >= C.MIN_TRACK: c += unimodal_sse(np.array(y) / np.mean(y))
    return c


def search_orders(T, ss, rng=None):
    """Costs of orders of sections ss (up to reversal). Each track's cost depends only on the order of its own sections,
    so it is tabulated once per track and looked up. Exact (all orders) for len(ss) <= EXACT_MAX; otherwise insertion-move
    local search from 200 random starts, keeping every order visited. Returns ({order: cost}, exact)."""
    T = [t for t in T if len(t) >= C.MIN_TRACK]
    tabs = []
    for t in T:
        st = tuple(sorted(t)); tab = {}
        for q in canon(st):
            y = np.array([t[s] for s in q]); tab[q] = unimodal_sse(y / y.mean())
        tabs.append((set(st), tab))
    def cost(p): return sum(tab[induce(p, st)] for st, tab in tabs)
    if len(ss) <= C.EXACT_MAX: return {p: cost(p) for p in canon(ss)}, True
    rng = rng or np.random.default_rng(0); seen = {}
    def canon1(p): return tuple(p) if p[0] < p[-1] else tuple(p[::-1])
    for _ in range(200):
        p = list(rng.permutation(ss)); c = cost(canon1(p)); seen[canon1(p)] = c; better = True
        while better:
            better = False
            for i in range(len(p)):
                for j in range(len(p)):
                    if i == j: continue
                    q = p[:i] + p[i + 1:]; q.insert(j, p[i]); k = canon1(q)
                    if k not in seen: seen[k] = cost(k)
                    if seen[k] < c - 1e-12: p, c, better = q, seen[k], True
    return seen, False
