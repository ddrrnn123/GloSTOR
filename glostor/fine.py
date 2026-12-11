"""Applying a saved registration (register.py npz) to points and outlines, and one-to-one glomerulus matching."""
import os, sys
import numpy as np, cv2
from scipy.ndimage import map_coordinates
from shapely.geometry import Polygon
from shapely.ops import transform
from .data import section_of
import config as C

_CACHE = {}


def load_fine(out, case, a, b):
    k = (out, case, a, b)
    if k not in _CACHE:
        f = os.path.join(out, 'cases', case, 'fine', f'{a}_to_{b}.npz')
        _CACHE[k] = dict(np.load(f)) if os.path.exists(f) else None
    return _CACHE[k]


def map_points(P, F, use_field=True):
    """Nx2 points in a's 10x PNG px -> b's 10x PNG px."""
    A, S = F['A'], int(F['S'])
    s = (P @ A[:, :2].T + A[:, 2]) / S
    if not use_field: return s * S
    u = F['u'].astype(np.float32)
    q = s.copy()
    for _ in range(20):
        d = np.stack([map_coordinates(u[c], [q[:, 1], q[:, 0]], order=1, mode='nearest') for c in (0, 1)], 1)
        q = s - d
    return q * S


def warp_poly(p, F, use_field=True):
    return transform(lambda x, y: tuple(map_points(np.column_stack([x, y]), F, use_field).T), p).buffer(0)


def to_ref(out, p, case, im, ref):
    """Polygon on image im -> reference image frame (10x PNG px), directly with one registration."""
    if im == ref: return p
    a, b = sorted([im, ref], key=section_of)
    F = load_fine(out, case, a, b)
    if F is None: return None
    if im == a: return warp_poly(p, F)
    # b -> a: q in b small px; s = q + u(q); then inverse affine
    A, S = F['A'].astype(np.float64), int(F['S'])
    Ai = np.linalg.inv(np.vstack([A, [0, 0, 1]]))
    u = F['u'].astype(np.float32)
    def rev(xy):
        q = (xy / S).astype(np.float32)
        d = np.stack([cv2.remap(u[c], q[:, 0:1], q[:, 1:2], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[:, 0] for c in (0, 1)], 1)
        s = (q + d) * S
        return s @ Ai[:2, :2].T + Ai[:2, 2]
    parts = [Polygon(rev(np.asarray(g.exterior.coords))).buffer(0) for g in getattr(p, 'geoms', [p]) if not g.is_empty]
    return max(parts, key=lambda g: g.area) if parts else None


def match(Pa, Pb, min_iou=C.MATCH_IOU):
    """Greedy one-to-one IoU matching. Returns [(i, j, iou)] with iou >= min_iou."""
    cand = []
    for i, p in enumerate(Pa):
        for j, q in enumerate(Pb):
            if not p.intersects(q): continue
            inter = p.intersection(q).area
            iou = inter / (p.area + q.area - inter)
            if iou >= min_iou: cand.append((iou, i, j))
    used_i, used_j, out = set(), set(), []
    for iou, i, j in sorted(cand, reverse=True):
        if i in used_i or j in used_j: continue
        used_i.add(i); used_j.add(j); out.append((i, j, iou))
    return out
