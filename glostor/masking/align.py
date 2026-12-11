"""Coarse alignment of all sections of a case to one canvas (the anchor section's thumbnail with a margin).
Each section is placed by a search over rotations and shifts, refined with ECC (enhanced correlation coefficient) on blurred
tissue masks, which does not depend on the stain."""
import cv2
import numpy as np
from scipy import ndimage as ndi

import config

ECC_SCALE = 4                       # ECC runs on thumbnails reduced 4x (about 34 um/px)


def _h(M):
    return np.vstack([M, [0, 0, 1]])


def _small(mask):
    (h, w) = mask.shape
    m = cv2.resize(mask.astype(np.float32), (max(1, w // ECC_SCALE), max(1, h // ECC_SCALE)), interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(m, (0, 0), 3)


def _dice(a, b):
    return 2 * (a & b).sum() / max(1, a.sum() + b.sum())


def warp_labels(lab, M_dst_to_src, shape):
    """Nearest-neighbour warp of a label image."""
    return cv2.warpAffine(lab.astype(np.float32), M_dst_to_src[:2], (shape[1], shape[0]), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP).astype(np.int32)


def _ecc(tmpl_small, mask, W, canvas_mask, motion=cv2.MOTION_AFFINE):
    """ECC refinement, kept only if tissue Dice improves."""
    S = np.diag([ECC_SCALE, ECC_SCALE, 1.0])
    d0 = _dice(canvas_mask, warp_labels(mask, W, canvas_mask.shape) > 0)
    try:
        Ws = (np.linalg.inv(S) @ W @ S)[:2].astype(np.float32)
        (_, Ws) = cv2.findTransformECC(tmpl_small, _small(mask), Ws, motion, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-05), None, 5)
        W2 = S @ _h(Ws.astype(np.float64)) @ np.linalg.inv(S)
        d2 = _dice(canvas_mask, warp_labels(mask, W2, canvas_mask.shape) > 0)
        if d2 > d0:
            return (W2, d2)
    except cv2.error:
        pass
    return (W, d0)


def _search_inits(canvas_mask, mask, shift_frac=0.25):
    ca = np.array(ndi.center_of_mass(canvas_mask))[::-1]
    cs = np.array(ndi.center_of_mass(mask))[::-1]
    (ys, xs) = np.nonzero(canvas_mask)
    ext = np.array([xs.max() - xs.min(), ys.max() - ys.min()], float)
    for deg in (0, 90, 180, 270):
        t = np.deg2rad(deg)
        R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
        for fx in (-shift_frac, 0, shift_frac):
            for fy in (-shift_frac, 0, shift_frac):
                W = np.eye(3)
                (W[:2, :2], W[:2, 2]) = (R, cs - R @ (ca + ext * [fx, fy]))
                yield (f'rot{deg}', W)


def _search(tmpl, mask, canvas_mask, min_gain=0.05):
    """Best rigid or affine fit over several rotations and shifts."""
    best = {}
    for (name, W) in _search_inits(canvas_mask, mask):
        (W, d) = _ecc(tmpl, mask, W, canvas_mask, cv2.MOTION_EUCLIDEAN)
        if d > best.get(name, (None, -1.0))[1]:
            best[name] = (W, d)
    rigid = max(best, key=lambda n: best[n][1])
    refined = {n: _ecc(tmpl, mask, W, canvas_mask) for (n, (W, _)) in best.items()}
    name = max(refined, key=lambda n: refined[n][1])
    if refined[name][1] < refined[rigid][1] + min_gain:
        name = rigid
    return (refined[name][0], refined[name][1], name)


def align_case(case, tissue, anchor, min_dice=0.6, margin_um=500, max_canvas_factor=3):
    """Returns ({stem: canvas-to-section transform}, {stem: info with tissue Dice}, canvas shape)."""
    H, Wd = tissue[anchor].shape
    lo, hi = np.array([0.0, 0.0]), np.array([Wd, H], float)
    m = margin_um / config.MASK_UM_PX
    lo = np.maximum(lo - m, [-(max_canvas_factor - 1) / 2 * Wd, -(max_canvas_factor - 1) / 2 * H])
    hi = np.minimum(hi + m, [(max_canvas_factor + 1) / 2 * Wd, (max_canvas_factor + 1) / 2 * H])
    off = np.floor(lo)
    shape = (int(np.ceil(hi[1] - off[1])), int(np.ceil(hi[0] - off[0])))
    C2A = np.array([[1, 0, off[0]], [0, 1, off[1]], [0, 0, 1]])
    canvas = warp_labels(tissue[anchor], C2A, shape) > 0
    tmpl = _small(canvas)
    out, info = {anchor: C2A}, {anchor: dict(init="anchor", dice=1.0)}
    for s in tissue:
        if s == anchor:
            continue
        W, _, name = _search(tmpl, tissue[s], canvas)
        W, d = _ecc(tmpl, tissue[s], W, canvas)
        out[s], info[s] = W, dict(init=f"search_{name}", dice=round(float(d), 3))
    _research_against_consensus(tissue, out, info, canvas, min_dice)
    return out, info, shape


def _research_against_consensus(tissue, W, info, canvas, max_dice, min_voters=3, voter_dice=0.7):
    """Search again, against the majority tissue, for sections that fit the anchor poorly."""
    voters = [s for s in W if info[s]['dice'] >= voter_dice]
    poor = [s for s in W if info[s]['dice'] < max_dice]
    if len(voters) < min_voters or not poor:
        return
    cons = np.mean([warp_labels(tissue[s], W[s], canvas.shape) > 0 for s in voters], 0) >= 0.5
    if not cons.any():
        return
    tmpl = _small(cons)
    for s in poor:
        d_now = _dice(cons, warp_labels(tissue[s], W[s], canvas.shape) > 0)
        (W2, d2, name) = _search(tmpl, tissue[s], cons)
        if d2 > d_now + 0.05:
            W[s] = W2
            d_anchor = _dice(canvas, warp_labels(tissue[s], W2, canvas.shape) > 0)
            info[s] = dict(init=f'consensus_{name}', dice=round(float(d_anchor), 3))

