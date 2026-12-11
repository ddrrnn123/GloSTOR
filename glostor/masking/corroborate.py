"""Cross-section corroboration. In the aligned canvas, the sections of a case vote on where tissue is: tissue a slide's own
mask missed is recovered, small pieces that no other section shows are removed, and pale IHC tissue is grown where at least
two other sections show tissue. The "layout" is the case's agreed tissue map, used only to decide what is corroborated."""
import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment
from skimage.morphology import disk
from skimage.segmentation import watershed

import config
from .align import warp_labels


def match_fraction(a, b, min_iou=0.3):
    """Share of pieces matched one-to-one between two label images."""
    (na, nb) = (a.max(), b.max())
    if na == 0 or nb == 0:
        return 0.0
    inter = np.zeros((na + 1, nb + 1))
    np.add.at(inter, (a.ravel(), b.ravel()), 1)
    iou = inter / np.maximum(inter.sum(1, keepdims=True) + inter.sum(0, keepdims=True) - inter, 1)
    (r, c) = linear_sum_assignment(-iou[1:, 1:])
    return float((iou[1:, 1:][r, c] >= min_iou).sum() / max(na, nb))


def choose_layout(pieces_in_anchor, candidates):
    """The section whose pieces agree best with the others seeds the layout."""
    scores = {r: np.mean([match_fraction(pieces_in_anchor[r], pieces_in_anchor[s]) for s in pieces_in_anchor if s != r] or [0]) for r in candidates}
    return (max(scores, key=scores.get), scores)


def _groups(mask, merge_um=150):
    r = max(1, int(merge_um / config.MASK_UM_PX / 2))
    (lab, _) = ndi.label(ndi.binary_dilation(mask, iterations=r))
    return lab * mask


def add_consensus_tissue(layout, tissue_in_anchor, near_um=300, min_votes=2, min_frac=0.3, min_mm2=0.5, tolerance_um=200):
    """Add tissue to the layout that several other sections show but the seed section lacks."""
    near = ndi.distance_transform_edt(layout == 0) * config.MASK_UM_PX <= near_um
    votes = np.zeros(layout.shape, np.int32)
    grow = max(1, int(tolerance_um / config.MASK_UM_PX))
    for t in tissue_in_anchor.values():
        g = _groups(t)
        lonely = np.setdiff1d(np.unique(g[(g > 0) & ~near]), np.unique(g[(g > 0) & near]))
        if len(lonely):
            votes += ndi.binary_dilation(np.isin(g, lonely), iterations=grow)
    need = max(min_votes, int(np.ceil(min_frac * len(tissue_in_anchor))))
    (lab, n) = ndi.label(votes >= need)
    out = layout.copy()
    for k in range(1, n + 1):
        comp = lab == k
        if comp.sum() >= min_mm2 * 1000000.0 / config.MASK_UM_PX ** 2:
            out[comp & (out == 0)] = out.max() + 1
    return out


def drop_unsupported_pieces(layout, tissue_in_anchor, min_frac=0.25, min_sections=4, near_um=300):
    """Remove layout pieces that few sections show."""
    n = int(layout.max())
    if n == 0 or len(tissue_in_anchor) < min_sections:
        return (layout, [])
    grow = max(1, int(near_um / config.MASK_UM_PX))
    seen = {k: 0 for k in range(1, n + 1)}
    for t in tissue_in_anchor.values():
        reach = ndi.binary_dilation(t, iterations=grow)
        for k in range(1, n + 1):
            if (reach & (layout == k)).any():
                seen[k] += 1
    need = min_frac * len(tissue_in_anchor)
    keep = [k for k in range(1, n + 1) if seen[k] >= need]
    dropped = [(k, seen[k], len(tissue_in_anchor)) for k in range(1, n + 1) if k not in keep]
    if not dropped:
        return (layout, [])
    out = np.zeros_like(layout)
    for (new_id, k) in enumerate(keep, start=1):
        out[layout == k] = new_id
    return (out, dropped)


def recover_tissue(pool, tissue, layout_here, min_overlap=0.5, max_mm2=5.0, near_um=300):
    """Add candidate tissue where the layout says tissue should be."""
    if layout_here.max() == 0:
        return (np.zeros_like(tissue), 0.0)
    candidate = pool & ~tissue
    if not candidate.any():
        return (np.zeros_like(tissue), 0.0)
    (comps, n) = ndi.label(candidate)
    out = np.zeros_like(tissue)
    px_mm2 = config.MASK_UM_PX ** 2 / 1000000.0
    inside = layout_here > 0
    objs = ndi.find_objects(comps)
    pieces = [(sl, comps[sl] == i + 1) for (i, sl) in enumerate(objs)]
    pieces = [(sl, p) for (sl, p) in pieces if p.sum() * px_mm2 <= max_mm2]
    layout_labels = [k for k in range(1, int(layout_here.max()) + 1) if (layout_here == k).any()]
    near = np.full((len(pieces), len(layout_labels)), np.inf)
    for (j, k) in enumerate(layout_labels):
        d = ndi.distance_transform_edt(layout_here != k)
        for (i, (sl, p)) in enumerate(pieces):
            near[i, j] = d[sl][p].min() * config.MASK_UM_PX
    for (i, (sl, p)) in enumerate(pieces):
        d = np.sort(near[i])
        if inside[sl][p].mean() >= min_overlap or (d[0] <= near_um and (len(d) == 1 or d[1] > near_um)):
            out[sl][p] = True
    return (out, float(out.sum() * px_mm2))


def rescue_moved(labels, layout_here, n_layout, max_move_um=2500, max_area_ratio=4.0):
    """Match a piece that moved on the slide to the unmatched layout piece it resembles."""
    present = set(np.unique(labels)) - {0}
    missing = [k for k in range(1, n_layout + 1) if k not in present and (layout_here == k).any()]
    extras = [k for k in present if k > n_layout]
    if not missing or not extras:
        return labels
    cen = lambda m: np.array(ndi.center_of_mass(m))
    pairs = []
    for e in extras:
        me = labels == e
        for k in missing:
            mk = layout_here == k
            ratio = me.sum() / mk.sum()
            dist = np.linalg.norm(cen(me) - cen(mk)) * config.MASK_UM_PX
            if dist <= max_move_um and 1 / max_area_ratio <= ratio <= max_area_ratio:
                pairs.append((dist, e, k))
    (used_e, used_k, out) = (set(), set(), labels.copy())
    for (_, e, k) in sorted(pairs):
        if e not in used_e and k not in used_k:
            out[labels == e] = k
            used_e.add(e)
            used_k.add(k)
    left = sorted(set(extras) - used_e)
    for (i, e) in enumerate(left, start=n_layout + 1):
        out[labels == e] = i
    return out


def label_by_layout(tissue, layout_here, max_assign_um=300, min_extra_mm2=0.3, allow_extra=True):
    """Give every tissue pixel the label of its layout piece; unexplained tissue gets a new label."""
    n_layout = int(layout_here.max())
    out = np.zeros(tissue.shape, np.int32)
    if not n_layout:
        return (rescue_moved(out, layout_here, n_layout), n_layout)
    seeds = np.where(tissue, layout_here, 0).astype(np.int32)
    missing = [k for k in range(1, n_layout + 1) if not (seeds == k).any() and (layout_here == k).any()]
    if missing:
        (dist, idx) = ndi.distance_transform_edt(~tissue, return_indices=True)
        for k in missing:
            piece = layout_here == k
            d = dist[piece]
            if len(d) and d.min() * config.MASK_UM_PX <= max_assign_um:
                j = np.argmin(d)
                (ys, xs) = np.nonzero(piece)
                seeds[idx[0][ys[j], xs[j]], idx[1][ys[j], xs[j]]] = k
    if seeds.any():
        out = watershed(np.zeros(tissue.shape, np.uint8), markers=seeds, mask=tissue).astype(np.int32)
    (leftover, nl) = ndi.label(tissue & (out == 0))
    if nl and (out > 0).any():
        (_, idx) = ndi.distance_transform_edt(out == 0, return_indices=True)
        dist_to_assigned = ndi.distance_transform_edt(out == 0)
        for (k, sl) in enumerate(ndi.find_objects(leftover), start=1):
            comp = leftover[sl] == k
            d = dist_to_assigned[sl][comp]
            if d.min() * config.MASK_UM_PX <= max_assign_um:
                (ys, xs) = np.nonzero(comp)
                j = int(np.argmin(d))
                (y, x) = (ys[j] + sl[0].start, xs[j] + sl[1].start)
                out[sl][comp] = out[idx[0][y, x], idx[1][y, x]]
    (rest, n) = ndi.label(tissue & (out == 0))
    extra = n_layout
    min_px = min_extra_mm2 * 1000000.0 / config.MASK_UM_PX ** 2
    for (k, sl) in enumerate(ndi.find_objects(rest), start=1):
        comp = rest[sl] == k
        if comp.sum() >= min_px:
            extra += 1
            out[sl][comp] = extra
    out = rescue_moved(out, layout_here, n_layout)
    if not allow_extra:
        out[out > n_layout] = 0
    return (out, n_layout)


def drop_uncorroborated(labels, layout_labels, W_s, canvas_shape, others_in_canvas, min_votes=1, tol_um=300, min_overlap=0.25):
    """Drop pieces outside the layout that no other section shows."""
    extras = [int(k) for k in np.unique(labels) if k and int(k) not in layout_labels]
    if not extras or not others_in_canvas:
        return (labels, 0.0)
    in_canvas = warp_labels(np.where(np.isin(labels, extras), labels, 0).astype(np.int32), W_s, canvas_shape)
    r = max(1, int(tol_um / config.MASK_UM_PX))
    (out, dropped) = (labels.copy(), 0)
    for k in extras:
        here = in_canvas == k
        votes = 0
        if here.any():
            grown = ndi.binary_dilation(here, iterations=r)
            need = min_overlap * here.sum()
            votes = sum((1 for t in others_in_canvas if (t & grown).sum() >= need))
        if votes < min_votes:
            dropped += int((labels == k).sum())
            out[labels == k] = 0
    return (out, float(dropped * config.MASK_UM_PX ** 2 / 1000000.0))


def grow_into_support(labels, candidate, others_in_section, min_support=2, trim_um=70, close_um=70):
    """Grow into candidate tissue where enough other sections show tissue."""
    if not labels.any() or len(others_in_section) < min_support:
        return (labels, 0)
    support = np.sum(others_in_section, axis=0)
    allowed = candidate & (support >= min_support) & (labels == 0)
    lab = labels > 0
    add = ndi.binary_propagation(lab, mask=allowed | lab) & ~lab
    r = int(round(trim_um / config.MASK_UM_PX))
    if r and add.any():
        add = ndi.binary_opening(add, structure=disk(r))
        add = ndi.binary_propagation(lab, mask=add | lab) & ~lab
    r = int(round(close_um / config.MASK_UM_PX))
    if r:
        pad = r + 1
        closed = ndi.binary_closing(np.pad(lab | add, pad), structure=disk(r))[pad:-pad, pad:-pad]
        add |= ndi.binary_fill_holes(closed | lab | add) & (support >= min_support) & ~lab
    if not add.any():
        return (labels, 0)
    out = watershed(np.zeros(labels.shape, np.uint8), markers=labels, mask=lab | add).astype(labels.dtype)
    out[lab] = labels[lab]
    return (out, int(add.sum()))


def attach_fragments(labels, candidates, max_um=150, max_mm2=0.1):
    """Attach small left-out mask fragments to the nearest piece."""
    if not labels.any():
        return (labels, 0)
    (dist, idx) = ndi.distance_transform_edt(labels == 0, return_indices=True)
    (lab, n) = ndi.label(candidates & (labels == 0))
    if not n:
        return (labels, 0)
    k = np.arange(1, n + 1)
    small = ndi.sum(np.ones_like(lab), lab, k) <= max_mm2 * 1000000.0 / config.MASK_UM_PX ** 2
    near = ndi.minimum(dist, lab, k) * config.MASK_UM_PX <= max_um
    add = np.isin(lab, k[small & near])
    out = labels.copy()
    out[add] = labels[idx[0][add], idx[1][add]]
    return (out, int(add.sum()))
