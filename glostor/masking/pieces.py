"""Tissue mask -> separate pieces of tissue on one slide, artifact removal, and the final footprint with a margin.
Piece labels are only a working device for the cross-section steps; they carry no identity and are not written out."""
import numpy as np
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu
from skimage.measure import regionprops
from skimage.morphology import disk

import config
from .methods import clean, mm2_to_px


def extract_pieces(mask, rgb=None, merge_um=150, min_mm2=0.1, rel_min=0.0, edge_max_width_um=150, dark_gray_max=100, return_rejected=False):
    """Label tissue pieces: join fragments, reject thin edge objects and dark debris, apply a minimum area."""
    radius = max(1, int(merge_um / config.MASK_UM_PX / 2))
    (groups, _) = ndi.label(ndi.binary_dilation(mask, disk(radius)))
    lab = groups * mask
    (H, W) = mask.shape
    gray = None if rgb is None else rgb.mean(2)
    (rejected, candidates) = ([], [])
    for p in regionprops(lab):
        (y0, x0, y1, x1) = p.bbox
        on_border = y0 <= 2 or x0 <= 2 or y1 >= H - 2 or (x1 >= W - 2)
        if on_border and p.minor_axis_length * config.MASK_UM_PX < edge_max_width_um:
            rejected.append((p.label, 'edge'))
        elif gray is not None and np.median(gray[p.coords[:, 0], p.coords[:, 1]]) < dark_gray_max:
            rejected.append((p.label, 'dark'))
        else:
            candidates.append(p)
    largest = max((p.area for p in candidates), default=0)
    out = np.zeros(lab.shape, np.int32)
    k = 0
    for p in sorted(candidates, key=lambda p: (p.bbox[1], p.bbox[0])):
        if p.area >= max(mm2_to_px(min_mm2), rel_min * largest):
            k += 1
            out[p.coords[:, 0], p.coords[:, 1]] = k
        else:
            rejected.append((p.label, 'small'))
    return (out, rejected) if return_rejected else out


def relabel(lab):
    """Number labels left to right."""
    props = sorted(regionprops(lab), key=lambda p: (p.bbox[1], p.bbox[0]))
    out = np.zeros_like(lab)
    for (k, p) in enumerate(props, start=1):
        out[p.coords[:, 0], p.coords[:, 1]] = k
    return out


def reject_border_artifacts(pieces, max_solidity=0.45, band_um=400, band_frac=0.3):
    """Drop scan-edge bands and coverslip lines."""
    (H, W) = pieces.shape
    out = pieces.copy()
    for p in regionprops(pieces):
        (y0, x0, y1, x1) = p.bbox
        (top, left, bottom, right) = (y0 <= 2, x0 <= 2, y1 >= H - 2, x1 >= W - 2)
        band = (top or bottom) and (y1 - y0) * config.MASK_UM_PX < band_um and (x1 - x0 > band_frac * W) or ((left or right) and (x1 - x0) * config.MASK_UM_PX < band_um and (y1 - y0 > band_frac * H))
        if (top or left or bottom or right) and (p.solidity < max_solidity or (top and bottom) or (left and right) or band):
            out[out == p.label] = 0
    return relabel(out)


def resegment_oversized(pieces, rgb, max_mm2=30):
    """Re-threshold a piece too large to be tissue (stained background)."""
    out = pieces.copy()
    gray = rgb.mean(2)
    for p in regionprops(pieces):
        if p.area < mm2_to_px(max_mm2):
            continue
        region = pieces == p.label
        sub = region & (gray < threshold_otsu(gray[region]))
        out[region] = 0
        new = extract_pieces(clean(sub, 2, 0.02, 0.005), rgb)
        out[new > 0] = new[new > 0] + out.max()
    return relabel(out)


def add_pale_pieces(pieces, pale_mask, rgb, gap_um=150, join_um=400, join_max_frac=0.25):
    """Add tissue found only by the pale mask."""
    r = max(1, int(gap_um / config.MASK_UM_PX))
    near = ndi.binary_dilation(pieces > 0, disk(r))
    (lab, _) = ndi.label(pale_mask)
    touching = np.unique(lab[near & (lab > 0)])
    residual = pale_mask & ~np.isin(lab, touching)
    new = extract_pieces(residual, rgb)
    largest = max((p.area for p in regionprops(pieces)), default=0)
    (dist, idx) = ndi.distance_transform_edt(pieces == 0, return_indices=True)
    out = pieces.copy()
    for p in regionprops(new):
        (ys, xs) = (p.coords[:, 0], p.coords[:, 1])
        i = dist[ys, xs].argmin()
        nearest = pieces[idx[0][ys[i], xs[i]], idx[1][ys[i], xs[i]]]
        if dist[ys[i], xs[i]] * config.MASK_UM_PX <= join_um and p.area < join_max_frac * (pieces == nearest).sum():
            out[ys, xs] = nearest
        elif p.area >= 0.1 * largest and p.solidity >= 0.5:
            out[ys, xs] = out.max() + 1
    return relabel(out)


def footprints(pieces, merge_um=150, margin_um=100):
    """Close and fill each piece and add a margin; pixels claimed twice go to the nearer piece."""
    close_r = max(1, int(merge_um / config.MASK_UM_PX / 2))
    margin_r = max(1, int(margin_um / config.MASK_UM_PX))
    pad = close_r + margin_r + 1
    (H, W) = pieces.shape
    union = np.zeros((H, W), bool)
    for (k, sl) in enumerate(ndi.find_objects(pieces), start=1):
        if sl is None:
            continue
        (y0, y1) = (max(0, sl[0].start - pad), min(H, sl[0].stop + pad))
        (x0, x1) = (max(0, sl[1].start - pad), min(W, sl[1].stop + pad))
        c = np.pad(pieces[y0:y1, x0:x1] == k, close_r)
        c = ndi.binary_erosion(ndi.binary_dilation(c, disk(close_r)), disk(close_r))
        c = ndi.binary_dilation(ndi.binary_fill_holes(c), disk(margin_r))[close_r:-close_r, close_r:-close_r]
        union[y0:y1, x0:x1] |= c
    (_, idx) = ndi.distance_transform_edt(pieces == 0, return_indices=True)
    return np.where(union, pieces[idx[0], idx[1]], 0).astype(np.int32)


def glass_colour(rgb):
    """Slide background colour: per-channel 97th percentile."""
    return tuple((int(v) for v in np.percentile(rgb.reshape(-1, 3), 97, axis=0)))


def clean_pieces(mask, rgb, pale=None):
    """The per-slide mask as labelled pieces."""
    pieces = resegment_oversized(reject_border_artifacts(extract_pieces(mask, rgb)), rgb)
    if pale is None:
        return pieces
    return reject_border_artifacts(add_pale_pieces(pieces, pale, rgb))
