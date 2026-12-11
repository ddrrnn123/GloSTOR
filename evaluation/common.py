"""Annotations used for scoring (never read by the pipeline), and shared helpers."""
import json
import os
import sys

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import config as C  # noqa: E402

Image.MAX_IMAGE_PIXELS = None


def hand_outlines_table(cases=None):
    """Hand glomerulus (capsule) outlines, polygons in 10x slide-PNG px."""
    H = pd.concat([pd.read_csv(os.path.join(C.HAND_DIR, f)) for f in ('structural_outlines.csv', 'ihc_outlines.csv')],
                  ignore_index=True)
    return H if cases is None else H[H.case.isin(cases)]


def hand_stacks():
    """Hand stacks (cutting levels); '*' marks IHC sections."""
    return pd.read_csv(os.path.join(C.HAND_DIR, 'hand_stacks.csv'))


def regions():
    """Annotated regions: region_id, case, image, stain, x0, y0 (10x px), um_per_px, n_G (see DATA.md)."""
    return pd.read_csv(os.path.join(C.HAND_SEG_DIR, 'regions.csv'))


def region_labels(region_id):
    return np.asarray(Image.open(os.path.join(C.HAND_SEG_DIR, 'labels', region_id + '.png'))).astype(np.int32)


def region_area(region_id):
    """True where the annotators looked (10x px, region grid)."""
    return np.asarray(Image.open(os.path.join(C.HAND_SEG_DIR, 'area', region_id + '.png')).convert('L')) > 0


def cut_to_region(prob5x, r):
    """A whole-slide probability map (5x) cut to one annotated region, zero outside the annotated area."""
    area = region_area(r.region_id)
    w, h = max(1, round(area.shape[1] * .5)), max(1, round(area.shape[0] * .5))
    x0, y0 = int(r.x0) // 2, int(r.y0) // 2
    out = np.zeros((h, w), np.uint8)
    sub = prob5x[y0:y0 + h, x0:x0 + w]
    out[:sub.shape[0], :sub.shape[1]] = sub
    outside = np.asarray(Image.fromarray(~area).resize((w, h), Image.NEAREST))
    out[outside] = 0
    return out


def tissue_truth(path, shape, shrink):
    """Hand tissue outline (geojson, 10x px) rasterised on a 1/shrink grid."""
    d = json.load(open(path))
    feats = d['features'] if isinstance(d, dict) else d
    im = Image.new('L', (shape[1], shape[0]), 0)
    draw = ImageDraw.Draw(im)
    for f in feats:
        g = f['geometry']
        polys = [g['coordinates']] if g['type'] == 'Polygon' else g['coordinates'] if g['type'] == 'MultiPolygon' else []
        for poly in polys:
            for i, ring in enumerate(poly):
                if len(ring) > 2:
                    draw.polygon([(x / shrink, y / shrink) for x, y in ring], fill=0 if i else 1)
    return np.asarray(im).astype(bool)
