"""Tissue masking against hand tissue outlines and hand glomerulus labels, for three masks: StainBridge's tissue mask,
the per-slide mask (step 1 before corroboration) and the corroborated mask.
  tissue Dice / recall   against the hand outline, per section, on the thumbnail grid (before the footprint margin)
  glomeruli missed       hand glomeruli with less than half of their area inside the mask (as applied to the slide, holes filled, 1/4 grid)
  outside                with the run's predictions: detections that fall outside every annotated area
  python evaluation/score_masking.py <run>   -> <run>/evaluation/masking/summary.txt"""
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage as ndi

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import config as C  # noqa: E402
from common import regions, region_labels, region_area, tissue_truth  # noqa: E402
from glostor.data import case_sections, is_structural  # noqa: E402
from glostor.masking import methods, pieces as pc, run as mr  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
GLOM_SHRINK = 4   # grid on which glomeruli are compared with the mask


def case_scores(case):
    stems = list(case_sections(case).image)
    final, _ = mr.final_pieces(case, stems)
    R = regions()
    R = R[R.case == case]
    objects = pd.read_csv(os.path.join(C.HAND_SEG_DIR, 'objects.csv'))
    tissue_rows, glom_rows = [], []
    for s in stems:
        full = np.asarray(mr.slide(case, s))
        rgb = np.asarray(mr.slide(case, s).reduce(C.MASK_SHRINK))
        stain = s.split('_', 2)[-1]
        family = 'structural' if is_structural(stain) else 'IHC'
        pale = methods.pale_mask(rgb) if family == 'IHC' else None
        per_slide = pc.clean_pieces(methods.main_mask(rgb, case, s), rgb, pale)
        sb = Image.open(os.path.join(C.MASKS_DIR, case, s + '_mask.png')).convert('L')
        sb_thumb = np.asarray(sb.resize((rgb.shape[1], rgb.shape[0]), Image.NEAREST)) > 0
        small = {'stainbridge': sb_thumb, 'per-slide': per_slide > 0, 'corroborated': final[s] > 0}

        gt_path = os.path.join(C.TISSUE_GT_DIR, f'{case}__{s}.geojson')
        if os.path.exists(gt_path):
            gt = tissue_truth(gt_path, rgb.shape[:2], C.MASK_SHRINK)
            for arm, m in small.items():
                inter = (m & gt).sum()
                tissue_rows.append(dict(arm=arm, family=family, dice=2 * inter / max(m.sum() + gt.sum(), 1),
                                        recall=inter / max(gt.sum(), 1)))

        glass = np.array(pc.glass_colour(full))
        size = (full.shape[1] // GLOM_SHRINK, full.shape[0] // GLOM_SHRINK)
        kept = {'stainbridge': np.asarray(sb.resize(size, Image.NEAREST)) > 0}
        for arm, labels in (('per-slide', per_slide), ('corroborated', final[s])):
            painted = np.asarray(Image.fromarray(mr.paint(full, labels)).resize(size, Image.NEAREST))
            kept[arm] = ndi.binary_fill_holes(ndi.binary_closing((painted != glass).any(2), np.ones((3, 3))))
        for r in R[R.image == s].itertuples():
            lab = region_labels(r.region_id)
            w, h = max(1, lab.shape[1] // GLOM_SHRINK), max(1, lab.shape[0] // GLOM_SHRINK)
            x0, y0 = int(r.x0) // GLOM_SHRINK, int(r.y0) // GLOM_SHRINK
            lab = np.asarray(Image.fromarray(lab).resize((w, h), Image.NEAREST))
            ids = objects[(objects.region_id == r.region_id) & (objects.cls == 'G')].k
            for arm, m in kept.items():
                win = np.zeros((h, w), bool)
                sub = m[y0:y0 + h, x0:x0 + w]
                win[:sub.shape[0], :sub.shape[1]] = sub
                for k in ids:
                    g = lab == k
                    if g.any():
                        glom_rows.append(dict(arm=arm, family=family, missed=bool(win[g].mean() < 0.5)))
    return tissue_rows, glom_rows


def outside_annotation(run, case):
    """Detections of the run whose centre lies in no annotated area, on annotated sections."""
    O = pd.read_csv(os.path.join(run, 'cases', case, 'objects.csv'))
    R = regions()
    R = R[R.case == case]
    rows = []
    for image, g in R.groupby('image'):
        areas = [(int(r.x0), int(r.y0), region_area(r.region_id)) for r in g.itertuples()]
        for d in O[O.image == image].itertuples():
            x, y = np.mean(json.loads(d.poly), axis=0).astype(int)
            inside = any(0 <= y - y0 < a.shape[0] and 0 <= x - x0 < a.shape[1] and a[y - y0, x - x0] for x0, y0, a in areas)
            rows.append(dict(family='structural' if is_structural(d.stain) else 'IHC', outside=not inside))
    return rows


def main(run):
    od = os.path.join(run, 'evaluation', 'masking')
    os.makedirs(od, exist_ok=True)
    cases = sorted(regions().case.unique())
    with Pool(int(os.environ.get('WORKERS', 4))) as pool:
        results = pool.map(case_scores, cases)
    T = pd.DataFrame([r for t, _ in results for r in t])
    G = pd.DataFrame([r for _, g in results for r in g])
    out = ['Tissue (mean per section) and hand glomeruli missed']
    for (arm, family), x in T.groupby(['arm', 'family']):
        m = G[(G.arm == arm) & (G.family == family)].missed
        out.append(f'{arm:13s} {family:11s} Dice {x.dice.mean():.3f}  recall {x.recall.mean():.3f}  missed {int(m.sum())} of {len(m)}')
    D = pd.DataFrame([r for c in cases if os.path.exists(os.path.join(run, 'cases', c, 'objects.csv'))
                      for r in outside_annotation(run, c)])
    if len(D):
        out += ['', 'Detections outside every annotated area: ' +
                ', '.join(f'{f} {int(x.outside.sum())} of {len(x)}' for f, x in D.groupby('family'))]
    text = '\n'.join(out)
    print(text)
    open(os.path.join(od, 'summary.txt'), 'w').write(text + '\n')


if __name__ == '__main__':
    main(os.path.abspath(sys.argv[1]))
