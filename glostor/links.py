"""3 Links: for every registered pair of sections, the glomeruli of a moved onto b and matched one-to-one
(IoU >= 0.3). Writes <out>/cases/<case>/links.csv (n_a, n_b, n_match, mean IoU per pair)."""
import os
import json

import numpy as np
import pandas as pd
from shapely.geometry import Polygon

from .data import case_sections
from .fine import load_fine, warp_poly, match
from .register import all_pairs


def links_case(out, case, O):
    polys = {k: [Polygon(json.loads(p)).buffer(0) for p in g.poly] for k, g in O.groupby('image')}
    rows = []
    for a, b in all_pairs(case_sections(case).image):
        F = load_fine(out, case, a, b)
        Pa, Pb = polys.get(a, []), polys.get(b, [])
        if F is None or not Pa or not Pb:
            continue
        m = match([warp_poly(p, F) for p in Pa], Pb)
        rows.append(dict(case=case, a=a, b=b, n_a=len(Pa), n_b=len(Pb), n_match=len(m),
                         mean_iou=np.mean([x[2] for x in m]) if m else np.nan))
    cols = ['case', 'a', 'b', 'n_a', 'n_b', 'n_match', 'mean_iou']
    pd.DataFrame(rows, columns=cols).to_csv(os.path.join(out, 'cases', case, 'links.csv'), index=False)
