"""1b Glomerulus outlines from the probability maps: connected regions of p >= 0.5 kept if >= 5,000 um2, mean probability
>= 0.9 (structural) / 0.8 (IHC), solidity >= 0.9. Polygons in 10x slide-PNG px. Writes <out>/cases/<case>/objects.csv."""
import os, sys, json
import numpy as np, pandas as pd, cv2
from PIL import Image
from skimage.measure import label, regionprops
from .data import case_sections, is_structural, section_id, log
from .masking.run import masked_path
import config as C

Image.MAX_IMAGE_PIXELS = None
COLUMNS = ['case', 'image', 'stain', 'section', 'conf', 'area_um2', 'poly']


def outlines_case(out, case):
    op = os.path.join(out, 'cases', case, 'objects.csv')
    if os.path.exists(op): return pd.read_csv(op)
    pdir = os.path.join(out, 'cases', case, 'prob')
    S = case_sections(case)
    S = S[[os.path.exists(os.path.join(pdir, section_id(case, i) + '.png')) for i in S.image]]
    rows = []
    for r in S.itertuples():
        W, H = Image.open(masked_path(out, case, r.image)).size
        p = np.asarray(Image.open(os.path.join(pdir, section_id(case, r.image) + '.png')).resize((W, H), Image.BILINEAR), np.float32) / 255
        st = is_structural(r.stain)
        for rp in regionprops(label(p >= C.PROB_CUT, connectivity=2), intensity_image=p):
            conf = C.CONF['structural' if st else 'ihc']
            if rp.area * C.UM_PX ** 2 < C.MIN_AREA_UM2 or rp.intensity_mean < conf or rp.solidity < C.SOLIDITY: continue
            sl = rp.slice; m = rp.image
            cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            pts = max(cs, key=cv2.contourArea)[:, 0, :].astype(float) + [sl[1].start, sl[0].start]
            if len(pts) < 4: continue
            rows.append(dict(case=case, image=r.image, stain=r.stain, section=r.section,
                             conf=float(rp.intensity_mean), area_um2=rp.area * C.UM_PX ** 2, poly=json.dumps(pts.round(1).tolist())))
    O = pd.DataFrame(rows, columns=COLUMNS); O.to_csv(op, index=False)
    log(case, f'outlines: {len(O)} glomeruli on {O.image.nunique()} of {len(S)} sections')
    return O
