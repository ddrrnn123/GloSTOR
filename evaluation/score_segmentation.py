"""Glomerulus segmentation against hand outlines in the annotated regions (labels: one value per hand object; class G =
glomerulus, Q = uncertain and ignored). Released and fine-tuned Omni-Seg, each without and with post-processing
(>= 5,000 um2, mean probability >= 0.9 structural / 0.8 IHC, solidity >= 0.9). Metrics: pixel Dice, F1 of glomeruli matched
one-to-one at IoU >= 0.5, median Dice of matched glomeruli, radius error = median |log(area ratio)| / 2.
  python evaluation/score_segmentation.py predict-released <run>   (GPU)
  python evaluation/score_segmentation.py score <run>              -> <run>/evaluation/segmentation/summary.txt"""
import os, sys
import numpy as np, pandas as pd
from PIL import Image
from skimage.measure import label, regionprops
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import config as C
from common import regions, region_labels, cut_to_region
from glostor.data import section_id
Image.MAX_IMAGE_PIXELS = None
RELEASED_CKPT = C.OMNISEG_DIR / 'Omni_seg_pipeline_gpu' / 'snapshots_2D' / 'fold1_with_white_Omni-Seg_normalwhole_1201' / 'MOTS_DynConv_fold1_with_white_UNet2D_ns_normalwhole_1106_e89.pth'


def predict_released(run):
    """The released Omni-Seg capsule model on the same masked slides, cut to the annotated regions."""
    import torch
    from glostor.segment import predict
    from glostor.masking.run import masked_path
    sys.path.insert(0, str(C.OMNISEG_DIR / 'Omni_seg_pipeline_gpu'))
    from unet2D_Dodnet_ns import UNet2D
    od = os.path.join(run, 'evaluation', 'segmentation', 'released_prob'); os.makedirs(od, exist_ok=True)
    m = UNet2D(num_classes=2, weight_std=False)
    sd = torch.load(RELEASED_CKPT, map_location='cpu', weights_only=False); m.load_state_dict(sd.get('model', sd), strict=True); m.cuda().eval()
    for (case, image), g in regions().groupby(['case', 'image']):
        if all(os.path.exists(os.path.join(od, i + '.png')) for i in g.region_id): continue
        im = Image.open(masked_path(run, case, image)).convert('RGB'); w, h = max(1, round(im.width * .5)), max(1, round(im.height * .5))
        arr = np.asarray(im.resize((w, h), Image.BOX), np.float32) / 255; glass = np.percentile(arr.reshape(-1, 3), 97, axis=0)
        pad = np.empty((max(h, C.OMNISEG_TILE), max(w, C.OMNISEG_TILE), 3), np.float32); pad[:] = glass; pad[:h, :w] = arr
        prob = (predict(m, pad)[:h, :w] * 255).round().astype(np.uint8)
        for r in g.itertuples():
            Image.fromarray(cut_to_region(prob, r)).save(os.path.join(od, r.region_id + '.png'))


def fine_tuned(run, r, cache):
    """The run's own probability map of the section, cut to the region."""
    p = os.path.join(run, 'cases', r.case, 'prob', section_id(r.case, r.image) + '.png')
    if not os.path.exists(p): return None
    if p not in cache: cache.clear(); cache[p] = np.asarray(Image.open(p))
    return cut_to_region(cache[p], r)


def score(run):
    OUT = os.path.join(run, 'evaluation', 'segmentation'); os.makedirs(OUT, exist_ok=True)
    Cr = regions(); Ob = pd.read_csv(os.path.join(C.HAND_SEG_DIR, 'objects.csv'))
    def released(r):
        p = os.path.join(OUT, 'released_prob', r.region_id + '.png')
        return np.asarray(Image.open(p)) if os.path.exists(p) else None
    cache = {}
    src = {'original': released, 'fine-tuned': lambda r: fine_tuned(run, r, cache)}
    rows, pix = [], []
    for r in Cr.itertuples():
        g = region_labels(r.region_id)
        ob = Ob[Ob.region_id == r.region_id]; G = set(ob[ob.cls == 'G'].k); Q = set(ob[ob.cls == 'Q'].k)
        hand = np.isin(g, list(G)); ignore = np.isin(g, list(Q)); fam = 'structural' if r.stain in C.STRUCTURAL else 'IHC'
        px_um2 = r.um_per_px ** 2; ga = np.bincount(g.ravel(), minlength=g.max() + 1)
        for model, f in src.items():
            q8 = f(r)
            if q8 is None: continue
            p = np.asarray(Image.fromarray(q8).resize((g.shape[1], g.shape[0]), Image.BILINEAR), np.float32) / 255
            lab = label(p >= C.PROB_CUT, connectivity=2)
            props = regionprops(lab, intensity_image=p)
            conf = C.CONF['structural' if fam == 'structural' else 'ihc']
            for post in (False, True):
                keep = [q.label for q in props if not post or (q.area * px_um2 >= C.MIN_AREA_UM2 and q.intensity_mean >= conf and q.solidity >= C.SOLIDITY)]
                pm = np.isin(lab, keep) & ~ignore
                pix.append(dict(model=model, post=post, family=fam, region=r.region_id, inter=int((pm & hand).sum()), pred=int(pm.sum()), hand=int(hand.sum())))
                m = np.isin(lab, keep) & (g > 0)
                pairs, inter = (np.unique(np.stack([g[m], lab[m]]), axis=1, return_counts=True) if m.any() else (np.zeros((2, 0), int), np.zeros(0)))
                la = np.bincount(lab.ravel(), minlength=lab.max() + 1)
                cand = sorted(((c / (ga[k] + la[j] - c), k, j, c) for (k, j), c in zip(pairs.T, inter) if k in G), reverse=True)
                uk, uj = set(), set()
                for iou, k, j, c in cand:
                    if iou < 0.5 or k in uk or j in uj: continue
                    uk.add(k); uj.add(j)
                    rows.append(dict(model=model, post=post, family=fam, region=r.region_id, matched=True, dice=2 * c / (ga[k] + la[j]), lr=np.log(la[j] / ga[k]) / 2))
                n_pred = len([j for j in keep if not ignore[lab == j].mean() > 0.5])
                rows.append(dict(model=model, post=post, family=fam, region=r.region_id, matched=False, n_hand=len(G), n_pred=n_pred, n_tp=len(uk)))
    D = pd.DataFrame(rows); X = pd.DataFrame(pix); D.to_csv(os.path.join(OUT, 'objects.csv'), index=False)
    out = []
    for (model, post, fam), x in D.groupby(['model', 'post', 'family']):
        cnt = x[~x.matched]; mt = x[x.matched]; tp, nh, npred = cnt.n_tp.sum(), cnt.n_hand.sum(), cnt.n_pred.sum()
        px = X[(X.model == model) & (X.post == post) & (X.family == fam)]
        P_, R_ = tp / max(npred, 1), tp / max(nh, 1)
        out.append(dict(family=fam, column=f'{model}{" + post-processing" if post else ""}', pixel_dice=2 * px.inter.sum() / max(px.pred.sum() + px.hand.sum(), 1),
                        precision=P_, recall=R_, f1=2 * P_ * R_ / max(P_ + R_, 1e-9), glom_dice=mt.dice.median(), radius_err=np.median(np.abs(mt.lr)), bias=np.median(mt.lr),
                        hand=int(nh), predicted=int(npred), matched=int(tp)))
    T = pd.DataFrame(out); T.to_csv(os.path.join(OUT, 'summary.csv'), index=False)
    order = ['original', 'original + post-processing', 'fine-tuned', 'fine-tuned + post-processing']
    L = [f'OmniSeg capsule vs hand glomerulus outlines, {Cr.shape[0]} annotated regions (fine-tuned: out-of-fold). Post-processing: >= 5,000 um2, mean prob >= 0.9 / 0.8, solidity >= 0.9.']
    for fam in ('structural', 'IHC'):
        t = T[T.family == fam].set_index('column').reindex(order)[['f1', 'glom_dice', 'radius_err']]
        L += ['', fam, t.to_string(float_format=lambda v: f'{v:.3f}')]
    s = '\n'.join(L); print(s); open(os.path.join(OUT, 'summary.txt'), 'w').write(s + '\n')


if __name__ == '__main__':
    cmd, run = sys.argv[1], os.path.abspath(sys.argv[2])
    if cmd == 'predict-released': predict_released(run)
    elif cmd == 'score': score(run)
