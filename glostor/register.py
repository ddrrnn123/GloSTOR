"""2 Registration of every pair of sections of a case (original, unmasked 10x slides).
Per pair: three affine candidates (glostor.xfeat: ours on the deconvolved matcher image; StainBridge's on two of its
matcher images), the one with the best tissue-mask Dice wins; then DeeperHistReg (default nonrigid parameters) on the
1/5 grid of the affinely warped moving slide. Pairs are named lower section number first.
Writes <out>/cases/<case>/fine/<a>_to_<b>.npz: A (2x3, a 10x px -> b 10x px), u (backward field on b's 1/5 grid, 1/5 px),
S, dice, setting; or <a>_to_<b>.failed when no affine was found."""
import os, sys, time, itertools
import numpy as np
from PIL import Image
from .data import case_sections, section_of, log
import config as C

Image.MAX_IMAGE_PIXELS = None
S = C.DHR_SHRINK


def _dhr_dir():
    """Folder of the installed deeperhistreg package (located without importing it: its __init__ needs extra libraries)."""
    import importlib.util
    return os.path.dirname(importlib.util.find_spec('deeperhistreg').origin)


def all_pairs(images):
    ims = sorted(set(images), key=section_of)
    return list(itertools.combinations(ims, 2))


def register_case(out, case, only=None):
    """only: optional list of (a, b) pairs (default: every pair of the case)."""
    import cv2, torch
    from . import xfeat as rx
    fdir = os.path.join(out, 'cases', case, 'fine'); os.makedirs(fdir, exist_ok=True)
    done = lambda a, b: os.path.exists(os.path.join(fdir, f'{a}_to_{b}.npz')) or os.path.exists(os.path.join(fdir, f'{a}_to_{b}.failed'))
    pairs = [p for p in (only or all_pairs(case_sections(case).image)) if not done(*p)]
    if not pairs: return
    sys.path.insert(0, _dhr_dir())   # DeeperHistReg's modules import each other by top-level name (as in the paper run)
    from dhr_preprocessing import preprocessing as pre
    from dhr_registration import nonrigid_registration_methods as nr
    from dhr_pipeline import registration_params as rp
    from dhr_utils import utils as du
    xf = rx.XFeat(); s3 = rx.load_step3()
    src = lambda combo, im: os.path.join(C.MATCHER_DIR, combo, case, im + '_normalized.png')
    mpath = lambda im: os.path.join(C.MASKS_DIR, case, im + '_mask.png')
    params = rp.default_nonrigid(); pp = params['preprocessing_params']; nrp = params['nonrigid_registration_params']; nrp['device'] = 'cuda:0'
    prep = pre.get_function(pp['preprocessing_function']); nonrigid = nr.get_function(nrp['nonrigid_registration_function'])
    to_tc = lambda im: torch.from_numpy(im.transpose(2, 0, 1).copy()).unsqueeze(0).to(torch.float32).to('cuda:0')
    cache = {}
    def small(im):
        if im not in cache:
            a = np.asarray(Image.open(os.path.join(C.IMAGES_DIR, case, im + '.png')).convert('RGB'))
            cache[im] = cv2.resize(a, (a.shape[1] // S, a.shape[0] // S), interpolation=cv2.INTER_AREA)
        return cache[im]
    for a, b in pairs:
        t0 = time.time(); cand = []
        for kind, combo in C.XF_SETTINGS:
            try:
                if kind == 'ours':
                    (mi, sm), (fi, sf) = rx.load_small(src(combo, a)), rx.load_small(src(combo, b))
                    A, n, nm, k, flip = rx.register(xf, mi, fi)
                    if A is None or n < rx.MIN_INLIERS: continue
                    ma, mb = rx.load_small(mpath(a), mode='L')[0] > 0, rx.load_small(mpath(b), mode='L')[0] > 0
                    w = cv2.warpAffine(ma.astype(np.uint8), A, (fi.shape[1], fi.shape[0]), flags=cv2.INTER_NEAREST) > 0
                    d = rx.dice(w, mb[:fi.shape[0], :fi.shape[1]])
                    Af = np.zeros((2, 3)); Af[:, :2] = A[:, :2] * sm / sf; Af[:, 2] = A[:, 2] / sf
                else:
                    r = s3.match_pair(np.array(Image.open(src(combo, a)).convert('L')), np.array(Image.open(src(combo, b)).convert('L')))
                    if r['M'] is None or r['fallback']: continue
                    Af = np.asarray(r['M'], float)[:2]
                    (mm, sm), (fm, sf) = rx.small_mask(mpath(a)), rx.small_mask(mpath(b))
                    Ms = np.zeros((2, 3)); Ms[:, :2] = Af[:, :2] * sf / sm; Ms[:, 2] = Af[:, 2] * sf
                    w = cv2.warpAffine(mm.astype(np.uint8), Ms, (fm.shape[1], fm.shape[0]), flags=cv2.INTER_NEAREST) > 0
                    d = 2 * (w & fm).sum() / max(w.sum() + fm.sum(), 1)
                cand.append((float(d), f'{kind}:{combo}', Af))
            except Exception as ex:
                log(case, a, b, kind, combo, 'failed:', repr(ex)[:120])
        if not cand:
            open(os.path.join(fdir, f'{a}_to_{b}.failed'), 'w').write('no affine\n'); log(case, a, b, 'no affine'); continue
        dice, setting, A = max(cand, key=lambda t: t[0])
        sa, sb = small(a), small(b)
        As = A.copy(); As[:, 2] /= S
        aw = cv2.warpAffine(sa, As, (sb.shape[1], sb.shape[0]), flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255))
        with torch.no_grad():
            ps, pt, _, _, _ = prep(to_tc(aw), to_tc(sb), None, None, pp)
        df = nonrigid(ps, pt, du.create_identity_displacement_field(ps), nrp).detach()
        h, w_ = sb.shape[:2]
        df = du.resample_displacement_field_to_size(df, (h, w_))[0].cpu().numpy()
        u = np.stack([df[..., 0] * w_ / 2, df[..., 1] * h / 2]).astype(np.float16)
        np.savez_compressed(os.path.join(fdir, f'{a}_to_{b}.npz'), A=A, u=u, S=S, dice=dice, setting=setting)
        log(case, a, '->', b, f'{setting} Dice {dice:.3f}', f'{time.time() - t0:.0f}s')
