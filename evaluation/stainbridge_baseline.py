"""Baseline registrations for the comparison with the original StainBridge (GPU).
Original StainBridge pairing: every slide of the case, sorted by slide number, list neighbours, moving = later slide,
fixed = earlier slide. Affine = StainBridge's own XFeat affine with the 'processed' setting for the pair's stain category
(structural<->structural deconv_mask_only, IHC<->structural raw_norm_only, IHC<->IHC deconv), read from its output
(STAINBRIDGE_AFFINES); a pair without that affine failed StainBridge's gate and breaks the chain. 'og_dhr' adds DeeperHistReg
with the same settings as GloSTOR. Writes <run>/evaluation/stainbridge_baseline/<case>/<moving>_to_<fixed>.npz (or .failed).
Usage: python evaluation/stainbridge_baseline.py <run> <case>"""
import os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
import config as C
from glostor.data import section_of
S = C.DHR_SHRINK


def stain_of(im): return im.split('_', 2)[2]
def is_struct(im): return stain_of(im) in C.STRUCTURAL


def og_combo(m, f):
    a, b = is_struct(m), is_struct(f)
    return 'deconv_mask_only' if a and b else ('deconv' if not a and not b else 'raw_norm_only')


def og_pairs(case):
    ims = sorted((f[:-4] for f in os.listdir(os.path.join(C.IMAGES_DIR, case)) if f.endswith('.png')), key=section_of)
    return [(b, a) for a, b in zip(ims, ims[1:])]   # (moving = later, fixed = earlier)


def og_affine(case, m, f):
    p = os.path.join(C.STAINBRIDGE_AFFINES, og_combo(m, f), case, f'{m}_to_{f}', 'sg_affine_init.npy')
    return np.load(p)[:2].astype(np.float64) if os.path.exists(p) else None


def baseline_dir(run, case): return os.path.join(run, 'evaluation', 'stainbridge_baseline', case)


def main(run, case):
    import cv2, torch
    from PIL import Image
    from glostor.register import _dhr_dir
    Image.MAX_IMAGE_PIXELS = None
    sys.path.insert(0, _dhr_dir())
    from dhr_preprocessing import preprocessing as pre
    from dhr_registration import nonrigid_registration_methods as nr
    from dhr_pipeline import registration_params as rp
    from dhr_utils import utils as du
    params = rp.default_nonrigid(); pp = params['preprocessing_params']; nrp = params['nonrigid_registration_params']; nrp['device'] = 'cuda:0'
    prep = pre.get_function(pp['preprocessing_function']); nonrigid = nr.get_function(nrp['nonrigid_registration_function'])
    to_tc = lambda im: torch.from_numpy(im.transpose(2, 0, 1).copy()).unsqueeze(0).to(torch.float32).to('cuda:0')
    od = baseline_dir(run, case); os.makedirs(od, exist_ok=True)
    cache = {}
    def small(im):
        if im not in cache:
            a = np.asarray(Image.open(os.path.join(C.IMAGES_DIR, case, im + '.png')).convert('RGB'))
            cache[im] = cv2.resize(a, (a.shape[1] // S, a.shape[0] // S), interpolation=cv2.INTER_AREA)
        return cache[im]
    for m, f in og_pairs(case):
        base = os.path.join(od, f'{m}_to_{f}')
        if os.path.exists(base + '.npz') or os.path.exists(base + '.failed'): continue
        A = og_affine(case, m, f)
        if A is None:
            open(base + '.failed', 'w').write(f'no StainBridge affine ({og_combo(m, f)}, N1 gate)\n'); continue
        t0 = time.time()
        sm, sf = small(m), small(f)
        As = A.copy(); As[:, 2] /= S
        mw = cv2.warpAffine(sm, As, (sf.shape[1], sf.shape[0]), flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255))
        with torch.no_grad():
            ps, pt, _, _, _ = prep(to_tc(mw), to_tc(sf), None, None, pp)
        df = nonrigid(ps, pt, du.create_identity_displacement_field(ps), nrp).detach()
        h, w = sf.shape[:2]
        df = du.resample_displacement_field_to_size(df, (h, w))[0].cpu().numpy()
        u = np.stack([df[..., 0] * w / 2, df[..., 1] * h / 2]).astype(np.float16)
        np.savez_compressed(base + '.npz', A=A, u=u, S=S, combo=og_combo(m, f))
        print(case, m, '->', f, og_combo(m, f), f'{time.time() - t0:.0f}s', flush=True)
    open(os.path.join(od, 'DONE'), 'w').write(time.ctime() + '\n')


if __name__ == '__main__':
    main(os.path.abspath(sys.argv[1]), sys.argv[2])
