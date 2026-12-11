"""Affine candidates for registration.
  ours  XFeat on the matcher images at 1000 px, 4 rotations x mirror flip of the moving image, RANSAC affine restricted
        to near-similarities; the orientation with the most inliers wins.
  sb    StainBridge's own XFeat matcher (stainbridge_scripts/step3_xfeat.py, unchanged): mutual nearest neighbours,
        MAGSAC then RANSAC homography gates, unconstrained affine at full resolution.
XFeat and its weights come from accelerated_features (scripts/fetch_third_party.sh)."""
import os, sys, re, types
import numpy as np, torch, cv2
from PIL import Image
import config as C

Image.MAX_IMAGE_PIXELS = None
sys.path.insert(0, str(C.ACCELERATED_FEATURES_DIR))
from modules.xfeat import XFeat   # noqa: E402

MATCH_MAX = C.XFEAT_MATCH_MAX
TOP_K = 4096
RANSAC_PX = 5.0       # at match scale
MIN_INLIERS = 12


def natural_keys(text):
    return [int(c) if c.isdigit() else c for c in re.split(r'(\d+)', str(text))]


def orient(img, k, flip):
    """Rotate by k*90 deg (counter-clockwise) after an optional left-right flip."""
    if flip: img = img[:, ::-1]
    return np.ascontiguousarray(np.rot90(img, k))


def unorient_pts(pts, k, flip, shape):
    """Map points from the oriented image back to the original image (shape = original H, W)."""
    Hf, Wf = shape
    x, y = pts[:, 0], pts[:, 1]
    if k % 4 == 0: xo, yo = x, y
    elif k % 4 == 1: xo, yo = Wf - 1 - y, x
    elif k % 4 == 2: xo, yo = Wf - 1 - x, Hf - 1 - y
    else: xo, yo = y, Hf - 1 - x
    if flip: xo = Wf - 1 - xo
    return np.stack([xo, yo], 1)


def load_small(path, max_side=MATCH_MAX, mode='RGB'):
    im = Image.open(path).convert(mode)
    s = max_side / max(im.size)
    im.draft(mode, (round(im.width * s), round(im.height * s)))
    sm = im.resize((round(im.width * s), round(im.height * s)), Image.BILINEAR if mode == 'RGB' else Image.NEAREST)
    return np.asarray(sm), s


def to_tensor(img):
    return torch.from_numpy(img.astype(np.float32) / 255).permute(2, 0, 1)[None]


def register(xf, mov, fix):
    """Best affine (match scale) mapping mov -> fix over 8 orientations. Returns (A, n_inliers, n_matches, k, flip)."""
    best = (None, 0, 0, 0, False)
    with torch.no_grad():
        out_f = xf.detectAndCompute(to_tensor(fix).to(xf.dev), top_k=TOP_K)[0]
        if len(out_f['descriptors']) < MIN_INLIERS: return best
        for flip in (False, True):
            for k in range(4):
                mo = orient(mov, k, flip)
                out_m = xf.detectAndCompute(to_tensor(mo).to(xf.dev), top_k=TOP_K)[0]
                if len(out_m['descriptors']) < MIN_INLIERS: continue
                idx0, idx1 = xf.match(out_m['descriptors'], out_f['descriptors'], -1)
                pm = out_m['keypoints'][idx0].cpu().numpy(); pf = out_f['keypoints'][idx1].cpu().numpy()
                if len(pm) < MIN_INLIERS: continue
                pm0 = unorient_pts(pm, k, flip, mov.shape[:2])
                A, inl = cv2.estimateAffine2D(pm0, pf, method=cv2.RANSAC, ransacReprojThreshold=RANSAC_PX, maxIters=5000, confidence=0.999)
                if A is None: continue
                sv = np.linalg.svd(A[:, :2], compute_uv=False)
                if not (0.75 < sv.min() and sv.max() < 1.33 and sv.max() / sv.min() < 1.2): continue   # near-similarity only
                n = int(inl.sum())
                if n > best[1]: best = (A, n, len(pm), k, flip)
    return best


def dice(a, b):
    return 2 * (a & b).sum() / max(a.sum() + b.sum(), 1)


def load_step3():
    """StainBridge's step3_xfeat with the XFeat model from accelerated_features (no network access needed). The two names it
    imports from StainBridge's helper library are stubbed; matching does not use them."""
    pkg = types.ModuleType('stainbridge'); pkg.__path__ = []
    for name, attrs in (('backends', {'find_cases': None}), ('naming', {'natural_keys': natural_keys})):
        m = types.ModuleType(f'stainbridge.{name}'); m.__dict__.update(attrs); sys.modules[f'stainbridge.{name}'] = m
    sys.modules['stainbridge'] = pkg
    # step3_xfeat imports StainBridge's own `config`, which would otherwise resolve to this repository's config.py
    import importlib.util
    ours = sys.modules.get('config')
    spec = importlib.util.spec_from_file_location('config', C.STAINBRIDGE_SCRIPTS / 'config.py')
    sbc = importlib.util.module_from_spec(spec); sys.modules['config'] = sbc; spec.loader.exec_module(sbc)
    sys.path.insert(0, str(C.STAINBRIDGE_SCRIPTS))
    try:
        import step3_xfeat as s3
    finally:
        if ours is not None: sys.modules['config'] = ours
        else: sys.modules.pop('config', None)
    model = XFeat(top_k=s3.XFEAT_TOP_K)
    s3._get_xfeat_model = lambda: model
    return s3


def small_mask(path, side=1000):
    m = Image.open(path).convert('L'); s = side / max(m.size)
    return np.asarray(m.resize((round(m.width * s), round(m.height * s)), Image.NEAREST)) > 0, s
