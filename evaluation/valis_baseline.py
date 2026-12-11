"""VALIS (Gatenbee et al., Nat Commun 2023; valis-wsi 1.2.0) as a baseline, on the same sections as GloSTOR, with its
default rigid + non-rigid registration. Files get random names, so VALIS orders the sections itself.
  python evaluation/valis_baseline.py register <run> <valis_out> <case>   (VALIS environment)
  python evaluation/valis_baseline.py score <run> <valis_out> <case>      same metrics and section pairs as score_registration
  python evaluation/valis_baseline.py table <run> <valis_out>             -> <valis_out>/table.csv, the registration table
Run score_registration.py on the GloSTOR run first."""
import os, sys, json, hashlib, shutil, time, pickle
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import config as C
from glostor.data import section_of, case_sections
PAPER = OUT = None   # the GloSTOR run and the VALIS output folder, set from the command line

MASK_S = 10


def images(case):
    """Exactly the sections GloSTOR registers."""
    return sorted(case_sections(case).image, key=section_of)


def alias(case, im):
    return 'x' + hashlib.sha1(f'{case}/{im}/valis'.encode()).hexdigest()[:12]


def case_dir(case): return os.path.join(OUT, 'runs', 'own', case)


# ---------------------------------------------------------------- register (VALIS env)
def _patch_valis_rematch():
    """VALIS 1.2.0 serial_rigid.rematch() compares old vs LightGlue matches with a similarity fit that can
    raise LinAlgError (SVD did not converge) on degenerate match sets, which aborts the whole registration.
    Give serial_rigid a SimilarityTransform whose failed fit yields NaN error, so VALIS just keeps the old matches."""
    import types
    from skimage import transform as sk_t
    from valis import serial_rigid
    if getattr(serial_rigid, '_glostor_patched', False): return
    class SafeSim(sk_t.SimilarityTransform):
        def estimate(self, src, dst, *a, **k):
            try:
                return super().estimate(src, dst, *a, **k)
            except np.linalg.LinAlgError:
                self.params = np.full((3, 3), np.nan); return False
    proxy = types.ModuleType('skimage_transform_safe')
    proxy.__dict__.update(sk_t.__dict__); proxy.SimilarityTransform = SafeSim
    serial_rigid.transform = proxy; serial_rigid._glostor_patched = True


def register(case):
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    from valis import registration
    from score_registration import landmark_sets, hand_outlines
    od = case_dir(case); src = os.path.join(od, 'src'); os.makedirs(src, exist_ok=True)
    if os.path.exists(os.path.join(od, 'DONE')): return
    import cv2
    ims = images(case); A = {im: alias(case, im) for im in ims}
    for im in ims:
        p = os.path.join(src, A[im] + '.png')
        if not os.path.exists(p): os.symlink(os.path.join(C.IMAGES_DIR, case, im + '.png'), p)
    json.dump(A, open(os.path.join(od, 'alias.json'), 'w'), indent=1)
    t0 = time.time()
    _patch_valis_rematch()
    reg = registration.Valis(src, os.path.join(od, 'valis'), imgs_ordered=False)
    reg.register()
    if any(reg.get_slide(A[im]).stack_idx is None for im in ims):
        raise RuntimeError('VALIS registration failed (see traceback above); not exporting')
    LM, _ = landmark_sets(case); H = hand_outlines(case)
    masks = {}
    for im in ims:
        p = os.path.join(C.MASKS_DIR, case, im + '_mask.png')
        if os.path.exists(p):
            a = np.asarray(Image.open(p).convert('L')); masks[im] = a[::MASK_S, ::MASK_S] > 0
    def export():
        # warp_xy has a large fixed cost per call, so warp every point of a slide in ONE call and split
        pts, outl, wm = {}, {}, {}
        for im in ims:
            sl = reg.get_slide(A[im])
            parts = []   # (setter, array)
            for pair, d in LM.items():
                if im in d:
                    names = sorted(d[im]); xy = np.array([d[im][n] for n in names], float)
                    parts.append((lambda w, pair=pair, names=names: pts.setdefault(f'{pair[0]}_{pair[1]}', {}).__setitem__(
                        im, {n: list(map(float, v)) for n, v in zip(names, w)}), xy))
            for (b, i2), P in H.items():
                if i2 != im: continue
                key = f'{b}|{im}'; outl[key] = [None] * len(P)
                for j, q in enumerate(P):
                    parts.append((lambda w, key=key, j=j: outl[key].__setitem__(j, w.tolist()), np.asarray(q, float).reshape(-1, 2)))
            if im in masks:   # tissue outlines (1/10 contours -> 10x px), warped as points: one common frame for all slides
                cs, _ = cv2.findContours(masks[im].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cs = [c for c in cs if len(c) >= 3]; wm[im] = [None] * len(cs)
                for j, c in enumerate(cs):
                    parts.append((lambda w, j=j: wm[im].__setitem__(j, w.tolist()), (c[:, 0, :].astype(float) + 0.5) * MASK_S))
            if not parts: continue
            allxy = np.vstack([a for _, a in parts])
            W = np.asarray(sl.warp_xy(allxy, non_rigid=True, crop=False), float)
            k = 0
            for setter, a in parts:
                setter(W[k:k + len(a)]); k += len(a)
        json.dump(dict(landmarks=pts, outlines=outl, tissue=wm), open(os.path.join(od, 'nonrigid_points.json'), 'w'))
        print(case, 'exported', f'{time.time() - t0:.0f}s', flush=True)
    export()
    order = sorted(ims, key=lambda im: reg.get_slide(A[im]).stack_idx)
    json.dump(dict(order=order, sections=[section_of(i) for i in order]), open(os.path.join(od, 'order.json'), 'w'))
    open(os.path.join(od, 'DONE'), 'w').write(f'{time.ctime()} {time.time() - t0:.0f}s\n')
    registration.kill_jvm()


# ---------------------------------------------------------------- score (glostor env)
def comb_dir(case=None):
    d = os.path.join(OUT, 'combined', 'evaluation', 'registration')
    return os.path.join(d, 'cases', case) if case else d


def raster_pair(Pa, Pb):
    """Two sets of warped tissue outlines (10x px, common frame) filled on one shared 1/MASK_S canvas."""
    import cv2
    allp = np.concatenate([np.asarray(p, float) for p in Pa + Pb]) / MASK_S
    lo = np.floor(allp.min(0)) - 2; hi = np.ceil(allp.max(0)) + 2
    W, Hh = int(hi[0] - lo[0]), int(hi[1] - lo[1])
    def fill(P):
        m = np.zeros((Hh, W), np.uint8)
        cv2.fillPoly(m, [np.round(np.asarray(p, float) / MASK_S - lo).astype(np.int32) for p in P], 1)
        return m > 0
    return fill(Pa), fill(Pb)


def score(case):
    import itertools
    import pandas as pd
    from glostor.frame3d import stacks, poly, match
    from score_registration import landmark_sets, hand_outlines
    LM, um = landmark_sets(case); H = hand_outlines(case)
    grp = {n: g for g, ims in stacks(PAPER, case) for n in ims}
    lrows, orows, mrows, frows = [], [], [], []
    v = 'valis'
    f = os.path.join(case_dir(case), 'nonrigid_points.json')
    if os.path.exists(f):
        J = json.load(open(f)); P = J['landmarks']; Ou = J['outlines']
        M = J.get('tissue', {})
        for n in grp: frows.append(dict(variant=v, case=case, image=n, group=grp[n], frame='valis', ref=None, hops=np.nan, weakest=np.nan))
        for (sa, sb), d in LM.items():
            st = [s for s in d if section_of(s) in (sa, sb)]
            if len(st) != 2: continue
            a, b = sorted(st, key=section_of)
            names = sorted(set(d[a]) & set(d[b]))
            if not names: continue
            w = P.get(f'{sa}_{sb}', {})
            base = dict(variant=v, case=case, a=a, b=b, group_a=grp.get(a), group_b=grp.get(b), same_frame=True)
            for x in names:
                pa, pb = w.get(a, {}).get(x), w.get(b, {}).get(x)
                e = np.hypot(pa[0] - pb[0], pa[1] - pb[1]) * C.UM_PX if pa and pb else np.nan
                lrows.append(dict(base, landmark=x, err_um=e))
        for g, ims in stacks(PAPER, case):
            for a, b in itertools.combinations(sorted(ims, key=section_of), 2):
                for bi in sorted({k[0] for k in H}):
                    if not H.get((bi, a)) or not H.get((bi, b)): continue
                    Pa, Pb = Ou.get(f'{bi}|{a}', []), Ou.get(f'{bi}|{b}', [])
                    m = match([poly(np.asarray(p)) for p in Pa], [poly(np.asarray(p)) for p in Pb])
                    orows.append(dict(variant=v, case=case, group=g, biopsy=bi, a=a, b=b, n_a=len(H[(bi, a)]), n_b=len(H[(bi, b)]),
                                      n_match=len(m), sum_iou=sum(x[2] for x in m), sum_dice=sum(2 * x[2] / (1 + x[2]) for x in m)))
                if M.get(a) and M.get(b):
                    ma, mb = raster_pair(M[a], M[b])
                    mrows.append(dict(variant=v, case=case, group=g, a=a, b=b, dice=2 * (ma & mb).sum() / max(ma.sum() + mb.sum(), 1)))
    od = comb_dir(case); os.makedirs(od, exist_ok=True)
    src = os.path.join(PAPER, 'evaluation', 'registration', 'cases', case)
    for name, rows in (('landmarks.csv', lrows), ('outlines.csv', orows), ('masks.csv', mrows), ('frames.csv', frows)):
        p0 = os.path.join(src, name)
        base = pd.read_csv(p0) if os.path.exists(p0) and os.path.getsize(p0) > 1 else pd.DataFrame()
        pd.concat([base, pd.DataFrame(rows)], ignore_index=True).to_csv(os.path.join(od, name), index=False)
    open(os.path.join(od, 'DONE'), 'w').write(time.ctime() + '\n')
    print(case, 'scored', flush=True)


def table():
    """Comparison table: landmark error, glomerulus Dice and tissue Dice by stain pairing, on the items every method can score."""
    import glob
    import pandas as pd
    d = comb_dir('*')
    rd = lambda f: pd.concat([pd.read_csv(p) for p in sorted(glob.glob(os.path.join(d, f))) if os.path.getsize(p) > 1])
    L, O, M = rd('landmarks.csv'), rd('outlines.csv'), rd('masks.csv')
    lm = L[(L.group_a == L.group_b) & L.group_a.notna()].pivot_table(index=['case', 'a', 'b', 'landmark'], columns='variant',
                                                                    values='err_um').dropna()
    ou = O.assign(m=np.minimum(O.n_a, O.n_b)).pivot_table(index=['case', 'group', 'biopsy', 'a', 'b'], columns='variant',
                                                         values=['sum_dice', 'n_match', 'm'], aggfunc='sum').dropna()
    ts = M.pivot_table(index=['case', 'group', 'a', 'b'], columns='variant', values='dice').dropna()
    def family(a, b):
        k = sum(x.split('_', 2)[2] in C.STRUCTURAL for x in (a, b))
        return ('IHC-IHC', 'S-IHC', 'S-S')[k]
    fam = lambda t: np.array([family(a, b) for a, b in zip(t.index.get_level_values('a'), t.index.get_level_values('b'))])
    fo, ft = fam(ou), fam(ts)
    rows = []
    for v, name in (('og_aff', 'StainBridge'), ('og_dhr', 'StainBridge + DHR'), ('valis', 'VALIS'), ('tree_dhr', 'GloSTOR')):
        r = dict(method=name, landmark_mean_um=lm[v].mean(), landmark_median_um=lm[v].median())
        for c in ('S-S', 'S-IHC', 'IHC-IHC', 'All'):
            so = ou if c == 'All' else ou[fo == c]
            r['glom_dice ' + c] = so['sum_dice', v].sum() / so['m', v].sum()
        for c in ('S-S', 'S-IHC', 'IHC-IHC', 'All'):
            r['tissue_dice ' + c] = (ts if c == 'All' else ts[ft == c])[v].mean()
        rows.append(r)
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(OUT, 'table.csv'), index=False)
    print(T.set_index('method').T.to_string(float_format=lambda v: f'{v:.3f}'))


if __name__ == '__main__':
    cmd = sys.argv[1]
    PAPER, OUT = os.path.abspath(sys.argv[2]), os.path.abspath(sys.argv[3])
    if cmd == 'register': register(sys.argv[4])
    elif cmd == 'score': score(sys.argv[4])
    elif cmd == 'table': table()
