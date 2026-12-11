"""Per-case scores of the registered frames against hand annotations: landmark error, glomerulus outline overlap and tissue
Dice. Variants: og_aff = StainBridge (slide-number chain, its affines), og_dhr = the same + DeeperHistReg, tree_dhr =
GloSTOR. The comparison table (valis_baseline.py table) uses the items these and VALIS can all score.
  python evaluation/score_registration.py <run> <case>   -> <run>/evaluation/registration/cases/<case>/"""
import os, sys, json, glob, re, itertools, time
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import config as C
from glostor.data import section_of, log
from glostor.frame3d import Edge, build_tree, frames, stacks, load_npz, poly, match, warp_to
from stainbridge_baseline import og_pairs, og_affine, baseline_dir
from common import hand_outlines_table

VARIANTS = ('og_aff', 'og_dhr', 'tree_dhr')
FIELD = dict(og_aff=False, og_dhr=True, tree_dhr=True)
MASK_S = 10


def og_frames(run, case, variant):
    """Original chain; a missing StainBridge affine splits it. Root of each piece = its middle slide."""
    field = FIELD[variant]; pieces, edges = [], {}
    pairs = og_pairs(case)
    if not pairs: return {}
    ims = [pairs[0][1]] + [m for m, f in pairs]
    cur = [ims[0]]
    for m, f in pairs:
        A = og_affine(case, m, f)
        if A is None: pieces.append(cur); cur = [m]; continue
        u = None
        if field:
            z = load_npz(os.path.join(baseline_dir(run, case), f'{m}_to_{f}.npz'))
            if z is None: raise FileNotFoundError(f'no DeeperHistReg field for {case} {m} -> {f}: run stainbridge_baseline.py first')
            u = z[1]
        edges[(m, f)] = Edge(m, f, A, u, 5, 1.0); cur.append(m)
    pieces.append(cur)
    F = {}
    for k, p in enumerate(pieces):
        E = {key: e for key, e in edges.items() if key[0] in p and key[1] in p}
        F[k] = build_tree(f'c{k}', p, E, p[len(p) // 2])
    return F


def frames_for(run, case, variant):
    if variant.startswith('og'): F = og_frames(run, case, variant)
    else: F = frames(run, case, field=FIELD[variant])
    return F, {n: fr for fr in F.values() for n in fr.nodes}


def landmark_sets(case):
    """{(sa, sb): {stem: {name: xy 10x px}}} from S<n>_<stain>_<a>_<b>.geojson (pair key from the file name)."""
    off = pd.read_csv(C.CROP_OFFSETS_CSV)
    off['stem'] = off.image_name.str.replace('.png', '', regex=False); off = off[off.case_folder == case]
    O = {r.stem: (r.crop_x0, r.crop_y0, r.downsample) for r in off.itertuples()}
    stems = list(O); out = {}
    for f in glob.glob(os.path.join(C.LANDMARKS_DIR, case, '*.geojson')):
        m = re.match(r'^S(\d+)_(.+?)_(\d+)_(\d+)$', os.path.basename(f)[:-8])
        if not m: continue
        pre = f'image_{int(m.group(1)):02d}_'
        c = [s for s in stems if s.startswith(pre) and s[len(pre):].split('_')[0].lower() == m.group(2).lower().split('_')[0]]
        if not c: continue
        x0, y0, ds = O[c[0]]
        for feat in json.load(open(f))['features']:
            p = np.array(feat['geometry']['coordinates'][0], float).mean(0)
            out.setdefault((int(m.group(3)), int(m.group(4))), {}).setdefault(c[0], {})[feat['properties'].get('name')] = ((p[0] - x0) / ds, (p[1] - y0) / ds)
    return out, {k: 0.2627 * v[2] for k, v in O.items()}


def hand_outlines(case):
    H = hand_outlines_table([case])
    return {(b, im): [np.asarray(json.loads(p), float) for p in g.poly] for (b, im), g in H.groupby(['biopsy', 'image'])}


def score_case(run, case):
    od = os.path.join(run, 'evaluation', 'registration', 'cases', case); os.makedirs(od, exist_ok=True)
    allF = {v: frames_for(run, case, v) for v in VARIANTS}
    LM, um = landmark_sets(case)
    H = hand_outlines(case)
    grp = {n: g for g, ims in stacks(run, case) for n in ims}
    lrows, orows, mrows, frows = [], [], [], []
    for v, (F, where) in allF.items():
        field = FIELD[v]
        for n in grp:
            fr = where.get(n)
            frows.append(dict(variant=v, case=case, image=n, group=grp[n], frame=fr.key if fr else None,
                              ref=fr.ref if fr else None, hops=fr.hops(n) if fr else np.nan, weakest=fr.weakest(n) if fr else np.nan))
        for (sa, sb), d in LM.items():
            st = [s for s in d if section_of(s) in (sa, sb)]
            if len(st) != 2: continue
            a, b = sorted(st, key=section_of)
            names = sorted(set(d[a]) & set(d[b]))
            if not names: continue
            fa, fb = where.get(a), where.get(b)
            same = fa is not None and fa is fb
            base = dict(variant=v, case=case, a=a, b=b, group_a=grp.get(a), group_b=grp.get(b), same_frame=same)
            if not same:
                lrows += [dict(base, landmark=x, err_um=np.nan) for x in names]; continue
            Pa = fa.to_ref(np.array([d[a][x] for x in names]), a, field)
            Pb = fa.to_ref(np.array([d[b][x] for x in names]), b, field)
            e = np.hypot(*(Pa - Pb).T) * um.get(fa.ref, 1.05)
            lrows += [dict(base, landmark=x, err_um=y) for x, y in zip(names, e)]
        cache = {}
        for g, ims in stacks(run, case):
            for a, b in itertools.combinations(sorted(ims, key=section_of), 2):
                fa, fb = where.get(a), where.get(b)
                if fa is None or fa is not fb: continue
                for bi in sorted({k[0] for k in H}):
                    Pa, Pb = H.get((bi, a), []), H.get((bi, b), [])
                    if not Pa or not Pb: continue
                    m = match([poly(fa.to_ref(p, a, field)) for p in Pa], [poly(fa.to_ref(p, b, field)) for p in Pb])
                    orows.append(dict(variant=v, case=case, group=g, biopsy=bi, a=a, b=b, n_a=len(Pa), n_b=len(Pb),
                                      n_match=len(m), sum_iou=sum(x[2] for x in m), sum_dice=sum(2 * x[2] / (1 + x[2]) for x in m)))
                ma = cache.get(a) if a in cache else cache.setdefault(a, warp_to(fa, case, a, MASK_S, field, 'mask', cache))
                mb = cache.get(b) if b in cache else cache.setdefault(b, warp_to(fa, case, b, MASK_S, field, 'mask', cache))
                if ma is not None and mb is not None:
                    mrows.append(dict(variant=v, case=case, group=g, a=a, b=b, dice=2 * (ma & mb).sum() / max(ma.sum() + mb.sum(), 1)))
        log(case, v, 'scored')
    pd.DataFrame(lrows).to_csv(os.path.join(od, 'landmarks.csv'), index=False)
    pd.DataFrame(orows).to_csv(os.path.join(od, 'outlines.csv'), index=False)
    pd.DataFrame(mrows).to_csv(os.path.join(od, 'masks.csv'), index=False)
    pd.DataFrame(frows).to_csv(os.path.join(od, 'frames.csv'), index=False)
    open(os.path.join(od, 'DONE'), 'w').write(time.ctime() + '\n')


if __name__ == '__main__':
    score_case(os.path.abspath(sys.argv[1]), sys.argv[2])
