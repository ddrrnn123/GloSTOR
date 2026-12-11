"""Stacks and section orders against hand annotations.
The hand reference is made with the pipeline's own tracking, stain offset and cost, with hand outlines in place of the
automatic ones, separately for each biopsy piece the annotators identified. It is read from HAND_DIR/order_reference.csv
if that file exists (the fixed reference behind the paper's table); otherwise it is built from this run's registrations. The run's order of
the best-overlapping stack is compared with it on the shared sections (any tied hand order counts), beside slide-number
order, VALIS (if its runs are present) and random order.
  python evaluation/score_order.py <run> [--valis <valis_out>]   -> <run>/evaluation/order/summary.txt"""
import os, sys, json, itertools
import numpy as np, pandas as pd
from shapely.geometry import Polygon
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import config as C
from glostor.data import section_of
from glostor.order import tracks_for, search_orders, induce
from common import hand_outlines_table, hand_stacks


def hand_reference(run, od):
    """Hand tracks and order costs on the hand stacks (as hand_reference.py of the paper run)."""
    H = hand_outlines_table(); HG = hand_stacks(); SH = pd.read_csv(os.path.join(run, 'pair_shares.csv'))
    rows = []
    for c, Oc in H.groupby('case'):
        st = HG[HG.case == c]
        if st.empty or not os.path.isdir(os.path.join(run, 'cases', c)): continue
        img = dict(zip(Oc.section, Oc.image)); sh = SH[SH.case == c]
        for gi, g in enumerate(st.stacks.iloc[0].replace('*', '').split(' / ')):
            secs_all = [int(s) for s in g.split(',') if int(s) in img]
            if len(secs_all) < C.MIN_TRACK: continue
            ims = [img[s] for s in secs_all]
            shs = {i: sh[((sh.a == i) | (sh.b == i)) & sh.a.isin(ims) & sh.b.isin(ims)].share.sum() for i in ims}
            for b, x in Oc[Oc.section.isin(secs_all)].groupby('biopsy'):
                present = [i for i in ims if i in set(x.image)]
                if len(present) < C.MIN_TRACK: continue
                med = max(present, key=lambda i: shs[i]); rest = sorted([i for i in present if i != med], key=lambda i: -shs[i])
                k = (len(rest) + 1) // 2; seq = rest[:k][::-1] + [med] + rest[k:]
                secs = [section_of(i) for i in seq]
                polys = {section_of(i): (i, [Polygon(json.loads(p)).buffer(0) for p in y.poly]) for i, y in x.groupby('image')}
                T, _ = tracks_for(run, polys, secs, c); stn = dict(zip(x.section, x.stain))
                for t_i, t in enumerate(T):
                    if len(t) < C.MIN_TRACK: continue
                    for s, _, w, a in t:
                        rows.append(dict(case=c, biopsy=b, group=gi, secs=','.join(map(str, sorted(secs))), track=t_i, section=s, stain=stn[s], area_px=a, r=np.sqrt(a / np.pi)))
    D = pd.DataFrame(rows)
    D['logr'] = np.log(D.r); D['dev'] = D.logr - D.groupby(['case', 'biopsy', 'group', 'track']).logr.transform('mean')
    off = D.groupby('stain').dev.median(); D['r_adj'] = np.exp(D.logr - D.stain.map(off)); D.to_csv(os.path.join(od, 'tracks.csv'), index=False)
    Cs = []
    for (c, b, gi, secs), x in D.groupby(['case', 'biopsy', 'group', 'secs']):
        T = [dict(zip(t.section, t.r_adj)) for _, t in x.groupby('track')]
        cost, exact = search_orders(T, tuple(map(int, secs.split(','))))
        keep = sorted(cost.items(), key=lambda kv: kv[1]); keep = keep if len(keep) <= 5040 else keep[:500]
        for p, v in keep: Cs.append(dict(case=c, biopsy=b, group=gi, secs=secs, order='>'.join(map(str, p)), cost=v, n_tracks=len(T)))
    Ch = pd.DataFrame(Cs); Ch.to_csv(os.path.join(od, 'costs.csv'), index=False)
    return D, Ch


def kendall(a, b):
    pb = {s: i for i, s in enumerate(b)}; x = [pb[s] for s in a]; return sum(x[i] > x[j] for i, j in itertools.combinations(range(len(x)), 2))


def metrics(a, refs):
    n = len(a); npair = n * (n - 1) / 2; cands = [y for h in refs for y in (h, h[::-1])]; b = min(cands, key=lambda y: kendall(a, y)); k = kendall(a, b)
    pa = {s: i for i, s in enumerate(a)}
    return dict(exact=float(k == 0), pairwise=1 - k / npair, swaps=k, swaps_norm=k / npair, disp_max=max(abs(pa[s] - i) for i, s in enumerate(b)), within1=float(k <= 1))


def units(run, Ch, valis):
    """One row per (hand stack, biopsy piece) and method."""
    Z = pd.read_csv(os.path.join(run, 'orders.csv'))
    Z['order'] = [r.order if isinstance(r.order, str) and r.order else r.tied.split(' | ')[0] for r in Z.itertuples()]
    T = lambda s: tuple(map(int, s.split('>')))
    rng = np.random.default_rng(0); rows = []
    for (c, bi, lev), h in Ch.groupby(['case', 'biopsy', 'group']):
        hand = [T(o) for o in h[h.cost - h.cost.min() < 1e-9].order]
        hs = set(map(int, h.secs.iloc[0].split(',')))
        cand = [(len(set(T(r.order)) & hs), i, r) for i, r in enumerate(Z[Z.case == c].itertuples())]
        if not cand: continue
        n, _, r = max(cand, key=lambda t: (t[0], -t[1]))
        if n < 3: continue
        sh = set(T(r.order)) & hs
        refs = sorted({induce(o, sh) for o in hand})
        orders = {'GloSTOR': induce(T(r.order), sh), 'slide number': induce(tuple(sorted(sh)), sh)}
        f = os.path.join(valis, 'runs', 'own', c, 'order.json') if valis else ''
        if os.path.exists(f):
            v = tuple(json.load(open(f))['sections'])
            if sh <= set(v): orders['VALIS'] = induce(v, sh)
        rec = {k: metrics(v, refs) for k, v in orders.items()}
        rec['random'] = pd.DataFrame([metrics(induce(tuple(rng.permutation(sorted(sh))), sh), refs) for _ in range(500)]).mean().to_dict()
        for k, m in rec.items():
            rows.append(dict(case=c, biopsy=bi, level=lev, method=k, n_sec=len(sh), **m))
    return pd.DataFrame(rows)


def main(run, valis=None):
    run = os.path.abspath(run); od = os.path.join(run, 'evaluation', 'order'); os.makedirs(os.path.join(od, 'hand_ref'), exist_ok=True)
    fixed = os.path.join(C.HAND_DIR, 'order_reference.csv')
    Ch = pd.read_csv(fixed) if os.path.exists(fixed) else hand_reference(run, os.path.join(od, 'hand_ref'))[1]
    U = units(run, Ch, valis); U.to_csv(os.path.join(od, 'units.csv'), index=False)
    L = ['Hand reference: ' + ('HAND_DIR/order_reference.csv' if os.path.exists(fixed) else "built from this run")]
    key = ['case', 'biopsy', 'level']
    big = U[(U.method == 'GloSTOR') & (U.n_sec >= 4)][key]
    for title, x in (('All stacks', U), ('Stacks with >= 4 sections', U.merge(big, on=key))):
        L += ['', f'{title} (n={int((x.method == "GloSTOR").sum())})', f'{"method":14s} exact   Kendall tau']
        for m in ('random', 'slide number', 'VALIS', 'GloSTOR'):
            y = x[x.method == m]
            if len(y): L.append(f'{m:14s} {y.exact.mean():5.1%}   {2 * y.pairwise.mean() - 1:.3f}')
    t = '\n'.join(L); print(t); open(os.path.join(od, 'summary.txt'), 'w').write(t + '\n')


if __name__ == '__main__':
    a = sys.argv[1:]
    main(a[0], a[a.index('--valis') + 1] if '--valis' in a else None)
