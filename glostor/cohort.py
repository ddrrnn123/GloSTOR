"""4-6 over all cases (CPU): stacks (cutting levels), tracks, and one section order per stack.
4 Stacks: two sections belong to one stack if they share glomeruli. Pair score = summed IoU of matched glomeruli /
  min(n_a, n_b). The cut-off is set from the data (Otsu split of all pair scores of the run); per case, average-linkage
  clustering stops below it; a section left alone joins its strongest partner if that pair is above it; a stack of 1-2
  sections joins the 3+ stack it shares most with if their mean score is >= 0.75 x the cut-off.
5 Tracks per stack (glostor.order). 6 One order per stack, fitted to all of its tracks.
Direction (which end is first) cannot be known from size; orders are written with the lower section number first.
Writes <out>/{pair_shares,groups,tracks,orders,costs}.csv and summary.txt."""
import os, sys, json, itertools
import numpy as np, pandas as pd
from shapely.geometry import Polygon
from .data import section_of, log
from .order import tracks_for, search_orders
import config as C


def otsu(x):
    x = np.sort(np.asarray(x, float)); best, t = -1, None
    for i in range(1, len(x)):
        if x[i] == x[i - 1]: continue
        a, b = x[:i], x[i:]; v = len(a) * len(b) * (a.mean() - b.mean()) ** 2
        if v > best: best, t = v, (x[i - 1] + x[i]) / 2
    return t


def case_shares(Lk):
    """Pair score for stacks: summed IoU of matched glomeruli / min(n_a, n_b)."""
    Lk = Lk.assign(m=np.minimum(Lk.n_a, Lk.n_b), siou=Lk.n_match * Lk.mean_iou.fillna(0))
    g = Lk.groupby(['a', 'b']).agg(n_match=('n_match', 'sum'), siou=('siou', 'sum'), m=('m', 'sum')).reset_index()
    g['share'] = g.siou / g.m
    return g


def cluster(ims, Sh, tau, frag=C.FRAG_MERGE):
    """Average-linkage: merge the two groups with the highest mean share while it is >= tau; then lone sections and
    1-2 section fragments (see module docstring)."""
    sh = {(r.a, r.b): r.share for r in Sh.itertuples()}; sh.update({(b, a): v for (a, b), v in list(sh.items())})
    G = [[i] for i in ims]
    while len(G) > 1:
        best = (-1, None)
        for i, j in itertools.combinations(range(len(G)), 2):
            v = [sh[(x, y)] for x in G[i] for y in G[j] if (x, y) in sh]
            if v and np.mean(v) > best[0]: best = (np.mean(v), (i, j))
        if best[1] is None or best[0] < tau: break
        i, j = best[1]; G[i] = G[i] + G[j]; G.pop(j)
    for g in [g for g in G if len(g) == 1]:
        x = g[0]; cand = [(v, y) for (a, y), v in sh.items() if a == x]
        if not cand: continue
        v, y = max(cand)
        if v < tau: continue
        tgt = next(h for h in G if y in h)
        if tgt is not g: tgt.append(x); g.remove(x)
    G = [g for g in G if g]
    if frag > 0:
        for g in sorted([g for g in G if len(g) <= 2], key=len):
            big = [h for h in G if len(h) >= 3 and h is not g]
            cand = [(np.mean([sh[(x, y)] for x in g for y in h if (x, y) in sh] or [0]), h) for h in big]
            if not cand: continue
            v, h = max(cand, key=lambda t: t[0])
            if v >= frag * tau: h.extend(g); g.clear()
        G = [g for g in G if g]
    return [sorted(g, key=section_of) for g in G]


def run_cohort(out, cases=None):
    cases = cases or sorted(d for d in os.listdir(os.path.join(out, 'cases')) if os.path.exists(os.path.join(out, 'cases', d, 'DONE')))
    L = pd.concat([pd.read_csv(os.path.join(out, 'cases', c, 'links.csv')) for c in cases])
    SH = pd.concat([case_shares(L[L.case == c]).assign(case=c) for c in cases]); SH.to_csv(os.path.join(out, 'pair_shares.csv'), index=False)
    tau = otsu(SH.share.dropna())
    lo, hi = SH.share[SH.share < tau], SH.share[SH.share >= tau]
    lines = [f'GloSTOR: {len(cases)} cases.',
             f'Stacks: section pairs share glomeruli or not. Cut-off {tau:.2f} from the data (Otsu over {len(SH)} pairs; '
             f'below: median {lo.median():.2f}, n={len(lo)}; above: median {hi.median():.2f}, n={len(hi)}).']
    G, rows = [], []
    for c in cases:
        O = pd.read_csv(os.path.join(out, 'cases', c, 'objects.csv'))
        ims = sorted(O.image.unique(), key=section_of); sh = SH[SH.case == c]
        groups = cluster(ims, sh, tau)
        for gi, g in enumerate(groups):
            G.append(dict(case=c, group=gi, sections=','.join(str(section_of(i)) for i in g), images='|'.join(g)))
            if len(g) < C.MIN_TRACK: continue
            shs = {i: sh[(sh.a == i) | (sh.b == i)][lambda d: d.a.isin(g) & d.b.isin(g)].share.sum() for i in g}
            x = O[O.image.isin(g)]
            present = [i for i in g if i in set(x.image)]
            if len(present) < C.MIN_TRACK: continue
            med = max(present, key=lambda i: shs[i]); rest = sorted([i for i in present if i != med], key=lambda i: -shs[i])
            k = (len(rest) + 1) // 2; seq = rest[:k][::-1] + [med] + rest[k:]   # best-connected section in the middle = reference
            secs = [section_of(i) for i in seq]
            polys = {section_of(i): (i, [Polygon(json.loads(p)).buffer(0) for p in y.poly]) for i, y in x.groupby('image')}
            T, _ = tracks_for(out, polys, secs, c)
            st = dict(zip(x.section, x.stain))
            for k, t in enumerate(T):
                if len(t) < C.MIN_TRACK: continue
                for s, j, w, a in t:
                    rows.append(dict(case=c, group=gi, secs=','.join(map(str, sorted(secs))), track=k, section=s, stain=st[s],
                                     area_px=a, r=np.sqrt(a / np.pi), x=w.centroid.x, y=w.centroid.y))
    Gd = pd.DataFrame(G); Gd.to_csv(os.path.join(out, 'groups.csv'), index=False)
    sizes = Gd.sections.str.count(',') + 1
    lines.append(f'  {len(Gd)} stacks in {len(cases)} cases; sections per stack: ' + ', '.join(f'{k}: {v}' for k, v in sizes.value_counts().sort_index().items()))
    D = pd.DataFrame(rows)
    D['logr'] = np.log(D.r); D['dev'] = D.logr - D.groupby(['case', 'group', 'track']).logr.transform('mean')
    off = D.groupby('stain').dev.median(); D['r_adj'] = np.exp(D.logr - D.stain.map(off))
    D.to_csv(os.path.join(out, 'tracks.csv'), index=False)
    lines.append(f'Tracks: {D.groupby(["case", "group", "track"]).ngroups} glomeruli on >= {C.MIN_TRACK} sections. Stain offset in log r: {off.round(3).to_dict()}')
    R, Cs = [], []
    for (c, gi, secs), x in D.groupby(['case', 'group', 'secs']):
        T = [dict(zip(t.section, t.r_adj)) for _, t in x.groupby('track')]
        ss = tuple(map(int, secs.split(',')))
        cost, exact = search_orders(T, ss)
        keep = sorted(cost.items(), key=lambda kv: kv[1])
        if len(keep) > 5040: keep = keep[:500]   # large stacks: store the best 500 orders
        for p, v in keep: Cs.append(dict(case=c, group=gi, secs=secs, order='>'.join(map(str, p)), cost=v, n_tracks=len(T)))
        vals = sorted(set(round(v, 12) for v in cost.values())); m = vals[0]
        tied = ['>'.join(map(str, p)) for p in sorted(p for p, v in cost.items() if v - m < 1e-9)]   # numeric order: first = used
        R.append(dict(case=c, group=gi, sections=secs, n_tracks=len(T), order=tied[0] if len(tied) == 1 else '',
                      status='determined' if len(tied) == 1 else f'undetermined: {len(tied)} orders tie', tied=' | '.join(tied),
                      margin=(vals[1] - m) if len(vals) > 1 else 0.0, search='all orders' if exact else 'local search'))
    R = pd.DataFrame(R); R.to_csv(os.path.join(out, 'orders.csv'), index=False); pd.DataFrame(Cs).to_csv(os.path.join(out, 'costs.csv'), index=False)
    det = R.status.eq('determined')
    lines.append(f'Stack orders: {len(R)}; determined {det.sum()} ({det.mean():.0%}), undetermined (tie) {(~det).sum()}.')
    lines.append('Direction (which end is first) cannot be known from size; orders are written with the lower section number first.')
    t = '\n'.join(lines); print(t); open(os.path.join(out, 'summary.txt'), 'w').write(t + '\n')
