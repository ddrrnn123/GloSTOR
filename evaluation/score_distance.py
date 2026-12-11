"""Glomerulus overlap after registration by how far apart two sections are, counted (A) in the GloSTOR order and (B) in
slide number (after score_registration).
  python evaluation/score_distance.py <run>   -> <run>/evaluation/registration/by_distance.csv"""
import glob
import os
import sys

import numpy as np
import pandas as pd

BINS, NAMES = [0, 1, 2, 3, 99], ['1 (adjacent)', '2', '3', '4+']
VARIANTS = ['og_aff', 'og_dhr', 'tree_dhr']


def sec(im): return int(im.split('_')[1])


def by_bin(O, gap):
    O = O.assign(bin=pd.cut(gap, BINS, labels=NAMES), den=np.minimum(O.n_a, O.n_b))
    W = O[O.variant.isin(VARIANTS)].pivot_table(index=['case', 'group', 'biopsy', 'a', 'b', 'bin', 'den'], columns='variant',
                                               values='sum_dice', observed=True).dropna().reset_index()
    return [dict(distance=b, n=len(d), **{v: d[v].sum() / d.den.sum() for v in VARIANTS}) for b, d in W.groupby('bin', observed=True)]


def main(run):
    reg = os.path.join(run, 'evaluation', 'registration')
    O = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(reg, 'cases', '*', 'outlines.csv')) if os.path.getsize(f) > 1])
    pos = {}
    for r in pd.read_csv(os.path.join(run, 'orders.csv')).itertuples():
        order = r.order if isinstance(r.order, str) and r.order else r.tied.split(' | ')[0]
        for i, s in enumerate(order.split('>')):
            pos[(r.case, r.group, int(s))] = i
    O['pa'] = [pos.get((c, g, sec(a))) for c, g, a in zip(O.case, O.group, O.a)]
    O['pb'] = [pos.get((c, g, sec(b))) for c, g, b in zip(O.case, O.group, O.b)]
    O = O.dropna(subset=['pa', 'pb'])
    rank = {}
    for (c, g), d in O.groupby(['case', 'group']):
        for i, s in enumerate(sorted(set(d.a.map(sec)) | set(d.b.map(sec)))):
            rank[(c, g, s)] = i
    slide_gap = [abs(rank[(c, g, sec(a))] - rank[(c, g, sec(b))]) for c, g, a, b in zip(O.case, O.group, O.a, O.b)]
    T = pd.DataFrame([dict(counted_in=name, **row) for name, gap in (('GloSTOR order', (O.pa - O.pb).abs().astype(int)),
                                                                     ('slide number', slide_gap)) for row in by_bin(O, gap)])
    T.to_csv(os.path.join(reg, 'by_distance.csv'), index=False)
    print(T.round(3).to_string(index=False))


if __name__ == '__main__':
    main(os.path.abspath(sys.argv[1]))
