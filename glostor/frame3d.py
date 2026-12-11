"""7 3D stacks. Per stack, every section is moved into the frame of one reference section (the section with the highest
summed glomerulus-sharing score inside the stack) through a maximum spanning tree of the pairwise registrations, weighted by
that score (a pair with no score falls back to -1 + its tissue-mask Dice). Each tree edge is the pair's affine + DeeperHistReg.
The section order (orders.csv) gives z; spacing is uniform and the direction unknown.
Writes <out>/stacks/<case>/stack_<g>/: <image>.png (each section on the reference's 1/5 grid, in z order), outlines_ref.geojson (glomerulus
outlines in the frame, with a track id per glomerulus), stack.json (reference, tree, hops, z order)."""
import os, sys, json, itertools, time
import numpy as np, pandas as pd
from scipy.ndimage import map_coordinates
from .data import section_of, log
import config as C


def sample(u, q):
    return np.stack([map_coordinates(u[c], [q[:, 1], q[:, 0]], order=1, mode='nearest') for c in (0, 1)], 1)


class Edge:
    """m -> f: affine A (10x px) then DeeperHistReg backward field u on f's 1/S grid (register.py npz)."""
    def __init__(self, m, f, A, u=None, S=5, w=np.nan):
        self.m, self.f, self.A, self.S, self.w = m, f, np.asarray(A, np.float64)[:2], int(S), w
        self.u = None if u is None else np.asarray(u, np.float32)
        self.Li = np.linalg.inv(self.A[:, :2])

    def fwd(self, P, field):
        s = (P @ self.A[:, :2].T + self.A[:, 2]) / self.S
        if not field or self.u is None: return s * self.S
        q = s.copy()
        for _ in range(20): q = s - sample(self.u, q)
        return q * self.S

    def inv(self, P, field):
        q = P / self.S
        s = q + sample(self.u, q) if field and self.u is not None else q
        return (s * self.S - self.A[:, 2]) @ self.Li.T


class Frame:
    """Sections sharing one coordinate frame: tree edges, rooted at ref."""
    def __init__(self, key, ref, parent):
        self.key, self.ref, self.parent = key, ref, parent    # parent[n] = (edge, next node toward ref)
        self.nodes = [ref] + list(parent)

    def path(self, n):
        out = []
        while n != self.ref:
            e, nxt = self.parent[n]; out.append((e, n)); n = nxt
        return out

    def hops(self, n): return len(self.path(n))

    def weakest(self, n):
        w = [e.w for e, _ in self.path(n)]
        return float(min(w)) if w else np.nan

    def to_ref(self, P, n, field):
        P = np.asarray(P, np.float64)
        for e, cur in self.path(n): P = e.fwd(P, field) if e.m == cur else e.inv(P, field)
        return P

    def from_ref(self, P, n, field):
        P = np.asarray(P, np.float64)
        for e, cur in reversed(self.path(n)): P = e.inv(P, field) if e.m == cur else e.fwd(P, field)
        return P


def build_tree(key, nodes, edges, ref):
    """Maximum spanning tree (Kruskal) over edges {(a, b): Edge}, rooted at ref; nodes not reached stay unplaced."""
    comp = {n: n for n in nodes}
    def find(x):
        while comp[x] != x: comp[x] = comp[comp[x]]; x = comp[x]
        return x
    adj = {n: [] for n in nodes}
    for (a, b), e in sorted(edges.items(), key=lambda kv: -kv[1].w):
        ra, rb = find(a), find(b)
        if ra == rb: continue
        comp[ra] = rb; adj[a].append((b, e)); adj[b].append((a, e))
    parent, todo = {}, [ref]
    while todo:
        x = todo.pop()
        for y, e in adj[x]:
            if y != ref and y not in parent: parent[y] = (e, x); todo.append(y)
    return Frame(key, ref, parent)


def load_npz(path):
    if not os.path.exists(path): return None
    z = np.load(path)
    return z['A'], z['u'], int(z['S']), float(z['dice']) if 'dice' in z else np.nan


def stacks(out, case):
    G = pd.read_csv(os.path.join(out, 'groups.csv'))
    return [(int(r.group), r.images.split('|')) for r in G[G.case == case].itertuples()]


def edges_for(out, case, ims, field=True):
    sh = pd.read_csv(os.path.join(out, 'pair_shares.csv')); sh = sh[sh.case == case]
    share = {(r.a, r.b): r.share for r in sh.itertuples()}
    E = {}
    for a, b in itertools.combinations(sorted(ims, key=section_of), 2):
        z = load_npz(os.path.join(out, 'cases', case, 'fine', f'{a}_to_{b}.npz'))
        if z is None: continue
        A, u, S, dice = z
        v = share.get((a, b), np.nan)
        w = v if np.isfinite(v) else -1 + (dice if np.isfinite(dice) else 0)   # any sharing score beats the Dice fallback
        E[(a, b)] = Edge(a, b, A, u if field else None, S, w)
    return E, share


def frames(out, case, field=True):
    """{group: Frame}. field=False: affine only."""
    F = {}
    for g, ims in stacks(out, case):
        E, share = edges_for(out, case, ims, field)
        tot = {i: sum(v for (a, b), v in share.items() if i in (a, b) and a in ims and b in ims and np.isfinite(v)) for i in ims}
        ref = max(ims, key=lambda i: (tot[i], -section_of(i)))
        F[g] = build_tree(f'g{g}', ims, E, ref)
    return F


def poly(P):
    from shapely.geometry import Polygon
    g = Polygon(P).buffer(0)
    if g.geom_type == 'MultiPolygon': g = max(g.geoms, key=lambda x: x.area)
    return g


def match(Pa, Pb):
    cand = []
    for i, p in enumerate(Pa):
        for j, q in enumerate(Pb):
            if p.is_empty or q.is_empty or not p.intersects(q): continue
            inter = p.intersection(q).area; iou = inter / (p.area + q.area - inter)
            if iou >= C.MATCH_IOU: cand.append((iou, i, j))
    ui, uj, res = set(), set(), []
    for iou, i, j in sorted(cand, reverse=True):
        if i in ui or j in uj: continue
        ui.add(i); uj.add(j); res.append((i, j, iou))
    return res


def ref_grid(case, ref, step):
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    W, H = Image.open(os.path.join(C.IMAGES_DIR, case, ref + '.png')).size
    h, w = H // step, W // step
    yy, xx = np.mgrid[0:h, 0:w]
    return np.column_stack([(xx.ravel() + 0.5) * step, (yy.ravel() + 0.5) * step]), (h, w)


def warp_to(fr, case, n, step, field, kind, cache):
    """Section n's image ('rgb') or tissue mask ('mask') resampled onto fr.ref's grid at 1/step."""
    import cv2
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    key = (n, step, kind)
    if key not in cache.setdefault('src', {}):
        p = os.path.join(C.IMAGES_DIR, case, n + '.png') if kind == 'rgb' else os.path.join(C.MASKS_DIR, case, n + '_mask.png')
        if not os.path.exists(p): cache['src'][key] = None
        else:
            a = np.asarray(Image.open(p).convert('RGB' if kind == 'rgb' else 'L'))
            cache['src'][key] = cv2.resize(a, (a.shape[1] // step, a.shape[0] // step), interpolation=cv2.INTER_AREA)
    src = cache['src'][key]
    if src is None: return None
    G, (h, w) = ref_grid(case, fr.ref, step)
    Q = fr.from_ref(G, n, field) / step - 0.5
    mx, my = Q[:, 0].reshape(h, w).astype(np.float32), Q[:, 1].reshape(h, w).astype(np.float32)
    if kind == 'rgb': return cv2.remap(src, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
    return cv2.remap(src, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0


def stack_outputs(out, case, F=None):
    import cv2
    from shapely.geometry import mapping
    F = F or frames(out, case)
    O = pd.read_csv(os.path.join(out, 'cases', case, 'objects.csv'))
    R = pd.read_csv(os.path.join(out, 'orders.csv')); R = R[R.case == case]
    cache = {}
    for g, fr in F.items():
        d = os.path.join(out, 'stacks', case, f'stack_{g}'); os.makedirs(d, exist_ok=True)
        placed = [n for n in fr.nodes]
        unplaced = [n for _, ims in stacks(out, case) if _ == g for n in ims if n not in placed]
        Rg = R[R.group == g]
        order = None
        if len(Rg):
            r = Rg.iloc[0]
            order = dict(order=r.order if isinstance(r.order, str) and r.order else r.tied.split(' | ')[0],
                         n_tracks=int(r.n_tracks), status=r.status)
        z = {int(s): k for k, s in enumerate(order['order'].split('>'))} if order else {}
        for n in sorted(placed, key=lambda n: z.get(section_of(n), 999 + section_of(n))):
            im = warp_to(fr, case, n, C.IMG_STEP, True, 'rgb', cache)
            cv2.imwrite(os.path.join(d, n + '.png'), im[:, :, ::-1])
        # outlines in the frame; tracks by IoU >= 0.3 between sections (union-find)
        feats = []
        P = [(r.image, poly(fr.to_ref(np.asarray(json.loads(r.poly), float), r.image, True))) for r in O[O.image.isin(placed)].itertuples()]
        par = list(range(len(P)))
        def find(i):
            while par[i] != i: par[i] = par[par[i]]; i = par[i]
            return i
        by = {}
        for i, (n, p) in enumerate(P): by.setdefault(n, []).append(i)
        for na, nb in itertools.combinations(by, 2):
            for i, j, _ in match([P[k][1] for k in by[na]], [P[k][1] for k in by[nb]]):
                par[find(by[na][i])] = find(by[nb][j])
        ids = {}
        for i, (n, p) in enumerate(P):
            r = find(i); ids.setdefault(r, len(ids))
            feats.append(dict(type='Feature', geometry=mapping(p), properties=dict(image=n, section=section_of(n),
                              z=z.get(section_of(n)), track=int(ids[r]))))
        json.dump(dict(type='FeatureCollection', features=feats), open(os.path.join(d, 'outlines_ref.geojson'), 'w'))
        sizes = pd.Series([f['properties']['track'] for f in feats]).value_counts() if feats else pd.Series(dtype=int)
        meta = dict(case=case, group=g, reference=fr.ref, frame_px='10x PNG px of the reference; images here on the 1/5 grid',
                    sections=[dict(image=n, section=section_of(n), hops=fr.hops(n), weakest_edge_share=fr.weakest(n), z=z.get(section_of(n)))
                              for n in sorted(placed, key=section_of)],
                    unplaced=unplaced,
                    tree=[dict(a=e.m, b=e.f, share=e.w) for n, (e, _) in fr.parent.items()],
                    z_order=dict(order, note='uniform spacing; direction (which end is first) unknown; tied: first tied order') if order else None,
                    n_outlines=len(feats), n_tracks_3plus=int((sizes >= 3).sum()))
        json.dump(meta, open(os.path.join(d, 'stack.json'), 'w'), indent=1, default=float)
    open(os.path.join(out, 'stacks', case, 'DONE'), 'w').write(time.ctime() + '\n')
    log(case, f'3D stacks written: {len(F)}')
