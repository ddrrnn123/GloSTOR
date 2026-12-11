"""Fine-tune the Omni-Seg capsule task on hand glomerulus outlines. One model for structural stains and one for IHC, each
trained as two folds by case (fold k trains on the cases with crc32(case) % 2 == k and is used on the others).
Start: the released Omni-Seg weights (unchanged network). 512 px patches at 5x (70% centred on a glomerulus), flips,
90-degree turns, mild colour jitter; cross-entropy + Dice on the glomerulus class, uncertain outlines ignored; Adam 5e-5,
batch 8, mixed precision; 4,000 iterations (structural), 10,000 (IHC).
  python training/finetune.py <structural|ihc> <fold 0|1>   -> weights/<kind>_fold<k>.pth, weights/training_cases.txt
Data: HAND_SEG_DIR (DATA.md); the rows of regions.csv with train == 1."""
import os
import sys
import time
import zlib

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as Fn
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'evaluation'))
import config as C  # noqa: E402
from common import regions, region_labels  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
KIND, FOLD = sys.argv[1], int(sys.argv[2])
assert KIND in ('structural', 'ihc')
ITERS = int(os.environ.get('ITERS', 4000 if KIND == 'structural' else 10000))
PS = 512
RELEASED = (C.OMNISEG_DIR / 'Omni_seg_pipeline_gpu' / 'snapshots_2D' / 'fold1_with_white_Omni-Seg_normalwhole_1201' /
            'MOTS_DynConv_fold1_with_white_UNet2D_ns_normalwhole_1106_e89.pth')
fold_of = lambda case: zlib.crc32(case.encode()) % 2
Ob = pd.read_csv(os.path.join(C.HAND_SEG_DIR, 'objects.csv'))


def load(r):
    im = Image.open(os.path.join(C.HAND_SEG_DIR, 'images', r.region_id + '.png')).convert('RGB'); w, h = max(1, round(im.width * .5)), max(1, round(im.height * .5))
    x = np.asarray(im.resize((w, h), Image.BOX), np.float32) / 255
    g = region_labels(r.region_id)
    ob = Ob[Ob.region_id == r.region_id]; G = set(ob[ob.cls == 'G'].k); Q = set(ob[ob.cls == 'Q'].k)
    y = np.zeros(g.shape, np.uint8); y[np.isin(g, list(G))] = 1; y[np.isin(g, list(Q))] = 255
    y = np.asarray(Image.fromarray(y).resize((w, h), Image.NEAREST))
    glass = np.percentile(x.reshape(-1, 3), 97, axis=0)
    if x.shape[0] < PS or x.shape[1] < PS:
        H2, W2 = max(x.shape[0], PS), max(x.shape[1], PS); xp = np.empty((H2, W2, 3), np.float32); xp[:] = glass; xp[:x.shape[0], :x.shape[1]] = x
        yp = np.zeros((H2, W2), np.uint8); yp[:y.shape[0], :y.shape[1]] = y; x, y = xp, yp
    return x, y


def main():
    sys.path.insert(0, str(C.OMNISEG_DIR / 'Omni_seg_pipeline_gpu'))
    from unet2D_Dodnet_ns import UNet2D
    R = regions()
    R = R[(R.train == 1) & (R.stain.isin(C.STRUCTURAL) == (KIND == 'structural'))]
    torch.manual_seed(FOLD); rng = np.random.default_rng(FOLD)
    tr = R[R.case.map(fold_of) == FOLD]
    data = [load(r) for r in tr.itertuples()]
    fg = [np.argwhere(y == 1) for _, y in data]
    print(f'{KIND} fold {FOLD}: train {len(tr)} regions ({tr.case.nunique()} cases, {int(tr.n_G.sum())} glomeruli)', flush=True)
    model = UNet2D(num_classes=2, weight_std=False); sd = torch.load(RELEASED, map_location='cpu', weights_only=False)
    model.load_state_dict(sd.get('model', sd), strict=True); model.cuda().train()
    opt = torch.optim.Adam(model.parameters(), lr=5e-5); scaler = torch.cuda.amp.GradScaler(); t0 = time.time()
    for it in range(ITERS):
        xs, ys = [], []
        for _ in range(8):
            i = rng.integers(len(data)); x, y = data[i]; H, W = y.shape
            if len(fg[i]) and rng.random() < 0.7:
                cy, cx = fg[i][rng.integers(len(fg[i]))]; y0 = int(np.clip(cy - rng.integers(64, PS - 64), 0, H - PS)); x0 = int(np.clip(cx - rng.integers(64, PS - 64), 0, W - PS))
            else: y0, x0 = rng.integers(0, H - PS + 1), rng.integers(0, W - PS + 1)
            px, py = x[y0:y0 + PS, x0:x0 + PS].copy(), y[y0:y0 + PS, x0:x0 + PS].copy()
            k = rng.integers(4); px, py = np.rot90(px, k), np.rot90(py, k)
            if rng.random() < .5: px, py = px[:, ::-1], py[:, ::-1]
            px = np.clip((px - .5) * rng.uniform(.85, 1.15) + .5 + rng.uniform(-.06, .06, 3), 0, 1)
            xs.append(np.ascontiguousarray(px.transpose(2, 0, 1), dtype=np.float32)); ys.append(np.ascontiguousarray(py))
        xb = torch.from_numpy(np.stack(xs)).cuda(); yb = torch.from_numpy(np.stack(ys).astype(np.int64)).cuda()
        with torch.autocast('cuda', dtype=torch.float16):
            out = model(xb, torch.full((8,), 2, device='cuda'), torch.full((8,), 0, device='cuda')).float()
        ce = Fn.cross_entropy(out, yb, ignore_index=255)
        p = torch.softmax(out, 1)[:, 1]; v = (yb != 255).float(); t = (yb == 1).float()
        dice = 1 - (2 * (p * t * v).sum() + 1) / ((p * v).sum() + (t * v).sum() + 1)
        loss = ce + dice; opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        if it % 250 == 0: print(f'it {it} loss {loss.item():.3f} ce {ce.item():.3f} dice {dice.item():.3f} {time.time() - t0:.0f}s', flush=True)
    C.WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), C.WEIGHTS_DIR / f'{KIND}_fold{FOLD}.pth')
    listed = C.WEIGHTS_DIR / 'training_cases.txt'
    known = set(listed.read_text().split()) if listed.exists() else set()
    listed.write_text('\n'.join(sorted(known | set(R.case))) + '\n')


if __name__ == '__main__':
    main()
