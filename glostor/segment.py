"""1a Glomerulus probability maps: OmniSeg (capsule task, 5x) fine-tuned on hand outlines, one model for structural stains
and one for IHC, each trained as two folds split by case (fold k trained on the cases with crc32(case) % 2 == k).
A case of the training cohort is predicted by the fold that did not see it (as for every result in the paper); any other
case by the mean of both folds. Input: the masked slide halved to 5x, padded with the slide's glass colour; 512 px tiles with
50% overlap, softmax averaged. Writes <out>/cases/<case>/prob/<section_id>.png (probability x 255, at 5x)."""
import os, sys, zlib
import numpy as np, torch
from PIL import Image
from .data import case_sections, is_structural, section_id, log
from .masking.run import masked_path
import config as C

Image.MAX_IMAGE_PIXELS = None


def fold_of(case): return zlib.crc32(case.encode()) % 2


def tile_starts(n, P=C.OMNISEG_TILE):
    if n <= P: return [0]
    s = list(range(0, n - P + 1, P // 2))
    if s[-1] != n - P: s.append(n - P)
    return s


@torch.no_grad()
def predict(model, img, task=C.OMNISEG_TASK, batch=16, P=C.OMNISEG_TILE):
    """img float32 HxWx3 in [0,1], already padded to >= P. Returns foreground probability HxW."""
    H, W = img.shape[:2]
    x = torch.from_numpy(img.transpose(2, 0, 1)).cuda()
    acc = torch.zeros((H, W), device='cuda'); cnt = torch.zeros((H, W), device='cuda')
    coords = [(y, xx) for y in tile_starts(H) for xx in tile_starts(W)]
    for i in range(0, len(coords), batch):
        cs = coords[i:i + batch]
        b = torch.stack([x[:, y:y + P, xx:xx + P] for y, xx in cs])
        n = len(cs)
        out = model(b, torch.full((n,), task, device='cuda'), torch.full((n,), C.OMNISEG_SCALE, device='cuda'))
        prob = torch.softmax(out.float(), 1)[:, 1]
        for (y, xx), p in zip(cs, prob):
            acc[y:y + P, xx:xx + P] += p; cnt[y:y + P, xx:xx + P] += 1
    return (acc / cnt).cpu().numpy()


_NETS = {}
def net(kind, k):
    if (kind, k) not in _NETS:
        sys.path.insert(0, str(C.OMNISEG_DIR / 'Omni_seg_pipeline_gpu'))
        from unet2D_Dodnet_ns import UNet2D
        m = UNet2D(num_classes=2, weight_std=False)
        m.load_state_dict(torch.load(C.WEIGHTS_DIR / f'{kind}_fold{k}.pth', map_location='cpu', weights_only=False))
        _NETS[(kind, k)] = m.cuda().eval()
    return _NETS[(kind, k)]


def predict_case(out, case):
    od = os.path.join(out, 'cases', case, 'prob'); os.makedirs(od, exist_ok=True)
    listed = C.WEIGHTS_DIR / 'training_cases.txt'          # cases used for fine-tuning, written by training/finetune.py
    cohort = {l.strip() for l in open(listed) if l.strip()} if listed.exists() else set()
    n = 0
    for r in case_sections(case).itertuples():
        p = os.path.join(od, section_id(case, r.image) + '.png')
        if os.path.exists(p): continue
        kind = 'structural' if is_structural(r.stain) else 'ihc'
        im = Image.open(masked_path(out, case, r.image)).convert('RGB'); w, h = max(1, round(im.width * .5)), max(1, round(im.height * .5))
        arr = np.asarray(im.resize((w, h), Image.BOX), np.float32) / 255; glass = np.percentile(arr.reshape(-1, 3), 97, axis=0)
        pad = np.empty((max(h, C.OMNISEG_TILE), max(w, C.OMNISEG_TILE), 3), np.float32); pad[:] = glass; pad[:h, :w] = arr
        if case in cohort:
            prob = predict(net(kind, 1 - fold_of(case)), pad)[:h, :w]
        else:
            prob = np.mean([predict(net(kind, k), pad)[:h, :w] for k in (0, 1)], 0)
        Image.fromarray((prob * 255).round().astype(np.uint8)).save(p); n += 1
    log(case, f'glomerulus probability maps: {n} new')
