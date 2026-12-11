"""Step 1, corroborated tissue masking of one case. Each slide gets its own mask; the sections are aligned; tissue is then
recovered, removed or grown according to what the other sections of the case show. Everything outside the final mask is
painted the slide's glass colour. Writes <out>/cases/<case>/masked/<image>.png (10x, same grid as the input), used for
glomerulus segmentation only; registration uses the original slides."""
import os

import numpy as np
from PIL import Image

import config
from ..data import case_sections, log
from . import align, corroborate as co, methods, pieces as pc
from .names import category_of, stain_of

Image.MAX_IMAGE_PIXELS = None


def masked_path(out, case, stem):
    return os.path.join(out, "cases", case, "masked", stem + ".png")


def slide(case, stem):
    return Image.open(os.path.join(config.IMAGES_DIR, case, stem + ".png")).convert("RGB")


def final_pieces(case, stems):
    """{stem: labelled final tissue on the thumbnail grid}, {stem: alignment info}."""
    tissue, per_slide, mask_all, pool, grow_pool = {}, {}, {}, {}, {}
    for s in stems:
        rgb = np.asarray(slide(case, s).reduce(config.MASK_SHRINK))
        ihc = category_of(stain_of(s)) == "IHC"
        main = methods.main_mask(rgb, case, s)
        pale = methods.pale_mask(rgb) if ihc else None
        per_slide[s] = pc.clean_pieces(main, rgb, pale)
        tissue[s] = per_slide[s] > 0
        mask_all[s] = main if pale is None else main | pale
        pool[s] = methods.pool_mask(rgb)
        if ihc:
            grow_pool[s] = mask_all[s] | pool[s] | pale

    structural = [s for s in stems if category_of(stain_of(s)) == "structural"]
    anchor = next((s for s in stems if stain_of(s) in config.ANCHOR_STAINS), (structural or stems)[0])
    to_canvas, info, shape = align.align_case(case, tissue, anchor)

    warped = {s: align.warp_labels(per_slide[s], to_canvas[s], shape) for s in stems}
    seed, _ = co.choose_layout(warped, structural or stems)
    good = {s: align.warp_labels(tissue[s], to_canvas[s], shape) > 0 for s in stems if info[s]["dice"] >= config.POOR_DICE}
    layout = co.add_consensus_tissue(warped[seed], good)
    layout, _ = co.drop_unsupported_pieces(layout, good)
    layout_labels = {int(k) for k in np.unique(layout) if k}

    final = {}
    for s in stems:
        layout_here = align.warp_labels(layout, np.linalg.inv(to_canvas[s]), tissue[s].shape)
        recovered, _ = co.recover_tissue(pool[s], tissue[s], layout_here, min_overlap=config.RECOVER_OVERLAP)
        t = tissue[s] | recovered
        labels, _ = co.label_by_layout(t, layout_here, allow_extra=True)
        labels, _ = co.attach_fragments(labels, mask_all[s], config.ATTACH_UM)
        if info[s]["dice"] >= config.CORROBORATE_DICE:
            labels, _ = co.drop_uncorroborated(labels, layout_labels, to_canvas[s], shape,
                                               [m for k, m in good.items() if k != s])
        if s in grow_pool and info[s]["dice"] >= config.POOR_DICE:
            inv = np.linalg.inv(to_canvas[s])
            others = [align.warp_labels(tissue[o], to_canvas[o] @ inv, t.shape) > 0
                      for o in stems if o != s and info[o]["dice"] >= config.POOR_DICE]
            labels, _ = co.grow_into_support(labels, grow_pool[s], others, config.GROW_SUPPORT, config.GROW_TRIM_UM)
        final[s] = labels
    return final, info


def paint(full, labels):
    """Slide array with everything outside the footprint of `labels` set to glass colour."""
    fp = pc.footprints(labels) > 0
    full = full.copy()
    H, W = full.shape[:2]
    d = config.MASK_SHRINK
    big = Image.fromarray((fp * 255).astype(np.uint8)).resize((fp.shape[1] * d, fp.shape[0] * d), Image.BILINEAR)
    big = np.asarray(big) > 127
    keep = np.zeros((H, W), bool)
    h, w = min(H, big.shape[0]), min(W, big.shape[1])
    keep[:h, :w] = big[:h, :w]
    full[~keep] = pc.glass_colour(full)
    return full


def mask_case(out, case):
    stems = list(case_sections(case).image)
    if all(os.path.exists(masked_path(out, case, s)) for s in stems):
        return
    final, info = final_pieces(case, stems)
    os.makedirs(os.path.dirname(masked_path(out, case, stems[0])), exist_ok=True)
    for s in stems:
        p = masked_path(out, case, s)
        Image.fromarray(paint(np.asarray(slide(case, s)), final[s])).save(p + ".tmp.png")
        os.replace(p + ".tmp.png", p)
        log(case, s, f"masked (alignment Dice {info[s]['dice']:.2f})")
