# Data

No data are distributed with this code. This page describes what it reads. Everything defaults to a folder under
`STAINBRIDGE_DATA_ROOT`, and every path can be set separately by the variable of the same name in `config.py`.

## Pipeline inputs (from the StainBridge preprocessing)

| Path | Content | Variable |
|---|---|---|
| `MVI_deid_images/<case>/image_<NN>_<stain>.png` | 10x slide images, about 1.05 um/px; `NN` is the slide number | `IMAGES_DIR` |
| `MVI_deid_images/regions_10x_exact_manifest.csv` | `case_folder, image_name, mode`; rows with `mode == Full` are sections | `SLIDE_MANIFEST` |
| `MVI_deid_masks/<case>/<image>_mask.png` | StainBridge tissue masks (registration only) | `MASKS_DIR` |
| `Normalized_matching_sweep/<setting>/<case>/<image>_normalized.png` | StainBridge matcher images | `MATCHER_DIR` |
| `stainbridge_scripts/` | StainBridge's `step3_xfeat.py` and `config.py` | `STAINBRIDGE_SCRIPTS` |

Structural stains are PAS, H&E, Trichrome (`Trich`) and silver (`PAMS`); every other stain is treated as IHC.

## Annotations (training and evaluation only)

| Path | Content | Variable |
|---|---|---|
| `eval_set/regions.csv` | `region_id, case, image, stain, x0, y0, um_per_px, n_G, train`: one annotated region of a section, with its top-left corner in 10x px; `train` marks the regions used for fine-tuning | `HAND_SEG_DIR` |
| `eval_set/objects.csv` | `region_id, k, cls`: label value `k` is a glomerulus (`G`) or uncertain (`Q`) | |
| `eval_set/labels/<region_id>.png` | one label value per hand object, on the region's 10x grid | |
| `eval_set/area/<region_id>.png` | nonzero where the region was annotated | |
| `eval_set/images/<region_id>.png` | region image used for fine-tuning (outside the region painted glass colour) | |
| `hand_tables/structural_outlines.csv`, `ihc_outlines.csv` | glomerulus outlines: `case, image, section, stain, biopsy, poly` (JSON polygon, 10x px); `biopsy` is the biopsy piece the annotator assigned | `HAND_DIR` |
| `hand_tables/order_reference.csv` (optional) | `case, biopsy, group, secs, order, cost, n_tracks`: the cost of each section order on the hand tracks; fixes the ordering reference (see `evaluation/score_order.py`) | |
| `hand_tables/hand_stacks.csv` | `case, stacks`: hand grouping of sections, e.g. `1,2,3* / 5,6,7` | |
| `MVI_deid_tissue_gt/<case>__<image>.geojson` | hand tissue outlines, 10x px | `TISSUE_GT_DIR` |
| `MVI_deid_landmarks/<case>/S<n>_<stain>_<a>_<b>.geojson` | landmark pairs between sections `a` and `b` | `LANDMARKS_DIR` |
| `MVI_deid_images/crop_offsets.csv` | `case_folder, image_name, crop_x0, crop_y0, downsample`: scanner px to PNG px | `CROP_OFFSETS_CSV` |
| `XFeat_alignment_sweep/` | StainBridge's pairwise affines (baseline) | `STAINBRIDGE_AFFINES` |
