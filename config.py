"""Paths and settings for GloSTOR.

Every input path can be overridden with an environment variable of the same name. By default the data are expected under
./data (STAINBRIDGE_DATA_ROOT); see DATA.md. The settings below are the ones the paper's results were produced with.
"""
import os
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent


def _path(name: str, default: Path) -> Path:
    return Path(os.environ.get(name, str(default)))


# ---- inputs (read-only; produced by the StainBridge preprocessing) ----
STAINBRIDGE_DATA_ROOT = _path("STAINBRIDGE_DATA_ROOT", PROJECT_DIR / "data")
IMAGES_DIR = _path("IMAGES_DIR", STAINBRIDGE_DATA_ROOT / "MVI_deid_images")              # 10x slide PNGs
SLIDE_MANIFEST = _path("SLIDE_MANIFEST", IMAGES_DIR / "regions_10x_exact_manifest.csv")  # which PNGs are full slides
CROP_OFFSETS_CSV = _path("CROP_OFFSETS_CSV", IMAGES_DIR / "crop_offsets.csv")            # PNG px -> scanner px
MASKS_DIR = _path("MASKS_DIR", STAINBRIDGE_DATA_ROOT / "MVI_deid_masks")                 # StainBridge tissue masks (registration)
MATCHER_DIR = _path("MATCHER_DIR", STAINBRIDGE_DATA_ROOT / "Normalized_matching_sweep")  # StainBridge matcher images
STAINBRIDGE_AFFINES = _path("STAINBRIDGE_AFFINES", STAINBRIDGE_DATA_ROOT / "XFeat_alignment_sweep")  # StainBridge affines
WEIGHTS_DIR = _path("WEIGHTS_DIR", PROJECT_DIR / "weights")                              # fine-tuned Omni-Seg folds

# ---- third-party code, used unchanged (scripts/fetch_third_party.sh) ----
OMNISEG_DIR = _path("OMNISEG_DIR", PROJECT_DIR / "third_party" / "Omni-Seg")
ACCELERATED_FEATURES_DIR = _path("ACCELERATED_FEATURES_DIR", PROJECT_DIR / "third_party" / "accelerated_features")
STAINBRIDGE_SCRIPTS = _path("STAINBRIDGE_SCRIPTS", STAINBRIDGE_DATA_ROOT / "stainbridge_scripts")

# ---- annotations: training and evaluation only, never read by the pipeline ----
LANDMARKS_DIR = _path("LANDMARKS_DIR", STAINBRIDGE_DATA_ROOT / "MVI_deid_landmarks")
TISSUE_GT_DIR = _path("TISSUE_GT_DIR", STAINBRIDGE_DATA_ROOT / "MVI_deid_tissue_gt")
HAND_SEG_DIR = _path("HAND_SEG_DIR", STAINBRIDGE_DATA_ROOT / "eval_set")   # annotated regions and glomerulus labels
HAND_DIR = _path("HAND_DIR", STAINBRIDGE_DATA_ROOT / "hand_tables")        # glomerulus outline polygons, hand stacks

# ---- constants ----
UM_PX = 1.05                  # 10x PNG resolution (um per px)
STRUCTURAL = ("PAS", "H&E", "Trich", "PAMS")

# 1 corroborated tissue masking (on thumbnails)
MASK_SHRINK = 8               # thumbnail = 10x PNG reduced 8x
MASK_UM_PX = 8.4              # thumbnail resolution
ANCHOR_STAINS = ("H&E", "PAS")  # the first such section anchors the case canvas
POOR_DICE = 0.5               # sections aligned worse than this do not vote
RECOVER_OVERLAP = 0.5         # share of a candidate piece that must lie on agreed tissue to be recovered
ATTACH_UM = 150               # left-out mask fragments this close to tissue are attached
CORROBORATE_DICE = 0.65       # uncorroborated pieces are removed only on sections aligned at least this well
GROW_SUPPORT = 2              # pale IHC grows only where at least this many other sections show tissue
GROW_TRIM_UM = 70

# 2 glomerulus outlines: fine-tuned Omni-Seg capsule (task 2) at 5x, 512 px tiles, 50% overlap
OMNISEG_TILE = 512
OMNISEG_TASK, OMNISEG_SCALE = 2, 0
PROB_CUT = 0.5                # pixel probability for a glomerulus
MIN_AREA_UM2 = 5000           # smallest glomerulus kept
CONF = {"structural": 0.9, "ihc": 0.8}   # mean probability inside the outline
SOLIDITY = 0.9

# 3 registration: best of three XFeat affines by tissue-mask Dice, then DeeperHistReg (default nonrigid) on the 1/5 grid
XFEAT_MATCH_MAX = 1000
XF_SETTINGS = (("ours", "deconv"), ("sb", "deconv_mask_only"), ("sb", "raw_norm_only"))
DHR_SHRINK = 5

# 4 links, stacks, tracks, order
MATCH_IOU = 0.3               # one-to-one glomerulus match between two registered sections
TRACK_IOU = 0.3
MIN_TRACK = 3                 # a track (glomerulus) must be on >= 3 sections
FRAG_MERGE = 0.75             # a 1-2 section stack joins the 3+ stack it shares most with at >= 0.75 x the cut-off
EXACT_MAX = 10                # stacks up to this size: every order scored; larger: local search

# 5 3D frame
IMG_STEP = 5                  # stack images written on the 1/5 grid
