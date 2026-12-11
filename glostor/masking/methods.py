"""Single-slide tissue masks, computed on a thumbnail (the 10x slide reduced 8x, about 8.4 um/px).
  main_mask   entropy mask (EntropyMasker; Song et al., Sci Rep 2023, github.com/CirculatoryHealth/EntropyMasker), cleaned;
              on PAMS the upper bound of the threshold search window is raised from 4 to 6 (mounting-medium film)
  pale_mask   optical density or band-pass texture with hysteresis, for pale IHC
  pool_mask   permissive entropy mask: candidate tissue for cross-section recovery"""
import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.signal import argrelextrema
from skimage.filters import apply_hysteresis_threshold, gaussian, threshold_otsu
from skimage.filters.rank import entropy
from skimage.morphology import binary_closing, disk, remove_small_holes, remove_small_objects

import config
from .names import stain_of


def mm2_to_px(mm2: float) -> int:
    return int(mm2 * 1000000.0 / config.MASK_UM_PX ** 2)


def clean(mask, close_radius=2, max_hole_mm2=0.02, min_object_mm2=0.005):
    """Close, drop specks, fill small holes."""
    mask = binary_closing(mask, disk(close_radius))
    mask = remove_small_objects(mask, mm2_to_px(min_object_mm2))
    return remove_small_holes(mask, mm2_to_px(max_hole_mm2))


def optical_density(rgb):
    """Per-channel optical density relative to this slide's glass (97th percentile)."""
    I0 = np.percentile(rgb.reshape(-1, 3), 97, axis=0).clip(1, None)
    return -np.log10(np.clip((rgb.astype(np.float32) + 1) / (I0 + 1), 0.001, 1))


def texture_energy(rgb, sigma_fine=1, sigma_coarse=4, sigma_energy=3):
    """Local RMS of a difference-of-Gaussians response of the gray image."""
    g = rgb.mean(2).astype(np.float32)
    dog = gaussian(g, sigma_fine, preserve_range=True) - gaussian(g, sigma_coarse, preserve_range=True)
    return np.sqrt(gaussian(dog ** 2, sigma_energy, preserve_range=True))


def od_texture(rgb, case=None, stem=None, tex_strong=1.0, od_strong=0.08, weak=0.5):
    """Pale-tissue mask: texture or optical density above threshold, grown by hysteresis."""
    od = gaussian(optical_density(rgb).sum(2), 2)
    score = np.maximum(texture_energy(rgb) / tex_strong, od / od_strong)
    return clean(apply_hysteresis_threshold(score, weak, 1.0), 3, 0.05, 0.005)


def entropy_threshold_mask(rgb, window=(1, 4)):
    """Threshold the local entropy at the last histogram minimum inside `window` (Otsu if there is none)."""
    (lo, hi) = window
    ent = entropy(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), disk(5))
    (counts, edges) = np.histogram(ent, 30)
    thr = None
    for i in argrelextrema(counts, np.less)[0]:
        if lo < edges[i] < hi:
            thr = edges[i]
    fallback = thr is None
    if fallback:
        thr = threshold_otsu(ent)
    return (ent >= thr, fallback)


def entropymasker_all_clean(rgb, case=None, stem=None):
    """Permissive entropy mask: every component, standard cleaning."""
    return clean(entropy_threshold_mask(rgb)[0], 2, 0.02, 0.005)


def entropymasker_all_tidy(rgb, case=None, stem=None):
    """As above, also dropping components under 0.1 mm2."""
    m = clean(entropy_threshold_mask(rgb)[0], 2, 0.02, 0.005)
    return remove_small_objects(m, mm2_to_px(0.1))


PAMS_ENTROPY_WINDOW = (1, 6)


def entropymasker_pams_tuned(rgb, case=None, stem=None):
    """The main mask: tidy entropy mask, wider search window on PAMS."""
    if stain_of(stem or '') != 'PAMS':
        return entropymasker_all_tidy(rgb)
    m = entropy_threshold_mask(rgb, window=PAMS_ENTROPY_WINDOW)[0]
    return remove_small_objects(clean(m, 2, 0.02, 0.005), mm2_to_px(0.1))


main_mask, pale_mask, pool_mask = entropymasker_pams_tuned, od_texture, entropymasker_all_clean
