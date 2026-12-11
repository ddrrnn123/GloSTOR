"""Stain names from file names: image_<NN>_<stain>."""
import config


def stain_of(stem):
    return stem.split("_", 2)[-1]


def category_of(stain):
    return "structural" if stain in config.STRUCTURAL else "IHC"
