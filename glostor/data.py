"""The sections of a case, and helpers for section names."""
import os
import time

import pandas as pd

import config as C


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def section_of(image):
    """image_<NN>_<stain> -> NN (used only as a name; the pipeline never assumes slide numbers follow the cutting order)."""
    return int(image.split('_')[1])


def is_structural(stain):
    return stain in C.STRUCTURAL


def all_sections():
    """Every full-slide image listed in the slide manifest that exists on disk (cropped sub-regions are not sections)."""
    M = pd.read_csv(C.SLIDE_MANIFEST)
    M = M[M['mode'] == 'Full']
    M = M[[os.path.exists(os.path.join(C.IMAGES_DIR, r.case_folder, r.image_name)) for r in M.itertuples()]]
    S = pd.DataFrame(dict(case=M.case_folder, image=M.image_name.str[:-4]))
    S['stain'] = S.image.str.split('_', n=2).str[-1]
    S['section'] = S.image.map(section_of)
    return S.sort_values(['case', 'image']).reset_index(drop=True)


def case_sections(case):
    S = all_sections()
    return S[S.case == case].reset_index(drop=True)


def section_id(case, image):
    return f'{case}__{image}'.replace('&', 'and')


def cases():
    return sorted(all_sections().case.unique())
