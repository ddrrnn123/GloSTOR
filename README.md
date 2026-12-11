# GloSTOR: Cross-Stain Registration and Ordering of Renal Biopsy Sections

Glomerulus-guided section tracking, ordering and registration across structural and IHC stains.

## Abstract

Structural stains reveal renal tissue architecture, while immunohistochemistry (IHC) localizes proteins and cellular populations. Registering serial sections across these stains links morphology with marker expression in corresponding tissue structures. However, variable tissue placement and sparse IHC expression complicate segmentation and anatomical correspondence. Pairwise alignment alone also leaves section grouping and relative order unresolved, limiting coherent stack assembly, and registrations chained between slide-number neighbors accumulate error. We present GloSTOR, a glomerulus-guided framework for section tracking, ordering, and registration across structural and IHC stains. Tissue is masked with support from the other sections of a case, and Omni-Seg is fine-tuned to segment glomerular capsules across stains. Glomeruli tracked across sections group related sections into stacks, while trajectories of their cross-sectional sizes, measured before registration, guide relative ordering. Pairwise registration combines XFeat-based affine initialization with DeeperHistReg refinement, and transformations are composed along a maximum spanning tree weighted by glomerular correspondence. This keeps the 2D alignment separate from the estimated section order. Compared with the evaluated baselines, GloSTOR improves IHC glomerular segmentation and registration, with greater glomerular correspondence and tissue overlap. GloSTOR also achieved higher agreement with the annotation-derived reference order than the evaluated baselines. These findings support integrated anatomical association and relative stack assembly across structural and IHC sections, while physical cutting order remains to be independently validated.

## Pipeline

| Step | What it does | Code | Needs |
|---|---|---|---|
| 1 Tissue masking | Per-slide mask, then recovery, removal and growth supported by the other sections of the case | `glostor/masking/` | CPU |
| 2 Glomerulus segmentation | Fine-tuned Omni-Seg capsule model, separate structural and IHC weights, then size, confidence and solidity filters | `glostor/segment.py`, `outlines.py` | GPU |
| 3 Pairwise registration | Best of three XFeat affines by tissue Dice, then DeeperHistReg, for every pair of sections (unmasked slides) | `glostor/register.py`, `xfeat.py` | GPU |
| 4 Stacks, tracks, order | Glomeruli matched between registered sections group them into stacks and track each glomerulus; the order makes size rise then fall | `glostor/links.py`, `cohort.py`, `order.py` | CPU |
| 5 3D assembly | Registrations composed along a maximum spanning tree of glomerular overlap | `glostor/frame3d.py` | CPU |

The pipeline uses no slide-number order and no hand annotations.

## Quick start

```bash
pip install -r requirements.txt
bash scripts/fetch_third_party.sh
export STAINBRIDGE_DATA_ROOT=/path/to/data        # layout in DATA.md

python scripts/glostor.py all runs/my_run         # every case, on this machine (one GPU)
```

Each step can be run on its own (`python scripts/glostor.py -h`) and skips work already on disk.

- Installation: [INSTALL.md](INSTALL.md)
- Data layout and formats: [DATA.md](DATA.md)
- Training the segmentation models: [DEVELOP.md](DEVELOP.md)

## Outputs

| Path under the run folder | Content |
|---|---|
| `cases/<case>/masked/<image>.png` | slide with everything outside the tissue mask painted glass colour |
| `cases/<case>/prob/<case>__<image>.png` | glomerulus probability (x 255) at 5x |
| `cases/<case>/objects.csv` | glomerulus outlines (polygons, 10x px) |
| `cases/<case>/fine/<a>_to_<b>.npz` | pair registration: affine `A`, displacement field `u` on the 1/5 grid |
| `cases/<case>/links.csv` | glomeruli matched between each pair |
| `groups.csv`, `pair_shares.csv` | stacks and pair scores |
| `tracks.csv`, `orders.csv`, `costs.csv` | tracked glomeruli, one order per stack, cost of every order |
| `stacks/<case>/stack_<g>/` | aligned section images in order, outlines with track ids, `stack.json` |

## Reproducing the evaluation

Run these after the pipeline. Annotations are read only here.

| Paper result | Commands |
|---|---|
| Tissue masking | `python evaluation/score_masking.py <run>` (for detections without masking, repeat on a run whose `cases/<case>/masked/` holds the original slides) |
| Glomerulus segmentation | `python evaluation/score_segmentation.py predict-released <run>`, then `score <run>` |
| Registration comparison | per case: `python evaluation/stainbridge_baseline.py <run> <case>`, `python evaluation/score_registration.py <run> <case>`, `python evaluation/valis_baseline.py register <run> <valis_out> <case>`, `valis_baseline.py score <run> <valis_out> <case>`; then `valis_baseline.py table <run> <valis_out>` |
| Section ordering | `python evaluation/score_order.py <run> --valis <valis_out>` |
| Accuracy by section distance | `python evaluation/score_distance.py <run>` |

A fresh run may not match the paper to the last digit: affines can differ from the ones behind the paper's numbers for some
section pairs, mostly where tissue overlap is low, and probability maps can differ in a few pixels between GPUs.

## Repository layout

```
config.py       paths and every setting of the method
glostor/        the pipeline (masking/ is step 1)
scripts/        command line, third-party download
training/       Omni-Seg fine-tuning
evaluation/     scoring and baselines (StainBridge, VALIS)
```

## Built on, and what was changed

| Component | Use here | Changes |
|---|---|---|
| [Omni-Seg](https://github.com/ddrrnn123/Omni-Seg) | network and released weights | network code unchanged; weights fine-tuned with `training/finetune.py` |
| [XFeat](https://github.com/verlab/accelerated_features) | feature matching | none |
| [DeeperHistReg](https://pypi.org/project/deeperhistreg/) | deformable registration, default parameters | none |
| StainBridge | slide preprocessing, tissue masks, matcher images, affines, matcher | used as is; baseline in `evaluation/stainbridge_baseline.py` |
| [EntropyMasker](https://github.com/CirculatoryHealth/EntropyMasker) | per-slide mask | reimplemented in `glostor/masking/methods.py`: all components kept, cleaned, wider threshold window on PAMS |
| [VALIS](https://github.com/MathOnco/valis) 1.2.0 | baseline | one crash handled at run time (failed similarity fit keeps the previous matches) |

## Data and weights

The slides and annotations are clinical data and are not distributed. Model weights are not included in this repository.

## MIT License

Third-party code fetched or installed by this repository keeps its own license.

Copyright (c) 2026 The GloSTOR authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
