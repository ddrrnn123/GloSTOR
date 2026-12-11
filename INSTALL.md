# Installation

Python 3.10 and a CUDA GPU (needed for segmentation and registration).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash scripts/fetch_third_party.sh      # Omni-Seg and XFeat at fixed commits, into third_party/
```

Optional environments:

- VALIS baseline: a separate environment, `pip install -r evaluation/requirements-valis.txt` (also needs libvips and a Java runtime)
