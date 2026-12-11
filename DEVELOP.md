# Training the glomerulus models

`training/finetune.py` fine-tunes the capsule task of the released Omni-Seg model (`third_party/Omni-Seg`, which includes the
released checkpoint) on hand outlines. Annotation format: [DATA.md](DATA.md).

```bash
for kind in structural ihc; do for fold in 0 1; do python training/finetune.py $kind $fold; done; done
```

This writes `weights/<kind>_fold<k>.pth` and `weights/training_cases.txt`.

Folds are by case: fold `k` trains on cases with `crc32(case) % 2 == k`. At inference, a case listed in
`training_cases.txt` is predicted by the fold that did not see it, so reported results are out of fold; any other case is
predicted by the mean of both folds.
