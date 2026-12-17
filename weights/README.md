# Model weights

| path | content | size | in git |
|---|---|---|---|
| `model_meta.json` | label normalization ranges and pH / temperature medians used at inference | 1 KB | yes |
| `smiles_transformer/smiles_transformer.pt`, `vocab.json` | in-house SMILES Transformer (ChEMBL 37, 47-token vocabulary) | 22 MB | yes |
| `deep/fold{0-9}.pt` | MineCat (deep) state_dicts, one per cluster fold | 10 x 730 MB | no |
| `tree/{km,kcat}/fold{0-9}.joblib` | MineCat (tree): dict with `base` (4,864-input) and `first` (4,928-input, reads the radial-basis pH/T encoding) ExtraTrees, plus the `second` linear stacker | 80.8 GB in total | no |
| `composition/{km,kcat}/fold{0-9}.joblib` | MineCat (composition) ExtraTrees, no environment input | 71 GB in total | no |

The fold models are trained by `scripts/train/` directly into this layout, and
`scripts/predict.py` averages the ten fold models of each view.

## Downloading the large checkpoints

The deep, tree and composition checkpoints are too large for git and are deposited at Zenodo:

**DOI: [TO BE ASSIGNED]**

Place them in the layout above, or point `MINECAT_WEIGHTS` at their directory.

The tree and composition checkpoints are deposited **gzipped**, which compresses them about
fourfold (80.8 GB to 19 GB, and 71 GB to 18 GB). Decompress before use and restore the file names
in the table above:

```bash
gunzip -k tree_rbf_km_fold0.pkl.gz
mv tree_rbf_km_fold0.pkl weights/tree/km/fold0.joblib
```

The deep checkpoints are deposited **as-is**, not gzipped: PyTorch `.pt` files are ZIP archives
whose tensors are already deflate-compressed, so gzip returns only about 1.08x on them.

The deposit includes `SHA256SUMS.txt`; verify your downloads against it, since silent partial
transfers of multi-gigabyte files are common.

## Notes

The tree and composition checkpoints are scikit-learn 1.7.2 pickles; load them with the same
scikit-learn version. Fully grown 1,000-tree forests are large; `predict.py --folds 0,1,2` uses a
subset of fold models if memory or disk is limited.

**Environment encoding.** The tree's `first` stage expects 4,864 feature columns plus the
64-column Gaussian radial-basis encoding of pH and temperature produced by
`minecat.data.environment_matrix`, which matches the deep network's encoding. Checkpoints fitted
against the earlier two-column raw-scalar encoding are **not** compatible with the current code
and will fail on feature count. If you hold weights from a release before that change, retrain or
download the current deposit.
