# MineCat

MineCat predicts the enzyme kinetic parameters **K<sub>M</sub>** (Michaelis constant) and
**k<sub>cat</sub>** (turnover number) for an enzyme-substrate pair, and is evaluated under a
leakage-free split in which no enzyme family (MMseqs2 cluster at 40% sequence identity) is
shared between training and test data.

MineCat combines three complementary views, blended in log<sub>10</sub> space:

| View | Model | Inputs |
|---|---|---|
| **MineCat (tree)** | Extremely Randomized Trees + pH/temperature stacking cascade | frozen ProtT5-XL, in-house SMILES Transformer, MolT5-large, MolGNet and EC2Vec embeddings (4,864-d) |
| **MineCat (deep)** | multi-modal network (8 modalities, bidirectional substrate-protein cross-attention, CGC multi-task head) with structure-reconstruction auxiliary decoders (distogram, interaction fingerprint, pocket denoising) | MolGNet atom tokens, MolT5, SMILES Transformer, ESM2-35M residues, EC2Vec, chai-1 binding-pocket EGNN, pH/temperature |
| **MineCat (composition)** | Extremely Randomized Trees | identity-independent descriptors: AAC + CKSAAP + CTD (protein), MACCS + Morgan (substrate) |

Blend weights (tree / deep / composition) are chosen leave-one-fold-out on the cluster
split: K<sub>M</sub> 0.715 / 0.250 / 0.035 and k<sub>cat</sub> 0.595 / 0.255 / 0.150.

## Results (10-fold cluster cross-validation, 48,891 pairs)

Fold-mean test R<sup>2</sup> (SD over folds); full metrics in `results/` and Figure 2.

| Model | K<sub>M</sub> R<sup>2</sup> | k<sub>cat</sub> R<sup>2</sup> |
|---|---|---|
| **MineCat (ensemble)** | **0.412** (0.063) | **0.229** (0.052) |
| MineCat (tree) | 0.407 (0.061) | 0.213 (0.051) |
| MineCat (deep) | 0.364 (0.066) | 0.139 (0.078) |
| MineCat (composition) | 0.313 (0.065) | 0.131 (0.042) |
| EF-UniKP (best published predictor, retrained on the same folds) | 0.379 (0.059) | 0.189 (0.056) |

For reference, a conventional random 10-fold split gives K<sub>M</sub> R<sup>2</sup> 0.672 and
k<sub>cat</sub> R<sup>2</sup> 0.678 for the same ensemble (Figure S13).

## Repository layout

```
minecat/                     Python package
  models/                    MineCatDeep, cross-attention, EGNN, CGC head
  features/                  featurizers: ESM2 / ProtT5, MolT5 / SMILES Transformer,
                             composition descriptors, EC2Vec, chai-1 structure features
  smiles_transformer/        in-house SMILES Transformer (model, tokenizer, encoder)
  data.py, deep_dataset.py   dataset, labels, cluster splits, metrics; deep-model batching
  ensemble.py                leave-one-fold-out simplex blend
scripts/
  data/                      cluster_folds.py, fold_structures.py (chai-1),
                             build_features.py, build_molgnet_features.py
  smiles_transformer/        prepare_corpus.py, build_vocab.py, pretrain.py (ChEMBL 37)
  train/                     train_tree.py, train_deep.py, train_composition.py, build_ensemble.py
  analysis/                  test_train_identity.py (remote-homology analysis)
  predict.py                 K_M / k_cat prediction for new pairs
data/                        dataset (48,891 rows with folds), random-split folds, example input
results/                     out-of-fold predictions of all MineCat views and 9 published predictors
weights/                     model metadata + SMILES Transformer weights (other weights: see weights/README.md)
figures/                     figure scripts, source data and rendered figures (see figures/README.md)
```

## Installation

```bash
conda env create -f environment.yml      # or: pip install -r requirements.txt
conda activate minecat
pip install -e .                          # optional (editable install keeps the repo-relative default paths)
```

A CUDA GPU is recommended for feature extraction and the deep model; the tree models are CPU-only.
Two external resources are needed for featurization and are **not** redistributed here:

* **EC2Vec** (GPL-3.0): `git clone https://github.com/MengLiu90/EC2Vec external/EC2Vec`
  (or set `MINECAT_EC2VEC` to its `Embedding_Results/embedded_EC_number.csv`).
* **MolGNet** (distributed with PreTKcat): `git clone https://github.com/MrVincentCai/PreTKcat external/PreTKcat`;
  run `scripts/data/build_molgnet_features.py` in an environment with `torch_geometric`.

Structure features use **chai-1** (`pip install chai_lab==0.6.1`).

## Quick start

**Reproduce the paper's numbers and figures** (no GPU, no model weights needed):

```bash
python scripts/train/build_ensemble.py --from-shipped    # LOFO blend from the released out-of-fold predictions
bash figures/make_all_figures.sh                          # regenerates Figures 2-7 and S6, S7, S9-S13
```

**Predict K<sub>M</sub> / k<sub>cat</sub> for new pairs** (requires the trained weights, see `weights/README.md`).
Input: a CSV with `Sequence`, `Smiles`, `EC`, and optionally `ph`, `temp_c` (e.g. `data/examples/example_pairs.csv`).

```bash
python scripts/data/fold_structures.py --csv pairs.csv --out structures/          # chai-1 cofold (optional)
python scripts/data/build_features.py  --csv pairs.csv --structures structures/ --out pairs_features/
python scripts/data/build_molgnet_features.py --csv pairs.csv --out pairs_features/ --pretkcat external/PreTKcat
python scripts/predict.py --csv pairs.csv --features pairs_features/ --out predictions.csv
```

`predictions.csv` contains log<sub>10</sub> K<sub>M</sub> [M], log<sub>10</sub> k<sub>cat</sub> [s<sup>-1</sup>],
log<sub>10</sub> k<sub>cat</sub>/K<sub>M</sub>, the spread across the 10 fold models, and each view's own prediction.
Rows with both pH and temperature use the condition-aware arm; other rows the condition-free arm.

### Choosing the blend weights

`--blend` (and per-task `--blend-km` / `--blend-kcat`) selects how the three views are mixed:

| value | tree / deep / composition | when to use |
|---|---|---|
| `internal` (default) | K<sub>M</sub> 0.715 / 0.250 / 0.035, k<sub>cat</sub> 0.595 / 0.255 / 0.150 | all inputs |
| `"0.2,0.3,0.5"` | explicit, renormalized to sum to 1 | custom |

The deployed weights apply to every input regardless of provenance.

> **Withdrawn.** An earlier release also offered a composition-heavy `external` preset
> (K<sub>M</sub> 0.00 / 0.30 / 0.70), on the grounds that the tree member's optimal weight
> collapsed to 0.00 on independent datasets and that a domain classifier separated internal
> from external pairs far better in the tree and deep feature spaces than in the composition
> space. **Neither holds.** Refitting per dataset gives a tree weight of 0.70 on HXKm and
> 0.00 on CatPred40 only, not 0.00 throughout. And the separations were inflated by a
> substrate-notation mismatch: the external collections record substrates in RDKit-canonical
> notation with stereochemistry while the training corpus uses a Kekule, stereochemistry-free
> convention, so every string-based substrate encoder was scored on inputs it was not trained
> to read. After correcting the notation, the tree's separation on EnzyExtract falls from
> 0.973 to 0.646, against 0.634 for composition. The preset has been removed and
> `--blend external` now raises an error explaining why.

**Sequence identity does not select the weights.** Identity to the training set strongly
affects *accuracy* (K<sub>M</sub> R<sup>2</sup> 0.416 at >=40% global identity, 0.350 below 10%), but not the
optimal *weights*: refitting them per identity bin inside the cluster split changes R<sup>2</sup> by
-0.017 to +0.006 (mean -0.002, i.e. no gain), and the composition weight shows no trend with
identity. Reproduce with:

```bash
python scripts/analysis/blend_weight_sensitivity.py
```

**Train from scratch** (10-fold cluster CV; each tree fold takes roughly an hour on ~30 CPU cores, each deep fold several hours on one GPU):

```bash
python scripts/data/fold_structures.py --csv data/minecat_dataset.csv.gz --out structures/
python scripts/data/build_features.py  --csv data/minecat_dataset.csv.gz --structures structures/ --out features/
python scripts/data/build_molgnet_features.py --csv data/minecat_dataset.csv.gz --out features/
python scripts/train/train_tree.py --task km;          python scripts/train/train_tree.py --task kcat
python scripts/train/train_composition.py --task km;   python scripts/train/train_composition.py --task kcat
python scripts/train/train_deep.py
python scripts/train/build_ensemble.py
```

Optional: retrain the SMILES Transformer on ChEMBL 37 with `scripts/smiles_transformer/`
(the released weights are in `weights/smiles_transformer/`).

All paths can be redirected with `MINECAT_DATASET`, `MINECAT_FEATURES`, `MINECAT_WEIGHTS`,
`MINECAT_RESULTS` and `MINECAT_EC2VEC` (see `minecat/config.py`).

## Data

`data/minecat_dataset.csv.gz` merges K<sub>M</sub> and k<sub>cat</sub> records from the CataPro
and OpenEnzymeDB predictor datasets (which derive from BRENDA and SABIO-RK), with reaction
conditions and the 10 cluster folds; see `data/README.md`.

## Deposited weights and source data

The fitted weights of all three members, and the out-of-fold predictions that regenerate every
figure and table in the article, are deposited at Zenodo under DOI **[TO BE ASSIGNED]**. See
`weights/README.md` for the layout and for which files are gzipped.

Reproducing the article's numbers needs only the deposited predictions, not the weights; the
weights are there so that MineCat can be run on new enzymes without retraining.

## Citation

If you use MineCat, please cite the accompanying article (citation to be added on publication)
and the Zenodo deposit.

## License

Code and the in-house SMILES Transformer weights: MIT (see `LICENSE`). Third-party models used
for featurization (ESM2, ProtT5, MolT5, MolGNet, EC2Vec, chai-1) are subject to their own licenses.
