"""Three-view convex blend (tree / deep / composition) in log10 space.

Weights live on the 2-simplex (w_tree + w_deep + w_comp = 1, all >= 0, grid step 0.05,
231 points). They are chosen LEAVE-ONE-FOLD-OUT: the weights applied to test fold f
maximize pooled R^2 on the out-of-fold predictions of the other nine folds, so no
held-out pair informs its own blend weights.

Deployed weights (mean over the 10 LOFO fits, cluster split; see results/):
    K_M  : tree 0.715 / deep 0.250 / composition 0.035
    k_cat: tree 0.595 / deep 0.255 / composition 0.150

These are the only weights this package ships, and they apply to every input regardless of
provenance.

WITHDRAWN: an earlier release also provided a composition-heavy "external" preset
(w_tree = 0.00), selected by passing --blend external. It has been removed, and the
evidence offered for it does not stand:

  * The tree weight does not collapse on independent data. Refitting per dataset gives
    w_tree = 0.70 on HXKm and 0.00 on CatPred40 only, not 0.00 throughout.
  * The domain-classifier argument was an artefact. The external collections record
    substrates in RDKit-canonical notation with stereochemistry while the training corpus
    uses a Kekule, stereochemistry-free convention, so every string-based substrate encoder
    was scored on inputs it was not trained to read. Correcting the notation takes the
    tree's internal-versus-external separation on EnzyExtract from 0.973 to 0.646, which is
    close to the composition value of 0.634 rather than far above it.

Anyone reproducing the published external results should use the deployed weights above.

NOTE ON SEQUENCE IDENTITY. Accuracy depends strongly on the MMseqs2 global identity between
a test enzyme and the training set (K_M R2 falls from 0.416 at >=40% to 0.350 below 10%),
but the optimal *weights* do not: refitting them per identity bin inside the cluster split
changes R2 by -0.017 to +0.006 (mean -0.002, i.e. no gain), and the composition weight
shows no trend with identity
(scripts/analysis/blend_weight_sensitivity.py reproduces the table). There is deliberately
no identity-dependent weight schedule.
"""
import numpy as np
from sklearn.metrics import r2_score

MEMBERS = ("tree", "deep", "comp")

# mean LOFO weights from the 10-fold cluster cross-validation (results/ensemble_weights_*.csv),
# refitted on the deployed radial-basis-encoded tree
DEFAULT_WEIGHTS = {
    "km": {"tree": 0.715, "deep": 0.250, "comp": 0.035},
    "kcat": {"tree": 0.595, "deep": 0.255, "comp": 0.150},
}

# The "external" preset was removed; see the module docstring. Explicit weights can still be
# passed as "tree,deep,comp", so nothing that was possible before is now impossible.
WEIGHT_PRESETS = {"internal": DEFAULT_WEIGHTS}


def parse_weights(spec, task):
    """Resolve a weight specification for one task.

    `spec` is a preset name from WEIGHT_PRESETS, or three non-negative numbers
    "tree,deep,comp" (renormalized to sum to 1), e.g. "0.0,0.3,0.7".
    """
    if spec in WEIGHT_PRESETS:
        return dict(WEIGHT_PRESETS[spec][task])
    if str(spec).strip().lower() == "external":
        raise ValueError(
            "the 'external' preset has been withdrawn and removed. It set w_tree = 0.00 on "
            "the basis of a tree-weight collapse that does not reproduce (w_tree is 0.70 on "
            "HXKm and 0.00 on CatPred40 only) and of feature-space separations that were "
            "inflated by a substrate-notation mismatch; correcting the notation takes the "
            "tree's separation on EnzyExtract from 0.973 to 0.646. Use the default "
            "'internal' weights, or pass explicit weights as 'tree,deep,comp'.")
    parts = [p for p in str(spec).replace("/", ",").split(",") if p.strip()]
    if len(parts) != 3:
        raise ValueError(f"--weights must be one of {sorted(WEIGHT_PRESETS)} or "
                         f"three numbers 'tree,deep,comp'; got {spec!r}")
    vals = [float(p) for p in parts]
    if min(vals) < 0 or sum(vals) <= 0:
        raise ValueError(f"blend weights must be non-negative and not all zero; got {vals}")
    total = sum(vals)
    return dict(zip(MEMBERS, [v / total for v in vals]))


def simplex_grid(step=0.05):
    n = int(round(1.0 / step))
    return np.array([(i * step, j * step, (n - i - j) * step)
                     for i in range(n + 1) for j in range(n + 1 - i)])


def best_weights(y, tree, deep, comp, step=0.05):
    """Grid search the simplex for the weights maximizing pooled R^2."""
    best_w, best_r = (1 / 3, 1 / 3, 1 / 3), -np.inf
    for wt, wd, wc in simplex_grid(step):
        r = r2_score(y, wt * tree + wd * deep + wc * comp)
        if r > best_r:
            best_r, best_w = r, (wt, wd, wc)
    return best_w, best_r


def lofo_blend(folds, y, tree, deep, comp, step=0.05):
    """Leave-one-fold-out blend. Returns (oof_blend, {fold: (w_tree, w_deep, w_comp)})."""
    folds = np.asarray(folds)
    out = np.empty(len(y), dtype=np.float64)
    weights = {}
    for f in np.unique(folds):
        te, other = folds == f, folds != f
        w, _ = best_weights(y[other], tree[other], deep[other], comp[other], step)
        out[te] = w[0] * tree[te] + w[1] * deep[te] + w[2] * comp[te]
        weights[int(f)] = w
    return out, weights


def blend(tree, deep, comp, weights):
    """Apply a {'tree','deep','comp'} weight dict to member predictions (log10)."""
    return (weights["tree"] * np.asarray(tree) + weights["deep"] * np.asarray(deep)
            + weights["comp"] * np.asarray(comp))
