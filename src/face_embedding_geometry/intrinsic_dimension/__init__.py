"""Local intrinsic dimension estimates and effective linear dimension."""

import numpy as np
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors


def estimate(features, neighborhoods=(5, 10, 20), two_nn_trim=0.1):
    """Estimate TwoNN and the bias-corrected local Levina–Bickel MLE."""
    features = np.asarray(features, dtype=np.float64)
    if features.ndim != 2 or not np.isfinite(features).all():
        raise ValueError("Expected a finite feature matrix")
    if not neighborhoods or any(type(k) is not int or k < 3 for k in neighborhoods) or not 0 <= two_nn_trim < 1:
        raise ValueError("MLE requires k >= 3 and TwoNN trim must be in [0, 1)")
    # Reject zero-distance repetitions from the neighborhood calculations. Report
    # their count; PCA still describes the supplied sample with its multiplicity.
    unique = features[np.sort(np.unique(features, axis=0, return_index=True)[1])]
    count = len(unique)
    if count <= max(neighborhoods):
        raise ValueError("Need more unique points than the largest neighborhood")
    distances = NearestNeighbors(n_neighbors=max(neighborhoods), metric="euclidean").fit(unique).kneighbors(return_distance=True)[0]
    if (distances <= 0).any():
        raise ValueError("Found unresolved zero-distance neighbors")
    log_ratio = np.sort(np.log(distances[:, 1] / distances[:, 0]))
    # The last empirical CDF value is one. Its log survival is undefined.
    kept = min(count - 1, int(count * (1 - two_nn_trim)))
    if kept < 2:
        raise ValueError("TwoNN trimming leaves too few points")
    predictor = log_ratio[:kept]
    response = -np.log1p(-np.arange(1, kept + 1) / count)
    denominator = predictor @ predictor
    if denominator <= 0:
        raise ValueError("TwoNN is undefined for equal nearest-neighbor distance ratios")
    mle = {}
    for k in neighborhoods:
        sums = np.log(distances[:, k - 1, None] / distances[:, : k - 1]).sum(axis=1)
        valid = sums > 0
        if not valid.any():
            raise ValueError(f"MLE is undefined for k={k} with equal neighbor distances")
        mle[str(k)] = {"estimate": float(np.mean((k - 2) / sums[valid])), "valid_points": int(valid.sum())}
    return {
        "two_nn": float((predictor @ response) / denominator),
        "two_nn_points": kept,
        "mle": mle,
        "unique_samples": count,
        "duplicates_removed": len(features) - count,
    }


def spectrum(features):
    """Return the sample covariance spectrum and its participation ratio."""
    features = np.asarray(features, dtype=np.float64)
    if features.ndim != 2 or len(features) < 2 or not np.isfinite(features).all() or np.all(features == features[0]):
        raise ValueError("A PCA spectrum requires at least two finite samples with variation")
    model = PCA(svd_solver="full").fit(features)
    eigenvalues = np.pad(model.explained_variance_, (0, features.shape[1] - len(model.explained_variance_)))
    total = eigenvalues.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError("Participation ratio requires nonzero finite variance")
    ratios = eigenvalues / total
    return {
        "eigenvalues": eigenvalues.tolist(),
        "cumulative_variance": np.cumsum(ratios).tolist(),
        "participation_ratio": float(1 / (ratios @ ratios)),
    }
