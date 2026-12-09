"""Paired local, global and class-separability metrics with bounded memory."""

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr


def local_metrics(original, reduced, neighborhoods, metric="euclidean", block_size=128):
    n = len(original)
    if len(reduced) != n or not neighborhoods or any(not 0 < k < n / 2 for k in neighborhoods) or block_size < 1:
        raise ValueError("Aligned samples and neighborhoods 0 < k < n/2 are required")
    counts = {k: np.zeros(3, dtype=np.int64) for k in neighborhoods}
    max_k = max(neighborhoods)
    for start in range(0, n, block_size):
        stop = min(n, start + block_size)
        ranks = []
        neighbors = []
        for features in (original, reduced):
            distances = cdist(features[start:stop], features, metric=metric)
            if not np.isfinite(distances).all():
                raise ValueError("Nonfinite neighborhood distance")
            rows = np.arange(stop - start)
            distances[rows, start + rows] = np.inf
            order = np.argsort(distances, axis=1, kind="stable")
            rank = np.empty_like(order)
            np.put_along_axis(rank, order, np.broadcast_to(np.arange(1, n + 1), order.shape), axis=1)
            ranks.append(rank)
            neighbors.append(order[:, :max_k].copy())
        old_rank_for_new = np.take_along_axis(ranks[0], neighbors[1], axis=1)
        new_rank_for_old = np.take_along_axis(ranks[1], neighbors[0], axis=1)
        for k in neighborhoods:
            additions = old_rank_for_new[:, :k]
            omissions = new_rank_for_old[:, :k]
            counts[k] += ((additions - k).clip(min=0).sum(), (omissions - k).clip(min=0).sum(), (additions <= k).sum())
    return {
        str(k): dict(
            trustworthiness=float(1 - 2 * t / (n * k * (2 * n - 3 * k - 1))),
            continuity=float(1 - 2 * c / (n * k * (2 * n - 3 * k - 1))),
            neighborhood_overlap=float(overlap / (n * k)),
        )
        for k, (t, c, overlap) in counts.items()
    }


def sample_pairs(n, count, rng):
    total = n * (n - 1) // 2
    if total < 1 or count < 1:
        raise ValueError("Pair sampling requires at least two rows and one pair")
    ranks = rng.choice(total, size=min(total, count), replace=False)
    indices = np.arange(n, dtype=np.int64)
    starts = indices * (2 * n - indices - 1) // 2
    left = np.searchsorted(starts, ranks, side="right") - 1
    return left, left + 1 + ranks - starts[left]


def pair_distances(features, left, right, metric="euclidean"):
    distances = np.empty(len(left), dtype=np.float64)
    for start in range(0, len(left), 4096):
        rows = slice(start, start + 4096)
        a, b = features[left[rows]].astype(np.float64), features[right[rows]].astype(np.float64)
        if metric == "euclidean":
            distances[rows] = np.linalg.norm(a - b, axis=1)
        elif metric == "cosine":
            norms = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
            if (norms == 0).any():
                raise ValueError("Cosine distance requires nonzero feature norms")
            distances[rows] = 1 - (np.einsum("ij,ij->i", a, b) / norms).clip(-1, 1)
        else:
            raise ValueError("Distance must be euclidean or cosine")
    return distances


def global_metrics(original_distances, reduced_distances):
    old = original_distances
    new = reduced_distances
    denominator = old @ old
    new_squared = new @ new
    if not denominator or not new_squared:
        return {"spearman": None, "normalized_stress": None, "stress_scale": None}
    scale = (old @ new) / new_squared
    residual = old - scale * new
    correlation = spearmanr(old, new).statistic if np.ptp(old) and np.ptp(new) else None
    return {
        "spearman": None if correlation is None else float(correlation),
        "normalized_stress": float(np.sqrt((residual @ residual) / denominator)),
        "stress_scale": float(scale),
    }


def separability_plan(labels, count, rng):
    """Sample genuine and impostor unordered pairs uniformly within each group, with replacement."""
    classes, group = np.unique(labels, return_inverse=True)
    ordered = np.argsort(group, kind="stable")
    sizes = np.bincount(group)
    starts = np.cumsum(sizes) - sizes
    if len(classes) < 2 or not (sizes >= 2).any() or count < 1:
        raise ValueError("Class separability requires at least two identities and repeated samples")
    weights = sizes * (sizes - 1)
    classes_g = rng.choice(len(sizes), count, p=weights / weights.sum())
    first = rng.integers(0, sizes[classes_g])
    second = rng.integers(0, sizes[classes_g] - 1)
    second += second >= first
    genuine = ordered[starts[classes_g] + first], ordered[starts[classes_g] + second]
    weights = sizes * (len(labels) - sizes)
    classes_i = rng.choice(len(sizes), count, p=weights / weights.sum())
    first = starts[classes_i] + rng.integers(0, sizes[classes_i])
    second = rng.integers(0, len(labels) - sizes[classes_i])
    second += (second >= starts[classes_i]) * sizes[classes_i]
    impostor = ordered[first], ordered[second]
    return genuine, impostor


def separability(features, labels, pairs, metric="euclidean", block_size=128):
    """Compute exact silhouette on the bounded common subset, and pair summaries."""
    _, group = np.unique(labels, return_inverse=True)
    n = len(group)
    sizes = np.bincount(group)
    if not 2 <= len(sizes) < n:
        raise ValueError("Silhouette requires 2..n-1 classes")
    total = 0.0
    order = np.argsort(group, kind="stable")
    inverse_order = np.argsort(order)
    starts = np.cumsum(sizes) - sizes
    for start in range(0, n, block_size):
        end = min(n, start + block_size)
        rows = np.arange(end - start)
        classes = group[start:end]
        distance = cdist(features[start:end], features[order], metric)
        if not np.isfinite(distance).all():
            raise ValueError("Nonfinite silhouette distance")
        distance[rows, inverse_order[start:end]] = 0.0
        sums = np.add.reduceat(distance, starts, axis=1)
        own = np.divide(sums[rows, classes], sizes[classes] - 1, out=np.zeros(len(rows)), where=sizes[classes] > 1)
        means = sums / sizes
        means[rows, classes] = np.inf
        other = means.min(axis=1)
        maximum = np.maximum(own, other)
        total += np.divide(other - own, maximum, out=np.zeros(len(rows)), where=(maximum > 0) & (sizes[classes] > 1)).sum()
    genuine, impostor = (pair_distances(features, *indices, metric=metric) for indices in pairs)
    lo, hi = (0, 2) if metric == "cosine" else (0, max(float(genuine.max()), float(impostor.max()), 1e-12))
    edges = np.linspace(lo, hi, 41)
    gi = 1 - genuine if metric == "cosine" else -genuine
    im = 1 - impostor if metric == "cosine" else -impostor
    similarity_edges = (1 - edges if metric == "cosine" else -edges)[::-1]
    return {
        "silhouette": float(total / n),
        "intra_class_distance": float(genuine.mean()),
        "inter_class_distance": float(impostor.mean()),
        "inter_intra_ratio": float(impostor.mean() / genuine.mean()) if genuine.mean() else None,
        "score": "cosine_similarity" if metric == "cosine" else "negative_euclidean_distance",
        "score_bin_edges": similarity_edges.tolist(),
        "genuine_histogram": np.histogram(gi, similarity_edges)[0].tolist(),
        "impostor_histogram": np.histogram(im, similarity_edges)[0].tolist(),
    }
