"""Identity-disjoint gallery/probe k-NN with validation-only selection."""

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.neighbors import KNeighborsClassifier


def gallery_probe(labels, roles=None, seed=42):
    labels = np.asarray(labels)
    if roles is None:
        rng = np.random.default_rng(seed)
        order = rng.permutation(len(labels))
        _, first, counts = np.unique(labels[order], return_index=True, return_counts=True)
        eligible = np.unique(labels[order])[counts >= 2]
        gallery = np.sort(order[first[counts >= 2]])
        probe = np.setdiff1d(np.flatnonzero(np.isin(labels, eligible)), gallery)
    else:
        roles = np.asarray(roles)
        if roles.shape != labels.shape or not np.isin(roles, ["gallery", "probe"]).all():
            raise ValueError("Expected one gallery or probe role per evaluation row")
        gallery, probe = np.flatnonzero(roles == "gallery"), np.flatnonzero(roles == "probe")
    if len(np.unique(labels[gallery])) < 2 or set(labels[gallery]) != set(labels[probe]):
        raise ValueError("Gallery and probe must cover the same two or more identities")
    return gallery, probe


def classify(features, labels, split, k, metric):
    gallery, probe = split
    if not 1 <= k <= len(gallery) or metric not in {"euclidean", "cosine"}:
        raise ValueError("Invalid k or k-NN distance")
    model = KNeighborsClassifier(n_neighbors=k, metric=metric, algorithm="brute")
    truth = labels[probe]
    predictions = model.fit(features[gallery], labels[gallery]).predict(features[probe])
    return scores(truth, predictions)


def scores(truth, predictions):
    return dict(
        accuracy=float(accuracy_score(truth, predictions)),
        macro_f1=float(f1_score(truth, predictions, average="macro", zero_division=0)),
        balanced_accuracy=float(balanced_accuracy_score(truth, predictions)),
    )


def select(features, labels, split, neighbors, metrics):
    candidates = [
        dict(k=k, metric=metric, **classify(features, labels, split, k, metric))
        for k in dict.fromkeys(neighbors)
        if k <= len(split[0])
        for metric in dict.fromkeys(metrics)
    ]
    if not candidates:
        raise ValueError("No k-NN candidates fit the validation gallery")
    return max(
        candidates, key=lambda row: (row["macro_f1"], row["balanced_accuracy"], row["accuracy"], -row["k"], row["metric"] == "euclidean")
    )
