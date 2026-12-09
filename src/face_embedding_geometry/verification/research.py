"""Independent validation calibration for original and projected verification."""

import csv
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_curve
from sklearn.model_selection import KFold

from ..embeddings.research import labels_and_ids, matrix, records, require_compatible
from ..geometry import pair_distances
from .runner import benchmark_features, score_report


def read_pairs(path, sample_records):
    identities, ids = labels_and_ids(sample_records)
    indices = {str(value): index for index, value in enumerate(ids)}
    if len(indices) != len(ids):
        raise ValueError("Validation pair IDs collide when represented as text")
    rows = []
    with Path(path).open(newline="") as stream:
        reader = csv.DictReader(stream)
        if set(reader.fieldnames or ()) != {"left", "right", "label"}:
            raise ValueError("Expected a CSV with left,right,label")
        for record in reader:
            left, right = indices[record["left"]], indices[record["right"]]
            label = int(record["label"])
            if left == right or label not in (0, 1) or bool(label) != (identities[left] == identities[right]):
                raise ValueError("Validation pair labels must match distinct samples' identities")
            rows.append((min(left, right), max(left, right), label))
    if len({row[:2] for row in rows}) != len(rows) or {row[2] for row in rows} != {0, 1}:
        raise ValueError("Validation requires unique genuine and impostor pairs")
    return tuple(np.asarray(rows, dtype=np.int64).T)


def pair_scores(features, left, right, method):
    if method == "cosine":
        return 1 - pair_distances(features, left, right, "cosine")
    if method == "euclidean":
        return -pair_distances(features, left, right, "euclidean")
    raise ValueError("Scoring must be cosine or euclidean")


def calibrate(features, pairs, methods):
    left, right, labels = pairs
    options = []
    for method in methods:
        scores = pair_scores(features, left, right, method)
        fpr, tpr, thresholds = roc_curve(labels, scores, drop_intermediate=False)
        index = int(np.argmax(tpr - fpr))
        threshold = float(thresholds[index])
        if not np.isfinite(threshold):
            threshold = float(np.nextafter(scores.max(), np.inf))
        options.append(dict(scoring=method, threshold=threshold, validation_balanced_accuracy=float((1 + tpr[index] - fpr[index]) / 2)))
    if not options:
        raise ValueError("At least one scoring strategy is required")
    return max(options, key=lambda item: (item["validation_balanced_accuracy"], item["scoring"] == "cosine"))


def inputs(benchmark, validation, source, options):
    require_compatible(benchmark, validation)
    prepared = benchmark_features(benchmark, source, **options)
    features, labels, left, right, ids, _ = prepared
    if ids is not None:
        left, right = np.searchsorted(ids, left), np.searchsorted(ids, right)
    return features, (left, right, labels), prepared


def evaluate(features, pairs, selection, fars, min_tail_count, folds=None):
    left, right, labels = pairs
    scores = pair_scores(features, left, right, selection["scoring"])
    report, roc = score_report(labels, scores, fars, min_tail_count, selection["threshold"])
    if folds is not None:
        report["fixed_threshold_accuracy_by_fold"] = [
            float(np.mean((scores[test] >= selection["threshold"]) == labels[test]))
            for _, test in KFold(n_splits=folds, shuffle=False).split(labels)
        ]
    return dict(selection=selection, **report), roc
