"""Evaluate official benchmark pairs from previously extracted FP32 features."""

import json
import math
from pathlib import Path

import numpy as np
from sklearn.metrics import auc, roc_curve

from ..datasets.path_manifest import file_sha256
from ..embeddings.inference import EmbeddingExtractor, normalize_fp32
from ..embeddings.storage import EmbeddingStore, output_directory
from .ijbc import image2template_feature, process_embeddings, template_observation_counts, verification_11
from .lfw import cross_validation_accuracy, legacy_best_accuracy, lfw_cv_report, load_bin_protocol, load_lfw_folder
from .protocols import load_ijbc


def score_report(labels, scores, fars, min_tail_count=10, threshold=None):
    labels, scores = np.asarray(labels), np.asarray(scores)
    if labels.ndim != 1 or labels.shape != scores.shape or set(np.unique(labels)) != {0, 1} or not np.isfinite(scores).all():
        raise ValueError("Scores require aligned genuine and impostor pairs")
    if min_tail_count < 1 or any(not 0 < target <= 1 for target in fars):
        raise ValueError("FAR targets must be in (0, 1] with positive tail support")
    if threshold is not None and not math.isfinite(threshold):
        raise ValueError("External threshold must be finite")
    fpr, tpr, thresholds = roc_curve(labels, scores, drop_intermediate=False)
    false_reject_rate = 1 - tpr
    difference = fpr - false_reject_rate
    above = int(np.searchsorted(difference, 0))
    # Interpolate the crossing of FAR and FRR between adjacent threshold points.
    below = max(0, above - 1)
    eer = float(np.interp(0, difference[below : above + 1], fpr[below : above + 1]))
    impostors = int(np.count_nonzero(labels == 0))
    genuine = len(labels) - impostors
    result = dict(
        roc_auc=float(auc(fpr, tpr)),
        eer=eer,
        genuine_pairs=genuine,
        impostor_pairs=impostors,
        empirical_far_resolution=1 / impostors,
        min_tail_count=min_tail_count,
        operating_points=[],
    )
    for target in fars:
        required = math.ceil(min_tail_count / target)
        point = dict(target_far=target, supported=impostors >= required, required_impostor_pairs=required)
        if point["supported"]:
            end = np.searchsorted(fpr, target, side="right")
            index = int(np.argmax(tpr[:end]))
            cutoff = float(thresholds[index])
            if not math.isfinite(cutoff):
                cutoff = float(np.nextafter(np.float64(scores.max()), np.inf))
            point.update(
                tar=float(tpr[index]),
                actual_far=float(fpr[index]),
                threshold=cutoff,
                false_accepts=round(float(fpr[index]) * impostors),
                false_rejects=round(float(1 - tpr[index]) * genuine),
            )
        result["operating_points"].append(point)
    if threshold is not None:
        accepted = scores.astype(np.float64) >= threshold
        result.update(
            external_threshold=threshold,
            external_threshold_accuracy=float(np.mean(accepted == labels)),
            external_threshold_far=float(accepted[labels == 0].mean()),
            external_threshold_tar=float(accepted[labels == 1].mean()),
        )
    return result, (fpr, tpr, thresholds)


def lfw_scores(features, labels, folds, *, folder, min_tail_count=10):
    features = normalize_fp32(features)
    scores = np.sum(features[::2] * features[1::2], axis=1, dtype=np.float32)
    report = cross_validation_accuracy(features, labels, folds)
    if folder:
        legacy = lfw_cv_report(features, labels, folds)
        required = math.ceil(min_tail_count / legacy["cv_far_target"])
        smallest_fold = min(int(np.count_nonzero(~fold)) for fold in np.array_split(labels, folds))
        supported = smallest_fold >= required
        report.update(cv_auc=legacy["cv_auc"], cv_far_1e3_supported=supported, cv_far_1e3_required_impostors_per_fold=required)
        if supported:
            report.update(legacy)
    return scores, report


def monitor_bin(model, device, model_color, source, *, batch_size=128, flip=True, folds=10):
    """Evaluate ordered verification pairs from a prealigned benchmark BIN."""
    from ..embeddings.extraction import benchmark_batches

    items, labels, info = load_bin_protocol(source)
    extractor = EmbeddingExtractor(model, device, model_color)
    if batch_size < 1:
        raise ValueError("Expected positive evaluation batch size")
    features = [raw + flipped if flip else raw for _, raw, flipped in benchmark_batches("lfw-bin", items, batch_size, extractor, flip, 0)]
    _, report = lfw_scores(np.concatenate(features), labels, folds, folder=False)
    return dict(pairs=info["num_pairs"], protocol_sha256=info["protocol_sha256"], flip=flip, **report)


def monitor_lfw(model, device, config, evaluation):
    """Monitor an explicitly supplied validation BIN using the legacy log schema."""
    report = monitor_bin(
        model,
        device,
        config.get("input_color", "RGB"),
        evaluation["validation_bin"],
        batch_size=evaluation.get("batch_size", 128),
        flip=evaluation.get("flip", True),
        folds=evaluation.get("folds", 10),
    )
    for key in ("pairs", "protocol_sha256", "flip"):
        del report[key]
    return report


def monitor_benchmarks(model, device, model_color, sources, *, batch_size):
    return {name: monitor_bin(model, device, model_color, source, batch_size=batch_size) for name, source in sources.items()}


def _check_protocol(store, identity):
    if identity != store.metadata.get("protocol"):
        raise ValueError("Benchmark protocol differs from the extraction manifest")


def benchmark_features(store, source, *, pairs=None, folds=10, norm_score=False, detector_score=True):
    """Read validated benchmark rows and the official pair order."""
    dataset = store.metadata["dataset"]
    ids = counts = None
    if dataset == "lfw-bin":
        _, labels, info = load_bin_protocol(source)
        _check_protocol(store, {"bin_sha256": info["protocol_sha256"]})
        if len(store.raw) != 2 * len(labels) or [row["sample_id"] for row in store.records()] != list(range(len(store.raw))):
            raise ValueError("LFW BIN sample order mismatch")
        features = store.raw if store.flipped is None else store.raw + store.flipped
        left, right = np.arange(0, len(features), 2), np.arange(1, len(features), 2)
    elif dataset == "lfw-folder":
        protocol = load_lfw_folder(source, pairs)
        _check_protocol(store, {"pairs_sha256": file_sha256(Path(pairs))})
        if folds != protocol.folds:
            raise ValueError("Fold count must match the LFW pairs header")
        labels = protocol.labels
        lookup = {row["sample_id"]: index for index, row in enumerate(store.records())}
        expected = {path.relative_to(protocol.root).as_posix() for pair in protocol.pairs for path in pair}
        if set(lookup) != expected or len(store.raw) != len(lookup):
            raise ValueError("LFW sample manifest differs from the protocol")
        indices = [lookup[path.relative_to(protocol.root).as_posix()] for pair in protocol.pairs for path in pair]
        features = store.raw if store.flipped is None else store.raw + store.flipped
        left, right = np.asarray(indices[::2]), np.asarray(indices[1::2])
    elif dataset == "ijbc":
        protocol = load_ijbc(source)
        _check_protocol(store, protocol.identity)
        labels = protocol.labels
        expected = zip(protocol.names, protocol.templates, protocol.medias, protocol.face_scores, strict=True)
        for record, (name, tid, mid, weight) in zip(store.records(), expected, strict=True):
            if (record["sample_id"], record["template_id"], record["media_id"], record["detector_score"]) != (
                name,
                tid,
                mid,
                float(weight),
            ):
                raise ValueError("IJB-C image and template metadata mismatch")
        if len(store.raw) != len(protocol.names):
            raise ValueError("IJB-C sample count mismatch")

        # Fuse flip, norm scoring and detection weighting in bounded batches.
        # Aggregation consumes an array in the original image order.
        processed = np.empty_like(store.raw)
        for start in range(0, len(store.raw), 4096):
            rows = slice(start, start + 4096)
            flipped = None if store.flipped is None else store.flipped[rows]
            processed[rows] = process_embeddings(
                store.raw[rows], flipped, flipped is not None, norm_score, detector_score, protocol.face_scores[rows]
            )
        features, ids, _ = image2template_feature(processed, protocol.templates, protocol.medias, show_progress=False)
        left, right = protocol.p1, protocol.p2
        counts = template_observation_counts(protocol.templates, protocol.medias)
    else:
        raise ValueError("Verification requires LFW or IJB-C embeddings")
    return features, labels, left, right, ids, counts


def evaluate(
    directory,
    source,
    output,
    *,
    pairs=None,
    folds=10,
    fars=(1e-4, 1e-3, 1e-2),
    min_tail_count=10,
    threshold=None,
    norm_score=False,
    detector_score=True,
):
    store = EmbeddingStore(directory)
    prepared = benchmark_features(store, source, pairs=pairs, folds=folds, norm_score=norm_score, detector_score=detector_score)
    return evaluate_prepared(
        store,
        prepared,
        output,
        folds=folds,
        fars=fars,
        min_tail_count=min_tail_count,
        threshold=threshold,
        norm_score=norm_score,
        detector_score=detector_score,
    )


def evaluate_prepared(store, prepared, output, *, folds, fars, min_tail_count, threshold=None, norm_score=False, detector_score=True):
    dataset = store.metadata["dataset"]
    report = dict(dataset=dataset, checkpoint_sha256=store.metadata["checkpoint_sha256"], flip=store.flipped is not None)
    features, labels, left, right, ids, counts = prepared
    if dataset == "ijbc":
        scores = verification_11(features, ids, left, right, show_progress=False, template_counts=counts)
        report.update(norm_score=norm_score, detector_score=detector_score, representation="original_512d_template")
    else:
        indices = np.column_stack((left, right)).ravel()
        scores, cv = lfw_scores(features[indices], labels, folds, folder=dataset == "lfw-folder", min_tail_count=min_tail_count)
        report.update(cv)
        report["legacy_full_set_diagnostic"] = legacy_best_accuracy(labels, scores)
    metrics, (fpr, tpr, thresholds) = score_report(labels, scores, fars, min_tail_count, threshold)
    report.update(metrics)
    output = output_directory(output)
    np.savez(output / "roc.npz", fpr=fpr, tpr=tpr, thresholds=thresholds)
    (output / "metrics.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    return report
