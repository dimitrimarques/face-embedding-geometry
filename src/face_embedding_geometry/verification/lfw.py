"""LFW loaders and reference verification metrics, adapted from libsface-train-advanced (MIT)."""

import pickle
from pathlib import Path
from dataclasses import dataclass
import cv2
import numpy as np
import torch
from torch.nn import functional as F
from sklearn.metrics import auc
from sklearn.model_selection import KFold
from ..datasets.path_manifest import file_sha256, safe_relative


@dataclass
class FolderProtocol:
    root: Path
    kind: str
    pairs: list[tuple[Path, Path]]
    labels: np.ndarray
    names: list[str]
    pairs_file: Path
    folds: int


class BinUnpickler(pickle.Unpickler):
    """Allow benchmark containers and NumPy arrays; reject arbitrary classes."""

    def find_class(self, module, name):
        allowed = {("numpy", "ndarray"): np.ndarray, ("numpy", "dtype"): np.dtype}
        for prefix in ("numpy.core.multiarray", "numpy._core.multiarray"):
            # NumPy's pickle reconstruction names changed between major versions.
            allowed[prefix, "_reconstruct"] = np.empty(0).__reduce__()[0]
            allowed[prefix, "scalar"] = np.float32(0).__reduce__()[0]
        if (module, name) in allowed:
            return allowed[module, name]
        raise pickle.UnpicklingError(f"Unsupported object in benchmark BIN: {module}.{name}")


def load_bin_protocol(path):
    path = Path(path).resolve()
    with path.open("rb") as stream:
        value = BinUnpickler(stream, encoding="bytes").load()
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise ValueError("Benchmark BIN must contain encoded images and pair labels")
    images, labels = value
    if isinstance(images, np.ndarray) and images.ndim == 1:
        images = images.tolist()
    if not isinstance(images, (list, tuple)):
        raise ValueError("Benchmark images must be encoded byte strings")
    encoded_images = []
    for image in images:
        if isinstance(image, np.ndarray) and image.dtype == np.uint8 and (image.ndim == 1 or (image.ndim == 2 and 1 in image.shape)):
            # CALFW/CPLFW/CFP-FF store compressed JPEG buffers as uint8 columns.
            image = image.tobytes()
        if not isinstance(image, bytes):
            raise ValueError("Benchmark images must contain encoded bytes or uint8 JPEG buffers")
        encoded_images.append(image)
    images = encoded_images
    labels = np.asarray(labels)
    if labels.ndim != 1 or not len(labels) or not np.isin(labels, [0, 1]).all() or len(images) != 2 * len(labels):
        raise ValueError("Benchmark images and binary pair labels must be aligned")
    if set(np.unique(labels)) != {0, 1}:
        raise ValueError("Benchmark requires genuine and impostor pairs")
    return (
        images,
        labels.astype(np.bool_),
        dict(
            protocol_file=str(path),
            protocol_sha256=file_sha256(path),
            num_images=len(images),
            num_pairs=len(labels),
            pair_order="consecutive",
        ),
    )


def decode_bin_image(encoded):
    image = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Could not decode benchmark image")
    if image.shape != (112, 112, 3):
        raise ValueError(f"Expected prealigned 112x112 benchmark image; got {image.shape}. No resizing is implicit.")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def cross_validation_accuracy(embeddings, labels, folds=10):
    """Select each threshold using the training folds, then score the held-out fold."""
    embeddings, labels = np.asarray(embeddings, dtype=np.float32), np.asarray(labels, dtype=np.bool_)
    if embeddings.shape != (2 * len(labels), 512) or not np.isfinite(embeddings).all():
        raise ValueError("Invalid standard benchmark embeddings")
    if not 2 <= folds <= len(labels):
        raise ValueError("Invalid benchmark fold count")
    distances = np.sum(np.square(embeddings[0::2] - embeddings[1::2]), axis=1, dtype=np.float32)
    thresholds = np.arange(0, 4, 0.01)
    accuracies, best_thresholds = [], []
    for training, testing in KFold(n_splits=folds, shuffle=False).split(np.arange(len(labels))):
        candidates = [np.mean((distances[training] < threshold) == labels[training]) for threshold in thresholds]
        threshold = thresholds[int(np.argmax(candidates))]
        best_thresholds.append(float(threshold))
        accuracies.append(float(np.mean((distances[testing] < threshold) == labels[testing])))
    return dict(
        cv_accuracy=float(np.mean(accuracies)),
        cv_accuracy_std=float(np.std(accuracies)),
        cv_accuracy_by_fold=accuracies,
        cv_l2_squared_thresholds=best_thresholds,
        cv_cosine_thresholds=[1 - threshold / 2 for threshold in best_thresholds],
        cv_folds=folds,
        cv_protocol="KFold(shuffle=False); squared L2 < threshold; grid arange(0,4,0.01); no PCA",
    )


def legacy_best_accuracy(labels, scores):
    """Legacy full-set threshold diagnostic; it is not held-out CV accuracy."""
    genuine = np.sort(scores[labels])
    impostor = np.sort(scores[~labels])
    candidates = impostor[-int(0.1 * len(impostor)) :]
    correct = len(genuine) - np.searchsorted(genuine, candidates, side="right")
    correct += np.searchsorted(impostor, candidates, side="right")
    index = int(np.argmax(correct))
    return dict(
        accuracy=float(correct[index] / len(scores)),
        threshold=float(candidates[index]),
        accuracy_protocol="Legacy full-set diagnostic; cosine > threshold; last 10% of impostor scores",
    )


def load_lfw_folder(root, pairs_file):
    root, pairs_file = Path(root).resolve(), Path(pairs_file).resolve()
    lines = pairs_file.read_text().splitlines()
    header = lines[0].split() if lines else []
    if len(header) != 2 or any(not value.isdecimal() for value in header):
        raise ValueError("LFW pairs header must specify folds and genuine pairs per fold")
    folds, pairs_per_class = map(int, header)
    if folds < 2 or pairs_per_class < 1:
        raise ValueError("LFW requires multiple folds with genuine and impostor pairs")
    expected = folds * pairs_per_class * 2
    pairs, labels, names = [], [], []

    def image(person, index):
        base = safe_relative(root, f"{person}/{person}_{int(index):04d}")
        for suffix in (".jpg", ".png"):
            path = Path(str(base) + suffix)
            if path.is_file():
                return path
        raise FileNotFoundError(f"LFW pair image is missing (.jpg/.png): {base}")

    for index, line in enumerate(lines[1:], start=1):
        columns = line.split()
        if len(columns) == 3:
            left, right = image(columns[0], columns[1]), image(columns[0], columns[2])
        elif len(columns) == 4:
            left, right = image(columns[0], columns[1]), image(columns[2], columns[3])
        else:
            raise ValueError(f"Invalid LFW pair at line {index + 1}")
        pairs.append((left, right))
        labels.append(len(columns) == 3)
        names.append(f"pair{index:04d}")
    if len(pairs) != expected or set(labels) != {True, False}:
        raise ValueError("LFW pairs do not match the declared protocol cardinality")
    fold_labels = np.asarray(labels, dtype=bool).reshape(folds, 2 * pairs_per_class)
    if not np.all(fold_labels.sum(axis=1) == pairs_per_class):
        raise ValueError("LFW fold labels disagree with the pairs header")
    return FolderProtocol(root, "lfw", pairs, np.asarray(labels, dtype=bool), names, pairs_file, folds)


def resized_input(path, model_color="RGB"):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot decode folder benchmark image: {path}")
    if model_color not in {"RGB", "BGR"}:
        raise ValueError("Unsupported model color")
    if model_color == "RGB":
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    pixels = torch.from_numpy(image.astype(np.float32)).permute(2, 0, 1).unsqueeze(0)
    pixels = F.interpolate(pixels, size=(112, 112), mode="bilinear", align_corners=False, antialias=False)
    return ((pixels - 127.5) / 127.5).squeeze(0)


def lfw_cv_report(features, labels, folds=10):
    """Match the reference's mean CV ROC and interpolated FAR=1e-3 diagnostic."""
    distances = np.sum(np.square(features[::2] - features[1::2]), axis=1, dtype=np.float32)
    grid, far_grid = np.arange(0, 4, 0.01), np.arange(0, 4, 0.001)
    tprs, fprs, tars, fars, thresholds = [], [], [], [], []
    for train, test in KFold(n_splits=folds, shuffle=False).split(np.arange(len(labels))):
        same, diff = np.sort(distances[test][labels[test]]), np.sort(distances[test][~labels[test]])
        if not len(same) or not len(diff):
            raise ValueError("Each LFW fold requires genuine and impostor pairs")
        tprs.append(np.searchsorted(same, grid, side="left") / len(same))
        fprs.append(np.searchsorted(diff, grid, side="left") / len(diff))
        train_diff = np.sort(distances[train][~labels[train]])
        training_far = np.searchsorted(train_diff, far_grid, side="left") / len(train_diff)
        unique_far, indices = np.unique(training_far, return_index=True)
        threshold = float(np.interp(1e-3, unique_far, far_grid[indices])) if training_far.max() >= 1e-3 else 0.0
        thresholds.append(threshold)
        tars.append(float(np.mean(same < threshold)))
        fars.append(float(np.mean(diff < threshold)))
    thresholds = np.asarray(thresholds)
    return dict(
        cv_auc=float(auc(np.mean(fprs, axis=0), np.mean(tprs, axis=0))),
        cv_tar_at_far_1e3=float(np.mean(tars)),
        cv_tar_std_at_far_1e3=float(np.std(tars)),
        cv_effective_far=float(np.mean(fars)),
        cv_far_target=1e-3,
        cv_far_protocol="Reference interpolated training-fold FAR; held-out evaluation; L2 squared < threshold",
        cv_far_l2_squared_thresholds=thresholds.tolist(),
        cv_far_cosine_thresholds=(1 - thresholds / 2).tolist(),
    )
