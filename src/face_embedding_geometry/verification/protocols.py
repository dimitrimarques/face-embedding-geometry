"""Public benchmark formats with local paths and immutable pair order."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..datasets.path_manifest import file_sha256, safe_relative


@dataclass
class IJBProtocol:
    names: list[str]
    paths: list[Path]
    landmarks: np.ndarray
    face_scores: np.ndarray
    templates: np.ndarray
    medias: np.ndarray
    p1: np.ndarray
    p2: np.ndarray
    labels: np.ndarray
    identity: dict


def load_ijbc(root):
    base = Path(root).resolve() / "IJBC"
    meta = base / "meta"
    media_file = meta / "ijbc_face_tid_mid.txt"
    image_file = meta / "ijbc_name_5pts_score.txt"
    pairs_file = meta / "ijbc_template_pair_label.txt"
    media = pd.read_csv(media_file, sep=r"\s+", header=None, dtype={0: str})
    images = pd.read_csv(image_file, sep=r"\s+", header=None, dtype={0: str})
    pairs = pd.read_csv(pairs_file, sep=r"\s+", header=None, dtype=np.int64)
    if media.shape[1] != 3 or images.shape[1] != 12 or pairs.shape[1] != 3:
        raise ValueError("Invalid IJB-C metadata columns")
    names = media[0].tolist()
    if not names or not media[0].is_unique or names != images[0].tolist() or any(not isinstance(name, str) for name in names):
        raise ValueError("IJB-C image names/order disagree")
    landmarks = images.iloc[:, 1:11].to_numpy(dtype=np.float32).reshape(-1, 5, 2)
    detector = images[11].to_numpy(dtype=np.float32)
    templates, medias = (media[column].to_numpy(dtype=np.int64) for column in (1, 2))
    p1, p2, labels = (pairs[column].to_numpy(dtype=np.int64) for column in (0, 1, 2))
    if not np.isfinite(landmarks).all() or not np.isfinite(detector).all():
        raise ValueError("Invalid IJB-C landmarks or face scores")
    if any((ids < 0).any() for ids in (templates, medias, p1, p2)) or set(np.unique(labels)) != {0, 1}:
        raise ValueError("IJB-C requires nonnegative IDs and genuine/impostor pairs")
    if not np.isin(np.unique(np.concatenate((p1, p2))), np.unique(templates)).all():
        raise ValueError("IJB-C pairs reference missing templates")
    paths = [safe_relative(base / "loose_crop", name) for name in names]
    identity = {file.name: file_sha256(file) for file in (media_file, image_file, pairs_file)}
    return IJBProtocol(names, paths, landmarks, detector, templates, medias, p1, p2, labels, identity)
