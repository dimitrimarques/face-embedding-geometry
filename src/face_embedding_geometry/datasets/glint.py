"""Glint360K image access and training-only flip augmentation."""

import random
from pathlib import Path

import numpy as np
import torch

from ..preprocessing.images import preprocess_rgb, read_rgb
from .partitions import index_metadata, open_index
from .path_manifest import safe_relative


def read_indexed_batch(connection, root, rng, sample_ids, model_color, flip_probability):
    images, labels = [], []
    for sample_id in sample_ids:
        row = connection.execute(
            """
            SELECT s.relative_path, s.byte_size, i.train_label
            FROM samples s JOIN identities i USING(original_label) WHERE s.train_id=?
            """,
            (sample_id,),
        ).fetchone()
        if row is None:
            raise ValueError(f"Unknown training sample ID: {sample_id}")
        relative, size, label = row
        image = read_rgb(safe_relative(root, relative), size)
        if rng.random() < flip_probability:
            image = np.ascontiguousarray(image[:, ::-1, :])
        images.append(image)
        labels.append(label)
    return preprocess_rgb(np.stack(images), model_color), torch.tensor(labels, dtype=torch.int64)


class PathDataset:
    def __init__(self, path, seed, flip_probability, model_color, *, source_root=None):
        self.path = Path(path).resolve()
        self.connection = open_index(self.path)
        try:
            self.metadata = index_metadata(self.connection)
        except Exception:
            self.connection.close()
            raise
        self.root = Path(source_root or self.metadata["source_root"]).resolve()
        self.model_color = model_color
        self.flip_probability = flip_probability
        self.rng = random.Random(seed)

    def batch(self, sample_ids):
        return read_indexed_batch(self.connection, self.root, self.rng, sample_ids, self.model_color, self.flip_probability)

    def close(self):
        self.connection.close()

    def samples(self, split, role=None):
        if split not in self.metadata["partitions"] or (
            role is not None and (split != "classification" or role not in {"gallery", "probe"})
        ):
            raise ValueError("Invalid partition or gallery/probe role")
        query = """
            SELECT s.original_id, i.original_label, i.identity, s.relative_path, s.byte_size, s.role
            FROM samples s JOIN identities i USING(original_label)
            WHERE i.purpose=? AND (? IS NULL OR s.role=?) ORDER BY s.original_id
        """
        for sample_id, label, identity, relative, size, sample_role in self.connection.execute(query, (split, role, role)):
            yield dict(
                sample_id=sample_id, label=label, identity=identity, path=safe_relative(self.root, relative), size=size, role=sample_role
            )
