"""Memory-mapped raw embeddings with compact norms and ordered sample metadata."""

import json
import os
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from ..datasets.path_manifest import file_sha256
from .inference import feature_norms


def output_directory(path):
    """Reserve a new directory. Readers recognize only committed manifests."""
    directory = Path(path).resolve()
    directory.mkdir(parents=True, exist_ok=False)
    return directory


def software_environment():
    return dict(
        python=platform.python_version(),
        platform=platform.platform(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        numpy=np.__version__,
        opencv=version("opencv-python-headless"),
        scikit_image=version("scikit-image"),
    )


def save_batches(output, count, batches, metadata, *, store_normalized=False, flip=False):
    if count < 1:
        raise ValueError("An embedding artifact must contain at least one sample")
    output = output_directory(output)
    raw = np.lib.format.open_memmap(output / "raw.npy", mode="w+", dtype=np.float32, shape=(count, 512))
    norms = np.lib.format.open_memmap(output / "norms.npy", mode="w+", dtype=np.float32, shape=(count,))
    normalized = (
        np.lib.format.open_memmap(output / "normalized.npy", mode="w+", dtype=np.float32, shape=raw.shape) if store_normalized else None
    )
    flipped = np.lib.format.open_memmap(output / "flipped.npy", mode="w+", dtype=np.float32, shape=raw.shape) if flip else None
    position = 0
    with (output / "samples.jsonl").open("x") as stream:
        for records, features, flip_features in batches:
            end = position + len(records)
            features = np.asarray(features, dtype=np.float32)
            if end > count or features.shape != (len(records), 512):
                raise ValueError("Sample metadata and raw features are misaligned")
            batch_norms = feature_norms(features)
            raw[position:end] = features
            norms[position:end] = batch_norms
            if normalized is not None:
                normalized[position:end] = features / batch_norms[:, None]
            if flipped is not None:
                flip_features = np.asarray(flip_features, dtype=np.float32)
                if flip_features.shape != features.shape or not np.isfinite(flip_features).all():
                    raise ValueError("Invalid flipped features")
                flipped[position:end] = flip_features
            for record in records:
                stream.write(json.dumps(record, allow_nan=False) + "\n")
            position = end
    if position != count:
        raise ValueError(f"Expected {count} samples, extracted {position}")
    for array in (raw, norms, normalized, flipped):
        if array is not None:
            array.flush()
    manifest = dict(
        metadata,
        schema_version=1,
        count=count,
        dimensions=512,
        dtype="float32",
        normalization="row_l2",
        stored_normalized=store_normalized,
        separate_flip=flip,
        samples_sha256=file_sha256(output / "samples.jsonl"),
        environment=software_environment(),
    )
    pending = output / ".manifest.tmp"
    pending.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    os.replace(pending, output / "manifest.json")
    return manifest


class EmbeddingStore:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.metadata = json.loads((self.directory / "manifest.json").read_text())
        if self.metadata.get("schema_version") != 1 or self.metadata.get("dimensions") != 512:
            raise ValueError("Unsupported embedding format")
        count = self.metadata["count"]
        self.raw = self._array("raw", (count, 512))
        self.norms = self._array("norms", (count,))
        self.normalized = self._array("normalized", self.raw.shape) if self.metadata["stored_normalized"] else None
        self.flipped = self._array("flipped", self.raw.shape) if self.metadata["separate_flip"] else None
        if file_sha256(self.directory / "samples.jsonl") != self.metadata["samples_sha256"]:
            raise ValueError("Sample manifest checksum mismatch")

    def _array(self, name, shape):
        values = np.load(self.directory / f"{name}.npy", mmap_mode="r", allow_pickle=False)
        if values.dtype != np.float32 or values.shape != shape:
            raise ValueError(f"Invalid {name} embedding array")
        return values

    def records(self):
        with (self.directory / "samples.jsonl").open() as stream:
            for line in stream:
                yield json.loads(line)

    def unit(self, rows):
        if self.normalized is not None:
            return self.normalized[rows]
        return self.raw[rows] / np.expand_dims(self.norms[rows], axis=-1)
