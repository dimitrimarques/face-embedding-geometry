"""Shared research input validation for private embedding stores."""

import hashlib
from itertools import compress
from pathlib import Path

import numpy as np

from ..datasets.path_manifest import file_sha256
from .storage import EmbeddingStore
from .inference import normalize_fp32


def read_store(path, purpose=None, *, glint=False, level="image"):
    store = EmbeddingStore(path)
    metadata = store.metadata
    if purpose is not None and metadata.get("split") != purpose:
        raise ValueError(f"Expected embedding split {purpose!r}")
    if glint and metadata.get("dataset") != "glint360k":
        raise ValueError("Expected a Glint360K embedding store")
    if metadata.get("dataset") in {"lfw-bin", "lfw-folder", "ijbc"} and purpose in {"fit", "validation"}:
        raise ValueError("Official benchmark samples cannot fit or select an experiment")
    if metadata.get("representation_level", "image") != level or not metadata.get("checkpoint_sha256"):
        raise ValueError("Incompatible embedding representation level or missing checkpoint identity")
    return store


def records(store, rows=None):
    options = store.records()
    if rows is not None:
        mask = np.zeros(len(store.raw), dtype=bool)
        mask[rows] = True
        options = compress(options, mask)
    result = list(options)
    expected = len(store.raw) if rows is None else len(rows)
    if len(result) != expected:
        raise ValueError("Embedding sample manifest does not match array length")
    return result


def labels_and_ids(sample_records):
    labels = [row.get("identity") for row in sample_records]
    ids = [row.get("sample_id") for row in sample_records]
    if any(not isinstance(label, str) or not label for label in labels) or any(value is None for value in ids):
        raise ValueError("This experiment requires identity and sample identifiers")
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate sample identifiers")
    return np.asarray(labels), ids


def sample_rows(count, limit, seed):
    if limit < 1 or count < 1:
        raise ValueError("Sample counts and limits must be positive")
    return np.sort(np.random.default_rng(seed).choice(count, min(limit, count), replace=False))


def matrix(store, rows, representation):
    values = store.raw[rows] if store.flipped is None else store.raw[rows] + store.flipped[rows]
    if representation == "l2_normalized":
        return store.unit(rows) if store.flipped is None else normalize_fp32(values)
    if representation == "raw":
        return values
    raise ValueError("Expected raw or l2_normalized embeddings")


def identity_hashes(identities):
    return sorted({hashlib.sha256(identity.encode("utf-8")).hexdigest() for identity in identities})


def manifest_hash(store):
    return file_sha256(Path(store.directory) / "manifest.json")


def require_compatible(left, right):
    if left.metadata["checkpoint_sha256"] != right.metadata["checkpoint_sha256"]:
        raise ValueError("Embedding stores reference different backbones")
