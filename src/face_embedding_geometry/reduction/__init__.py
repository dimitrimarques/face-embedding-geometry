"""Independent fitting, transformation and local persistence for PCA and UMAP."""

import json
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
from sklearn.decomposition import PCA

from ..datasets.path_manifest import file_sha256


def fit(method, features, dimensions, options=None):
    features = np.asarray(features)
    if features.ndim != 2 or not np.isfinite(features).all() or type(dimensions) is not int or dimensions < 1:
        raise ValueError("Expected finite features and positive dimensions")
    options = dict(options or {})
    if method == "pca":
        if options or dimensions > min(len(features) - 1, features.shape[1]):
            raise ValueError("PCA dimensions exceed the centered sample rank upper bound or options are unknown")
        return PCA(n_components=dimensions, svd_solver="full", whiten=False).fit(features)
    if method != "umap":
        raise ValueError("Only PCA and unsupervised UMAP are supported")
    if set(options) - {"n_neighbors", "min_dist", "metric", "n_epochs", "random_state", "transform_seed"}:
        raise ValueError("Unsupported UMAP option")
    from umap import UMAP

    parameters = dict(n_neighbors=15, min_dist=0.1, metric="euclidean", n_epochs=None, random_state=42, transform_seed=42)
    parameters.update(options)
    if not 2 <= parameters["n_neighbors"] < len(features):
        raise ValueError("UMAP n_neighbors must be smaller than fitting sample count")
    if dimensions >= len(features):
        raise ValueError("UMAP requires more fitting samples than output dimensions")
    # Random initialization supports high target dimensions without a spectral
    # eigensolve near the sample-count bound. Fixed seeds imply a single thread.
    return UMAP(n_components=dimensions, init="random", compatibility_layout=True, n_jobs=1, **parameters).fit(features)


def versions(method):
    packages = ["numpy", "scipy", "scikit-learn", "joblib"]
    if method == "umap":
        packages.extend(("umap-learn", "numba", "pynndescent"))
    return {package: version(package) for package in packages}


def save(directory, model, metadata):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    payload = directory / "reducer.joblib"
    joblib.dump(model, payload)
    manifest = dict(metadata, schema_version=1, versions=versions(metadata["method"]), payload_sha256=file_sha256(payload))
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")


def load(directory):
    """Load only a trusted local joblib reducer produced by this project."""
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest.get("schema_version") != 1 or manifest["versions"] != versions(manifest["method"]):
        raise ValueError("Incompatible reducer schema or software versions")
    payload = directory / "reducer.joblib"
    if manifest["payload_sha256"] != file_sha256(payload):
        raise ValueError("Reducer payload checksum mismatch")
    return joblib.load(payload), manifest


def transform(model, features, dimensions):
    values = np.asarray(model.transform(features))
    if values.shape != (len(features), dimensions) or not np.isfinite(values).all():
        raise ValueError("Invalid projected shape or nonfinite coordinates")
    return values
