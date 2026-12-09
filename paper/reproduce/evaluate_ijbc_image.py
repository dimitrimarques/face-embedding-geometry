"""Evaluate frozen image-level reductions before IJB-C template aggregation."""

import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np

from face_embedding_geometry.datasets.path_manifest import file_sha256
from face_embedding_geometry.embeddings.inference import normalize_fp32
from face_embedding_geometry.embeddings.research import manifest_hash, read_store
from face_embedding_geometry.experiments import projector
from face_embedding_geometry.reduction import transform
from face_embedding_geometry.verification.ijbc import image2template_feature, process_embeddings, verification_11
from face_embedding_geometry.verification.protocols import load_ijbc
from face_embedding_geometry.verification.runner import score_report

SEEDS = (42, 43, 44)
WIDTHS = (128, 256)
FARS = (1e-6, 1e-5, 1e-4, 1e-3)
CHECKPOINT = "b938bfc3ca04a8276a30d46f14be096404ef3367c0de9e79c9d32a41fa4ece8c"


def write_json(path, data):
    with path.open("x") as file:
        json.dump(data, file, allow_nan=False, indent=2)
        file.write("\n")


def prepare(args, store):
    protocol = load_ijbc(args.source)
    if store.metadata["protocol"] != protocol.identity or len(store.raw) != len(protocol.names):
        raise ValueError("IJB-C source metadata does not match its embedding manifest")
    reference_rows = zip(protocol.names, protocol.templates, protocol.medias, protocol.face_scores, strict=True)
    for record, row in zip(store.records(), reference_rows, strict=True):
        if (record["sample_id"], record["template_id"], record["media_id"], record["detector_score"]) != row:
            raise ValueError("IJB-C cached embeddings and official metadata have a different row order")
    refs = {}
    for seed in SEEDS:
        for method in ("pca", "umap"):
            for width in WIDTHS:
                path = args.reducers / f"seed-{seed}/{method}/{method}-{width}/manifest.json"
                manifest = json.loads(path.read_text())
                expected = (method, width, seed, CHECKPOINT, "image", "l2_normalized", True, 30000)
                keys = ("method", "dimensions", "seed", "checkpoint_sha256", "level", "representation", "flip", "fit_samples")
                if tuple(manifest[key] for key in keys) != expected:
                    raise ValueError("Incompatible frozen reducer")
                refs[f"{method}-{width}-seed-{seed}"] = dict(
                    manifest_sha256=file_sha256(path),
                    payload_sha256=manifest["payload_sha256"],
                    versions=manifest["versions"],
                )
    write_json(
        args.output / "protocol.json",
        dict(
            design="Descriptive IJB-C 1:1 extension with image-level projection before media and template aggregation",
            checkpoint_sha256=CHECKPOINT,
            input_manifest_sha256=manifest_hash(store),
            protocol_sha256=protocol.identity,
            reducers=refs,
            dimensions=WIDTHS,
            seeds=SEEDS,
            image_rows=len(store.raw),
            targets=FARS,
            scoring="Cosine similarity for all L2-normalized templates; empirical ROC, no deployed threshold",
            weighting="Multiply reduced coordinates by fused 512D norm and detector score; no reduced-image L2 normalization",
            aggregation="Average within each media, sum across media, L2-normalize each template",
        ),
    )
    args.cache.mkdir(mode=0o700)
    normalized = np.lib.format.open_memmap(args.cache / "unit.npy", mode="w+", dtype=np.float32, shape=store.raw.shape)
    weights = np.empty(len(store.raw), dtype=np.float32)
    for start in range(0, len(store.raw), 4096):
        rows = slice(start, start + 4096)
        fused = process_embeddings(store.raw[rows], store.flipped[rows], True, False, False)
        norms = np.linalg.norm(fused, axis=1)
        if not np.isfinite(norms).all() or np.any(norms <= 0):
            raise ValueError("Invalid fused norm")
        normalized[rows] = normalize_fp32(fused)
        weights[rows] = norms * protocol.face_scores[rows]
    normalized.flush()
    for key in ("templates", "medias", "p1", "p2", "labels"):
        np.save(args.cache / f"{key}.npy", getattr(protocol, key), allow_pickle=False)
    np.save(args.cache / "weights.npy", weights, allow_pickle=False)
    np.save(args.cache / "face_scores.npy", protocol.face_scores, allow_pickle=False)
    print(f"Prepared {len(weights):,} image rows and {len(protocol.labels):,} official pairs", flush=True)


def evaluate(args, store):
    start = time.perf_counter()
    protocol = json.loads((args.output / "protocol.json").read_text())
    if manifest_hash(store) != protocol["input_manifest_sha256"]:
        raise ValueError("Embedding store changed since preparation")
    arrays = {key: np.load(args.cache / f"{key}.npy", mmap_mode="r") for key in ("templates", "medias", "p1", "p2", "labels")}
    width = args.width
    method = args.stage
    if method == "original":
        width = store.raw.shape[1]
        face_scores = np.load(args.cache / "face_scores.npy", mmap_mode="r")
        weighted = np.empty(store.raw.shape, dtype=np.float32)
        for start_row in range(0, len(store.raw), 4096):
            rows = slice(start_row, start_row + 4096)
            weighted[rows] = process_embeddings(store.raw[rows], store.flipped[rows], True, False, True, face_scores[rows])
    else:
        directory = args.reducers / f"seed-{args.seed}/{method}/{method}-{width}"
        provenance = protocol["reducers"][f"{method}-{width}-seed-{args.seed}"]
        if file_sha256(directory / "manifest.json") != provenance["manifest_sha256"]:
            raise ValueError("Reducer manifest changed since preparation")
        model, _ = projector(directory, store, "l2_normalized", "image")
        unit = np.load(args.cache / "unit.npy", mmap_mode="r")
        weights = np.load(args.cache / "weights.npy", mmap_mode="r")
        print(f"Projecting {len(unit):,} images with {method.upper()} {width}D, seed {args.seed}", flush=True)
        weighted = transform(model, unit, width)
        weighted *= weights[:, None]

    representation = f"{method}-{width}" if method == "original" else f"{method}-{width}-seed-{args.seed}"
    templates, ids, _ = image2template_feature(weighted, arrays["templates"], arrays["medias"], show_progress=False)
    del weighted
    print(f"{representation}: scoring {len(ids):,} templates", flush=True)
    scores = verification_11(templates, ids, arrays["p1"], arrays["p2"], show_progress=False)
    report, (far, tar, _) = score_report(arrays["labels"], scores, FARS)
    assert (report["genuine_pairs"], report["impostor_pairs"]) == (19_557, 15_638_932)
    assert all(point["supported"] for point in report["operating_points"])
    assert all(point["actual_far"] <= point["target_far"] for point in report["operating_points"])
    if method == "original":
        reference = json.loads(args.reference.read_text())
        for key in ("roc_auc", "eer", "genuine_pairs", "impostor_pairs", "operating_points"):
            if report[key] != reference[key]:
                raise ValueError(f"Original IJB-C baseline differs at {key}")
    # Export only empirical rates sampled for plotting, with no per-pair scores or identifiers.
    grid = np.geomspace(FARS[0], 0.1, 350)
    curve = tar[np.searchsorted(far, grid, side="right") - 1]
    write_json(
        args.output / f"{representation}.json",
        dict(
            method=method,
            dimensions=width,
            seed=args.seed,
            templates=len(ids),
            elapsed_seconds=time.perf_counter() - start,
            peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            roc_grid_far=grid.tolist(),
            roc_grid_tar=curve.tolist(),
            **report,
        ),
    )
    print(f"{representation}: TAR {report['operating_points'][0]['tar']:.6f} at FAR 1e-6", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "original", "pca", "umap"])
    for name in ("store", "source", "cache", "reducers", "reference", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--seed", choices=SEEDS, type=int)
    parser.add_argument("--width", choices=WIDTHS, type=int)
    args = parser.parse_args()
    store = read_store(args.store, "official_test")
    if store.metadata["dataset"] != "ijbc" or store.metadata["checkpoint_sha256"] != CHECKPOINT or store.flipped is None:
        raise ValueError("IJB-C images require the frozen epoch 9 checkpoint and original plus flipped embeddings")
    if args.stage == "prepare":
        prepare(args, store)
    else:
        if args.stage != "original" and (args.width is None or args.seed is None):
            parser.error("A reduction requires --seed and --width")
        evaluate(args, store)


if __name__ == "__main__":
    main()
