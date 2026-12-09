"""Phase 4 experiment entry points for frozen, previously extracted embeddings."""

import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np

from . import classification, geometry, intrinsic_dimension, reduction
from .datasets.path_manifest import file_sha256
from .embeddings.inference import normalize_fp32
from .embeddings.research import (
    identity_hashes,
    labels_and_ids,
    manifest_hash,
    matrix,
    read_store,
    records,
    require_compatible,
    sample_rows,
)
from .embeddings.storage import output_directory, software_environment
from .utils.config import load_config


def representation(config, args):
    return args.representation or config["primary_representation"]


def e1(args, config, output):
    store = read_store(args.store, "fit", glint=True)
    options = config["intrinsic_dimension"]
    rows = sample_rows(len(store.raw), options["sample_size"], args.seed)
    rep = representation(config, args)
    features = matrix(store, rows, rep)
    local = intrinsic_dimension.estimate(features, options["neighborhoods"], options["two_nn_trim"])
    return [
        dict(
            experiment="e1",
            method="original",
            dimensions=512,
            representation=rep,
            samples=len(rows),
            input_manifest_sha256=manifest_hash(store),
            **local,
            **intrinsic_dimension.spectrum(features),
        )
    ]


def fit_reducers(args, config, output):
    output = output_directory(output)
    rep = representation(config, args)
    store = read_store(args.store, "fit", glint=args.level == "image", level=args.level)
    rules = config["reduction"]
    aggregation = store.metadata.get("template_aggregation")
    if args.level == "template" and (
        not isinstance(aggregation, dict)
        or set(aggregation) != {"flip", "norm_score", "detector_score"}
        or any(type(value) is not bool for value in aggregation.values())
        or rep != "l2_normalized"
    ):
        raise ValueError("Template fitting requires independent aggregated L2 templates and explicit aggregation settings")
    rows = sample_rows(len(store.raw), rules["fit_sample_size"], args.seed)
    labels, _ = labels_and_ids(records(store, rows))
    features = matrix(store, rows, rep)
    selection = args.dimensions or rules["target_dimensions"]
    methods = [args.method] if args.method else rules["methods"]
    for method in dict.fromkeys(methods):
        options = dict(rules["umap"], random_state=args.seed) if method == "umap" else {}
        for size in dict.fromkeys(selection):
            start = time.perf_counter()
            model = reduction.fit(method, features, size, options)
            reduction.save(
                output / f"{method}-{size}",
                model,
                dict(
                    method=method,
                    dimensions=size,
                    representation=rep,
                    level=args.level,
                    options=options,
                    flip=store.flipped is not None,
                    aggregation=aggregation,
                    seed=args.seed,
                    checkpoint_sha256=store.metadata["checkpoint_sha256"],
                    input_manifest_sha256=manifest_hash(store),
                    fitting_identity_hashes=identity_hashes(labels),
                    fit_samples=len(rows),
                    elapsed_seconds=time.perf_counter() - start,
                ),
            )
    return None


def projector(directory, store, rep, level, labels=None, aggregation=None):
    model, info = reduction.load(directory)
    if (info["checkpoint_sha256"], info["representation"], info["level"], info["aggregation"]) != (
        store.metadata["checkpoint_sha256"],
        rep,
        level,
        aggregation,
    ):
        raise ValueError("Reducer checkpoint or representation contract differs from this experiment")
    if level == "image" and info["flip"] != (store.flipped is not None):
        raise ValueError("Reducer and evaluation image embeddings use different flip-fusion policies")
    if labels is not None and not set(identity_hashes(labels)).isdisjoint(info["fitting_identity_hashes"]):
        raise ValueError("A fitted identity overlaps validation or evaluation")
    return model, info


def projected(directories, store, base, rep, labels):
    yield "original", base.shape[1], None, base
    for directory in directories:
        model, info = projector(directory, store, rep, "image", labels)
        yield info["method"], info["dimensions"], info["seed"], reduction.transform(model, base, info["dimensions"])


def e2(args, config, output):
    store = read_store(args.store, "classification", glint=True)
    rules = config["geometry"]
    rows = sample_rows(len(store.raw), rules["sample_size"], args.seed)
    sample_records = records(store, rows)
    labels, _ = labels_and_ids(sample_records)
    rep = representation(config, args)
    base = matrix(store, rows, rep)
    rng = np.random.default_rng(args.seed)
    left, right = geometry.sample_pairs(len(base), rules["pair_count"], rng)
    class_pairs = geometry.separability_plan(labels, rules["class_pair_count"], rng)
    metric = rules["metric"]
    old = geometry.pair_distances(base, left, right, metric)
    results = []
    for name, dimensions, fit_seed, values in projected(args.reducer, store, base, rep, labels):
        row = dict(
            experiment="e2",
            method=name,
            dimensions=dimensions,
            fit_seed=fit_seed,
            metric=metric,
            input_manifest_sha256=manifest_hash(store),
            representation=rep,
            samples=len(rows),
            pairs=len(left),
        )
        row.update(
            local=geometry.local_metrics(base, values, rules["neighborhoods"], metric, rules["block_size"]),
            **geometry.global_metrics(old, geometry.pair_distances(values, left, right, metric)),
            **geometry.separability(values, labels, class_pairs, metric, rules["block_size"]),
        )
        results.append(row)
        if dimensions == config["reduction"]["visualization_dimensions"]:
            from .visualization import scatter

            scatter(output / f"{name}-{dimensions}-fit-{fit_seed}", values, labels)
    return results


def classify(args, config, output):
    validation = read_store(args.validation, "validation", glint=True)
    test = read_store(args.store, "classification", glint=True)
    require_compatible(validation, test)
    v_records, t_records = records(validation), records(test)
    v_labels, v_ids = labels_and_ids(v_records)
    t_labels, t_ids = labels_and_ids(t_records)
    if not set(v_labels).isdisjoint(t_labels) or not set(v_ids).isdisjoint(t_ids):
        raise ValueError("Validation and classification overlap by identity or sample")
    v_split = classification.gallery_probe(v_labels, seed=args.seed)
    t_split = classification.gallery_probe(t_labels, [record.get("role") for record in t_records])
    rep = representation(config, args)
    v_base, t_base = matrix(validation, slice(None), rep), matrix(test, slice(None), rep)
    settings = config["classification"]
    results = []
    views = projected(args.reducer, test, t_base, rep, np.concatenate((v_labels, t_labels)))
    validation_views = projected(args.reducer, validation, v_base, rep, np.concatenate((v_labels, t_labels)))
    for (name, size, seed, test_x), (_, _, _, val_x) in zip(views, validation_views, strict=True):
        selection = classification.select(val_x, v_labels, v_split, settings["neighbors"], settings["metrics"])
        row = dict(
            experiment="classification",
            method=name,
            dimensions=size,
            fit_seed=seed,
            representation=rep,
            selection=selection,
            gallery=len(t_split[0]),
            probe=len(t_split[1]),
            validation_manifest_sha256=manifest_hash(validation),
            input_manifest_sha256=manifest_hash(test),
        )
        results.append(dict(row, **classification.classify(test_x, t_labels, t_split, selection["k"], selection["metric"])))
    return results


def verify(args, config, output):
    from .verification import research
    from .verification.runner import evaluate_prepared

    settings = config["verification"]
    benchmark = read_store(args.store, "official_test")
    dataset = benchmark.metadata["dataset"]
    level = "template" if dataset == "ijbc" else "image"
    validation = read_store(args.validation, "validation", level=level)
    aggregation = dict(flip=benchmark.flipped is not None, norm_score=args.norm_score, detector_score=args.detector_score)
    if level == "template":
        if validation.metadata.get("template_aggregation") != aggregation:
            raise ValueError("IJB-C requires independent validation templates with matching aggregation")
    elif (validation.flipped is not None) != aggregation["flip"]:
        raise ValueError("Verification validation and LFW need the same flip-fusion policy")
    if validation.metadata["dataset"] == dataset:
        raise ValueError("Official benchmark scoring must be calibrated on an independent dataset")
    v_records = records(validation)
    v_labels, _ = labels_and_ids(v_records)
    # LFW folders provide names. BIN and IJB-C 1:1 packs do not expose
    # identities in their verification artifact and need external overlap audit.
    test_ids = {row["identity"] for row in benchmark.records() if row.get("identity")}
    if test_ids.intersection(v_labels):
        raise ValueError("Benchmark and validation share named identities")
    v_pairs = research.read_pairs(args.validation_pairs, v_records)
    v_pairs_sha = file_sha256(Path(args.validation_pairs))
    features, t_pairs, prepared = research.inputs(
        benchmark,
        validation,
        args.source,
        dict(pairs=args.pairs, folds=settings["lfw_folds"], norm_score=args.norm_score, detector_score=args.detector_score),
    )
    rep = representation(config, args)
    if rep != "l2_normalized":
        raise ValueError("Use the L2-normalized verification contract")
    v_base = matrix(validation, slice(None), rep)
    t_base = features if level == "template" else normalize_fp32(features)
    official = evaluate_prepared(
        benchmark,
        prepared,
        output / "official-baseline",
        folds=settings["lfw_folds"],
        fars=settings["fars"],
        min_tail_count=settings["min_tail_count"],
        norm_score=args.norm_score,
        detector_score=args.detector_score,
    )
    results = [
        dict(
            experiment="verification_official_baseline",
            method="original",
            dimensions=512,
            input_manifest_sha256=manifest_hash(benchmark),
            roc_file="official-baseline/roc.npz",
            **official,
        )
    ]

    def views():
        yield "original", 512, None, v_base, t_base
        for directory in args.reducer:
            model, info = projector(
                directory, benchmark, rep, level, list(v_labels) + list(test_ids), aggregation if level == "template" else None
            )
            yield (
                info["method"],
                info["dimensions"],
                info["seed"],
                reduction.transform(model, v_base, info["dimensions"]),
                reduction.transform(model, t_base, info["dimensions"]),
            )

    for method, size, seed, val_x, test_x in views():
        selection = research.calibrate(val_x, v_pairs, settings["scoring"])
        report, roc = research.evaluate(
            test_x, t_pairs, selection, settings["fars"], settings["min_tail_count"], None if level == "template" else settings["lfw_folds"]
        )
        path = output / f"roc-{method}-{size}-fit-{seed}.npz"
        np.savez(path, fpr=roc[0], tpr=roc[1], thresholds=roc[2])
        results.append(
            dict(
                experiment="verification",
                method=method,
                dimensions=size,
                fit_seed=seed,
                dataset=dataset,
                roc_file=path.name,
                input_manifest_sha256=manifest_hash(benchmark),
                validation_manifest_sha256=manifest_hash(validation),
                validation_pairs_sha256=v_pairs_sha,
                **report,
            )
        )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("e1", "fit", "geometry", "classification", "verification"):
        command = commands.add_parser(name)
        command.add_argument("--store", required=True)
        command.add_argument("--output", required=True, type=Path)
        command.add_argument("--config", required=True)
        command.add_argument("--seed", type=int, default=42)
        command.add_argument("--representation", choices=("l2_normalized", "raw"))
        if name == "fit":
            command.add_argument("--method", choices=("umap", "pca"))
            command.add_argument("--dimensions", type=int, nargs="+")
            command.add_argument("--level", choices=("image", "template"), default="image")
        if name in {"geometry", "classification", "verification"}:
            command.add_argument("--reducer", action="append", default=[])
        if name in {"classification", "verification"}:
            command.add_argument("--validation", required=True)
        if name == "verification":
            command.add_argument("--source", required=True)
            command.add_argument("--pairs")
            command.add_argument("--validation-pairs", required=True)
            command.add_argument("--norm-score", action="store_true")
            command.add_argument("--no-detector-score", dest="detector_score", action="store_false")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.command == "fit":
        fit_reducers(args, config, args.output)
        return
    start = time.perf_counter()
    output = output_directory(args.output)
    run = {"e1": e1, "geometry": e2, "classification": classify, "verification": verify}[args.command]
    rows = run(args, config, output)
    info = dict(
        schema_version=1,
        command=args.command,
        seed=args.seed,
        config=config,
        results=rows,
        elapsed_seconds=time.perf_counter() - start,
        process_peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        environment=software_environment(),
    )
    temporary = output / ".results.json.tmp"
    temporary.write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
    temporary.replace(output / "results.json")


if __name__ == "__main__":
    main()
