"""Aggregate completed runs and render publication figures and LaTeX tables."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np
from scipy.stats import t

from ..embeddings.storage import output_directory

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def save(figure, target):
    for extension in ("pdf", "svg", "png"):
        figure.savefig(f"{target}.{extension}", bbox_inches="tight", dpi=300)
    plt.close(figure)


def scatter(target, values, labels):
    figure, axis = plt.subplots(figsize=(5, 4), layout="constrained")
    _, group = np.unique(labels, return_inverse=True)
    axis.scatter(values[:, 0], values[:, 1], c=group % 20, cmap="tab20", s=5, alpha=0.65, linewidths=0)
    axis.set(xlabel="Component 1", ylabel="Component 2")
    save(figure, target)


def limits(values):
    values = np.asarray(values)
    mean = float(values.mean())
    if len(values) < 2:
        return mean, None, None
    radius = float(t.ppf(0.975, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values)))
    return mean, mean - radius, mean + radius


def metrics(row):
    fields = (
        "two_nn",
        "participation_ratio",
        "spearman",
        "normalized_stress",
        "silhouette",
        "inter_intra_ratio",
        "intra_class_distance",
        "inter_class_distance",
        "accuracy",
        "macro_f1",
        "balanced_accuracy",
        "roc_auc",
        "eer",
        "cv_accuracy",
        "external_threshold_accuracy",
    )
    yield from ((field, row[field]) for field in fields if row.get(field) is not None)
    for name, values in row.get("mle", {}).items():
        yield f"mle_k_{name}", values["estimate"]
    for name, values in row.get("local", {}).items():
        yield from ((f"{field}_k_{name}", value) for field, value in values.items())
    for point in row.get("operating_points", []):
        if point["supported"]:
            yield f"TAR_at_FAR_{point['target_far']:.0e}", point["tar"]


def tex(value):
    return str(value).replace("_", r"\_").replace("%", r"\%")


def report(paths, output):
    output = output_directory(output)
    aggregate = defaultdict(dict)
    groups = defaultdict(list)
    for index, path in enumerate(paths):
        path = Path(path)
        run = json.loads(path.read_text())
        run_configuration = json.dumps(run["config"], sort_keys=True).encode()
        for row in run["results"]:
            validation_key = (row.get("validation_manifest_sha256"), row.get("validation_pairs_sha256"))
            protocol = hashlib.sha256(run_configuration + json.dumps(validation_key).encode()).hexdigest()
            group = (
                row["experiment"],
                row.get("dataset", ""),
                row["method"],
                row["dimensions"],
                row.get("representation", ""),
                row.get("metric", ""),
                row.get("input_manifest_sha256", ""),
                protocol,
            )
            key_seed = (run["seed"], row.get("fit_seed"))
            for field, value in metrics(row):
                resolved = aggregate[group + (field,)]
                if key_seed in resolved and resolved[key_seed] != value:
                    raise ValueError("Conflicting repeated run/fit seed results; report compatible runs separately")
                resolved[key_seed] = value
            if row["experiment"] == "e1":
                spectrum(output, index, row)
            if "genuine_histogram" in row:
                distribution(output, index, row)
            if "roc_file" in row:
                roc_path = path.parent / row["roc_file"]
                with np.load(roc_path, allow_pickle=False) as curve:
                    groups[row["dataset"]].append((f"{row['method']} {row['dimensions']}D (run {index+1})", curve["fpr"], curve["tpr"]))
    series = []
    for key, values in sorted(aggregate.items()):
        average, low, high = limits(list(values.values()))
        series.append(
            dict(
                zip(
                    (
                        "experiment",
                        "dataset",
                        "method",
                        "dimensions",
                        "representation",
                        "metric",
                        "input_manifest",
                        "configuration_hash",
                        "measure",
                        "replicates",
                        "mean",
                        "seed_ci_low",
                        "seed_ci_high",
                    ),
                    (*key, len(values), average, low, high),
                    strict=True,
                )
            )
        )
    if not series:
        raise ValueError("No numeric experiment results")
    (output / "summary.json").write_text(json.dumps(series, indent=2, allow_nan=False) + "\n")
    with (output / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(series[0]))
        writer.writeheader()
        writer.writerows(series)
    with (output / "summary.tex").open("w") as stream:
        stream.write("\\begin{tabular}{llllrr}\nExperiment & Dataset & Method & Metric & Dim. & Mean \\\\\n\\hline\n")
        for row in series:
            columns = [tex(row[key]) for key in ("experiment", "dataset", "method", "measure", "dimensions")]
            stream.write(" & ".join([*columns, f"{row['mean']:.4g}"]) + r" \\" + "\n")
        stream.write("\\end{tabular}\n")
    curves = defaultdict(list)
    for row in series:
        curves[
            (
                row["experiment"],
                row["dataset"],
                row["representation"],
                row["metric"],
                row["input_manifest"],
                row["configuration_hash"],
                row["measure"],
            )
        ].append(row)
    for index, (key, rows) in enumerate(curves.items(), 1):
        if key[0] == "e1":
            figure, axis = plt.subplots(figsize=(5, 3), layout="constrained")
            axis.errorbar([key[-1]], [rows[0]["mean"]], fmt="o", color="#296573")
            axis.set(ylabel="Estimated dimensions")
            save(figure, output / f"dimension-{index}-{key[-1]}")
        elif len(rows) >= 2:
            figure, axis = plt.subplots(figsize=(5, 3), layout="constrained")
            for method in sorted({row["method"] for row in rows}):
                points = sorted((row for row in rows if row["method"] == method), key=lambda row: row["dimensions"])
                axis.plot([row["dimensions"] for row in points], [row["mean"] for row in points], marker="o", label=method)
            axis.set(xlabel="Embedding dimensions", ylabel=key[-1].replace("_", " "))
            axis.legend()
            save(figure, output / f"curve-{index}-{key[-1]}")
    for dataset, values in groups.items():
        figure, axis = plt.subplots(figsize=(5, 4), layout="constrained")
        for label, fpr, tpr in values:
            axis.plot(fpr, tpr, label=label)
        axis.set(xlabel="False acceptance rate", ylabel="True acceptance rate", xscale="symlog", xlim=(0, 1))
        axis.legend(fontsize="small")
        save(figure, output / f"roc-{dataset}")


def spectrum(output, index, row):
    for suffix, label, field in (
        ("spectrum", "Eigenvalue", "eigenvalues"),
        ("variance", "Cumulative explained variance", "cumulative_variance"),
    ):
        figure, axis = plt.subplots(figsize=(5, 3), layout="constrained")
        axis.plot(np.arange(1, len(row[field]) + 1), row[field])
        axis.set(xlabel="Principal component", ylabel=label)
        save(figure, output / f"{suffix}-{index+1}")


def distribution(output, index, row):
    figure, axis = plt.subplots(figsize=(5, 3), layout="constrained")
    for label in ("genuine", "impostor"):
        counts = np.asarray(row[f"{label}_histogram"])
        axis.stairs(counts / counts.sum(), row["score_bin_edges"], label=label)
    axis.set(xlabel=row["score"].replace("_", " "), ylabel="Fraction of sampled pairs")
    axis.legend()
    save(figure, output / f"scores-{index+1}-{row['method']}-{row['dimensions']}-fit-{row.get('fit_seed')}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    report(args.runs, args.output)


if __name__ == "__main__":
    main()
