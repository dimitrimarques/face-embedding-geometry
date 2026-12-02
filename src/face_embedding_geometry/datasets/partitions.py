"""Build a local SQLite manifest from one explicitly selected Glint360K source."""

import csv
import hashlib
import json
import os
import random
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

from .path_manifest import file_sha256, manifest_records, safe_relative

PURPOSES = ("train", "fit", "validation", "classification")


def prepare_glint(manifest, output, *, source_name, source_root, seed, fit, validation, classification):
    counts = dict(fit=fit, validation=validation, classification=classification)
    if any(type(count) is not int or count < 1 for count in counts.values()):
        raise ValueError("Each holdout identity count must be a positive integer")
    # Relocate the selected source only. Other roots in a multisource metadata
    # file are provenance and are never opened by this preparation command.
    manifest = Path(manifest).resolve()
    metadata_path = manifest / "metadata.json" if manifest.is_dir() else manifest
    metadata = json.loads(metadata_path.read_text())
    sources = metadata.get("sources")
    if metadata.get("format") == "partial_fc_path_tfrecord":
        sources = [dict(metadata, name=metadata.get("source_name", "default"), label_offset=0, sample_id_offset=0)]
    if metadata.get("schema_version") != 2 or not isinstance(sources, list):
        raise ValueError("Expected a schema-2 path manifest")
    if metadata["format"] not in {"partial_fc_path_tfrecord", "partial_fc_multisource_path_tfrecord"}:
        raise ValueError("Embedded-image records are outside the path manifest contract")
    matches = [entry for entry in sources if entry["name"] == source_name]
    if len(matches) != 1:
        raise ValueError("Specify one exact Glint360K source name from the manifest")
    source = dict(matches[0])
    if source["path_mode"] != "relative" or not 1 <= source["num_classes"] <= source["num_images"]:
        raise ValueError("Invalid Glint360K source contract")
    if source["label_offset"] < 0 or source["sample_id_offset"] < 0:
        raise ValueError("Invalid source offsets")
    if not source["shards"] or len({row["name"] for row in source["shards"]}) != len(source["shards"]):
        raise ValueError("Invalid source shard inventory")
    global_shards = {row["name"]: row for row in metadata["shards"]}
    for shard in source["shards"]:
        path = safe_relative(metadata_path.parent, shard["name"])
        if shard != global_shards.get(shard["name"]) or path.stat().st_size != shard["size"]:
            raise ValueError("Shard differs from the source manifest")
    root = Path(source_root).resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    if source["num_classes"] < sum(counts.values()) + 2:
        raise ValueError("Partition counts must leave at least two training identities")
    labels_path = metadata_path.parent / "labels.tsv"
    identities = {}
    offset = source["label_offset"]
    with labels_path.open(newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            label = int(row["label"])
            if offset <= label < offset + source["num_classes"]:
                if row.get("source", source_name) != source_name or label in identities:
                    raise ValueError("Invalid source label mapping")
                identity, count = row["identity"], int(row["num_images"])
                if not identity or count < 1:
                    raise ValueError("Invalid Glint360K identity or sample count")
                identities[label] = (identity, count)
    if len(identities) != source["num_classes"] or len({row[0] for row in identities.values()}) != len(identities):
        raise ValueError("Incomplete or duplicate Glint360K identity mapping")
    rng = random.Random(seed)
    eligible = sorted(label for label, (_, count) in identities.items() if count >= 2)
    if len(eligible) < classification:
        raise ValueError("Not enough identities with at least two gallery/probe samples")
    evaluation = set(rng.sample(eligible, classification))
    other = sorted(set(identities) - evaluation)
    rng.shuffle(other)
    assignments = {label: "classification" for label in evaluation}
    for label in other[:fit]:
        assignments[label] = "fit"
    for label in other[fit : fit + validation]:
        assignments[label] = "validation"
    train_labels = {label: index for index, label in enumerate(sorted(set(identities) - set(assignments)))}
    gallery = {label: rng.randrange(identities[label][1]) for label in sorted(evaluation)}

    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="glint-index-", dir=output.parent) as directory:
        artifact = Path(directory) / "partitions.sqlite"
        with closing(sqlite3.connect(artifact)) as db, db:
            db.executescript("""
                CREATE TABLE metadata (value TEXT NOT NULL);
                CREATE TABLE identities (
                    original_label INTEGER PRIMARY KEY, identity TEXT NOT NULL UNIQUE,
                    num_images INTEGER NOT NULL, purpose TEXT NOT NULL, train_label INTEGER UNIQUE
                );
                CREATE TABLE samples (
                    original_id INTEGER PRIMARY KEY, original_label INTEGER NOT NULL,
                    relative_path TEXT NOT NULL UNIQUE, byte_size INTEGER NOT NULL,
                    train_id INTEGER UNIQUE, role TEXT,
                    FOREIGN KEY (original_label) REFERENCES identities(original_label)
                );
                CREATE INDEX sample_identity ON samples(original_label);
            """)
            db.executemany(
                "INSERT INTO identities VALUES (?, ?, ?, ?, ?)",
                (
                    (label, identity, count, assignments.get(label, "train"), train_labels.get(label))
                    for label, (identity, count) in identities.items()
                ),
            )
            observed = dict.fromkeys(identities, 0)
            rows, train_id = [], 0
            for record in manifest_records(metadata_path.parent, source):
                label, sample_id = record["label"], record["sample_id"]
                relative = Path(record["relative_path"])
                if not relative.parts:
                    raise ValueError("Empty sample path")
                role = None
                if label in evaluation:
                    role = "gallery" if observed[label] == gallery[label] else "probe"
                rows.append((sample_id, label, relative.as_posix(), record["byte_size"], train_id if label in train_labels else None, role))
                train_id += label in train_labels
                observed[label] += 1
                if len(rows) == 8192:
                    _insert_samples(db, rows)
                    rows.clear()
            _insert_samples(db, rows)
            if sum(observed.values()) != source["num_images"] or any(observed[label] != count for label, (_, count) in identities.items()):
                raise ValueError("Sample counts disagree with original identities")
            summaries = {}
            for purpose in PURPOSES:
                digest = hashlib.sha256()
                sample_count = 0
                query = """
                    SELECT i.identity, i.original_label, i.train_label, s.original_id,
                           s.relative_path, s.byte_size, s.train_id, s.role
                    FROM identities i JOIN samples s USING(original_label)
                    WHERE i.purpose=? ORDER BY i.original_label, s.original_id
                """
                for row in db.execute(query, (purpose,)):
                    digest.update(json.dumps(row, ensure_ascii=True, separators=(",", ":")).encode() + b"\n")
                    sample_count += 1
                summaries[purpose] = dict(
                    purpose=purpose,
                    seed=seed,
                    source=source_name,
                    num_identities=len(train_labels) if purpose == "train" else counts[purpose],
                    num_samples=sample_count,
                    manifest_sha256=digest.hexdigest(),
                )
            summary = dict(
                schema_version=1,
                seed=seed,
                dataset="glint360k",
                source=source_name,
                source_root=str(root),
                source_manifest_sha256=file_sha256(metadata_path),
                source_labels_sha256=file_sha256(labels_path),
                partitions=summaries,
            )
            db.execute("INSERT INTO metadata VALUES (?)", (json.dumps(summary, sort_keys=True),))
        os.link(artifact, output)
    return summary


def _insert_samples(db, rows):
    try:
        db.executemany("INSERT INTO samples VALUES (?, ?, ?, ?, ?, ?)", rows)
    except sqlite3.IntegrityError as exc:
        raise ValueError("Duplicate sample ID or path in Glint360K manifest") from exc


def open_index(path):
    return sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)


def index_metadata(connection):
    metadata = json.loads(connection.execute("SELECT value FROM metadata").fetchone()[0])
    if metadata["schema_version"] != 1 or metadata["dataset"] != "glint360k":
        raise ValueError("Expected a Glint360K partition index")
    return metadata
