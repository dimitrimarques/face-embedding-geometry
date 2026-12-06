"""Evaluate identical Glint360K holdout pairs at training epoch boundaries."""

import argparse
import hashlib
import json
import os
import tempfile
import time
from collections import defaultdict
from contextlib import closing
from pathlib import Path

import numpy as np

from ..datasets.glint import PathDataset
from ..datasets.path_manifest import file_sha256, safe_relative
from ..embeddings.inference import EmbeddingExtractor, normalize_fp32
from ..geometry import sample_pairs
from ..models.checkpoints import build_model, read_checkpoint, restore_backbone
from ..preprocessing.images import read_rgb
from ..utils.config import load_config
from ..utils.precision import configure_fp32
from .runner import score_report


def glint_protocol(dataset, seed=42):
    # Start with the small set of validation identities and use the sample
    # index. Ordering by original_id preserves the fixed protocol on resume.
    groups = defaultdict(list)
    rows = dataset.connection.execute("""
        SELECT s.original_id, s.original_label, s.relative_path, s.byte_size
        FROM identities i CROSS JOIN samples s ON s.original_label = i.original_label
        WHERE i.purpose = 'validation' ORDER BY s.original_id
        """)
    for sample, label, relative, size in rows:
        groups[label].append((sample, relative, size))
    if len(groups) < 2 or any(len(group) < 2 for group in groups.values()):
        raise ValueError("Glint validation requires at least two identities and two images per identity")
    rng = np.random.default_rng(seed)
    records, labels, genuine_left, genuine_right = [], [], [], []
    for label, group in groups.items():
        count = min(3, len(group))
        left, right = np.triu_indices(count, 1)
        genuine_left.extend(left + len(records))
        genuine_right.extend(right + len(records))
        records.extend(group[index] for index in sorted(rng.choice(len(group), count, replace=False)))
        labels.extend([label] * count)
    labels = np.asarray(labels)
    left, right = sample_pairs(len(records), 100000 + max(10000, len(genuine_left)), rng)
    different = labels[left] != labels[right]
    left = np.concatenate((genuine_left, left[different][:100000]))
    right = np.concatenate((genuine_right, right[different][:100000]))
    pair_labels = (labels[left] == labels[right]).astype(np.int8)
    ids = np.asarray([row[0] for row in records], dtype="<i8")
    protocol_sha = hashlib.sha256(ids[np.concatenate((left, right))].tobytes()).hexdigest()
    return records, left, right, pair_labels, protocol_sha


def monitor_glint(model, device, model_color, dataset, *, batch_size=64, seed=42):
    records, left, right, labels, protocol_sha = glint_protocol(dataset, seed)
    extractor = EmbeddingExtractor(model, device, model_color)
    features = []
    for start in range(0, len(records), batch_size):
        pixels = np.stack(
            [read_rgb(safe_relative(dataset.root, relative), size) for _, relative, size in records[start : start + batch_size]]
        )
        features.append(normalize_fp32(extractor(pixels)))
    features = np.concatenate(features)
    scores = np.empty(len(left), dtype=np.float32)
    for start in range(0, len(scores), 4096):
        block = slice(start, start + 4096)
        scores[block] = np.sum(features[left[block]] * features[right[block]], axis=1, dtype=np.float32)
    report, _ = score_report(labels, scores, (0.01, 0.001), 10)
    return dict(
        dataset="glint360k",
        split="validation",
        identities=dataset.metadata["partitions"]["validation"]["num_identities"],
        images=len(records),
        protocol_sha256=protocol_sha,
        seed=seed,
        device=str(device),
        **report,
    )


def watch_epochs(config, run_dir, *, device, once, trainer_pid=None):
    """Evaluate durable epoch checkpoints from a separate process."""
    options = config.get("evaluation", {})
    options = {key: options[key] for key in ("seed", "batch_size") if key in options}
    run_dir = Path(run_dir).resolve()
    if not run_dir.is_dir():
        raise FileNotFoundError(run_dir)
    trainer = Path(f"/proc/{trainer_pid}") if trainer_pid is not None else None
    if trainer is not None and not trainer.is_dir():
        raise ValueError("The specified trainer is not running")
    if not once:
        print(f"Watching epoch checkpoints in {run_dir}", flush=True)
    dataset_cfg = config["dataset"]
    index = file_sha256(Path(dataset_cfg["index"]))
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    configure_fp32(options.get("seed", 42), threads=2)
    with closing(
        PathDataset(dataset_cfg["index"], 42, 0, config["model"].get("input_color", "RGB"), source_root=dataset_cfg.get("source_root"))
    ) as dataset:
        while True:
            for checkpoint in sorted(run_dir.glob("e*_b0000000_s*.pt")):
                epoch = int(checkpoint.name.split("_", 1)[0][1:])
                result = run_dir / f"validation_epoch_{epoch:04d}.json"
                if result.exists():
                    continue
                state = read_checkpoint(checkpoint)
                if state["dataset_identity"]["index_sha256"] != index or state["epoch"] != epoch or state["batch_in_epoch"] != 0:
                    raise ValueError("Epoch checkpoint does not match this Glint validation index")
                model_config = state["config"]["model"]
                model = build_model(model_config)
                restore_backbone(model, state, model_config)
                report = monitor_glint(model.to(device).eval(), device, model_config.get("input_color", "RGB"), dataset, **options)
                report.update(epoch=epoch, checkpoint=checkpoint.name, global_step=state["global_step"])
                with tempfile.TemporaryDirectory(prefix=".validation-", dir=run_dir) as path:
                    payload = Path(path) / result.name
                    payload.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
                    try:
                        os.link(payload, result)
                    except FileExistsError:
                        continue
                print(json.dumps(report, allow_nan=False), flush=True)
                if epoch == config["training"]["epochs"]:
                    return
            if once or (run_dir / f"validation_epoch_{config['training']['epochs']:04d}.json").exists():
                return
            if trainer is not None and not trainer.is_dir():
                print("Trainer exited", flush=True)
                return
            time.sleep(30)


def main():
    parser = argparse.ArgumentParser(description="Evaluate Glint360K validation on saved epoch checkpoints.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--trainer-pid", type=int, help="Exit once this local trainer exits")
    parser.add_argument("--once", action="store_true", help="Evaluate checkpoints already saved and exit")
    args = parser.parse_args()
    # This process reads its run directory from --run-dir.
    os.environ.setdefault("FEG_TRAIN_OUTPUT", str(Path(args.run_dir).resolve()))
    try:
        watch_epochs(load_config(args.config), args.run_dir, device=args.device, once=args.once, trainer_pid=args.trainer_pid)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
