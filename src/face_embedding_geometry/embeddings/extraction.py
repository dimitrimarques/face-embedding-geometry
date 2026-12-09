"""Batch extraction for Glint360K and the original benchmark protocols."""

import os
from contextlib import closing
from itertools import islice
from pathlib import Path

import numpy as np
import torch

from ..datasets.glint import PathDataset
from ..datasets.path_manifest import file_sha256
from ..models.checkpoints import load_backbone
from ..preprocessing.images import read_rgb
from ..utils.precision import configure_fp32
from ..verification.ijbc import _load_aligned_batch
from ..verification.lfw import decode_bin_image, load_bin_protocol, load_lfw_folder, resized_input
from ..verification.protocols import load_ijbc
from .inference import EmbeddingExtractor
from .storage import save_batches


def glint_batches(dataset, split, batch_size, extractor, flip=False):
    samples = dataset.samples(split)
    while rows := list(islice(samples, batch_size)):
        images = np.stack([read_rgb(row["path"], row["size"]) for row in rows])
        records = [{key: row[key] for key in ("sample_id", "label", "identity", "role")} for row in rows]
        yield records, extractor(images), extractor(images[:, :, ::-1, :]) if flip else None


def benchmark_batches(dataset, items, batch_size, extractor, flip, workers, *, lfw_root=None):
    for start in range(0, len(items), batch_size):
        rows = items[start : start + batch_size]
        begin = start
        if dataset == "lfw-folder":
            pixels = torch.stack([resized_input(path, extractor.model_color) for path in rows])
            records = [dict(sample_id=path.relative_to(lfw_root).as_posix(), identity=path.parent.name) for path in rows]
            yield records, extractor.preprocessed(pixels), extractor.preprocessed(pixels.flip(3)) if flip else None
            continue
        if dataset == "lfw-bin":
            pixels = np.stack([decode_bin_image(value) for value in rows])
            records = [dict(sample_id=index, pair_index=index // 2) for index in range(begin, begin + len(rows))]
        else:
            paths, landmarks, records = zip(*rows)
            pixels = _load_aligned_batch(paths, landmarks, extractor.image_size, preprocess_workers=workers)
        if flip and dataset == "ijbc":
            features = extractor(np.concatenate([pixels, pixels[:, :, ::-1, :]], axis=0))
            yield records, features[: len(rows)], features[len(rows) :]
        else:
            yield records, extractor(pixels), extractor(pixels[:, :, ::-1, :]) if flip else None


def extract(
    dataset,
    source,
    output,
    checkpoint,
    *,
    device,
    batch_size,
    threads,
    seed,
    split=None,
    pairs=None,
    source_root=None,
    store_normalized=False,
    flip=True,
    workers=0,
    glint_flip=False,
):
    if batch_size < 1 or workers < 0:
        raise ValueError("Batch size must be positive and workers nonnegative")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    device = torch.device(device)
    if device.type not in {"cpu", "cuda"} or (device.type == "cuda" and not torch.cuda.is_available()):
        raise ValueError("Extraction requires CPU or an accessible CUDA device")
    configure_fp32(seed, threads)
    checkpoint_hash = file_sha256(Path(checkpoint))
    model, config = load_backbone(checkpoint, device)
    extractor = EmbeddingExtractor(model, device, config.get("input_color", "RGB"))
    metadata = dict(
        dataset=dataset,
        split=split or "official_test",
        seed=seed,
        checkpoint_sha256=checkpoint_hash,
        model="iresnet50",
        device=str(device),
        preprocessing=dict(
            size=[112, 112],
            model_color=extractor.model_color,
            normalization="(pixel - 127.5) / 127.5",
            alignment={"ijbc": "similarity_5pt", "lfw-folder": "prealigned_resize"}.get(dataset, "prealigned"),
            decoder="opencv",
            lfw_resize={"mode": "bilinear", "align_corners": False, "antialias": False} if dataset == "lfw-folder" else None,
        ),
    )
    if dataset == "glint360k":
        with closing(PathDataset(source, seed, 0.0, extractor.model_color, source_root=source_root)) as data:
            info = data.metadata["partitions"][split]
            metadata["partition"] = info
            return save_batches(
                output,
                info["num_samples"],
                glint_batches(data, split, batch_size, extractor, glint_flip),
                metadata,
                store_normalized=store_normalized,
                flip=glint_flip,
            )
    lfw_root = None
    if dataset == "lfw-bin":
        items, _, info = load_bin_protocol(source)
        metadata["protocol"] = {"bin_sha256": info["protocol_sha256"]}
    elif dataset == "lfw-folder":
        protocol = load_lfw_folder(source, pairs)
        items = list(dict.fromkeys(path for pair in protocol.pairs for path in pair))
        metadata["protocol"] = {"pairs_sha256": file_sha256(Path(pairs))}
        lfw_root = protocol.root
    elif dataset == "ijbc":
        protocol = load_ijbc(source)
        records = [
            dict(sample_id=name, template_id=int(tid), media_id=int(mid), detector_score=float(score))
            for name, tid, mid, score in zip(protocol.names, protocol.templates, protocol.medias, protocol.face_scores, strict=True)
        ]
        items = list(zip(protocol.paths, protocol.landmarks, records, strict=True))
        metadata["protocol"] = protocol.identity
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")
    return save_batches(
        output,
        len(items),
        benchmark_batches(dataset, items, batch_size, extractor, flip, workers, lfw_root=lfw_root),
        metadata,
        store_normalized=store_normalized,
        flip=flip,
    )
