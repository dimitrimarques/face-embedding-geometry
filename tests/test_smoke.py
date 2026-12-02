import hashlib
import json
import pickle
import struct
from contextlib import closing
from multiprocessing.connection import Listener
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F

from face_embedding_geometry.datasets.glint import PathDataset
from face_embedding_geometry.datasets.partitions import prepare_glint
from face_embedding_geometry.datasets.path_manifest import masked_crc32c
from face_embedding_geometry.embeddings.extraction import extract
from face_embedding_geometry.embeddings.inference import EmbeddingExtractor
from face_embedding_geometry.embeddings.storage import EmbeddingStore
from face_embedding_geometry.losses.adaface import AdaFace
from face_embedding_geometry.losses.partial_fc import PartialFC, PartialFCConfig
from face_embedding_geometry.models.checkpoints import build_model, load_backbone
from face_embedding_geometry.preprocessing.alignment import face_align_landmark
from face_embedding_geometry.preprocessing.images import preprocess_rgb
from face_embedding_geometry.training.engine import Trainer
from face_embedding_geometry.utils.config import load_config
from face_embedding_geometry.verification.protocols import load_ijbc
from face_embedding_geometry.verification.runner import evaluate, score_report

LANDMARKS = np.array(
    [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.729904, 92.2041]], dtype=np.float32
)


def varint(value):
    result = bytearray()
    while value >= 128:
        result.append((value & 127) | 128)
        value >>= 7
    result.append(value)
    return bytes(result)


def field(tag, value):
    if isinstance(value, int):
        return varint(tag << 3) + varint(value)
    return varint((tag << 3) | 2) + varint(len(value)) + value


def tfrecord(values):
    features = []
    for name, value in values.items():
        payload = field(1 if isinstance(value, bytes) else 3, field(1, value))
        features.append(field(1, field(1, name.encode()) + field(2, payload)))
    payload = field(1, b"".join(features))
    length = struct.pack("<Q", len(payload))
    return length + struct.pack("<I", masked_crc32c(length)) + payload + struct.pack("<I", masked_crc32c(payload))


def create_manifest(tmp_path, duplicate=False):
    root = tmp_path / "images"
    root.mkdir()
    image = np.zeros((112, 112, 3), dtype=np.uint8)
    records = []
    for label in range(6):
        for index in range(2):
            sample = label * 2 + index
            name = f"{sample}.png"
            image[:, :56] = (sample * 10, 120, 180)
            assert cv2.imwrite(str(root / name), image)
            relative = "0.png" if duplicate and sample == 1 else name
            records.append(
                tfrecord(dict(relative_path=relative.encode(), byte_size=(root / relative).stat().st_size, label=label, sample_id=sample))
            )
    content = b"".join(records)
    (tmp_path / "samples.tfrecord").write_bytes(content)
    (tmp_path / "labels.tsv").write_text("label\tidentity\tnum_images\n" + "".join(f"{label}\tglint:{label}\t2\n" for label in range(6)))
    meta = dict(
        schema_version=2,
        format="partial_fc_path_tfrecord",
        source_name="glint",
        path_mode="relative",
        num_classes=6,
        num_images=12,
        shards=[dict(name="samples.tfrecord", size=len(content), sha256=hashlib.sha256(content).hexdigest())],
    )
    (tmp_path / "metadata.json").write_text(json.dumps(meta))
    return dict(manifest=tmp_path, source_name="glint", source_root=root, seed=42, fit=1, validation=1, classification=1)


@pytest.fixture
def partition(tmp_path):
    args = create_manifest(tmp_path)
    database = tmp_path / "data.sqlite"
    prepare_glint(output=database, **args)
    return database, args


def test_partitions_and_preprocessing(partition, tmp_path):
    database, args = partition
    info = prepare_glint(output=tmp_path / "repeat.sqlite", **args)
    with closing(PathDataset(database, 42, 1.0, "RGB")) as dataset:
        rows = {name: list(dataset.samples(name)) for name in info["partitions"]}
        assert info == dataset.metadata
        assert len({row["identity"] for split in rows.values() for row in split}) == 6
        assert sum(len({row["identity"] for row in split}) for split in rows.values()) == 6
        assert len({row["sample_id"] for split in rows.values() for row in split}) == 12
        gallery, probe = (list(dataset.samples("classification", role)) for role in ("gallery", "probe"))
        assert gallery[0]["identity"] == probe[0]["identity"]
        assert gallery[0]["sample_id"] != probe[0]["sample_id"]
        inputs, labels = dataset.batch([0, 2, 4])
        assert inputs.shape == (3, 3, 112, 112)
        torch.testing.assert_close(labels, torch.arange(3))
        assert inputs[0, 0, 0, 0] == -1
        assert inputs[0, 0, 0, -1] > 0
    pixels = np.array([0, 127, 255], dtype=np.uint8)[None, None, None, :].repeat(112, 1).repeat(112, 2)
    torch.testing.assert_close(preprocess_rgb(pixels, "RGB"), preprocess_rgb(pixels, "BGR").flip(1))
    np.testing.assert_array_equal(face_align_landmark(pixels[0], LANDMARKS), pixels[0, :, :, ::-1])


def test_multisource_manifest_uses_only_glint(tmp_path):
    args = create_manifest(tmp_path)
    metadata_path = tmp_path / "metadata.json"
    glint = json.loads(metadata_path.read_text())
    glint.update(name="glint", label_offset=2, sample_id_offset=3)
    other = dict(name="outside", label_offset=0, sample_id_offset=0, source_root="unavailable")
    metadata_path.write_text(
        json.dumps(dict(schema_version=2, format="partial_fc_multisource_path_tfrecord", sources=[other, glint], shards=glint["shards"]))
    )
    (tmp_path / "labels.tsv").write_text(
        "label\tidentity\tnum_images\tsource\n0\toutside:0\t1\toutside\n"
        + "".join(f"{label + 2}\tglint:{label}\t2\tglint\n" for label in range(6))
    )
    index = tmp_path / "partitions.sqlite"
    prepare_glint(output=index, **args)
    with closing(PathDataset(index, 42, 0.0, "RGB")) as dataset:
        rows = [row for name in dataset.metadata["partitions"] for row in dataset.samples(name)]
        assert {row["sample_id"] for row in rows} == set(range(3, 15))
        assert all(row["identity"].startswith("glint:") for row in rows)


def test_rejects_duplicate_samples(tmp_path):
    args = create_manifest(tmp_path, duplicate=True)
    database = tmp_path / "invalid.sqlite"
    with pytest.raises(ValueError, match="Duplicate"):
        prepare_glint(output=database, **args)
    assert not database.exists()


def test_adaface_and_sampled_center_update():
    torch.manual_seed(1)
    head = AdaFace()
    partial = PartialFC(6, 512, PartialFCConfig(min_sampled_classes=3, max_sampled_classes=3))
    features = torch.randn(4, 512, requires_grad=True)
    batch = torch.tensor([2, 2, 4, 4])
    before = partial.centers.clone()
    cosine, labels, norms = partial.forward(features, batch, 0)
    ids = partial.sampled_ids
    assert set(batch.tolist()) <= set(ids.tolist())
    assert torch.equal(ids[labels], batch)
    F.cross_entropy(head(cosine, labels, norms), labels).backward()
    assert torch.isfinite(features.grad).all()
    partial.step(0.1)
    changed = (before != partial.centers).any(dim=1).nonzero().flatten()
    torch.testing.assert_close(changed, ids)


@pytest.fixture
def real_checkpoint(tmp_path):
    torch.manual_seed(7)
    torch.set_num_threads(2)
    config = dict(name="iresnet50", embedding_size=512, input_color="RGB", dropout=0.0)
    model = build_model(config).eval()
    result = EmbeddingExtractor(model)(np.zeros((2, 112, 112, 3), dtype=np.uint8))
    assert result.shape == (2, 512)
    assert result.dtype == np.float32 and np.isfinite(result).all()
    # The reference scratch initialization assumes training-mode BatchNorm.
    # Rescale only this fixture's synthetic weights for stable inference.
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, nn.Conv2d):
                module.weight.mul_(0.1)
    path = tmp_path / "backbone.pt"
    torch.save(dict(schema_version=1, precision={"dtype": "float32"}, config={"model": config}, backbone=model.state_dict()), path)
    return path


def test_backbone_checkpoint_and_embedding_artifact(partition, real_checkpoint, tmp_path):
    database, _ = partition
    model, config = load_backbone(real_checkpoint)
    assert config["input_color"] == "RGB" and not model.training
    directory = tmp_path / "embeddings"
    extract("glint360k", database, directory, real_checkpoint, split="fit", device="cpu", batch_size=1, threads=2, seed=42)
    store = EmbeddingStore(directory)
    assert isinstance(store.raw, np.memmap) and store.raw.shape == (2, 512)
    np.testing.assert_allclose(store.norms, np.linalg.norm(store.raw, axis=1))
    np.testing.assert_allclose(np.linalg.norm(store.unit(slice(None)), axis=1), 1, atol=1e-6)
    assert store.unit(0).shape == (512,)
    assert not (directory / "normalized.npy").exists()


@pytest.mark.parametrize("workers", [0, 1])
def test_training_exact_resume(partition, tmp_path, monkeypatch, workers):
    if workers:
        try:
            with Listener(family="AF_UNIX"):
                pass
        except PermissionError:
            pytest.skip("This environment blocks the Unix socket used for PyTorch tensor sharing")
    database, _ = partition
    path = Path(__file__).resolve().parents[1] / "configs" / "training.yaml"
    monkeypatch.setenv("FEG_GLINT_INDEX", str(database))
    monkeypatch.setenv("FEG_TRAIN_OUTPUT", str(tmp_path / "checkpoints"))
    config = load_config(path)
    config["runtime"].update(device="cpu", threads=2)
    config["training"].update(batch_size=2, log_every=1, checkpoint_every=10, milestones=[1])
    config["dataloader"] = {"num_workers": workers, "timeout": 15}
    assert config["dataset"]["index"] == str(database)

    # Exercise the real trainer and native classifier with a small backbone to
    # keep the continuous/resumed equality test fast.
    def tiny_model(_):
        return nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, 512), nn.BatchNorm1d(512))

    monkeypatch.setattr("face_embedding_geometry.training.engine.build_model", tiny_model)
    with Trainer(config) as trainer:
        checkpoint = trainer.run(max_steps=2)
        expected = trainer.train_step()
        assert expected["epoch_finished"]
        centers = trainer.partial_fc.centers.clone()
        parameters = {name: value.clone() for name, value in trainer.backbone.state_dict().items()}
    with Trainer(config, resume=checkpoint) as resumed:
        assert resumed.train_step() == expected
        torch.testing.assert_close(resumed.partial_fc.centers, centers, atol=0, rtol=0)
        for name, value in resumed.backbone.state_dict().items():
            torch.testing.assert_close(value, parameters[name], atol=0, rtol=0)


def _synthetic_images(tmp_path):
    rng = np.random.default_rng(6)
    folder = tmp_path / "lfw"
    encoded = {}
    for name in ("A", "B"):
        (folder / name).mkdir(parents=True)
        for index in (1, 2):
            pixels = rng.integers(0, 256, (112, 112, 3), dtype=np.uint8)
            assert cv2.imwrite(str(folder / name / f"{name}_{index:04}.png"), pixels)
            encoded[name, index] = cv2.imencode(".png", pixels)[1].tobytes()
    return folder, encoded


@pytest.mark.parametrize("benchmark", ["lfw-bin", "lfw-folder", "ijbc"])
def test_benchmark_workflow(benchmark, real_checkpoint, tmp_path):
    folder, encoded = _synthetic_images(tmp_path)
    pairs = None
    if benchmark == "lfw-folder":
        pairs = tmp_path / "pairs.txt"
        pairs.write_text("2 1\nA 1 2\nA 1 B 1\nB 1 2\nA 2 B 2\n")
        source = folder
    elif benchmark == "lfw-bin":
        source = tmp_path / "lfw.bin"
        order = [("A", 1), ("A", 2), ("A", 1), ("B", 1), ("B", 1), ("B", 2), ("A", 2), ("B", 2)]
        source.write_bytes(pickle.dumps(([encoded[key] for key in order], [True, False, True, False])))
    else:
        source = tmp_path
        meta = source / "IJBC" / "meta"
        loose = source / "IJBC" / "loose_crop"
        meta.mkdir(parents=True)
        loose.mkdir()
        names = ("a.png", "b.png", "c.png", "d.png")
        landmarks = " ".join(str(x) for x in LANDMARKS.reshape(-1))
        for name, value in zip(names, encoded.values(), strict=True):
            (loose / name).write_bytes(value)
        (meta / "ijbc_face_tid_mid.txt").write_text("a.png 10 1\nb.png 10 1\nc.png 11 2\nd.png 12 3\n")
        (meta / "ijbc_name_5pts_score.txt").write_text("".join(f"{name} {landmarks} 0.9\n" for name in names))
        (meta / "ijbc_template_pair_label.txt").write_text("10 11 1\n11 12 0\n")
        assert load_ijbc(source).p1.tolist() == [10, 11]
    directory, output = tmp_path / "embeddings", tmp_path / "results"
    extract(benchmark, source, directory, real_checkpoint, pairs=pairs, batch_size=2, threads=2, seed=42, device="cpu")
    metrics = evaluate(directory, source, output, pairs=pairs, folds=2)
    assert 0 <= metrics["eer"] <= 1
    assert 0 <= metrics["roc_auc"] <= 1
    assert not any(row["supported"] for row in metrics["operating_points"])
    assert metrics["genuine_pairs"] == (1 if benchmark == "ijbc" else 2)
    if benchmark == "lfw-folder":
        assert not metrics["cv_far_1e3_supported"]
        assert "cv_tar_at_far_1e3" not in metrics
    assert (output / "metrics.json").exists()


def test_score_ties_are_accepted_and_far_support_is_explicit():
    report, _ = score_report([1, 1, 0, 0], [0.8, 0.4, 0.8, 0.2], [0.01, 0.5], min_tail_count=1, threshold=0.8)
    assert not report["operating_points"][0]["supported"]
    assert report["operating_points"][1]["actual_far"] == 0.5
    assert report["external_threshold_accuracy"] == 0.5
