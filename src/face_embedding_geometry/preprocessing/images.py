"""Deterministic 112x112 image decoding and normalization."""

from pathlib import Path
import cv2
import numpy as np
import torch


def preprocess_rgb(images: np.ndarray, model_color: str = "RGB") -> torch.Tensor:
    images = np.asarray(images)
    if images.dtype != np.uint8 or images.ndim != 4 or images.shape[1:] != (112, 112, 3):
        raise ValueError("Expected an NHWC uint8 RGB batch of prealigned 112x112 images")
    if model_color not in {"RGB", "BGR"}:
        raise ValueError("model_color must be RGB or BGR")
    if model_color == "BGR":
        # Official AdaFace pretrained backbones expect BGR. New weights default to RGB.
        images = images[..., ::-1]
    values = (images.astype(np.float32) - np.float32(127.5)) / np.float32(127.5)
    return torch.from_numpy(np.ascontiguousarray(values.transpose(0, 3, 1, 2)))


def read_rgb(path: str | Path, expected_size: int | None = None) -> np.ndarray:
    # This new baseline uses OpenCV decoding. JPEG rounding is not guaranteed
    # to match TensorFlow's decoder, even with the same RGB normalization.
    path = Path(path)
    if expected_size is not None and path.stat().st_size != expected_size:
        raise ValueError(f"Source image byte size changed: {path}")
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Cannot decode image: {path}")
    if image.shape != (112, 112, 3):
        raise ValueError(f"Image is not prealigned 112x112: {path}: {image.shape}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
