"""Frozen FP32 backbone inference."""

import numpy as np
import torch
from ..preprocessing.images import preprocess_rgb
from ..utils.precision import require_fp32


def feature_norms(features: np.ndarray) -> np.ndarray:
    if features.ndim != 2 or not np.isfinite(features).all():
        raise ValueError("Finite FP32 embedding rows are required")
    norms = np.linalg.norm(features, axis=1)
    if np.any(norms == 0) or not np.isfinite(norms).all():
        raise ValueError("Zero or invalid embedding norms")
    return norms


def normalize_fp32(features: np.ndarray) -> np.ndarray:
    features = np.asarray(features, dtype=np.float32)
    return features / feature_norms(features)[:, None]


class EmbeddingExtractor:
    """Accept RGB uint8 NHWC; return raw FP32 embeddings for IJB norm weighting."""

    image_size = (112, 112)

    def __init__(self, model, device: str | torch.device = "cpu", model_color: str = "RGB"):
        self.model, self.device, self.model_color = model, torch.device(device), model_color

    @torch.inference_mode()
    def __call__(self, images: np.ndarray) -> np.ndarray:
        return self.preprocessed(preprocess_rgb(images, self.model_color))

    @torch.inference_mode()
    def preprocessed(self, inputs: torch.Tensor) -> np.ndarray:
        """Extract from explicit FP32 NCHW inputs, including resized folder protocols."""
        require_fp32(inputs)
        if inputs.ndim != 4 or inputs.shape[1:] != (3, 112, 112) or not torch.isfinite(inputs).all():
            raise ValueError("Expected finite FP32 NCHW 112x112 inputs")
        previous_mode = self.model.training
        self.model.eval()
        try:
            inputs = inputs.to(self.device)
            outputs = self.model(inputs)
            require_fp32(outputs)
            if outputs.shape != (len(inputs), 512) or not torch.isfinite(outputs).all():
                raise ValueError("Invalid backbone embedding shape or values")
            return outputs.cpu().numpy()
        finally:
            self.model.train(previous_mode)
