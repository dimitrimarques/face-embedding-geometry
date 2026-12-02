"""FP32 margin heads for sampled PartialFC logits.

AdaFace reference: https://github.com/mk-minchul/AdaFace/blob/master/head.py
Copyright (c) 2022 Minchul Kim. See NOTICES/AdaFace.txt.
The epsilon and EMA rate are explicit recipe parameters, not hidden defaults.
"""

import math

import torch
from torch import nn

from ..utils.precision import require_fp32


class AdaFace(nn.Module):
    """Apply adaptive margins to sampled cosine logits; centers live in PartialFC."""

    def __init__(
        self, margin: float = 0.4, margin_alpha: float = 0.333, mean_std_alpha: float = 0.05, scale: float = 64.0, epsilon: float = 1e-3
    ):
        super().__init__()
        if any(not math.isfinite(value) for value in (margin, margin_alpha, mean_std_alpha, scale, epsilon)):
            raise ValueError("AdaFace settings must be finite")
        if not 0 <= margin < math.pi or margin_alpha < 0 or not 0 < mean_std_alpha <= 1:
            raise ValueError("Invalid AdaFace margin or EMA configuration")
        if scale <= 0 or not 0 < epsilon < 0.1:
            raise ValueError("Invalid AdaFace scale or epsilon")
        self.margin, self.margin_alpha = margin, margin_alpha
        self.mean_std_alpha, self.scale, self.epsilon = mean_std_alpha, scale, epsilon
        self.register_buffer("batch_mean", torch.tensor(20.0, dtype=torch.float32))
        self.register_buffer("batch_std", torch.tensor(100.0, dtype=torch.float32))

    @torch.amp.custom_fwd(device_type="cuda", cast_inputs=torch.float32)
    def forward(self, cosine: torch.Tensor, labels: torch.Tensor, norms: torch.Tensor) -> torch.Tensor:
        require_fp32(cosine, norms)
        if labels.dtype != torch.int64 or labels.shape != (len(cosine),):
            raise ValueError("AdaFace requires one int64 label per embedding")
        if cosine.ndim != 2 or not len(labels) or labels.min() < 0 or labels.max() >= cosine.shape[1]:
            raise ValueError("Invalid AdaFace class logits or labels")
        if not torch.isfinite(cosine).all() or not torch.isfinite(norms).all() or torch.any(norms <= 0):
            raise ValueError("AdaFace requires finite cosines and positive finite norms")
        if self.training and len(cosine) < 2:
            raise ValueError("AdaFace sample standard deviation requires batch size >= 2")
        safe_norms = norms.detach().reshape(-1).clamp(0.001, 100.0)
        if len(safe_norms) != len(cosine):
            raise ValueError("Feature norms and logits must be aligned")
        if self.training:
            with torch.no_grad():
                self.batch_mean.lerp_(safe_norms.mean(), self.mean_std_alpha)
                self.batch_std.lerp_(safe_norms.std(correction=1), self.mean_std_alpha)
        quality = ((safe_norms - self.batch_mean) / (self.batch_std + self.epsilon) * self.margin_alpha).clamp(-1, 1)
        cosine = cosine.clamp(-1 + self.epsilon, 1 - self.epsilon)
        rows = torch.arange(len(labels), device=cosine.device)
        angle = (cosine[rows, labels].acos() - self.margin * quality).clamp(self.epsilon, math.pi - self.epsilon)
        target = angle.cos() - self.margin * (1 + quality)
        logits = cosine.clone()
        logits[rows, labels] = target
        return logits * self.scale
