"""IResNet50 architecture, independently implemented from the official InsightFace reference.

Reference: https://github.com/deepinsight/insightface/blob/master/recognition/arcface_torch/backbones/iresnet.py
InsightFace source code is MIT licensed. No pretrained weights are bundled.
"""

import torch
from torch import nn

from ..utils.precision import require_fp32


class IBasicBlock(nn.Module):
    def __init__(self, input_channels: int, channels: int, stride: int = 1):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(input_channels, eps=1e-5)
        self.conv1 = nn.Conv2d(input_channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels, eps=1e-5)
        self.prelu = nn.PReLU(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, stride=stride, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(channels, eps=1e-5)
        self.downsample = None
        if input_channels != channels or stride != 1:
            self.downsample = nn.Sequential(
                nn.Conv2d(input_channels, channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(channels, eps=1e-5),
            )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        residual = images if self.downsample is None else self.downsample(images)
        features = self.prelu(self.bn2(self.conv1(self.bn1(images))))
        return self.bn3(self.conv2(features)) + residual


class IResNet50(nn.Module):
    """112x112 NCHW inputs; raw 512-dimensional features including their norm."""

    def __init__(self, embedding_size: int = 512, dropout: float = 0.0):
        super().__init__()
        if embedding_size != 512 or not 0 <= dropout < 1:
            raise ValueError("The initial baseline requires 512 features and valid dropout")
        self.conv1 = nn.Conv2d(3, 64, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64, eps=1e-5)
        self.prelu = nn.PReLU(64)
        current_channels = 64
        for stage, (channels, depth) in enumerate(zip((64, 128, 256, 512), (3, 4, 14, 3)), 1):
            blocks = [IBasicBlock(current_channels, channels, stride=2)]
            blocks.extend(IBasicBlock(channels, channels) for _ in range(depth - 1))
            setattr(self, f"layer{stage}", nn.Sequential(*blocks))
            current_channels = channels
        self.bn2 = nn.BatchNorm2d(512, eps=1e-5)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(512 * 7 * 7, embedding_size)
        self.features = nn.BatchNorm1d(embedding_size, eps=1e-5)
        self.features.weight.requires_grad_(False)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.normal_(module.weight, std=0.1)
            elif isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d)):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        # Export captures only tensor operations; eager execution enforces the contract.
        if not torch.compiler.is_compiling() and not torch.jit.is_tracing():
            require_fp32(images, allow_autocast=True)
            if images.ndim != 4 or images.shape[1:] != (3, 112, 112):
                raise ValueError("Expected NCHW RGB 112x112 inputs")
        features = self.prelu(self.bn1(self.conv1(images)))
        for stage in (self.layer1, self.layer2, self.layer3, self.layer4):
            features = stage(features)
        return self.features(self.fc(self.dropout(self.bn2(features).flatten(1))))
