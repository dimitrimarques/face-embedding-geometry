"""Strictly load compatible 512-dimensional IResNet-50 backbones."""

from pathlib import Path

import torch

from .iresnet import IResNet50


def build_model(config):
    if config.get("name", "iresnet50") != "iresnet50" or config.get("input_color", "RGB") not in {"RGB", "BGR"}:
        raise ValueError("Expected IResNet-50 with an explicit RGB or BGR contract")
    if set(config) - {"name", "input_color", "embedding_size", "dropout"}:
        raise ValueError("Unsupported IResNet-50 option")
    return IResNet50(config.get("embedding_size", 512), config.get("dropout", 0.0)).float()


def read_checkpoint(path, *, mmap=True):
    if Path(path).suffix not in {".pt", ".pth"}:
        raise ValueError("Expected a trusted .pt or .pth checkpoint")
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=mmap)
    if state.get("schema_version") != 1 or state.get("precision", {}).get("dtype") != "float32":
        raise ValueError("Unsupported FP32 checkpoint")
    return state


def restore_backbone(model, state, config):
    original = state["config"]["model"]
    if original.get("input_color", "RGB") != config.get("input_color", "RGB") or original.get("name", "iresnet50") != "iresnet50":
        raise ValueError("Checkpoint does not match the backbone or color contract")
    if original.get("embedding_size", 512) != 512:
        raise ValueError("Expected a 512-dimensional checkpoint")
    model.load_state_dict(state["backbone"], strict=True)


def load_backbone(path, device="cpu"):
    state = read_checkpoint(path)
    config = state["config"]["model"]
    model = build_model(config)
    restore_backbone(model, state, config)
    return model.to(device).eval(), config
