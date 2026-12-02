"""FP32 parameter storage with selective CUDA autocast and no TF32."""

import random
from collections.abc import Iterable

import numpy as np
import torch


def configure_fp32(seed: int = 42, threads: int = 8) -> dict:
    if threads < 1:
        raise ValueError("threads must be positive")
    torch.set_num_threads(threads)
    torch.set_default_dtype(torch.float32)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # torch.export in 2.14 reads legacy cuDNN bookkeeping even when the current
    # API reports IEEE. Synchronize that bookkeeping to False before applying
    # current settings; otherwise capture fails inside cudnn.set_flags().
    # https://github.com/pytorch/pytorch/issues/179445
    torch.backends.cudnn.allow_tf32 = False
    if hasattr(torch.backends.cuda.matmul, "fp32_precision"):
        torch.backends.fp32_precision = "ieee"
        torch.backends.cuda.matmul.fp32_precision = "ieee"
        torch.backends.cudnn.fp32_precision = "ieee"
        torch.backends.cudnn.conv.fp32_precision = "ieee"
        torch.backends.cudnn.rnn.fp32_precision = "ieee"
        if hasattr(torch.backends.mkldnn, "fp32_precision"):
            torch.backends.mkldnn.fp32_precision = "ieee"
        for operator in ("matmul", "conv", "rnn"):
            backend = getattr(torch.backends.mkldnn, operator, None)
            if backend is not None and hasattr(backend, "fp32_precision"):
                backend.fp32_precision = "ieee"
    else:
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = False
    torch.use_deterministic_algorithms(True)
    return precision_policy()


def precision_policy() -> dict:
    current = hasattr(torch.backends.cuda.matmul, "fp32_precision")
    if torch.get_default_dtype() != torch.float32:
        raise RuntimeError("Default floating-point dtype changed from FP32")
    policy = dict(
        dtype="float32",
        autocast=False,
        grad_scaler=False,
        torch_version=str(torch.__version__),
        deterministic=torch.are_deterministic_algorithms_enabled(),
        cudnn=dict(benchmark=torch.backends.cudnn.benchmark, deterministic=torch.backends.cudnn.deterministic),
    )
    if current:
        policy.update(
            matmul=torch.backends.cuda.matmul.fp32_precision,
            convolution=torch.backends.cudnn.conv.fp32_precision,
            rnn=torch.backends.cudnn.rnn.fp32_precision,
        )
        if any(policy[key] != "ieee" for key in ("matmul", "convolution", "rnn")):
            raise RuntimeError("The effective FP32 policy permits reduced precision")
        policy["mkldnn"] = {}
        for operator in ("matmul", "conv", "rnn"):
            backend = getattr(torch.backends.mkldnn, operator, None)
            if backend is not None and hasattr(backend, "fp32_precision"):
                effective = backend.fp32_precision
                policy["mkldnn"][operator] = effective
                if effective != "ieee":
                    raise RuntimeError("MKLDNN computation is not full FP32")
    else:
        policy.update(matmul="ieee", convolution="ieee", rnn="ieee")
        if torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32:
            raise RuntimeError("TF32 is enabled")
    return policy


def requested_precision(runtime: dict) -> str:
    """Resolve recipe syntax without probing or initializing a CUDA device."""
    precision = runtime.get("precision", "fp32")
    if not isinstance(precision, str) or precision not in {"fp32", "fp16", "bf16", "auto"}:
        raise ValueError("runtime.precision must be fp32, fp16, bf16 or auto")
    mixed = runtime.get("mixed_precision")
    if mixed is None:
        return precision
    if not isinstance(mixed, dict) or set(mixed) - {"enabled", "dtype"}:
        raise ValueError("runtime.mixed_precision accepts only enabled and dtype")
    dtype = mixed.get("dtype", "auto")
    if type(mixed.get("enabled")) is not bool or not isinstance(dtype, str) or dtype not in {"auto", "fp16", "bf16", "fp32"}:
        raise ValueError("mixed_precision requires a boolean enabled and dtype auto, fp16, bf16 or fp32")
    if precision != "fp32":
        raise ValueError("Use either runtime.precision or runtime.mixed_precision to select AMP")
    return mixed.get("dtype", "auto") if mixed["enabled"] else "fp32"


def backend_options(runtime: dict) -> dict:
    """Resolve backend flags without weakening the default global determinism.

    cuDNN's deterministic flag can add a restriction, but false never overrides
    runtime.deterministic. Disabling global determinism requires explicit opt-in.
    """
    deterministic = runtime.get("deterministic", True)
    cudnn = runtime.get("cudnn", {})
    if type(deterministic) is not bool:
        raise ValueError("runtime.deterministic must be boolean")
    if not isinstance(cudnn, dict) or set(cudnn) - {"benchmark", "deterministic"}:
        raise ValueError("runtime.cudnn accepts only benchmark and deterministic")
    options = dict(benchmark=cudnn.get("benchmark", False), deterministic=cudnn.get("deterministic", False))
    if any(type(value) is not bool for value in options.values()):
        raise ValueError("runtime.cudnn flags must be boolean")
    return dict(deterministic=deterministic, cudnn=options)


def configure_training_precision(runtime: dict, device: torch.device) -> dict:
    """Configure explicit backend policy, selective AMP and IEEE FP32 math."""
    options = backend_options(runtime)
    policy = configure_fp32(runtime["seed"], runtime["threads"])
    torch.use_deterministic_algorithms(options["deterministic"])
    torch.backends.cudnn.benchmark = options["cudnn"]["benchmark"]
    torch.backends.cudnn.deterministic = options["cudnn"]["deterministic"]
    policy.update(options)
    mode = requested_precision(runtime)
    if mode == "fp32":
        return policy
    if device.type != "cuda" or not torch.cuda.is_available():
        raise ValueError("Mixed precision training requires an accessible CUDA device; select fp32 for CPU")
    with torch.cuda.device(device):
        bf16_supported = torch.cuda.is_bf16_supported(including_emulation=False)
    if mode == "auto":
        mode = "bf16" if bf16_supported else "fp16"
    if mode == "bf16" and not bf16_supported:
        raise ValueError("BF16 requires native GPU support; select fp16 or auto")
    policy.update(autocast=True, autocast_dtype=mode, grad_scaler=mode == "fp16")
    return policy


def backbone_autocast(policy: dict, device: torch.device):
    dtype = torch.bfloat16 if policy.get("autocast_dtype") == "bf16" else torch.float16
    return torch.autocast(device_type=device.type, dtype=dtype, enabled=policy["autocast"])


def require_fp32(*tensors: torch.Tensor, allow_autocast: bool = False) -> None:
    if any(tensor.dtype != torch.float32 for tensor in tensors):
        raise TypeError("This baseline requires float32 tensors")
    if not allow_autocast and (torch.is_autocast_enabled("cpu") or torch.is_autocast_enabled("cuda")):
        raise RuntimeError("Autocast is incompatible with the FP32 baseline")


@torch.no_grad()
def tensors_are_finite(tensors: Iterable[torch.Tensor]) -> bool:
    """Check a device/dtype group with one host synchronization, without overflow.

    Infinity norms preserve the isfinite decision even for very large finite
    values. Unlike a sum or L2 norm, this reduction cannot overflow on them.
    """
    groups = {}
    for tensor in tensors:
        if tensor.numel():
            groups.setdefault((tensor.device, tensor.dtype), []).append(tensor.detach())
    for group in groups.values():
        maxima = torch._foreach_norm(group, ord=float("inf"))
        if not torch.isfinite(torch.stack(maxima)).all():
            return False
    return True
