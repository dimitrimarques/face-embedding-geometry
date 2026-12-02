"""Native sampled classifiers from the single-device reference."""

import math
from dataclasses import asdict, dataclass
import torch
from torch.nn import functional as F
from ..utils.precision import require_fp32


@dataclass(frozen=True)
class PartialFCConfig:
    sample_rate: float = 0.1
    min_sampled_classes: int = 20000
    max_sampled_classes: int = 40000
    momentum: float = 0.9
    weight_decay: float = 5e-4
    lr_multiplier: float = 1.0
    init_stddev: float = 0.01
    seed: int = 42
    optimizer: str = "sgd"
    beta1: float = 0.9
    beta2: float = 0.999
    epsilon: float = 1e-7
    implementation: str = "cpu"

    def __post_init__(self):
        if any(
            not math.isfinite(value)
            for value in (
                self.sample_rate,
                self.momentum,
                self.weight_decay,
                self.lr_multiplier,
                self.init_stddev,
                self.beta1,
                self.beta2,
                self.epsilon,
            )
        ):
            raise ValueError("PartialFC settings must be finite")
        if not 0 < self.sample_rate <= 1:
            raise ValueError("sample_rate must be in (0, 1]")
        if not 1 <= self.min_sampled_classes <= self.max_sampled_classes:
            raise ValueError("Invalid sampled-class bounds")
        if not 0 <= self.momentum < 1 or self.weight_decay < 0 or self.lr_multiplier <= 0:
            raise ValueError("Invalid sparse SGD parameters")
        if self.init_stddev <= 0:
            raise ValueError("init_stddev must be positive")
        if self.optimizer not in {"sgd", "adamw"}:
            raise ValueError("Only SGD and AdamW center optimizers are supported")
        if self.implementation not in {"cpu", "native_cuda"}:
            raise ValueError("Unknown PartialFC implementation")
        if self.implementation == "native_cuda" and self.optimizer != "sgd":
            raise ValueError("Native CUDA PartialFC currently requires sampled-row SGD")
        if not 0 <= self.beta1 < 1 or not 0 <= self.beta2 < 1 or self.epsilon <= 0:
            raise ValueError("Invalid center AdamW parameters")

    def sampled_class_count(self, num_classes: int) -> int:
        return min(num_classes, max(self.min_sampled_classes, min(math.ceil(num_classes * self.sample_rate), self.max_sampled_classes)))


class PartialFC:
    """Sample deterministic rows with CPU or CUDA storage; preserve sparse SGD."""

    def __init__(
        self,
        num_classes: int,
        embedding_size: int,
        config: PartialFCConfig,
        *,
        learning_rate: float = 0.001,
        device: str | torch.device = "cpu",
    ):
        if num_classes < 2 or embedding_size < 1:
            raise ValueError("PartialFC requires at least two classes and positive feature size")
        if not math.isfinite(learning_rate) or learning_rate < 0:
            raise ValueError("Invalid initial center learning rate")
        storage_device = torch.device(device) if config.implementation == "native_cuda" else torch.device("cpu")
        if config.implementation == "native_cuda" and storage_device.type != "cuda":
            raise ValueError("Native CUDA PartialFC requires a CUDA training device")
        self.config = config
        self.num_classes, self.embedding_size = num_classes, embedding_size
        self.num_sample = config.sampled_class_count(num_classes)
        generator = torch.Generator(device="cpu").manual_seed(config.seed)
        self.centers = torch.empty(num_classes, embedding_size, dtype=torch.float32, device="cpu")
        for start in range(0, num_classes, 16384):
            self.centers[start : start + 16384].normal_(std=config.init_stddev, generator=generator)
        self.momentum = torch.zeros_like(self.centers) if config.optimizer == "sgd" else None
        if storage_device.type == "cuda":
            # Initialize with the same CPU generator so class weights and RNG do not change.
            self.centers = self.centers.to(storage_device)
            self.momentum = self.momentum.to(storage_device)
        self.optimizer = None
        if config.optimizer == "adamw":
            # Dense gradients match indexed nn.Parameter gradients in official PFC.
            # Disable foreach/fused to bound CPU optimizer temporary allocations.
            self.optimizer = torch.optim.AdamW(
                [self.centers],
                lr=learning_rate * config.lr_multiplier,
                betas=(config.beta1, config.beta2),
                eps=config.epsilon,
                weight_decay=config.weight_decay,
                foreach=False,
                fused=False,
            )
        self.active_centers = self.sampled_ids = None

    def sample(self, labels: torch.Tensor, global_step: int) -> tuple[torch.Tensor, torch.Tensor]:
        if labels.dtype != torch.int64 or labels.ndim != 1 or global_step < 0:
            raise ValueError("PartialFC requires int64 labels and a nonnegative step")
        labels = labels.detach().to(device="cpu", dtype=torch.int64).reshape(-1)
        if not len(labels) or labels.min() < 0 or labels.max() >= self.num_classes:
            raise ValueError("Labels are outside the manifest class mapping")
        positives = labels.unique(sorted=True)
        mask = torch.ones(self.num_classes, dtype=torch.bool)
        mask[positives] = False
        negatives = torch.arange(self.num_classes)[mask]
        needed = max(0, self.num_sample - len(positives))
        generator = torch.Generator().manual_seed((self.config.seed + global_step * 1000003) % (2**63 - 1))
        order = torch.randperm(len(negatives), generator=generator)
        selected = negatives[order[:needed]]
        ids = torch.cat((positives, selected)).sort().values
        return ids, torch.searchsorted(ids, labels)

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor, global_step: int):
        require_fp32(embeddings)
        if self.active_centers is not None:
            raise RuntimeError("Previous sampled centers must be updated before another forward")
        ids, local_labels = self.sample(labels, global_step)
        active = self.centers.index_select(0, ids.to(self.centers.device)).to(embeddings.device).detach().requires_grad_(True)
        self.active_centers, self.sampled_ids = active, ids
        cosine = F.linear(F.normalize(embeddings, dim=1), F.normalize(active, dim=1))
        norms = embeddings.norm(p=2, dim=1)
        return cosine, local_labels.to(embeddings.device), norms

    @torch.no_grad()
    def step(self, learning_rate: float):
        active, ids = self.active_centers, self.sampled_ids
        if active is None or active.grad is None:
            raise RuntimeError("PartialFC step requires a completed backward")
        ids = ids.to(self.centers.device)
        gradient = active.grad.detach().to(self.centers.device)
        require_fp32(gradient)
        if not torch.isfinite(gradient).all() or not math.isfinite(learning_rate) or learning_rate < 0:
            raise FloatingPointError("Non-finite center gradient or invalid learning rate")
        if self.optimizer is not None:
            self.optimizer.param_groups[0]["lr"] = learning_rate * self.config.lr_multiplier
            if self.centers.grad is None:
                self.centers.grad = torch.zeros_like(self.centers)
            else:
                self.optimizer.zero_grad(set_to_none=False)
            self.centers.grad.index_copy_(0, ids, gradient)
            self.optimizer.step()
            state = self.optimizer.state[self.centers]
            if any(not torch.isfinite(value).all() for value in (self.centers, state["exp_avg"], state["exp_avg_sq"])):
                raise FloatingPointError("Non-finite AdamW center update")
        else:
            centers = active.detach().to(self.centers.device)
            velocity = self.momentum[ids] * self.config.momentum + gradient
            velocity.add_(centers, alpha=self.config.weight_decay)
            updated = centers - learning_rate * self.config.lr_multiplier * velocity
            if not torch.isfinite(updated).all():
                raise FloatingPointError("Non-finite center update")
            self.momentum.index_copy_(0, ids, velocity)
            self.centers.index_copy_(0, ids, updated)
        self.active_centers = self.sampled_ids = None

    def state_dict(self) -> dict:
        if self.active_centers is not None:
            raise RuntimeError("Save checkpoints only after the center update")
        saved = dict(centers=self.centers.detach().cpu(), config=asdict(self.config))
        if self.optimizer is not None:
            saved["optimizer"] = self.optimizer.state_dict()
        else:
            saved["momentum"] = self.momentum.detach().cpu()
        return saved

    def load_state_dict(self, saved: dict):
        if saved.get("hard_negatives"):
            raise ValueError("Hard-negative checkpoint is outside the native baseline")
        # Legacy SGD configurations predate the explicit optimizer fields.
        if PartialFCConfig(**saved["config"]) != self.config:
            raise ValueError("PartialFC configuration changed across resume")
        for name in (("centers",) if self.optimizer is not None else ("centers", "momentum")):
            values = saved[name]
            require_fp32(values)
            if values.shape != self.centers.shape or values.device.type != "cpu":
                raise ValueError("Invalid CPU center store in checkpoint")
            if not torch.isfinite(values).all():
                raise ValueError("Non-finite CPU center state")
            getattr(self, name).copy_(values)
        if self.optimizer is not None:
            self.optimizer.load_state_dict(saved["optimizer"])
            state = self.optimizer.state.get(self.centers, {})
            if state:
                for name in ("exp_avg", "exp_avg_sq"):
                    values = state[name]
                    require_fp32(values)
                    if values.shape != self.centers.shape or values.device.type != "cpu" or not torch.isfinite(values).all():
                        raise ValueError("Invalid CPU AdamW center state")
                step = state["step"]
                if step.ndim != 0 or not torch.isfinite(step) or step < 0 or step != step.floor():
                    raise ValueError("Invalid AdamW center step")
            self.centers.grad = None
