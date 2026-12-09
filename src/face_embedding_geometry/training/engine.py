"""Single-device IResNet-50, AdaFace and native Partial FC training."""

import json
import math
import os
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

from ..datasets.glint import PathDataset
from ..datasets.path_manifest import file_sha256
from ..losses.adaface import AdaFace
from ..losses.partial_fc import PartialFC, PartialFCConfig
from ..models.checkpoints import build_model, read_checkpoint, restore_backbone
from ..utils.checkpoint import prune_step_checkpoints, restore_rng, rng_state, save_checkpoint
from ..utils.precision import backbone_autocast, configure_training_precision, tensors_are_finite
from .loader import TrainingBatchLoader, loader_options
from .stream import WeightedSourceStream


def validate_config(config):
    allowed = {"model", "head", "dataset", "augmentation", "partial_fc", "training", "runtime", "dataloader", "evaluation"}
    if set(config) - allowed:
        raise ValueError("Unsupported training configuration section")
    run, dataset, training = (config[key] for key in ("runtime", "dataset", "training"))
    if dataset.get("name") != "glint360k" or not dataset.get("index"):
        raise ValueError("A Glint360K partition index is required")
    for value in (dataset["index"], dataset.get("source_root"), training.get("output_dir")):
        if value is not None and "${" in value:
            raise ValueError("Resolve all training path environment variables before running")
    if not training.get("output_dir"):
        raise ValueError("A private training output directory is required")
    if set(config["augmentation"]) != {"flip_probability"}:
        raise ValueError("Only the reference flip-only augmentation is supported")
    evaluation = config.get("evaluation")
    if evaluation is not None:
        validate_evaluation(evaluation)
    device = torch.device(run["device"])
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("Expected CPU or one CUDA device")
    for key in ("batch_size", "epochs", "checkpoint_every", "log_every"):
        if type(training[key]) is not int or training[key] < (2 if key == "batch_size" else 1):
            raise ValueError(f"Invalid training.{key}")
    for key in ("steps_per_epoch", "checkpoint_keep_last"):
        if key in training and (type(training[key]) is not int or training[key] < 1):
            raise ValueError(f"Invalid training.{key}")
    for key in ("learning_rate", "weight_decay", "momentum", "gamma", "center_learning_rate", "gradient_clip_norm"):
        if key in training and (not math.isfinite(training[key]) or training[key] < 0):
            raise ValueError(f"Invalid training.{key}")
    if not 0 <= config["augmentation"]["flip_probability"] <= 1:
        raise ValueError("Flip probability must be in [0, 1]")
    if training.get("optimizer", {}).get("name", "sgd") not in {"sgd", "adamw"}:
        raise ValueError("Expected SGD or AdamW")
    if training.get("schedule", "multistep") not in {"multistep", "polynomial"}:
        raise ValueError("Expected a multistep or polynomial schedule")
    warmup = training.get("warmup_epochs", 0)
    if type(warmup) is not int or not 0 <= warmup < training["epochs"] or (warmup and training.get("schedule") != "polynomial"):
        raise ValueError("Warmup requires a polynomial schedule and must precede its horizon")
    PartialFCConfig(**config["partial_fc"])
    loader_options(config.get("dataloader"), device)
    return device


def validate_evaluation(evaluation):
    if not isinstance(evaluation, dict):
        raise ValueError("Expected evaluation settings")
    options = {"batch_size", "benchmarks"}
    if evaluation.get("glint360k") is True:
        options.update(("glint360k", "seed"))
        seed = evaluation.get("seed", 42)
        if type(seed) is not int or seed < 0:
            raise ValueError("Glint360K evaluation seed must be a nonnegative integer")
    elif evaluation.get("validation_bin"):
        options.update(("validation_bin", "flip", "folds"))
    elif evaluation and "benchmarks" not in evaluation:
        raise ValueError("Specify Glint360K, a validation BIN or standard benchmarks for epoch evaluation")
    if set(evaluation) - options:
        raise ValueError("Unsupported epoch evaluation settings")
    batch_size = evaluation.get("batch_size", 64)
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("Evaluation batch_size must be a positive integer")
    if "benchmarks" in evaluation:
        sources = evaluation["benchmarks"]
        if not isinstance(sources, dict) or not sources or set(sources) - {"lfw", "cfp_fp", "agedb_30"}:
            raise ValueError("Expected evaluation.benchmarks paths keyed by lfw, cfp_fp or agedb_30")
        for name, source in sources.items():
            if not isinstance(source, str) or not source or "${" in source or not Path(source).is_file():
                raise ValueError(f"evaluation.benchmarks.{name} must point to a readable local BIN: {source}")


class Trainer:
    def __init__(self, config, *, resume=None, initialize_from=None):
        if resume is not None and initialize_from is not None:
            raise ValueError("Initialization and full-state resume are mutually exclusive")
        self.device = validate_config(config)
        self.config = config
        run, dataset, training = (config[key] for key in ("runtime", "dataset", "training"))
        self.training = training
        self.output = Path(training["output_dir"]).resolve()
        if resume is None and self.output.exists() and any(self.output.iterdir()):
            raise FileExistsError("Choose a fresh output directory for a new run")
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requires an accessible GPU and driver")
        self.precision = configure_training_precision(run, self.device)
        self.dataset = PathDataset(
            dataset["index"],
            run["seed"],
            config["augmentation"]["flip_probability"],
            config["model"].get("input_color", "RGB"),
            source_root=dataset.get("source_root"),
        )
        try:
            self._initialize(dataset, run, training, resume, initialize_from)
        except Exception:
            if hasattr(self, "loader"):
                self.loader.close()
            self.dataset.close()
            raise

    def _initialize(self, dataset, run, training, resume, initialize_from):
        info = self.dataset.metadata["partitions"]["train"]
        self.dataset_identity = dict(partition=info, source_root=str(self.dataset.root), index_sha256=file_sha256(self.dataset.path))
        self.batch_size = training["batch_size"]
        full_steps = info["num_samples"] // self.batch_size
        self.steps_per_epoch = min(training.get("steps_per_epoch", full_steps), full_steps)
        if not self.steps_per_epoch:
            raise ValueError("The training partition has no complete batch")
        source = dict(name=info["source"], exposure_weight=1.0, sample_id_offset=0, num_images=info["num_samples"])
        self.stream = WeightedSourceStream(
            [source], run["seed"], dataset.get("shuffle_buffer", 100000), sampling=dataset.get("sampling", "weighted_buffer_shuffle")
        )
        self.loader = TrainingBatchLoader(
            self.dataset, self.stream, self.batch_size, self.config.get("dataloader"), self.device, run["seed"]
        )
        self.backbone = build_model(self.config["model"]).to(self.device)
        self.head = AdaFace(**self.config["head"]).to(self.device)
        self.partial_fc = PartialFC(
            info["num_identities"],
            512,
            PartialFCConfig(**self.config["partial_fc"]),
            learning_rate=training.get("center_learning_rate", training["learning_rate"]),
            device=self.device,
        )
        optimizer = training.get("optimizer", {})
        common = dict(lr=training["learning_rate"], weight_decay=training["weight_decay"])
        if optimizer.get("name") == "adamw":
            self.optimizer = torch.optim.AdamW(
                self.backbone.parameters(),
                **common,
                betas=(optimizer.get("beta1", 0.9), optimizer.get("beta2", 0.999)),
                eps=optimizer.get("epsilon", 1e-7),
            )
        else:
            self.optimizer = torch.optim.SGD(self.backbone.parameters(), **common, momentum=training["momentum"])
        self.polynomial = training.get("schedule") == "polynomial"
        if self.polynomial:
            total = training["epochs"] * self.steps_per_epoch
            warmup = training.get("warmup_epochs", 0) * self.steps_per_epoch

            def factor(step):
                if warmup and step < warmup:
                    return (step + 1) / warmup
                return max(0.0, (total - step) / max(1, total - warmup))

            self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, factor)
        else:
            self.scheduler = torch.optim.lr_scheduler.MultiStepLR(self.optimizer, training["milestones"], gamma=training["gamma"])
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.precision["grad_scaler"])
        self.epoch = self.batch_in_epoch = self.global_step = 0
        if resume is not None:
            self.restore(resume)
        elif initialize_from is not None:
            restore_backbone(self.backbone, read_checkpoint(initialize_from), self.config["model"])

    def __enter__(self):
        return self

    def __exit__(self, *_):
        try:
            self.loader.close()
        finally:
            self.dataset.close()

    def train_step(self):
        if self.epoch >= self.training["epochs"]:
            raise RuntimeError("Training horizon is complete")
        self.backbone.train()
        self.head.train()
        batch = self.loader.next(self.steps_per_epoch - self.batch_in_epoch)
        images = batch.images.to(self.device, non_blocking=self.loader.options["pin_memory"])
        self.optimizer.zero_grad(set_to_none=True)
        with backbone_autocast(self.precision, self.device):
            features = self.backbone(images)
        features = features.float()
        with torch.autocast(device_type=self.device.type, enabled=False):
            cosine, labels, norms = self.partial_fc.forward(features, batch.labels, self.global_step)
            logits = self.head(cosine, labels, norms)
            loss = F.cross_entropy(logits, labels)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite training loss")
        self.scaler.scale(loss).backward()
        self.scaler.unscale_(self.optimizer)
        parameters = [parameter for parameter in self.backbone.parameters() if parameter.requires_grad]
        center_gradient = self.partial_fc.active_centers.grad
        if center_gradient is None or any(parameter.grad is None for parameter in parameters):
            raise FloatingPointError("Missing training gradient")
        if self.scaler.is_enabled():
            center_gradient.mul_(1.0 / self.scaler.get_scale())
        skipped = not (tensors_are_finite(parameter.grad for parameter in parameters) and bool(torch.isfinite(center_gradient).all()))
        learning_rate = self.optimizer.param_groups[0]["lr"]
        center_lr = self.training.get("center_learning_rate", learning_rate)
        if skipped:
            if not self.scaler.is_enabled():
                raise FloatingPointError("Non-finite training gradients")
            scaler_state = self.scaler.state_dict()
            scaler_state["scale"] *= scaler_state["backoff_factor"]
            scaler_state["_growth_tracker"] = 0
            self.scaler.update(new_scale=scaler_state["scale"])
            self.scaler.load_state_dict(scaler_state)
            self.partial_fc.active_centers = self.partial_fc.sampled_ids = None
            self.optimizer.zero_grad(set_to_none=True)
        else:
            if "gradient_clip_norm" in self.training:
                torch.nn.utils.clip_grad_norm_(parameters, self.training["gradient_clip_norm"], error_if_nonfinite=True)
            self.partial_fc.step(center_lr)
            self.scaler.step(self.optimizer)
            self.scaler.update()
        if not tensors_are_finite(self.backbone.parameters()):
            raise FloatingPointError("Non-finite backbone update")
        if self.polynomial and not skipped:
            self.scheduler.step()
        self.global_step += 1
        self.batch_in_epoch += 1
        epoch_finished = self.batch_in_epoch == self.steps_per_epoch
        if epoch_finished:
            self.epoch += 1
            self.batch_in_epoch = 0
            if not self.polynomial:
                self.scheduler.step()
        return dict(
            global_step=self.global_step,
            epoch=self.epoch,
            epoch_finished=epoch_finished,
            loss=float(loss.detach()),
            accuracy=float((cosine.detach().argmax(dim=1) == labels).float().mean()),
            learning_rate=learning_rate,
            center_learning_rate=center_lr,
            feature_norm_mean=float(norms.detach().mean()),
            sampled_classes=logits.shape[1],
            optimizer_step_skipped=skipped,
        )

    def state_dict(self):
        return dict(
            schema_version=1,
            project="face-embedding-geometry",
            config=self.config,
            precision=self.precision,
            dataset_identity=self.dataset_identity,
            backbone=self.backbone.state_dict(),
            head=self.head.state_dict(),
            partial_fc=self.partial_fc.state_dict(),
            optimizer=self.optimizer.state_dict(),
            scheduler=self.scheduler.state_dict(),
            scaler=self.scaler.state_dict(),
            epoch=self.epoch,
            batch_in_epoch=self.batch_in_epoch,
            global_step=self.global_step,
            steps_per_epoch=self.steps_per_epoch,
            stream=self.stream.state_dict(),
            rng=rng_state(),
            augmentation_rng=self.dataset.rng.getstate(),
        )

    def restore(self, path):
        saved = read_checkpoint(path, mmap=False)
        if saved.get("project") != "face-embedding-geometry":
            raise ValueError("Only standalone checkpoints support full resume; use backbone initialization for legacy weights")
        for key in ("model", "head", "dataset", "augmentation", "partial_fc", "runtime", "dataloader"):
            if saved["config"].get(key) != self.config.get(key):
                raise ValueError(f"Configuration changed across resume: {key}")
        ignored = {"output_dir", "log_every", "checkpoint_every", "checkpoint_keep_last"}
        saved_training = {key: value for key, value in saved["config"]["training"].items() if key not in ignored}
        if saved_training != {key: value for key, value in self.training.items() if key not in ignored}:
            raise ValueError("Training settings changed across resume")
        if saved["dataset_identity"] != self.dataset_identity or saved["steps_per_epoch"] != self.steps_per_epoch:
            raise ValueError("Training partition or epoch length changed across resume")
        if saved["precision"] != self.precision:
            raise ValueError("Precision contract changed across resume")
        self.epoch, self.batch_in_epoch, self.global_step = (saved[key] for key in ("epoch", "batch_in_epoch", "global_step"))
        if (
            not 0 <= self.batch_in_epoch < self.steps_per_epoch
            or self.global_step != self.epoch * self.steps_per_epoch + self.batch_in_epoch
        ):
            raise ValueError("Invalid checkpoint position")
        restore_backbone(self.backbone, saved, self.config["model"])
        self.head.load_state_dict(saved["head"])
        self.partial_fc.load_state_dict(saved["partial_fc"])
        self.optimizer.load_state_dict(saved["optimizer"])
        self.scheduler.load_state_dict(saved["scheduler"])
        self.scaler.load_state_dict(saved["scaler"])
        self.stream.load_state_dict(saved["stream"])
        self.dataset.rng.setstate(saved["augmentation_rng"])
        restore_rng(saved["rng"])

    def save(self):
        path = self.output / f"e{self.epoch:04d}_b{self.batch_in_epoch:07d}_s{self.global_step:010d}.pt"
        save_checkpoint(path, self.state_dict())
        if "checkpoint_keep_last" in self.training:
            prune_step_checkpoints(self.output, self.training["checkpoint_keep_last"], self.steps_per_epoch, self.global_step)
        return path

    def run(self, max_steps=None, *, show_progress=None):
        if max_steps is not None and max_steps < 1:
            raise ValueError("max_steps must be positive")
        if self.epoch >= self.training["epochs"]:
            raise ValueError("Checkpoint already reached the configured training horizon")
        first = self.global_step
        self.output.mkdir(parents=True, exist_ok=True)
        attempt = 0
        while True:
            try:
                log = (self.output / f"steps_from_{first:010d}_attempt_{attempt:04d}.jsonl").open("x")
                break
            except FileExistsError:
                attempt += 1
        show_progress = sys.stderr.isatty() if show_progress is None else show_progress
        dashboard = None
        result, saved_step = None, None
        with log:
            try:
                if show_progress:
                    from .progress import EpochDashboard, gpu_memory_text

                    dashboard = EpochDashboard(self.training["epochs"], self.steps_per_epoch)
                while self.epoch < self.training["epochs"]:
                    if dashboard is not None and dashboard.progress is None:
                        dashboard.begin(
                            self.epoch + 1, self.batch_in_epoch, self.optimizer.param_groups[0]["lr"], gpu_memory_text(self.device)
                        )
                    row = self.train_step()
                    if row["epoch_finished"] or self.global_step % self.training["checkpoint_every"] == 0:
                        result, saved_step = self.save(), self.global_step
                    evaluation = self.config.get("evaluation")
                    if row["epoch_finished"] and evaluation:
                        if evaluation.get("glint360k"):
                            from ..verification.glint_validation import monitor_glint

                            row["validation"] = monitor_glint(
                                self.backbone,
                                self.device,
                                self.dataset.model_color,
                                self.dataset,
                                batch_size=evaluation.get("batch_size", 64),
                                seed=evaluation.get("seed", 42),
                            )
                        elif evaluation.get("validation_bin"):
                            from ..verification.runner import monitor_lfw

                            row["lfw"] = monitor_lfw(self.backbone, self.device, self.config["model"], evaluation)
                        if evaluation.get("benchmarks"):
                            from ..verification.runner import monitor_benchmarks

                            row["benchmarks"] = monitor_benchmarks(
                                self.backbone,
                                self.device,
                                self.dataset.model_color,
                                evaluation["benchmarks"],
                                batch_size=evaluation.get("batch_size", 64),
                            )
                    log.write(json.dumps(row, allow_nan=False) + "\n")
                    log.flush()
                    if dashboard is not None:
                        dashboard.update(row, gpu_memory_text(self.device))
                    if (row["epoch_finished"] and evaluation) or (dashboard is None and self.global_step % self.training["log_every"] == 0):
                        print(json.dumps(row, allow_nan=False), flush=True)
                    if max_steps is not None and self.global_step - first >= max_steps:
                        break
                if saved_step != self.global_step:
                    result = self.save()
                if dashboard is not None:
                    dashboard.close("PAUSED")
                return result
            finally:
                if dashboard is not None:
                    dashboard.close("INTERRUPTED")
