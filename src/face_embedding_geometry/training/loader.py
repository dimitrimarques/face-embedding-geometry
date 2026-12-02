"""Ordered CPU prefetch with legacy-exact sampling, augmentation and checkpoints."""

import copy
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
import math
import os
import random

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from ..datasets.glint import read_indexed_batch
from ..datasets.partitions import open_index


def loader_options(config: dict | None, device: torch.device) -> dict:
    options = dict(num_workers=0, pin_memory=False, persistent_workers=False, prefetch_factor=2, timeout=120.0)
    if config is not None:
        if not isinstance(config, dict) or set(config) - set(options):
            raise ValueError("Unsupported dataloader options")
        options.update(config)
    if type(options["num_workers"]) is not int or options["num_workers"] < 0:
        raise ValueError("dataloader.num_workers must be a nonnegative integer")
    for name in ("pin_memory", "persistent_workers"):
        if type(options[name]) is not bool:
            raise ValueError(f"dataloader.{name} must be boolean")
    factor = options["prefetch_factor"]
    if not (factor is None and options["num_workers"] == 0) and (type(factor) is not int or factor < 1):
        raise ValueError("dataloader.prefetch_factor must be a positive integer with workers")
    timeout = options["timeout"]
    if type(timeout) not in {int, float} or not math.isfinite(timeout) or timeout < 0:
        raise ValueError("dataloader.timeout must be finite and nonnegative")
    options["pin_memory"] = options["pin_memory"] and device.type == "cuda"
    if not options["num_workers"]:
        options.update(persistent_workers=False, prefetch_factor=None, timeout=0)
    return options


def advance_augmentation_rng(rng, count):
    for _ in range(count):
        rng.random()


@dataclass
class BatchRequest:
    sample_ids: list[int]
    rng_before: tuple
    rng_after: tuple


@dataclass
class PreparedBatch:
    images: torch.Tensor
    labels: torch.Tensor
    sample_ids: list[int]
    rng_after: tuple

    def pin_memory(self):
        self.images = self.images.pin_memory()
        self.labels = self.labels.pin_memory()
        return self


def seed_worker(worker_id: int):
    """Limit nested thread pools only in child processes; never initialize CUDA."""
    seed = torch.utils.data.get_worker_info().seed
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    cv2.setNumThreads(1)


def identity_batch(batch):
    return batch


@contextmanager
def worker_thread_environment():
    """Spawn children with bounded BLAS pools; restore the parent's environment."""
    names = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
    previous = {name: os.environ.get(name) for name in names}
    try:
        for name in names:
            os.environ[name] = "1"
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


class WorkerBatchDataset(Dataset):
    """Pickle source roots and a path, without the manifest or its SQLite handle."""

    def __init__(self, dataset):
        self.path = dataset.path
        self.root = dataset.root
        self.model_color = dataset.model_color
        self.flip_probability = dataset.flip_probability
        self.connection = None

    def __getitem__(self, request: BatchRequest):
        if self.connection is None:
            self.connection = open_index(self.path)
        rng = random.Random()
        rng.setstate(request.rng_before)
        images, labels = read_indexed_batch(self.connection, self.root, rng, request.sample_ids, self.model_color, self.flip_probability)
        if rng.getstate() != request.rng_after:
            raise RuntimeError("Augmentation RNG planner differs from the pixel implementation")
        return PreparedBatch(images, labels, request.sample_ids, request.rng_after)


class PrefetchSampler(Sampler):
    """Speculative sampling lives only in the parent; no queue state is committed."""

    def __init__(self, dataset, stream, batch_size):
        self.dataset, self.stream, self.batch_size = dataset, stream, batch_size
        self.remaining = 0
        self.active = True

    def __len__(self):
        return self.remaining

    def __iter__(self):
        producer = copy.deepcopy(self.stream)
        rng = random.Random()
        rng.setstate(self.dataset.rng.getstate())
        for _ in range(self.remaining):
            if not self.active:
                return
            ids = producer.batch(self.batch_size)
            before = rng.getstate()
            advance_augmentation_rng(rng, len(ids))
            yield BatchRequest(ids, before, rng.getstate())


class TrainingBatchLoader:
    """Commit sample IDs and augmentation state only when the model consumes a batch."""

    def __init__(self, dataset, stream, batch_size, config, device, seed):
        self.dataset, self.stream, self.batch_size = dataset, stream, batch_size
        self.device = device
        self.options = loader_options(config, device)
        self.iterator = self.loader = self.sampler = None
        self.remaining = 0
        if torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1:
            raise NotImplementedError("The training stream/checkpoint engine is single-rank; distributed sharding is required before DDP")
        if self.options["num_workers"]:
            self.sampler = PrefetchSampler(dataset, stream, batch_size)
            self.loader = DataLoader(
                WorkerBatchDataset(dataset),
                batch_size=None,
                sampler=self.sampler,
                collate_fn=identity_batch,
                worker_init_fn=seed_worker,
                generator=torch.Generator().manual_seed(seed),
                multiprocessing_context="spawn",
                in_order=True,
                **self.options,
            )

    def next(self, remaining_in_epoch: int) -> PreparedBatch:
        if self.loader is None:
            ids = self.stream.batch(self.batch_size)
            images, labels = self.dataset.batch(ids)
            result = PreparedBatch(images, labels, ids, self.dataset.rng.getstate())
            if self.options["pin_memory"]:
                with torch.cuda.device(self.device):
                    return result.pin_memory()
            return result
        if self.iterator is None:
            self.sampler.remaining = self.remaining = remaining_in_epoch
            self.sampler.active = True
            context = torch.cuda.device(self.device) if self.device.type == "cuda" else nullcontext()
            with context, worker_thread_environment():
                self.iterator = iter(self.loader)
        result = next(self.iterator)
        expected_ids = self.stream.batch(self.batch_size)
        if result.sample_ids != expected_ids:
            raise RuntimeError("Prefetch changed the committed sample sequence")
        self.dataset.rng.setstate(result.rng_after)
        self.remaining -= 1
        if not self.remaining:
            try:
                next(self.iterator)
            except StopIteration:
                self.iterator = None
            else:
                raise RuntimeError("DataLoader crossed the configured epoch boundary")
        return result

    def finish_prefetch(self):
        """Stop scheduling, then retire bounded speculative work without committing it."""
        if self.iterator is None:
            return
        self.sampler.active = False
        # Let shared-storage serialization and pinning finish before terminating
        # workers. Abandoning their tensor feeder threads mid-copy can abort C++.
        for _ in range(self.options["num_workers"] * self.options["prefetch_factor"] + 1):
            try:
                next(self.iterator)
            except StopIteration:
                break
            except Exception:
                # This discarded batch belongs to unconsumed future work. Its
                # failure must not replace a failure from the consumed batch.
                break

    def close(self):
        iterator = self.iterator if self.iterator is not None else getattr(self.loader, "_iterator", None)
        self.finish_prefetch()
        # DataLoader has no public close API. Centralize its iterator shutdown so
        # persistent processes and the pinning thread terminate on all exit paths.
        if iterator is not None:
            shutdown = getattr(iterator, "_shutdown_workers", None)
            if shutdown is not None:
                shutdown()
        if self.loader is not None:
            self.loader._iterator = None
        self.iterator = None
