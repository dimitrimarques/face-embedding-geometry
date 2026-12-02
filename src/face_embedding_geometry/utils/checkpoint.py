"""Atomic, immutable checkpoint generations with RNG and stream position."""

import os
import random
import re
import tempfile
from pathlib import Path

import numpy as np
import torch


def rng_state() -> dict:
    numpy_state = np.random.get_state()
    return dict(
        python=random.getstate(),
        torch=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        numpy=dict(
            name=numpy_state[0], keys=numpy_state[1].tolist(), position=numpy_state[2], gaussian=numpy_state[3], cached=numpy_state[4]
        ),
    )


def restore_rng(saved: dict) -> None:
    random.setstate(saved["python"])
    torch.set_rng_state(saved["torch"].cpu())
    if saved["cuda"]:
        if not torch.cuda.is_available() or len(saved["cuda"]) != torch.cuda.device_count():
            raise ValueError("CUDA RNG state requires the same visible devices")
        torch.cuda.set_rng_state_all(saved["cuda"])
    state = saved["numpy"]
    np.random.set_state((state["name"], np.asarray(state["keys"], dtype=np.uint32), state["position"], state["gaussian"], state["cached"]))


def save_checkpoint(path: Path, state: dict) -> None:
    if path.exists():
        raise FileExistsError(f"Checkpoint generations are immutable: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="sface-checkpoint-", dir=path.parent) as directory:
        temp = Path(directory) / "state.pt"
        with temp.open("wb") as stream:
            torch.save(state, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temp, path)
        descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


def prune_step_checkpoints(directory: Path, keep_last: int, steps_per_epoch: int, current_step: int) -> list[Path]:
    """Prune native mid-epoch snapshots only after a new checkpoint is durable.

    Epoch-boundary snapshots (batch zero), unrelated files and future snapshots
    from a later continuation are preserved.
    """
    if type(keep_last) is not int or keep_last < 1 or steps_per_epoch < 1:
        raise ValueError("Checkpoint retention and epoch length must be positive integers")
    candidates = []
    for path in directory.iterdir():
        match = re.fullmatch(r"e(\d{4,})_b(\d{7,})_s(\d{10,})\.pt", path.name)
        if match is None or path.is_symlink() or not path.is_file():
            continue
        epoch, batch, step = map(int, match.groups())
        if 0 < batch < steps_per_epoch and step == epoch * steps_per_epoch + batch and step <= current_step:
            candidates.append((step, path))
    removed = []
    for _, path in sorted(candidates)[:-keep_last]:
        path.unlink()
        removed.append(path)
    if removed:
        descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    return removed
