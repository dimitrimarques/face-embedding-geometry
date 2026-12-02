"""Checkpointable weighted mixtures with buffer or global-cycle source shuffling.

Exposure probabilities equal manifest weights normalized across sources.
The legacy mode preserves sample-ID ordering before bounded buffer shuffling.
The global mode visits complete source permutations and saves their CPU RNG state.
"""

import random

import torch


class SourceStream:
    def __init__(self, offset: int, count: int, buffer_size: int, seed: int):
        if count < 1 or buffer_size < 1:
            raise ValueError("Stream and shuffle-buffer sizes must be positive")
        self.offset, self.count, self.buffer_size = offset, count, buffer_size
        self.rng = random.Random(seed)
        self.position = 0
        self.buffer = []

    def next(self) -> int:
        if not self.buffer:
            self.position = min(self.count, self.buffer_size)
            self.buffer = list(range(self.offset, self.offset + self.position))
        choice = self.rng.randrange(len(self.buffer))
        result = self.buffer[choice]
        if self.position < self.count:
            self.buffer[choice] = self.offset + self.position
            self.position += 1
        else:
            self.buffer[choice] = self.buffer[-1]
            self.buffer.pop()
        return result

    def state_dict(self):
        return dict(position=self.position, buffer=list(self.buffer), rng=self.rng.getstate())

    def load_state_dict(self, saved):
        position, buffer = saved["position"], saved["buffer"]
        if not 0 <= position <= self.count or len(buffer) > self.buffer_size:
            raise ValueError("Invalid source-stream position")
        if len(set(buffer)) != len(buffer) or any(not self.offset <= value < self.offset + position for value in buffer):
            raise ValueError("Invalid source shuffle buffer")
        self.position, self.buffer = position, list(buffer)
        self.rng.setstate(saved["rng"])


class GlobalSourceStream:
    """Visit every source image once per independently shuffled cycle."""

    def __init__(self, offset: int, count: int, seed: int):
        if count < 1 or offset < 0:
            raise ValueError("Source count must be positive and offset nonnegative")
        self.offset, self.count = offset, count
        self.rng = torch.Generator(device="cpu").manual_seed(seed)
        self.order = torch.empty(0, dtype=torch.int64)
        self.position = 0

    def next(self) -> int:
        if self.position == len(self.order):
            self.order = torch.randperm(self.count, generator=self.rng)
            self.position = 0
        result = self.offset + int(self.order[self.position])
        self.position += 1
        return result

    def state_dict(self):
        return dict(
            kind="global_permutation_v1",
            offset=self.offset,
            count=self.count,
            position=self.position,
            order=self.order.clone(),
            rng=self.rng.get_state(),
        )

    def load_state_dict(self, saved):
        if saved.get("kind") != "global_permutation_v1" or saved.get("offset") != self.offset or saved.get("count") != self.count:
            raise ValueError("Global source schema or namespace changed across resume")
        order, position = saved["order"], saved["position"]
        if (
            not isinstance(order, torch.Tensor)
            or order.device.type != "cpu"
            or order.dtype != torch.int64
            or order.ndim != 1
            or len(order) not in {0, self.count}
            or type(position) is not int
            or not 0 <= position <= len(order)
        ):
            raise ValueError("Invalid global permutation state")
        if len(order) and not torch.equal(order.sort().values, torch.arange(self.count)):
            raise ValueError("Global source order must be a complete permutation")
        self.rng.set_state(saved["rng"])
        self.order, self.position = order.clone(), position


class WeightedSourceStream:
    def __init__(self, sources: list[dict], seed: int, buffer_size: int = 100000, *, sampling="weighted_buffer_shuffle"):
        if sampling not in {"weighted_buffer_shuffle", "weighted_global_shuffle"}:
            raise ValueError("Unsupported source sampling mode")
        self.sampling = sampling
        self.names = [source["name"] for source in sources]
        self.weights = [source["exposure_weight"] for source in sources]
        self.rng = random.Random(seed)
        self.streams = [
            (
                GlobalSourceStream(source["sample_id_offset"], source["num_images"], seed + (index + 1) * 1000003)
                if sampling == "weighted_global_shuffle"
                else SourceStream(source["sample_id_offset"], source["num_images"], buffer_size, seed + (index + 1) * 1000003)
            )
            for index, source in enumerate(sources)
        ]
        self.draws = 0

    def batch(self, size: int) -> list[int]:
        if size < 1:
            raise ValueError("Batch size must be positive")
        result = []
        for _ in range(size):
            index = self.rng.choices(range(len(self.streams)), self.weights, k=1)[0]
            result.append(self.streams[index].next())
        self.draws += size
        return result

    def state_dict(self):
        saved = dict(
            names=self.names,
            weights=self.weights,
            draws=self.draws,
            rng=self.rng.getstate(),
            streams=[stream.state_dict() for stream in self.streams],
        )
        if self.sampling != "weighted_buffer_shuffle":
            saved["sampling"] = self.sampling
        return saved

    def load_state_dict(self, saved):
        if saved.get("sampling", "weighted_buffer_shuffle") != self.sampling:
            raise ValueError("Source sampling mode changed across resume")
        if saved["names"] != self.names or saved["weights"] != self.weights or len(saved["streams"]) != len(self.streams):
            raise ValueError("Source mixture changed across resume")
        self.rng.setstate(saved["rng"])
        self.draws = saved["draws"]
        for stream, state in zip(self.streams, saved["streams"]):
            stream.load_state_dict(state)
