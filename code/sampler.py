"""Deterministic, explicitly committed batch order for exact mid-epoch resume.

Iteration never advances the cursor. The trainer calls ``advance`` only after a
complete optimizer update and ``zero_grad``. With num_workers=0 there is no
prefetch queue whose uncommitted samples could be mistaken for completed work.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from typing import Any

import torch


class StatefulBatchSampler:
    VERSION = 1

    def __init__(self, size: int, batch_size: int, seed: int):
        self._integer("size", size, minimum=1)
        self._integer("batch_size", batch_size, minimum=1)
        self._integer("seed", seed, minimum=0)
        self.size = size
        self.batch_size = batch_size
        self.seed = seed
        self.epoch = 1
        self.next_batch = 0
        self.permutation: list[int] = []
        self.start_epoch(1)

    @staticmethod
    def _integer(name: str, value: Any, minimum: int) -> None:
        if type(value) is not int or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")

    def __len__(self) -> int:
        """Number of batches in a full epoch, including a partial last batch."""
        return math.ceil(self.size / self.batch_size)

    def start_epoch(self, epoch: int) -> None:
        """Explicitly begin an epoch. This does not touch global RNG state."""
        self._integer("epoch", epoch, minimum=1)
        generator = torch.Generator(device="cpu")
        generator.manual_seed((self.seed + epoch) % (2**63 - 1))
        self.permutation = torch.randperm(self.size, generator=generator).tolist()
        self.epoch = epoch
        self.next_batch = 0

    def remaining_batches(self) -> Iterator[list[int]]:
        """Yield uncommitted index batches without changing ``next_batch``."""
        for batch_number in range(self.next_batch, len(self)):
            start = batch_number * self.batch_size
            yield self.permutation[start : start + self.batch_size]

    def __iter__(self) -> Iterator[list[int]]:
        return self.remaining_batches()

    def advance(self) -> None:
        """Commit exactly one completed optimizer update."""
        if self.next_batch >= len(self):
            raise RuntimeError("Cannot advance past the end of this epoch")
        self.next_batch += 1

    def state_dict(self) -> dict[str, Any]:
        return {
            "version": self.VERSION,
            "size": self.size,
            "batch_size": self.batch_size,
            "seed": self.seed,
            "epoch": self.epoch,
            "next_batch": self.next_batch,
            "permutation": list(self.permutation),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if not isinstance(state, dict) or state.get("version") != self.VERSION:
            raise ValueError("Unsupported sampler state version")
        for name in ("size", "batch_size", "seed"):
            if type(state.get(name)) is not int or state[name] != getattr(self, name):
                raise ValueError(f"Sampler {name} mismatch: {state.get(name)!r} != {getattr(self, name)!r}")
        epoch, cursor = state.get("epoch"), state.get("next_batch")
        self._integer("epoch", epoch, minimum=1)
        self._integer("next_batch", cursor, minimum=0)
        if cursor > len(self):
            raise ValueError("Sampler cursor is outside the epoch")
        order = state.get("permutation")
        if (
            not isinstance(order, list)
            or len(order) != self.size
            or any(type(i) is not int for i in order)
            or set(order) != set(range(self.size))
        ):
            raise ValueError("Sampler permutation must contain every dataset index exactly once")
        # No mutation occurs before every field has passed validation.
        self.epoch = epoch
        self.next_batch = cursor
        self.permutation = list(order)
