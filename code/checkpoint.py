"""Full-state checkpoints, strict resume checks and safe stop requests.

Checkpoint files contain Python/NumPy RNG objects and therefore use pickle.
Only load files created locally by this project or otherwise explicitly trusted.
Each run directory must have one writer; the trainer provides that exclusion.
"""

from __future__ import annotations

import os
import gc
import zipfile
import pickle
import types
from pathlib import Path
import random
import shutil
import signal
import tempfile
from typing import Any

import numpy as np
import torch


SCHEMA_VERSION = 1


class _BoundedUnpickler(pickle.Unpickler):
    def load(self):
        try:
            return super().load()
        finally:
            # Break C-unpickler -> persistent_load -> load_tensor -> storages.
            # gc.collect alone does not release this retained C-level graph.
            self.persistent_load = lambda _: None
            self.memo.clear()


_bounded_pickle = types.ModuleType('bounded_checkpoint_pickle')
_bounded_pickle.Unpickler = _BoundedUnpickler
_bounded_pickle.load = pickle.load


class CheckpointError(RuntimeError):
    """Unreadable or incompatible checkpoint; never triggers a fresh run."""


def capture_rng_state() -> dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state().clone(),
        "torch_cuda": [state.clone() for state in torch.cuda.get_rng_state_all()]
        if torch.cuda.is_available()
        else None,
    }


def restore_rng_state(state: dict[str, Any]) -> None:
    required = {"python", "numpy", "torch_cpu", "torch_cuda"}
    if not isinstance(state, dict) or not required.issubset(state):
        raise ValueError("Checkpoint is missing required RNG states")
    cuda_states = state["torch_cuda"]
    if cuda_states is not None:
        if not torch.cuda.is_available():
            raise ValueError("Checkpoint contains CUDA RNG states but CUDA is unavailable; exact resume is refused")
        if len(cuda_states) != torch.cuda.device_count():
            raise ValueError("CUDA device count changed; exact RNG restoration is refused")
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"].cpu())
    if cuda_states is not None:
        torch.cuda.set_rng_state_all([item.cpu() for item in cuda_states])


def previous_checkpoint_path(path: str | Path) -> Path:
    path = Path(path)
    return path.with_name(f"{path.stem}.prev{path.suffix}")


def _validate_payload(payload: Any) -> None:
    if not isinstance(payload, dict):
        raise CheckpointError("Checkpoint root must be a dictionary")
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise CheckpointError(f"Unsupported checkpoint schema_version: {payload.get('schema_version')!r}")
    kind = payload.get("kind")
    common = {"model_state", "config", "data_fingerprint", "best_metric"}
    if kind == "best":
        required = common | {"best_epoch"}
    elif kind == "latest":
        required = common | {
            "optimizer_state", "scheduler_state", "scaler_state", "epoch", "next_batch",
            "global_step", "early_stopping_count", "rng_state", "sampler_state",
            "epoch_accumulators", "history", "status",
        }
    else:
        raise CheckpointError(f"Unknown checkpoint kind: {kind!r}; expected 'latest' or 'best'")
    missing = sorted(required - payload.keys())
    if missing:
        raise CheckpointError(f"Checkpoint is missing fields: {', '.join(missing)}")
    if not isinstance(payload["model_state"], dict) or not isinstance(payload["config"], dict):
        raise CheckpointError("model_state and config must be dictionaries")
    if not isinstance(payload["data_fingerprint"], str) or not payload["data_fingerprint"]:
        raise CheckpointError("data_fingerprint must be a nonempty string")
    if kind == "latest":
        for key, minimum in (("epoch", 1), ("next_batch", 0), ("global_step", 0), ("early_stopping_count", 0)):
            if type(payload[key]) is not int or payload[key] < minimum:
                raise CheckpointError(f"Invalid checkpoint field {key}: {payload[key]!r}")
        if not isinstance(payload["history"], list):
            raise CheckpointError("history must be a list")
        sampler = payload["sampler_state"]
        if not isinstance(sampler, dict) or any(
            sampler.get(key) != payload[key] for key in ("epoch", "next_batch")
        ):
            raise CheckpointError("Checkpoint epoch/cursor disagrees with sampler state")
    elif type(payload["best_epoch"]) is not int or payload["best_epoch"] < 1:
        raise CheckpointError("best_epoch must be a positive integer")


def load_checkpoint(path: str | Path, map_location: Any = "cpu") -> dict[str, Any]:
    """Load a trusted local file. A broken latest is never silently skipped."""
    path = Path(path)
    try:
        payload = torch.load(path, map_location=map_location, weights_only=False, pickle_module=_bounded_pickle)
        _validate_payload(payload)
        return payload
    except Exception as exc:
        previous = previous_checkpoint_path(path)
        hint = f" Previous checkpoint: {previous}." if previous.exists() else " No previous checkpoint was found."
        raise CheckpointError(f"Cannot load checkpoint {path}: {exc}.{hint} No automatic restart or fallback was performed.") from exc
    finally:
        # torch's unpickler closures can retain whole storage graphs in cycles.
        # Tensor bytes are invisible to Python's allocation-count GC heuristic.
        gc.collect()


def verify_checkpoint_file(path):
    """Validate all archive CRCs and schema without allocating a second CPU copy."""
    with zipfile.ZipFile(path) as archive:
        if archive.testzip() is not None:
            raise CheckpointError('Checkpoint archive CRC failure')
    value = None
    try:
        value = torch.load(path, map_location='cpu', weights_only=False, mmap=True, pickle_module=_bounded_pickle)
        _validate_payload(value)
    finally:
        del value
        gc.collect()  # release mmap handles before Windows atomic replacement


def _fsync_directory(directory: Path) -> None:
    """Best-effort directory sync on platforms that support directory handles."""
    if os.name != "posix":
        return
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _save_checkpoint_once(path: str | Path, payload: dict[str, Any], keep_previous: bool = True) -> None:
    """Serialize completely, fsync and atomically replace within one directory.

    A failed serialization or replacement leaves the old target intact. Before
    replacement its validated content is copied atomically to ``*.prev.pt``.
    If the existing target is corrupt, an already retained previous file is kept.
    """
    path = Path(path)
    prepared = dict(payload)
    prepared.setdefault("schema_version", SCHEMA_VERSION)
    _validate_payload(prepared)
    path.parent.mkdir(parents=True, exist_ok=True)
    staging: Path | None = None
    backup_staging: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(mode="wb", prefix=f".{path.name}.", suffix=".tmp", dir=path.parent, delete=False) as stream:
            staging = Path(stream.name)
            torch.save(prepared, stream)
            stream.flush()
            os.fsync(stream.fileno())
        verify_checkpoint_file(staging)
        if keep_previous and path.exists():
            try:
                verify_checkpoint_file(path)
            except (CheckpointError, OSError, RuntimeError, zipfile.BadZipFile, EOFError):
                # Preserve a known earlier backup instead of copying corruption.
                pass
            else:
                with path.open("rb") as source, tempfile.NamedTemporaryFile(
                    mode="wb", prefix=f".{path.name}.backup.", suffix=".tmp", dir=path.parent, delete=False
                ) as backup:
                    backup_staging = Path(backup.name)
                    shutil.copyfileobj(source, backup)
                    backup.flush()
                    os.fsync(backup.fileno())
                os.replace(backup_staging, previous_checkpoint_path(path))
                backup_staging = None
        os.replace(staging, path)
        staging = None
        _fsync_directory(path.parent)
    finally:
        for temporary in (staging, backup_staging):
            if temporary is not None:
                temporary.unlink(missing_ok=True)


def save_checkpoint(path: str | Path, payload: dict[str, Any], keep_previous: bool = True) -> None:
    """One bounded memory-error retry; old files survive every failed attempt."""
    for attempt in range(2):
        gc.collect()
        try:
            return _save_checkpoint_once(path, payload, keep_previous)
        except (MemoryError, RuntimeError) as exc:
            memory_error = isinstance(exc, MemoryError) or any(s in str(exc).lower() for s in ('not enough memory', 'out of memory', 'defaultcpuallocator'))
            if not memory_error or attempt:
                raise
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        finally:
            gc.collect()


def validate_compatibility(
    saved_config: dict[str, Any],
    current_config: dict[str, Any],
    saved_fingerprint: str,
    current_fingerprint: str,
) -> None:
    """Refuse structural/training changes, including device or random seed.

    Only top-level location/label fields may move. All other settings, including
    training.device and decoding validation settings, must match exactly.
    """
    if saved_fingerprint != current_fingerprint:
        raise ValueError("Data/tokenizer/vocabulary fingerprint mismatch; refusing to resume")
    if not isinstance(saved_config, dict) or not isinstance(current_config, dict):
        raise ValueError("Both configurations must be dictionaries")
    ignored = {"run_name", "run_dir", "output_dir", "data_dir"}
    saved = {key: value for key, value in saved_config.items() if key not in ignored}
    current = {key: value for key, value in current_config.items() if key not in ignored}
    if saved != current:
        changed = sorted(key for key in saved.keys() | current.keys() if saved.get(key) != current.get(key) or (key in saved) != (key in current))
        raise ValueError(
            f"Resume configuration mismatch in: {', '.join(changed)}. "
            "Model, optimizer, seed, device and validation settings must remain compatible; no fresh run was started."
        )


# Descriptive alias for callers that use the shorter name in external scripts.
compatible = validate_compatibility


class StopController:
    """Turn Ctrl+C into a deferred stop at the next safe optimizer boundary.

    Repeated signals request the same graceful stop, never an unsafe exception.
    Use as a context manager in the main thread so handlers are always restored.
    """

    def __init__(self) -> None:
        self.requested = False
        self.received_signal: int | None = None
        self._previous: dict[int, Any] = {}

    def request_stop(self) -> None:
        self.requested = True

    def _handle(self, signum: int, frame: Any) -> None:
        self.received_signal = signum
        self.requested = True

    def __enter__(self) -> StopController:
        if self._previous:
            raise RuntimeError("StopController cannot be nested or entered twice")
        for signum in (signal.SIGINT, signal.SIGTERM):
            self._previous[signum] = signal.getsignal(signum)
            signal.signal(signum, self._handle)
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        for signum, handler in self._previous.items():
            signal.signal(signum, handler)
        self._previous.clear()
