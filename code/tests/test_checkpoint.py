import copy
from pathlib import Path
import random
import signal

import numpy as np
import pytest
import torch

import checkpoint
from checkpoint import (
    CheckpointError, StopController, capture_rng_state, load_checkpoint,
    previous_checkpoint_path, restore_rng_state, save_checkpoint,
    validate_compatibility,
)
from sampler import StatefulBatchSampler


def tiny_payload():
    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    x = torch.tensor([[0.25, 0.5]])
    model(x).square().sum().backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    sampler = StatefulBatchSampler(4, 2, 42)
    sampler.advance()
    return {
        "kind": "latest", "model_state": copy.deepcopy(model.state_dict()),
        "optimizer_state": copy.deepcopy(optimizer.state_dict()),
        "scheduler_state": None, "scaler_state": None,
        "epoch": 1, "next_batch": 1, "global_step": 1,
        "best_metric": {"bleu": 0.0, "loss": 3.0}, "early_stopping_count": 0,
        "rng_state": capture_rng_state(), "sampler_state": sampler.state_dict(),
        "config": {"model": {"type": "toy"}, "training": {"seed": 42, "device": "cpu"}},
        "data_fingerprint": "synthetic-unit-fixture-v1",
        "epoch_accumulators": {"loss_sum": 2.0, "tokens": 2},
        "history": [], "status": "paused",
    }


def test_full_state_checkpoint_restores_model_optimizer_rng(tmp_path):
    random.seed(7)
    np.random.seed(7)
    torch.manual_seed(7)
    payload = tiny_payload()
    path = tmp_path / "latest.pt"
    save_checkpoint(path, payload)
    expected_random = (random.random(), np.random.rand(3), torch.rand(3))
    random.random()
    np.random.rand(3)
    torch.rand(3)
    loaded = load_checkpoint(path)
    restore_rng_state(loaded["rng_state"])
    actual_random = (random.random(), np.random.rand(3), torch.rand(3))
    assert actual_random[0] == expected_random[0]
    np.testing.assert_array_equal(actual_random[1], expected_random[1])
    assert torch.equal(actual_random[2], expected_random[2])
    restored_model = torch.nn.Linear(2, 2)
    restored_model.load_state_dict(loaded["model_state"])
    restored_optimizer = torch.optim.Adam(restored_model.parameters(), lr=123.0)
    restored_optimizer.load_state_dict(loaded["optimizer_state"])
    assert restored_optimizer.param_groups[0]["lr"] == 0.01
    for key, tensor in restored_model.state_dict().items():
        assert torch.equal(tensor, payload["model_state"][key])
    for index, state in restored_optimizer.state_dict()["state"].items():
        for key, value in state.items():
            assert torch.equal(value, payload["optimizer_state"]["state"][index][key])
    assert loaded["epoch"] == 1 and loaded["next_batch"] == 1


def test_best_is_distinct_and_does_not_require_optimizer(tmp_path):
    payload = tiny_payload()
    best = {key: payload[key] for key in ("model_state", "config", "data_fingerprint", "best_metric")}
    best.update(kind="best", best_epoch=1)
    path = tmp_path / "best.pt"
    save_checkpoint(path, best)
    loaded = load_checkpoint(path)
    assert loaded["kind"] == "best"
    assert "optimizer_state" not in loaded


def test_previous_valid_checkpoint_is_retained(tmp_path):
    path = tmp_path / "latest.pt"
    payload = tiny_payload()
    save_checkpoint(path, payload)
    payload["global_step"] = 2
    save_checkpoint(path, payload)
    assert load_checkpoint(path)["global_step"] == 2
    assert load_checkpoint(previous_checkpoint_path(path))["global_step"] == 1
    path.write_bytes(b"corrupt target")
    payload["global_step"] = 3
    save_checkpoint(path, payload)
    assert load_checkpoint(path)["global_step"] == 3
    assert load_checkpoint(previous_checkpoint_path(path))["global_step"] == 1


def test_failed_serialization_does_not_destroy_previous_file(tmp_path, monkeypatch):
    path = tmp_path / "latest.pt"
    payload = tiny_payload()
    save_checkpoint(path, payload)
    before = path.read_bytes()

    def fail_save(obj, stream):
        stream.write(b"partial")
        raise OSError("synthetic disk failure")

    monkeypatch.setattr(checkpoint.torch, "save", fail_save)
    with pytest.raises(OSError, match="synthetic disk failure"):
        save_checkpoint(path, payload)
    assert path.read_bytes() == before
    assert not list(tmp_path.glob("*.tmp"))


def test_failed_final_replace_keeps_original_checkpoint(tmp_path, monkeypatch):
    path = tmp_path / "latest.pt"
    payload = tiny_payload()
    save_checkpoint(path, payload)
    before = path.read_bytes()
    original_replace = checkpoint.os.replace

    def fail_replace(src, dst):
        if Path(dst) == path:
            raise OSError("synthetic final replace failure")
        original_replace(src, dst)

    monkeypatch.setattr(checkpoint.os, "replace", fail_replace)
    with pytest.raises(OSError, match="synthetic final replace failure"):
        save_checkpoint(path, payload)
    assert path.read_bytes() == before
    assert load_checkpoint(previous_checkpoint_path(path))["global_step"] == 1
    assert not list(tmp_path.glob("*.tmp"))


def test_invalid_checkpoint_does_not_silently_fallback(tmp_path):
    path = tmp_path / "latest.pt"
    payload = tiny_payload()
    save_checkpoint(path, payload)
    save_checkpoint(path, payload)
    path.write_bytes(b"not a checkpoint")
    with pytest.raises(CheckpointError, match="No automatic restart or fallback") as error:
        load_checkpoint(path)
    assert "latest.prev.pt" in str(error.value)
    invalid = tiny_payload()
    invalid["next_batch"] = 0
    with pytest.raises(CheckpointError, match="disagrees"):
        save_checkpoint(tmp_path / "invalid.pt", invalid)


@pytest.mark.parametrize("change", ["seed", "lr", "device", "model"])
def test_incompatible_resume_rejected(change):
    saved = {"model": {"type": "gru"}, "training": {"seed": 42, "lr": 0.001, "device": "cpu"}}
    current = copy.deepcopy(saved)
    if change == "model":
        current["model"]["type"] = "transformer"
    else:
        current["training"][change] = {"seed": 2026, "lr": 0.002, "device": "cuda"}[change]
    with pytest.raises(ValueError, match="configuration mismatch"):
        validate_compatibility(saved, current, "same", "same")
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        validate_compatibility(saved, saved, "old", "new")


def test_only_top_level_run_paths_may_change():
    saved = {"model": {"type": "gru"}, "training": {"seed": 42}, "run_dir": "one"}
    current = copy.deepcopy(saved)
    current["run_dir"] = "two"
    validate_compatibility(saved, current, "same", "same")


def test_real_sigint_is_deferred_and_handler_restored():
    previous = signal.getsignal(signal.SIGINT)
    with StopController() as stop:
        signal.raise_signal(signal.SIGINT)
        assert stop.requested
        assert stop.received_signal == signal.SIGINT
        # A second Ctrl+C is still deferred, allowing atomic save to finish.
        signal.raise_signal(signal.SIGINT)
        assert stop.requested
    assert signal.getsignal(signal.SIGINT) is previous


def test_explicit_stop_request():
    stop = StopController()
    assert not stop.requested
    stop.request_stop()
    assert stop.requested
