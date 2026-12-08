"""Eight synthetic optimizer updates per run, never a Multi30k experiment.

These tests compare every model/Adam tensor, RNG state, cursor and non-timing
history value exactly. The validation numbers below are a deterministic test
fixture, not translation performance measurements.
"""

import copy
import csv
from dataclasses import replace
import random
import signal

import numpy as np
import pytest
import torch

from checkpoint import StopController, capture_rng_state, load_checkpoint
from data import prepare_records
from train import Trainer


@pytest.fixture
def prepared(tmp_path):
    train = [
        {"de": "ein Hund", "en": "a dog"},
        {"de": "ein kleiner Hund", "en": "a small dog"},
        {"de": "eine Katze", "en": "a cat"},
        {"de": "eine kleine Katze", "en": "a small cat"},
        {"de": "ein Hund rennt", "en": "a dog runs"},
        {"de": "eine Katze rennt", "en": "a cat runs"},
        {"de": "der Hund sitzt", "en": "the dog sits"},
        {"de": "die Katze sitzt", "en": "the cat sits"},
    ]
    return prepare_records(
        {"train": train, "validation": train[:2], "test": train[-2:]},
        tmp_path / "synthetic-data", revision="synthetic-resume-unit-test-v1",
        min_freq=1, synthetic=True,
    )


def config_for(kind):
    if kind == "transformer":
        model = {"type": kind, "d_model": 8, "heads": 2, "encoder_layers": 1,
                 "decoder_layers": 1, "ff_dim": 16, "dropout": 0.2}
    else:
        model = {"type": kind, "embedding_dim": 8, "hidden_dim": 12,
                 "num_layers": 1, "dropout": 0.2}
    return {
        "model": model,
        "training": {"device": "cpu", "seed": 42, "lr": 0.003,
                     "batch_size": 2, "max_epochs": 2, "min_epochs": 1,
                     "patience": 5, "checkpoint_every": 100, "grad_clip": 1.0,
                     "precision": "fp32", "num_workers": 0, "teacher_forcing": 1.0},
        "data": {"path": "synthetic-unit-tests-only"},
        "decoding": {"max_length": 8, "alpha": 0.6},
    }


def synthetic_validation(model, prepared, config, device, stop):
    model.eval()
    # Deliberately consume all CPU RNGs: Trainer must isolate validation RNG use.
    random.random()
    np.random.rand()
    torch.rand(1)
    with torch.no_grad():
        squared = sum(float(p.square().sum()) for p in model.parameters())
        count = sum(p.numel() for p in model.parameters())
    loss = squared / count
    return loss, 1.0 / (1.0 + loss)


def assert_tree_equal(a, b):
    if isinstance(a, torch.Tensor):
        assert isinstance(b, torch.Tensor)
        assert torch.equal(a, b)
    elif isinstance(a, np.ndarray):
        np.testing.assert_array_equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            assert_tree_equal(a[key], b[key])
    elif isinstance(a, (tuple, list)):
        assert type(a) is type(b) and len(a) == len(b)
        for left, right in zip(a, b):
            assert_tree_equal(left, right)
    else:
        assert a == b


def non_timing_history(history):
    return [{key: value for key, value in row.items()
             if not key.endswith("seconds") and key != "peak_cuda_bytes"}
            for row in history]


@pytest.mark.parametrize("kind", ["gru", "transformer", "gru_attention"])
def test_exact_mid_epoch_resume_all_models(tmp_path, prepared, kind):
    config = config_for(kind)
    continuous = Trainer(config, prepared, tmp_path / "continuous", validation_fn=synthetic_validation)
    continuous.run()
    expected_model = copy.deepcopy(continuous.model.state_dict())
    expected_optimizer = copy.deepcopy(continuous.optimizer.state_dict())
    expected_rng = capture_rng_state()

    interrupted_dir = tmp_path / "interrupted"
    interrupted = Trainer(config, prepared, interrupted_dir, validation_fn=synthetic_validation)

    def interrupt_after_second_update(trainer, stop):
        if trainer.global_step == 2:
            signal.raise_signal(signal.SIGINT)

    with StopController() as stop:
        interrupted.run(stop=stop, after_step=interrupt_after_second_update)
        assert stop.requested and stop.received_signal == signal.SIGINT
    saved = load_checkpoint(interrupted_dir / "latest.pt")
    assert saved["status"] == "paused"
    assert saved["global_step"] == 2
    assert saved["epoch"] == 1
    assert saved["next_batch"] == 2
    assert saved["sampler_state"]["next_batch"] == 2
    assert saved["epoch_accumulators"]["token_count"] > 0

    resumed = Trainer(config, prepared, interrupted_dir,
                      resume_path=interrupted_dir / "latest.pt", validation_fn=synthetic_validation)
    completed_steps = []
    resumed.run(after_step=lambda trainer, stop: completed_steps.append(trainer.global_step))
    assert completed_steps == list(range(3, 9))
    assert resumed.status == "completed"
    assert resumed.global_step == continuous.global_step == 8
    assert_tree_equal(resumed.model.state_dict(), expected_model)
    assert_tree_equal(resumed.optimizer.state_dict(), expected_optimizer)
    assert_tree_equal(capture_rng_state(), expected_rng)
    assert_tree_equal(resumed.sampler.state_dict(), continuous.sampler.state_dict())
    assert non_timing_history(resumed.history) == non_timing_history(continuous.history)
    assert resumed.best_metric == continuous.best_metric
    assert resumed.best_epoch == continuous.best_epoch
    with (interrupted_dir / "metrics.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["epoch"] for row in rows] == ["1", "2"]
    assert load_checkpoint(interrupted_dir / "latest.pt")["kind"] == "latest"
    best = load_checkpoint(interrupted_dir / "best.pt")
    assert best["kind"] == "best"
    assert best["best_epoch"] == resumed.best_epoch
    assert "optimizer_state" not in best


def test_pause_during_validation_does_not_repeat_training(tmp_path, prepared):
    config = config_for("gru")
    continuous = Trainer(config, prepared, tmp_path / "continuous", validation_fn=synthetic_validation)
    continuous.run()
    expected_rng = capture_rng_state()

    def interrupt_validation(model, prepared, config, device, stop):
        random.random()
        np.random.rand()
        torch.rand(3)
        stop.request_stop()
        return None

    path = tmp_path / "interrupted"
    interrupted = Trainer(config, prepared, path, validation_fn=interrupt_validation)
    interrupted.run()
    saved = load_checkpoint(path / "latest.pt")
    assert saved["global_step"] == 4
    assert saved["next_batch"] == len(interrupted.sampler)
    assert saved["history"] == []
    resumed = Trainer(config, prepared, path, resume_path=path / "latest.pt",
                      validation_fn=synthetic_validation)
    steps = []
    resumed.run(after_step=lambda trainer, stop: steps.append(trainer.global_step))
    assert steps == [5, 6, 7, 8]
    assert_tree_equal(resumed.model.state_dict(), continuous.model.state_dict())
    assert_tree_equal(resumed.optimizer.state_dict(), continuous.optimizer.state_dict())
    assert_tree_equal(capture_rng_state(), expected_rng)
    assert non_timing_history(resumed.history) == non_timing_history(continuous.history)


def test_resume_rejects_changed_config_or_data_and_best_file(tmp_path, prepared):
    config = config_for("gru")
    path = tmp_path / "run"
    trainer = Trainer(config, prepared, path, validation_fn=synthetic_validation)
    trainer.run()
    changed = copy.deepcopy(config)
    changed["training"]["lr"] = 0.0001
    with pytest.raises(ValueError, match="configuration mismatch"):
        Trainer(changed, prepared, path, resume_path=path / "latest.pt", validation_fn=synthetic_validation)
    other_manifest = copy.deepcopy(prepared.manifest)
    other_manifest["fingerprint"] = "different-vocabulary-fingerprint"
    other_data = replace(prepared, manifest=other_manifest)
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        Trainer(config, other_data, path, resume_path=path / "latest.pt", validation_fn=synthetic_validation)
    with pytest.raises(ValueError, match="not best.pt"):
        Trainer(config, prepared, path, resume_path=path / "best.pt", validation_fn=synthetic_validation)


def test_completed_resume_has_no_updates_and_repairs_csv_best(tmp_path, prepared):
    config = config_for("gru")
    path = tmp_path / "run"
    trainer = Trainer(config, prepared, path, validation_fn=synthetic_validation)
    trainer.run()
    saved = load_checkpoint(path / "latest.pt")
    (path / "metrics.csv").write_text("stale,partial\n", encoding="utf-8")
    (path / "best.pt").write_bytes(b"interrupted derived-file write")
    resumed = Trainer(config, prepared, path, resume_path=path / "latest.pt",
                      validation_fn=synthetic_validation)
    updates = []
    resumed.run(after_step=lambda trainer, stop: updates.append(trainer.global_step))
    assert updates == []
    assert resumed.global_step == saved["global_step"] == 8
    assert_tree_equal(resumed.model.state_dict(), saved["model_state"])
    assert_tree_equal(load_checkpoint(path / "best.pt")["model_state"], saved["best_model_state"])
    with (path / "metrics.csv").open(newline="", encoding="utf-8") as handle:
        assert [row["epoch"] for row in csv.DictReader(handle)] == ["1", "2"]
