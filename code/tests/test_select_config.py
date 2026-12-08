"""Selection uses mocked local validation checkpoints; no models are trained."""

import copy
from pathlib import Path

import pytest

import select_config as selection


def candidate(*, kind="gru", lr=0.001, dropout=0.2, seed=42,
              bleu=20.0, loss=2.0, epoch=10, status="completed", fingerprint="same-data"):
    model = {"type": kind, "dropout": dropout}
    if kind == "transformer":
        model.update(d_model=256, heads=4, encoder_layers=2, decoder_layers=2, ff_dim=512)
    else:
        model.update(embedding_dim=256, hidden_dim=512, num_layers=1)
    return {
        "kind": "latest", "status": status,
        "best_metric": {"bleu4": bleu, "loss": loss}, "best_epoch": epoch,
        "data_fingerprint": fingerprint,
        "config": {"model": model,
                   "training": {"seed": seed, "lr": lr, "batch_size": 64,
                                "max_epochs": 30, "device": "cpu"},
                   "data": {"path": "data/processed"},
                   "decoding": {"alpha": 0.6, "max_length": None}},
    }


def select_mocked(monkeypatch, checkpoints, purpose):
    originals = copy.deepcopy(checkpoints)
    paths = [Path(f"candidate-{i}") for i in range(len(checkpoints))]
    table = {path / "latest.pt": checkpoint for path, checkpoint in zip(paths, checkpoints)}
    monkeypatch.setattr(selection, "load_checkpoint", lambda path: table[Path(path)])
    result = selection.select_config(paths, purpose)
    assert checkpoints == originals, "Selection must not mutate loaded configurations"
    return result


@pytest.mark.parametrize("kind,lrs", [("gru", (0.001, 0.0003)),
                                     ("transformer", (0.0003, 0.0001))])
def test_dropout_uses_validation_winner_and_changes_only_dropout(monkeypatch, kind, lrs):
    runs = [candidate(kind=kind, lr=lrs[0], bleu=19.0),
            candidate(kind=kind, lr=lrs[1], bleu=20.0, status="early_stopped")]
    result = select_mocked(monkeypatch, runs, "dropout")
    expected = copy.deepcopy(runs[1]["config"])
    expected["model"]["dropout"] = 0.3
    metadata = result.pop("selection")
    assert result == expected
    assert metadata["validation_only"] is True
    assert metadata["purpose"] == "dropout"
    assert metadata["selected_best_metric"] == runs[1]["best_metric"]


@pytest.mark.parametrize("first,second", [
    ({"bleu": 21.0, "loss": 2.0, "epoch": 10}, {"bleu": 20.0, "loss": 1.0, "epoch": 5}),
    ({"bleu": 20.0, "loss": 1.0, "epoch": 10}, {"bleu": 20.0, "loss": 2.0, "epoch": 5}),
    ({"bleu": 20.0, "loss": 1.0, "epoch": 5}, {"bleu": 20.0, "loss": 1.0, "epoch": 10}),
])
def test_selection_orders_bleu_then_loss_then_earlier_epoch(monkeypatch, first, second):
    result = select_mocked(monkeypatch, [candidate(lr=0.001, **first),
                                       candidate(lr=0.0003, **second)], "dropout")
    assert result["training"]["lr"] == 0.001


def test_attention_inherits_best_of_three_gru_configs(monkeypatch):
    runs = [candidate(lr=0.001, bleu=18), candidate(lr=0.0003, bleu=19),
            candidate(lr=0.0003, dropout=0.3, bleu=20)]
    result = select_mocked(monkeypatch, runs, "attention")
    expected = copy.deepcopy(runs[2]["config"])
    expected["model"]["type"] = "gru_attention"
    result.pop("selection")
    assert result == expected


@pytest.mark.parametrize("kind", ["gru", "transformer", "gru_attention"])
def test_repeat_changes_seed_only(monkeypatch, kind):
    run = candidate(kind=kind)
    result = select_mocked(monkeypatch, [run], "repeat")
    expected = copy.deepcopy(run["config"])
    expected["training"]["seed"] = 2026
    result.pop("selection")
    assert result == expected


@pytest.mark.parametrize("status", ["running", "paused", "failed"])
def test_incomplete_runs_cannot_select_configuration(monkeypatch, status):
    with pytest.raises(ValueError, match="completed"):
        select_mocked(monkeypatch, [candidate(status=status)], "repeat")


def test_best_file_and_missing_validation_metric_rejected(monkeypatch):
    run = candidate()
    run["kind"] = "best"
    with pytest.raises(ValueError, match="completed"):
        select_mocked(monkeypatch, [run], "repeat")
    with pytest.raises(ValueError, match="completed"):
        select_mocked(monkeypatch, [candidate(bleu=None)], "repeat")


@pytest.mark.parametrize("purpose,count", [("dropout", 1), ("attention", 2), ("repeat", 2)])
def test_candidate_count_matches_prespecified_budget(monkeypatch, purpose, count):
    with pytest.raises(ValueError, match="requires"):
        select_mocked(monkeypatch, [candidate() for _ in range(count)], purpose)


@pytest.mark.parametrize("change,error", [
    ({"fingerprint": "other-data"}, "fingerprints"),
    ({"kind": "transformer"}, "model types"),
    ({"seed": 2026}, "seed 42"),
])
def test_candidate_data_model_and_seed_must_match(monkeypatch, change, error):
    with pytest.raises(ValueError, match=error):
        select_mocked(monkeypatch, [candidate(lr=0.001), candidate(lr=0.0003, **change)], "dropout")


def test_dropout_requires_initial_dropout_and_distinct_learning_rates(monkeypatch):
    with pytest.raises(ValueError, match="dropout 0.2"):
        select_mocked(monkeypatch, [candidate(lr=0.001), candidate(lr=0.0003, dropout=0.3)], "dropout")
    with pytest.raises(ValueError, match="must differ"):
        select_mocked(monkeypatch, [candidate(), candidate()], "dropout")


def test_attention_cannot_inherit_transformer(monkeypatch):
    with pytest.raises(ValueError, match="GRU"):
        select_mocked(monkeypatch, [candidate(kind="transformer") for _ in range(3)], "attention")


def test_duplicate_run_paths_rejected_before_loading(monkeypatch):
    def unexpected_load(path):
        pytest.fail("Duplicate paths should be rejected before loading checkpoints")
    monkeypatch.setattr(selection, "load_checkpoint", unexpected_load)
    with pytest.raises(ValueError, match="distinct"):
        selection.select_config([Path("same-run"), Path("same-run")], "dropout")


@pytest.mark.parametrize("section,key,value", [
    ("model", "hidden_dim", 1024),
    ("training", "batch_size", 32),
    ("training", "max_epochs", 60),
    ("decoding", "alpha", 0.0),
])
def test_search_does_not_mix_other_settings(monkeypatch, section, key, value):
    runs = [candidate(lr=0.001), candidate(lr=0.0003)]
    runs[1]["config"][section][key] = value
    with pytest.raises(ValueError, match="other than learning rate/dropout"):
        select_mocked(monkeypatch, runs, "dropout")


def test_selection_provenance_does_not_disqualify_matching_settings(monkeypatch):
    runs = [candidate(lr=0.001, bleu=19), candidate(lr=0.0003, bleu=20)]
    runs[1]["config"]["selection"] = {"purpose": "test-existing-provenance"}
    result = select_mocked(monkeypatch, runs, "dropout")
    assert result["selection"]["purpose"] == "dropout"
    assert result["training"]["lr"] == 0.0003


def test_dropout_search_rejects_attention_model(monkeypatch):
    with pytest.raises(ValueError, match="two base models"):
        select_mocked(monkeypatch, [candidate(kind="gru_attention", lr=0.001),
                                   candidate(kind="gru_attention", lr=0.0003)], "dropout")


@pytest.mark.parametrize("kind,lrs", [("gru", (0.001, 0.01)),
                                     ("transformer", (0.0003, 0.001))])
def test_dropout_search_rejects_unplanned_learning_rate(monkeypatch, kind, lrs):
    with pytest.raises(ValueError, match="frozen search budget"):
        select_mocked(monkeypatch, [candidate(kind=kind, lr=lr) for lr in lrs], "dropout")


@pytest.mark.parametrize("runs", [
    [candidate(lr=0.001), candidate(lr=0.0003), candidate(lr=0.001)],
    [candidate(lr=0.001), candidate(lr=0.001), candidate(lr=0.001, dropout=0.3)],
    [candidate(lr=0.001), candidate(lr=0.0001), candidate(lr=0.001, dropout=0.3)],
])
def test_attention_requires_exact_three_trial_layout(monkeypatch, runs):
    with pytest.raises(ValueError, match="two specified learning-rate runs"):
        select_mocked(monkeypatch, runs, "attention")


def test_attention_rejects_dropout_trial_using_losing_learning_rate(monkeypatch):
    runs = [candidate(lr=0.001, bleu=20), candidate(lr=0.0003, bleu=19),
            candidate(lr=0.0003, dropout=0.3, bleu=21)]
    with pytest.raises(ValueError, match="winning learning rate"):
        select_mocked(monkeypatch, runs, "attention")


def test_attention_can_keep_original_dropout_when_third_trial_loses(monkeypatch):
    runs = [candidate(lr=0.001, bleu=20), candidate(lr=0.0003, bleu=19),
            candidate(lr=0.001, dropout=0.3, bleu=18)]
    result = select_mocked(monkeypatch, runs, "attention")
    assert result["model"]["type"] == "gru_attention"
    assert result["model"]["dropout"] == 0.2
    assert result["training"]["lr"] == 0.001
