"""Analysis tests use invented tiny fixtures; none are experimental results."""
import copy
import csv
import json

import numpy as np
import pytest

from analyze import (attention_axes, compare_metrics, length_summary, make_cases,
                     plot_curves, plot_heatmap, read_predictions, verify_cached_pair)
from utils import file_sha256


def row(sample_id="test:0", length=3):
    return {"id": sample_id, "source": "Ein Mann .", "reference": "A man walks outside .",
            "prediction": "A man walks outside .", "source_length": length, "src_oov_rate": 0.,
            "source_tokens": ["Ein", "Mann", "."], "tokens": ["A", "man", "<eos>"],
            "ended": True, "attention": [[0., .8, .2, 0., 0.], [0., .1, .9, 0., 0.], [0., 0., 0., 0., 1.]]}


def write_predictions(path, rows):
    path.write_text("".join(json.dumps(item) + "\n" for item in rows), encoding="utf-8")


def test_length_buckets_use_frozen_boundaries_and_preserve_missing_f1():
    rows = [row("test:0", 3), row("test:1", 5), row("test:2", 8)]
    result = length_summary(rows, {"bertscore_f1_per_sentence": [.5, .7, .9]}, [3, 5])
    assert [result["groups"][name]["count"] for name in ("short", "medium", "long")] == [1, 1, 1]
    assert result["groups"]["medium"]["bertscore_f1"] == .7
    assert result["groups"]["short"]["bleu4"] == pytest.approx(100.)
    missing = length_summary(rows, {"bertscore_f1_per_sentence": None}, [3, 3])
    assert missing["groups"]["medium"]["count"] == 0
    assert missing["groups"]["medium"]["bleu4"] is None
    assert missing["groups"]["long"]["bertscore_f1"] is None


def test_pair_verification_prevents_wrong_metrics_alignment(tmp_path):
    path = tmp_path / "predictions.jsonl"
    rows = [row()]
    write_predictions(path, rows)
    metrics = {"prediction_sha256": file_sha256(path), "prediction_ids": ["test:0"], "bertscore_f1_per_sentence": [.8]}
    verify_cached_pair(path, rows, metrics)
    wrong = dict(metrics, prediction_ids=["test:9"])
    with pytest.raises(ValueError, match="order"):
        verify_cached_pair(path, rows, wrong)
    write_predictions(path, [dict(row(), prediction="changed")])
    with pytest.raises(ValueError, match="SHA256"):
        verify_cached_pair(path, rows, metrics)


def test_attention_labels_actual_generation_eos_and_source_specials():
    matrix, source, target = attention_axes(row())
    assert matrix.shape == (3, 5)
    assert source == ["<bos>", "Ein", "Mann", ".", "<eos>"]
    assert target == ["A", "man", "<eos>"]
    value = row()
    value["tokens"] = ["A", "man"]
    assert attention_axes(value)[2][-1] == "<eos>"
    value["source_tokens"] = ["<bos>", "Ein", "Mann", ".", "<eos>", "<pad>"]
    value["attention"] = [weights + [0.] for weights in value["attention"]]
    assert attention_axes(value)[0].shape == (3, 5)
    value["attention"][0][0] = 8
    with pytest.raises(ValueError, match="sum"):
        attention_axes(value)


def test_attention_rejects_missing_or_mislabeled_weights():
    with pytest.raises(ValueError, match="No actual"):
        attention_axes(dict(row(), attention=None))
    with pytest.raises(ValueError, match="Source token"):
        attention_axes(dict(row(), source_tokens=[]))
    with pytest.raises(ValueError, match="Generated token"):
        attention_axes(dict(row(), tokens=["one"], ended=False))


def test_case_selection_reproducible_and_not_auto_labeled(tmp_path):
    rows = [row(f"test:{i}") for i in range(12)]
    path, baseline = tmp_path / "pred.jsonl", tmp_path / "baseline.jsonl"
    write_predictions(path, rows)
    write_predictions(baseline, [dict(value, prediction="baseline") for value in rows])
    first = make_cases(path, tmp_path / "one.json", count=5, baseline_path=baseline)
    second = make_cases(path, tmp_path / "two.json", count=5, baseline_path=baseline)
    assert first == second
    assert first["selected_count"] == 5
    assert all(item["assessment"] == "unreviewed" and item["error_types"] == [] for item in first["cases"])
    assert all(item["baseline_prediction"] == "baseline" for item in first["cases"])
    write_predictions(baseline, rows[:-1])
    with pytest.raises(ValueError, match="same sample ids"):
        make_cases(path, tmp_path / "bad.json", baseline_path=baseline)


def test_plots_render_from_tiny_cached_fixtures(tmp_path):
    path = tmp_path / "predictions.jsonl"
    write_predictions(path, [row()])
    plot_heatmap(path, "test:0", tmp_path / "attention.png")
    (tmp_path / "metrics.csv").write_text(
        "epoch,train_loss,validation_loss,validation_bleu4,train_seconds\n1,4,5,3,1\n2,3,4,5,1\n", encoding="utf-8")
    plot_curves(tmp_path, tmp_path / "curves.png")
    assert (tmp_path / "attention.png").stat().st_size > 1000
    assert (tmp_path / "curves.png").stat().st_size > 1000


def metric_fixture(model="gru", beam=1):
    return {"model": model, "beam_width": beam, "split": "test", "data_fingerprint": "fixture-data",
            "max_length": 80, "alpha": .6, "seed": 42, "batch_size": 1, "device": "cpu",
            "timing_repeats": 3, "timing_scope": "generation", "metric_config": {"tokenize": "13a"},
            "versions": {"sacrebleu": "test"}, "complete_five_metrics": True, "prediction_ids": ["test:0"],
            "checkpoint_sha256": f"fixture-{model}", "generation_seconds": float(beam),
            "bleu1": 50., "bleu2": 40., "bleu4": 30., "rougeL": .4, "bertscore_f1": .5,
            "mean_generated_length": 5., "milliseconds_per_sentence": 1.,
            "generated_reference_length_ratio": 1., "unfinished_fraction": 0.}


def test_compare_uses_each_models_own_greedy(tmp_path):
    rows = [metric_fixture(), metric_fixture(beam=3), metric_fixture("transformer"), metric_fixture("transformer", 5)]
    rows[2]["generation_seconds"] = 2.
    rows[3]["generation_seconds"] = 8.
    paths = []
    for i, value in enumerate(rows):
        path = tmp_path / f"metrics{i}.json"
        path.write_text(json.dumps(value), encoding="utf-8")
        paths.append(path)
    summary = compare_metrics(paths, tmp_path / "summary.csv")
    ratios = {(value["model"], value["beam_width"]): value["relative_to_greedy"] for value in summary}
    assert ratios[("gru", 3)] == 3.
    assert ratios[("transformer", 5)] == 4.
    assert (tmp_path / "summary.csv.provenance.json").exists()


@pytest.mark.parametrize("changed", [{"split": "validation"}, {"data_fingerprint": "other"},
                                    {"checkpoint_sha256": "other"}, {"seed": 2026},
                                    {"device": "cuda"}, {"metric_config": {"tokenize": "different"}}])
def test_compare_rejects_incompatible_conditions(tmp_path, changed):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_text(json.dumps(metric_fixture()), encoding="utf-8")
    value = metric_fixture(beam=3)
    value.update(changed)
    b.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(ValueError):
        compare_metrics([a, b], tmp_path / "bad.csv")


def test_compare_requires_matching_greedy_and_unique_rows(tmp_path):
    path = tmp_path / "beam.json"
    path.write_text(json.dumps(metric_fixture(beam=3)), encoding="utf-8")
    with pytest.raises(ValueError, match="Greedy"):
        compare_metrics([path], tmp_path / "bad.csv")
    with pytest.raises(ValueError, match="Duplicate"):
        compare_metrics([path, path], tmp_path / "duplicate.csv")
