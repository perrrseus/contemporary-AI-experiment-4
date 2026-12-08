"""Analyze cached artifacts only: no training, model loading, or downloads."""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
from pathlib import Path
import random
from typing import Any, Mapping, Sequence

from data import load_prepared
from metrics import bleu_scores
from utils import atomic_text, file_sha256, project_path, write_json


def read_predictions(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    if not rows or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Predictions must be nonempty and have unique sample ids.")
    for row in rows:
        if not isinstance(row.get("prediction"), str) or not isinstance(row.get("reference"), str):
            raise ValueError("Each prediction needs text and its original reference.")
    return rows


def _read_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def verify_cached_pair(prediction_path, rows, metrics):
    if metrics.get("prediction_sha256") != file_sha256(prediction_path):
        raise ValueError("Metrics do not belong to this prediction file (SHA256 mismatch).")
    if metrics.get("prediction_ids") != [row["id"] for row in rows]:
        raise ValueError("Metrics prediction order differs from the cached rows.")
    f1 = metrics.get("bertscore_f1_per_sentence")
    if f1 is not None and (len(f1) != len(rows) or any(not math.isfinite(float(x)) for x in f1)):
        raise ValueError("BERTScore per-sentence values are missing, nonfinite or misaligned.")


def length_summary(rows: Sequence[Mapping[str, Any]], metrics: Mapping[str, Any],
                   thresholds: Sequence[int]) -> dict[str, Any]:
    """Recompute corpus BLEU in each bucket; never average sentence BLEU."""
    if len(thresholds) != 2 or thresholds[0] > thresholds[1]:
        raise ValueError("Expected the two ordered training-set length thresholds.")
    f1 = metrics.get("bertscore_f1_per_sentence")
    if f1 is not None and len(f1) != len(rows):
        raise ValueError("BERTScore values are not aligned to prediction rows.")
    indices = {"short": [], "medium": [], "long": []}
    for index, row in enumerate(rows):
        length = int(row["source_length"])
        if length < 0:
            raise ValueError("Source token length must be nonnegative.")
        bucket = "short" if length <= thresholds[0] else "medium" if length <= thresholds[1] else "long"
        indices[bucket].append(index)
    result = {
        "thresholds": list(thresholds),
        "threshold_source": "training source token lengths excluding BOS/EOS/PAD",
        "rule": "short <= q1; q1 < medium <= q2; long > q2",
        "bertscore_available": f1 is not None,
        "groups": {},
    }
    for name, positions in indices.items():
        selected = [rows[i] for i in positions]
        bleu = bleu_scores([row["prediction"] for row in selected], [row["reference"] for row in selected]) if selected else {}
        lengths = [int(row["source_length"]) for row in selected]
        denominator = sum(lengths)
        oov = sum(float(row["src_oov_rate"]) * int(row["source_length"]) for row in selected)
        result["groups"][name] = {
            "count": len(selected), "ids": [row["id"] for row in selected],
            "bleu4": bleu.get("bleu4"),
            "bleu4_signature": bleu.get("bleu_signatures", {}).get("bleu4"),
            "bertscore_f1": sum(float(f1[i]) for i in positions) / len(positions) if positions and f1 is not None else None,
            "source_token_oov_rate": oov / denominator if denominator else None,
        }
    return result


def analyze_length(prediction_path, metrics_path, data_path, output):
    rows = read_predictions(prediction_path)
    metrics = _read_json(metrics_path)
    verify_cached_pair(prediction_path, rows, metrics)
    prepared = load_prepared(data_path)
    if prepared.fingerprint != metrics.get("data_fingerprint"):
        raise ValueError("Cached metrics and prepared data have different fingerprints.")
    split = metrics.get("split")
    if split not in ("validation", "test"):
        raise ValueError("Length analysis expects validation or test predictions.")
    expected_rows = prepared.splits[split]
    if [row["id"] for row in rows] != [row["id"] for row in expected_rows]:
        raise ValueError("Predictions must cover the complete split in original order.")
    for prediction, original in zip(rows, expected_rows):
        if prediction["source_length"] != original["src_length"] or prediction["reference"] != original["reference"]:
            raise ValueError("Cached lengths/references disagree with the prepared split.")
    result = length_summary(rows, metrics, prepared.manifest["length_thresholds"])
    result.update({"data_fingerprint": prepared.fingerprint, "split": split,
                   "prediction_sha256": file_sha256(prediction_path),
                   "metrics_sha256": file_sha256(metrics_path)})
    write_json(output, result)
    return result


def _pyplot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def plot_curves(run_dir, output):
    """Render observed epochs only; interrupted epochs remain in checkpoints."""
    path = Path(run_dir) / "metrics.csv"
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("No completed epochs are available to plot.")
    epochs = [int(row["epoch"]) for row in rows]
    if epochs != sorted(set(epochs)):
        raise ValueError("Epoch log contains duplicated or out-of-order epochs.")
    losses = [float(row["train_loss"]) for row in rows]
    val_losses = [float(row["validation_loss"]) for row in rows]
    bleu = [float(row["validation_bleu4"]) for row in rows]
    seconds, running = [], 0.0
    for row in rows:
        running += float(row["train_seconds"])
        seconds.append(running)
    if any(not math.isfinite(value) for sequence in (losses, val_losses, bleu, seconds) for value in sequence):
        raise ValueError("Training log contains nonfinite curve values.")
    plt = _pyplot()
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.6), constrained_layout=True)
    axes[0].plot(epochs, losses, label="Train CE")
    axes[0].plot(epochs, val_losses, label="Validation CE")
    axes[0].set(xlabel="Epoch", ylabel="Loss / non-PAD target token", title="Fitting and generalization")
    axes[0].legend()
    axes[1].plot(seconds, bleu, marker="o", markersize=3)
    axes[1].set(xlabel="Cumulative training time (s), excluding validation", ylabel="Validation corpus BLEU-4",
                title="Quality versus training cost")
    for axis in axes:
        axis.grid(alpha=.25)
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=180)
    plt.close(figure)
    return {"completed_epochs": len(rows), "metrics_sha256": file_sha256(path), "output": str(destination)}


def attention_axes(row: Mapping[str, Any]):
    """Resolve actual generated/source tokens against saved attention dimensions."""
    import numpy as np
    if row.get("attention") is None:
        raise ValueError("No actual decoding attention was saved for this sample; generate with --attention.")
    matrix = np.asarray(row["attention"], dtype=float)
    if matrix.ndim != 2 or min(matrix.shape) == 0 or not np.isfinite(matrix).all() or (matrix < -1e-7).any():
        raise ValueError("Expected a finite, nonnegative [generated, source] attention matrix.")
    if not np.allclose(matrix.sum(axis=1), 1.0, atol=1e-4):
        raise ValueError("Saved decoding attention rows do not sum to one.")
    source = list(row["source_tokens"])
    if matrix.shape[1] == len(source) + 2:
        source = ["<bos>", *source, "<eos>"]
    if matrix.shape[1] != len(source):
        raise ValueError("Source token labels do not align with saved attention columns.")
    generated = list(row["tokens"])
    if matrix.shape[0] == len(generated) + 1 and row.get("ended"):
        generated.append("<eos>")
    if matrix.shape[0] != len(generated):
        raise ValueError("Generated token labels do not align with saved attention rows.")
    source_positions = [i for i, token in enumerate(source) if token != "<pad>"]
    target_positions = [i for i, token in enumerate(generated) if token not in ("<pad>", "<bos>")]
    if not source_positions or not target_positions:
        raise ValueError("Attention heatmap has no visible source or generated tokens.")
    return (matrix[np.ix_(target_positions, source_positions)],
            [source[i] for i in source_positions], [generated[i] for i in target_positions])


def plot_heatmap(prediction_path, sample_id, output):
    rows = read_predictions(prediction_path)
    selected = [row for row in rows if row["id"] == sample_id]
    if len(selected) != 1:
        raise ValueError(f"Sample {sample_id!r} was not found exactly once.")
    matrix, source, generated = attention_axes(selected[0])
    plt = _pyplot()
    figure, axis = plt.subplots(figsize=(max(5.0, .4 * len(source)), max(3.5, .35 * len(generated))),
                                constrained_layout=True)
    heatmap = axis.imshow(matrix, aspect="auto", cmap="viridis", vmin=0, vmax=1)
    axis.set_xticks(range(len(source)), source, rotation=60, ha="right")
    axis.set_yticks(range(len(generated)), generated)
    axis.set(xlabel="German source tokens (PAD excluded)", ylabel="Actual generated English tokens",
             title=f"Autoregressive attention: {sample_id}; EOS included when generated")
    figure.colorbar(heatmap, ax=axis, label="Attention weight")
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=180)
    plt.close(figure)
    return {"sample_id": sample_id, "shape": list(matrix.shape), "output": str(destination)}


def make_cases(prediction_path, output, seed=42, count=30, baseline_path=None):
    if count < 1:
        raise ValueError("Case count must be positive.")
    rows = read_predictions(prediction_path)
    baseline = {}
    if baseline_path is not None:
        baseline_rows = read_predictions(baseline_path)
        baseline = {row["id"]: row for row in baseline_rows}
        if set(baseline) != {row["id"] for row in rows}:
            raise ValueError("Baseline and candidate must cover the same sample ids.")
        for row in rows:
            other = baseline[row["id"]]
            if (row.get("source"), row["reference"]) != (other.get("source"), other["reference"]):
                raise ValueError("Baseline source/reference differs from candidate.")
    positions = sorted(random.Random(seed).sample(range(len(rows)), min(count, len(rows))))
    cases = []
    for position in positions:
        row = rows[position]
        cases.append({"id": row["id"], "source": row.get("source"), "reference": row["reference"],
                      "prediction": row["prediction"], "baseline_prediction": baseline[row["id"]]["prediction"] if baseline else None,
                      "source_length": row.get("source_length"), "assessment": "unreviewed",
                      "error_types": [], "notes": "", "display_selection_reason": ""})
    result = {"selection_seed": seed, "selection_method": "uniform sample without replacement; original order preserved",
              "population_count": len(rows), "requested_count": count, "selected_count": len(cases),
              "prediction_sha256": file_sha256(prediction_path),
              "baseline_prediction_sha256": file_sha256(baseline_path) if baseline_path else None,
              "error_type_suggestions": ["omission", "repetition", "entity_or_number", "word_order", "lexical_choice", "early_eos", "other"],
              "interpretation": "Manual review only; inspect both successes and failures. Attention is not a causal explanation.",
              "cases": cases}
    write_json(output, result)
    return result


def compare_metrics(metric_paths, output):
    """Summarize matched decoding conditions; timing ratios use each own Greedy."""
    if not metric_paths:
        raise ValueError("At least one metrics file is required.")
    rows = [_read_json(path) for path in metric_paths]
    keys = ("split", "data_fingerprint", "max_length", "alpha", "seed", "batch_size", "device",
            "timing_repeats", "timing_scope", "metric_config", "versions", "complete_five_metrics", "prediction_ids")
    for key in keys:
        if any(key not in row for row in rows):
            raise ValueError(f"Missing comparison setting: {key}")
        if any(row[key] != rows[0][key] for row in rows[1:]):
            raise ValueError(f"Cannot compare incompatible {key} settings.")
    identities = [(row["model"], row["beam_width"]) for row in rows]
    if len(set(identities)) != len(identities):
        raise ValueError("Duplicate model/beam conditions.")
    greedy = {row["model"]: row for row in rows if row["beam_width"] == 1}
    for row in rows:
        if row["model"] not in greedy:
            raise ValueError(f"Missing same-model Greedy timing for {row['model']}.")
        if row["checkpoint_sha256"] != greedy[row["model"]]["checkpoint_sha256"]:
            raise ValueError("Same-model decoding conditions used different checkpoints.")
        if not math.isfinite(float(row["generation_seconds"])) or float(row["generation_seconds"]) <= 0:
            raise ValueError("Generation timings must be finite and positive.")
    columns = ["model", "seed", "beam_width", "bleu1", "bleu2", "bleu4", "rougeL", "bertscore_f1",
               "mean_generated_length", "generation_seconds", "milliseconds_per_sentence", "relative_to_greedy",
               "generated_reference_length_ratio", "unfinished_fraction", "complete_five_metrics", "split", "checkpoint_sha256"]
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=columns)
    writer.writeheader()
    summaries = []
    for row in sorted(rows, key=lambda item: (item["model"], item["beam_width"])):
        summary = {key: row.get(key) for key in columns}
        summary["relative_to_greedy"] = float(row["generation_seconds"]) / float(greedy[row["model"]]["generation_seconds"])
        writer.writerow(summary)
        summaries.append(summary)
    atomic_text(output, stream.getvalue())
    write_json(str(output) + ".provenance.json", {
        "compatibility": {key: rows[0][key] for key in keys if key != "prediction_ids"},
        "sources": [{"path": str(Path(path).resolve()), "sha256": file_sha256(path)} for path in metric_paths],
        "timing_ratio": "same-model generation_seconds / its Greedy generation_seconds",
        "units": {"bleu": "0-100", "rougeL": "raw F1", "bertscore_f1": "raw F1"},
    })
    return summaries


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    curves = sub.add_parser("curves")
    curves.add_argument("--run", required=True)
    curves.add_argument("--output", required=True)
    length = sub.add_parser("length")
    length.add_argument("--predictions", required=True)
    length.add_argument("--metrics", required=True)
    length.add_argument("--data", default="data/processed")
    length.add_argument("--output", required=True)
    heatmap = sub.add_parser("heatmap")
    heatmap.add_argument("--predictions", required=True)
    heatmap.add_argument("--sample-id", required=True)
    heatmap.add_argument("--output", required=True)
    cases = sub.add_parser("cases")
    cases.add_argument("--predictions", required=True)
    cases.add_argument("--baseline-predictions")
    cases.add_argument("--seed", type=int, default=42)
    cases.add_argument("--count", type=int, default=30)
    cases.add_argument("--output", required=True)
    compare = sub.add_parser("compare")
    compare.add_argument("--metrics", nargs="+", required=True)
    compare.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    if args.command == "curves":
        result = plot_curves(project_path(args.run), project_path(args.output))
    elif args.command == "length":
        result = analyze_length(project_path(args.predictions), project_path(args.metrics), project_path(args.data), project_path(args.output))
    elif args.command == "heatmap":
        result = plot_heatmap(project_path(args.predictions), args.sample_id, project_path(args.output))
    elif args.command == "cases":
        result = make_cases(project_path(args.predictions), project_path(args.output), args.seed, args.count,
                            project_path(args.baseline_predictions) if args.baseline_predictions else None)
    else:
        result = compare_metrics([project_path(path) for path in args.metrics], project_path(args.output))
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
