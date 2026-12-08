"""Protocol and cached-output safeguards, using only temporary synthetic files."""

import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from decode import DecodeResult
from evaluate import evaluate, freeze_protocol, score_saved, validate_protocol
from utils import file_sha256


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def validation_rows(self):
        return [dict(model=model, beam_width=width, checkpoint_sha256=f"sha_{model}",
                     split="validation", data_fingerprint="fixture_fingerprint", max_length=80,
                     alpha=.6, seed=42, bleu4=10.0 + (width == 3))
                for model in ("gru", "transformer", "gru_attention") for width in (1, 3, 5)]

    def write_rows(self, rows):
        paths = []
        for index, row in enumerate(rows):
            path = self.root / f"validation_{index}.json"
            path.write_text(json.dumps(row), encoding="utf-8")
            paths.append(path)
        return paths

    def test_complete_nine_conditions_freeze_with_evidence_and_no_overwrite(self):
        rows = self.validation_rows()
        paths = self.write_rows(rows)
        output = self.root / "protocol.json"
        protocol = freeze_protocol(paths, output)
        self.assertEqual(len(protocol["conditions"]), 9)
        self.assertEqual(protocol["recommended_width_by_validation"], {m: 3 for m in ("gru", "transformer", "gru_attention")})
        for evidence, path in zip(protocol["validation_evidence"], paths):
            self.assertEqual(evidence["sha256"], file_sha256(path))
        validate_protocol(protocol, rows[0])
        with self.assertRaises(FileExistsError):
            freeze_protocol(paths, output)

    def test_missing_duplicated_or_test_results_cannot_freeze(self):
        rows = self.validation_rows()
        cases = [rows[:-1], rows[:-1] + [copy.deepcopy(rows[0])]]
        test_rows = copy.deepcopy(rows)
        test_rows[0]["split"] = "test"
        cases.append(test_rows)
        incomplete_rows = copy.deepcopy(rows)
        del incomplete_rows[0]["bleu4"]
        cases.append(incomplete_rows)
        for index, case in enumerate(cases):
            with self.subTest(index=index), self.assertRaises(ValueError):
                freeze_protocol(self.write_rows(case), self.root / f"bad_{index}.json")

    def test_three_greedy_second_seed_results_can_freeze_only_explicit_replication(self):
        rows = [dict(row, seed=2026, checkpoint_sha256=row["checkpoint_sha256"] + "_seed2026")
                for row in self.validation_rows() if row["beam_width"] == 1]
        paths = self.write_rows(rows)
        with self.assertRaises(ValueError):
            freeze_protocol(paths, self.root / "not_explicit.json")
        protocol = freeze_protocol(paths, self.root / "replication.json", greedy_replication=True)
        self.assertEqual(len(protocol["conditions"]), 3)
        self.assertEqual({row["seed"] for row in protocol["conditions"]}, {2026})
        self.assertEqual({row["beam_width"] for row in protocol["conditions"]}, {1})
        for row in rows:
            validate_protocol(protocol, dict(row, split="test"))
        with self.assertRaises(ValueError):
            validate_protocol(protocol, dict(rows[0], split="test", beam_width=3))

    def test_greedy_replication_rejects_mixed_seeds(self):
        rows = [dict(row, seed=2026) for row in self.validation_rows() if row["beam_width"] == 1]
        rows[-1]["seed"] = 42
        with self.assertRaisesRegex(ValueError, "seed"):
            freeze_protocol(self.write_rows(rows), self.root / "mixed_seeds.json", greedy_replication=True)

    def test_validation_checkpoints_data_seed_and_decode_settings_must_agree(self):
        for field, value in (("checkpoint_sha256", "different_weights"),
                             ("data_fingerprint", "different_vocab"), ("seed", 2026),
                             ("max_length", 81), ("alpha", .9)):
            with self.subTest(field=field):
                rows = self.validation_rows()
                rows[0][field] = value
                with self.assertRaises(ValueError):
                    freeze_protocol(self.write_rows(rows), self.root / f"bad_{field}.json")

    def test_final_conditions_cannot_change_after_freeze(self):
        rows = self.validation_rows()
        protocol = freeze_protocol(self.write_rows(rows), self.root / "protocol.json")
        for field, value in (("checkpoint_sha256", "other_weights"),
                             ("data_fingerprint", "other_data"), ("max_length", 70),
                             ("alpha", .7), ("beam_width", 2), ("model", "other_model"), ("seed", 2026)):
            metadata = dict(rows[0], split="test")
            metadata[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_protocol(protocol, metadata)
        with self.assertRaises(ValueError):
            validate_protocol(dict(protocol, schema_version=0), rows[0])

    def test_nonfinite_scores_and_invalid_decoding_values_cannot_freeze(self):
        for index, (field, value) in enumerate((("bleu4", float("nan")), ("bleu4", float("inf")),
                                               ("bleu4", -1), ("bleu4", 101), ("max_length", 0),
                                               ("max_length", 1.5), ("alpha", float("nan")),
                                               ("alpha", -.1))):
            rows = self.validation_rows()
            for row in rows:
                row[field] = value
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                freeze_protocol(self.write_rows(rows), self.root / f"invalid_{index}.json")

    def prediction_fixture(self, split="validation"):
        rows = [dict(id="sample-0", prediction="a <unk> runs", reference="a dachshund runs"),
                dict(id="sample-1", prediction="a child stands", reference="a child stands")]
        predictions = self.root / "predictions.jsonl"
        predictions.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        metadata = self.root / "generation.json"
        metadata.write_text(json.dumps({"split": split, "prediction_sha256": file_sha256(predictions),
                                        "model": "gru", "beam_width": 1}), encoding="utf-8")
        return predictions, metadata, rows

    def test_cache_sha_rejects_changed_predictions_before_scoring(self):
        predictions, metadata, _ = self.prediction_fixture()
        predictions.write_text(predictions.read_text(encoding="utf-8") + "\n", encoding="utf-8")
        with patch("evaluate.score_texts") as scorer:
            with self.assertRaises(ValueError):
                score_saved(predictions, metadata, self.root / "metrics.json", skip_bertscore=True)
            scorer.assert_not_called()

    def test_cached_scoring_preserves_raw_references_ids_and_metadata(self):
        predictions, metadata, rows = self.prediction_fixture()
        metric_result = {"bleu1": 20.0, "bleu2": 15.0, "bleu4": 5.0, "rougeL": .3, "bertscore_f1": .4}
        output = self.root / "metrics.json"
        with patch("evaluate.score_texts", return_value=metric_result) as scorer:
            result = score_saved(predictions, metadata, output, bert_device="cpu")
        scorer.assert_called_once_with([row["prediction"] for row in rows], [row["reference"] for row in rows],
                                       include_bertscore=True, bert_device="cpu")
        self.assertEqual(result["prediction_ids"], ["sample-0", "sample-1"])
        self.assertEqual(result["prediction_sha256"], file_sha256(predictions))
        self.assertEqual(result["model"], "gru")
        self.assertGreaterEqual(result["metric_seconds"], 0)
        self.assertTrue(output.exists())
        with self.assertRaises(FileExistsError):
            score_saved(predictions, metadata, output)

    def test_final_test_cannot_skip_bertscore(self):
        predictions, metadata, _ = self.prediction_fixture(split="test")
        with patch("evaluate.score_texts") as scorer:
            with self.assertRaises(ValueError):
                score_saved(predictions, metadata, self.root / "metrics.json", skip_bertscore=True)
            scorer.assert_not_called()

    def trace_fixture(self):
        """All sources/checkpoints/generation are fabricated test fixtures."""
        checkpoint_path = self.root / "fixture_best.pt"
        checkpoint_path.write_bytes(b"mock checkpoint; not a trained model")
        saved = {"kind": "best", "data_fingerprint": "synthetic", "model_state": {},
                 "config": {"model": {"type": "gru_attention"}, "training": {"seed": 42},
                            "data": {"path": str(self.root)}, "decoding": {"alpha": .4, "max_length": 8}}}
        class FixtureVocabulary:
            itos = ["<pad>", "<unk>", "<bos>", "<eos>", "a", "cat", "walks"]
            def __len__(self):
                return len(self.itos)
            def decode(self, tokens):
                return [self.itos[t] for t in tokens if t not in (0, 2, 3)]
        records = [{"id": str(index), "src_ids": [2, 5, 3], "src_length": 1,
                    "source": "Katze", "reference": "a cat", "src_tokens": ["Katze"],
                    "tgt_tokens": ["a", "cat"]} for index in range(2)]
        prepared = SimpleNamespace(fingerprint="synthetic", manifest={"revision": "fixture", "max_decode_length": 8},
                                   src_vocab=FixtureVocabulary(), tgt_vocab=FixtureVocabulary(),
                                   splits={"validation": records})
        args = SimpleNamespace(output=str(self.root / "output"), checkpoint=str(checkpoint_path),
                               data=None, split="validation", beam_width=1, device="cpu", bert_device=None,
                               timing_repeats=2, attention=True, protocol=None, skip_bertscore=True)
        return saved, prepared, args

    def test_attention_trace_is_outside_timing_and_uses_saved_alpha(self):
        saved, prepared, args = self.trace_fixture()
        trace_flags = []
        def fake_generate(model, src, lengths, **kwargs):
            traced = kwargs.get("return_attention", False)
            trace_flags.append(traced)
            self.assertEqual(kwargs["alpha"], .4)
            rows = [torch.tensor([.0, 1., .0]), torch.tensor([.0, .0, 1.])] if traced else None
            return DecodeResult([4, 3], rows, True, -1.0, -1.0)
        with patch("evaluate.load_checkpoint", return_value=saved), \
             patch("evaluate.load_prepared", return_value=prepared), \
             patch("evaluate.build_model", return_value=torch.nn.Module()), \
             patch("evaluate.generate", side_effect=fake_generate), \
             patch("evaluate.score_texts", return_value={"bleu4": 1.0}):
            result = evaluate(args)
        # Two warmup sentences, then 2x2 timing runs, then two separate traces.
        self.assertEqual(trace_flags, [False] * 6 + [True] * 2)
        self.assertEqual(len(result["generation_seconds_repeats"]), 2)
        self.assertIn("attention_trace_seconds", result)
        rows = [json.loads(row) for row in (Path(args.output) / "predictions.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(rows[0]["token_ids"], [4, 3])
        self.assertEqual(len(rows[0]["attention"]), len(rows[0]["token_ids"]))

    def test_attention_trace_that_changes_tokens_is_rejected(self):
        saved, prepared, args = self.trace_fixture()
        def fake_generate(model, src, lengths, **kwargs):
            traced = kwargs.get("return_attention", False)
            return DecodeResult([5, 3] if traced else [4, 3], None, True, -1.0, -1.0)
        with patch("evaluate.load_checkpoint", return_value=saved), \
             patch("evaluate.load_prepared", return_value=prepared), \
             patch("evaluate.build_model", return_value=torch.nn.Module()), \
             patch("evaluate.generate", side_effect=fake_generate), \
             patch("evaluate.score_texts") as scorer:
            with self.assertRaisesRegex(RuntimeError, "changed generated tokens"):
                evaluate(args)
            scorer.assert_not_called()


if __name__ == "__main__":
    unittest.main()
