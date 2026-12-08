"""Metric contract tests without downloading or running a BERTScore model."""

import math
import inspect
import os
import sys
import types
import unittest
from unittest.mock import Mock, patch

import torch

from metrics import BERT_MODEL, bleu_scores, score_texts


def mocked_bert():
    package = types.ModuleType("bert_score")
    package.score = Mock(return_value=(torch.tensor([.95, .95]), torch.tensor([.05, .05]),
                                      torch.tensor([.2, .8])))
    utilities = types.ModuleType("bert_score.utils")
    utilities.model2layers = {BERT_MODEL: 18}
    return package, utilities


class MetricTests(unittest.TestCase):
    def test_installed_bertscore_import_and_default_parameters_without_model_download(self):
        os.environ.setdefault("USE_TF", "0")
        os.environ.setdefault("USE_FLAX", "0")
        from bert_score import score
        from bert_score.utils import model2layers
        parameters = inspect.signature(score).parameters
        for name in ("idf", "rescale_with_baseline", "all_layers", "use_fast_tokenizer"):
            self.assertIs(parameters[name].default, False)
        self.assertIsNone(parameters["num_layers"].default)
        self.assertEqual(parameters["batch_size"].default, 64)
        self.assertEqual(model2layers[BERT_MODEL], 18)

    def test_bleu_is_corpus_cumulative_with_global_brevity_penalty(self):
        refs = ["the cat is on the mat", "a dog runs fast"]
        hyps = ["the cat is on the mat", "a dog runs"]
        scores = bleu_scores(hyps, refs)
        # All candidate n-grams match; lengths 9 and 10 produce one corpus BP.
        expected = 100.0 * math.exp(1.0 - 10.0 / 9.0)
        for n in (1, 2, 4):
            self.assertAlmostEqual(scores[f"bleu{n}"], expected, places=6)
            signature = scores["bleu_signatures"][f"bleu{n}"]
            for component in ("case:mixed", "eff:no", "tok:13a", "smooth:exp", f"max_order:{n}"):
                self.assertIn(component, signature)
        mean_sentence_bleu1 = (100.0 + 100.0 * math.exp(1 - 4 / 3)) / 2
        self.assertNotAlmostEqual(scores["bleu1"], mean_sentence_bleu1, places=5)

    def test_bleu_keeps_case_and_high_orders_are_not_ngram_precision(self):
        scores = bleu_scores(["The cat is on the mat"], ["the cat is on the mat"])
        self.assertAlmostEqual(scores["bleu1"], 100 * 5 / 6)
        expected_bleu2 = 100 * math.sqrt((5 / 6) * (4 / 5))
        self.assertAlmostEqual(scores["bleu2"], expected_bleu2)
        self.assertNotAlmostEqual(scores["bleu2"], 80.0)

    def test_rouge_is_sentence_f1_arithmetic_mean(self):
        scores = score_texts(["a b", "a b c d"], ["a c", "a b c d"], include_bertscore=False)
        self.assertEqual(scores["rougeL_per_sentence"], [.5, 1.0])
        self.assertEqual(scores["rougeL"], .75)
        self.assertFalse(scores["complete_five_metrics"])
        self.assertIsNone(scores["bertscore_f1"])

    def test_bertscore_uses_required_backbone_defaults_and_mean_of_sentence_f1(self):
        package, utilities = mocked_bert()
        hyps = ["a <unk> is running", "a child stands"]
        refs = ["a dachshund is running", "a child stands"]
        with patch.dict(sys.modules, {"bert_score": package, "bert_score.utils": utilities}):
            result = score_texts(hyps, refs)
        package.score.assert_called_once_with(hyps, refs, model_type="microsoft/deberta-large-mnli",
                                              lang="en", verbose=True)
        self.assertAlmostEqual(result["bertscore_f1"], .5)
        self.assertTrue(result["complete_five_metrics"])
        self.assertEqual(result["metric_config"]["bertscore_auto_layer"], 18)
        # P/R tensors deliberately differ: averaging P/R then taking F1 is wrong.
        self.assertNotAlmostEqual(result["bertscore_f1"], 2 * .95 * .05 / (.95 + .05))
        self.assertAlmostEqual(result["bertscore_f1_per_sentence"][0], .2)
        self.assertAlmostEqual(result["bertscore_f1_per_sentence"][1], .8)

    def test_cpu_override_does_not_change_other_bertscore_options(self):
        package, utilities = mocked_bert()
        with patch.dict(sys.modules, {"bert_score": package, "bert_score.utils": utilities}):
            result = score_texts(["one", "two"], ["one", "two"], bert_device="cpu")
        kwargs = package.score.call_args.kwargs
        self.assertEqual(kwargs, {"model_type": BERT_MODEL, "lang": "en", "verbose": True, "device": "cpu"})
        self.assertEqual(result["metric_config"]["bertscore_device_override"], "cpu")

    def test_alignment_and_string_inputs_are_required(self):
        with self.assertRaises(ValueError):
            bleu_scores([], [])
        with self.assertRaises(ValueError):
            score_texts(["one"], ["one", "two"], include_bertscore=False)
        with self.assertRaises(TypeError):
            bleu_scores([["tokens"]], ["reference"])


if __name__ == "__main__":
    unittest.main()
