"""Finite-state decoder tests expose beam bookkeeping and EOS mistakes."""

import math
import unittest

import torch
from torch import nn

from decode import generate, greedy_search, length_normalized_score
from models import build_model


class ToyDecoder(nn.Module):
    """A prefix-dependent model with known path probabilities."""

    def __init__(self, distributions, attention=False):
        super().__init__()
        self.distributions = distributions
        self.provide_attention = attention
        self.calls = []

    def encode(self, src, src_lengths):
        return {"source_width": src.shape[1]}

    def init_decode_state(self, memory):
        return ()

    def decode_step(self, token, state, memory):
        previous = token.item()
        if previous == 3:
            raise AssertionError("A completed EOS candidate must never be extended.")
        prefix = state + (() if previous == 2 else (previous,))
        self.calls.append(prefix)
        probabilities = self.distributions[prefix]
        logits = torch.full((1, 8), float("-inf"))
        for index, probability in probabilities.items():
            logits[0, index] = math.log(probability)
        attention = None
        if self.provide_attention:
            attention = torch.zeros(1, memory["source_width"])
            attention[0, min(len(prefix), memory["source_width"] - 1)] = 1
        return logits, prefix, attention


class DecodeTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(29)
        self.src = torch.tensor([[2, 5, 3]])
        self.lengths = torch.tensor([3])

    def test_beam_finds_better_path_than_greedy(self):
        model = ToyDecoder({(): {4: .6, 5: .4}, (4,): {3: .51, 6: .49},
                            (5,): {3: .99, 6: .01}})
        greedy = generate(model, self.src, self.lengths, max_length=2)
        beam = generate(model, self.src, self.lengths, beam_width=3, max_length=2)
        self.assertEqual(greedy.tokens, [4, 3])
        self.assertEqual(beam.tokens, [5, 3])
        self.assertGreater(beam.log_probability, greedy.log_probability)
        self.assertAlmostEqual(beam.log_probability, math.log(.4 * .99), places=6)

    def test_eos_candidates_are_retained_and_never_expanded(self):
        # The best finished path is created first; later paths must not overwrite it.
        model = ToyDecoder({(): {3: .6, 4: .4}, (4,): {3: .5, 5: .5}, (4, 5): {3: 1.0}})
        result = generate(model, self.src, self.lengths, beam_width=3, max_length=3, alpha=0.0)
        self.assertEqual(result.tokens, [3])
        self.assertTrue(result.ended)
        self.assertIn((4, 5), model.calls)

    def test_greedy_does_not_keep_a_low_probability_eos_side_branch(self):
        model = ToyDecoder({(): {4: .9, 3: .1}, (4,): {5: .9, 3: .1}})
        result = generate(model, self.src, self.lengths, beam_width=1, max_length=2)
        self.assertEqual(result.tokens, [4, 5])
        self.assertFalse(result.ended)

    def test_bos_pad_forbidden_but_probabilities_not_renormalized(self):
        model = ToyDecoder({(): {0: .4, 2: .3, 4: .2, 3: .1}, (4,): {3: 1.0}})
        result = generate(model, self.src, self.lengths, max_length=3)
        self.assertEqual(result.tokens, [4, 3])
        self.assertAlmostEqual(result.log_probability, math.log(.2), places=6)

    def test_maximum_length_and_attention_rows_follow_generated_prefix(self):
        model = ToyDecoder({(): {4: 1.0}, (4,): {5: 1.0}, (4, 5): {6: 1.0}}, attention=True)
        result = generate(model, self.src, self.lengths, max_length=3, return_attention=True)
        self.assertEqual(result.tokens, [4, 5, 6])
        self.assertFalse(result.ended)
        self.assertEqual(len(result.attention), 3)
        torch.testing.assert_close(torch.stack(result.attention), torch.eye(3))

    def test_length_normalization_and_eos_length_convention(self):
        self.assertEqual(length_normalized_score(-2.0, 1, .6), -2.0)
        self.assertAlmostEqual(length_normalized_score(-2.0, 2, .6), -2.0 / ((7 / 6) ** .6))
        model = ToyDecoder({(): {4: .5, 3: .5}, (4,): {3: 1.0}})
        result = generate(model, self.src, self.lengths, beam_width=3, max_length=2, alpha=.6)
        self.assertEqual(result.tokens, [4, 3])
        self.assertAlmostEqual(result.score, math.log(.5) / ((7 / 6) ** .6), places=6)

    def test_mode_restored_and_invalid_inputs_rejected(self):
        model = ToyDecoder({(): {3: 1.0}})
        model.train()
        generate(model, self.src, self.lengths)
        self.assertTrue(model.training)
        model.eval()
        generate(model, self.src, self.lengths)
        self.assertFalse(model.training)
        with self.assertRaises(ValueError):
            generate(model, self.src.repeat(2, 1), self.lengths.repeat(2))
        with self.assertRaises(ValueError):
            generate(model, self.src, self.lengths, beam_width=0)
        with self.assertRaises(ValueError):
            generate(model, self.src, self.lengths, max_length=0)

    def test_three_models_share_interface_and_beam_one_matches_greedy(self):
        for kind in ("gru", "gru_attention", "transformer"):
            cfg = dict(type=kind, dropout=0.0)
            if kind == "transformer":
                cfg.update(d_model=16, heads=4, encoder_layers=1, decoder_layers=1, ff_dim=24)
            else:
                cfg.update(embedding_dim=12, hidden_dim=16)
            model = build_model(cfg, 17, 19)
            greedy = greedy_search(model, self.src, self.lengths, max_length=5, return_attention=True)
            beam_one = generate(model, self.src, self.lengths, beam_width=1, max_length=5, return_attention=True)
            self.assertEqual(greedy.tokens, beam_one.tokens)
            self.assertEqual(greedy.log_probability, beam_one.log_probability)
            self.assertEqual(greedy.score, beam_one.score)
            self.assertNotIn(0, greedy.tokens)
            self.assertNotIn(2, greedy.tokens)
            self.assertLessEqual(len(greedy.tokens), 5)
            for width in (3, 5):
                result = generate(model, self.src, self.lengths, beam_width=width, max_length=4,
                                  return_attention=True)
                self.assertLessEqual(len(result.tokens), 4)
                self.assertTrue(math.isfinite(result.score))
                if kind == "gru_attention":
                    self.assertEqual(len(result.attention), len(result.tokens))
                    torch.testing.assert_close(torch.stack(result.attention).sum(-1), torch.ones(len(result.tokens)))


if __name__ == "__main__":
    unittest.main()
