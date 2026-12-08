"""Behavioral mask checks: test the outputs, not just mask tensor shapes."""

import unittest

import torch

from models import build_model
from models.attention import MultiHeadAttention, causal_mask, scaled_dot_product_attention


def config(kind):
    if kind == "transformer":
        return dict(type=kind, d_model=16, heads=4, encoder_layers=2, decoder_layers=2,
                    ff_dim=24, dropout=0.0)
    return dict(type=kind, embedding_dim=12, hidden_dim=16, dropout=0.0)


class MaskTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(45)
        self.src = torch.tensor([[2, 4, 3, 0], [2, 5, 6, 3]])
        self.lengths = torch.tensor([3, 4])
        self.tgt = torch.tensor([[2, 9, 10, 11], [2, 12, 13, 14]])

    def test_future_target_perturbation_cannot_change_earlier_output(self):
        model = build_model(config("transformer"), 32, 32).eval()
        with torch.no_grad():
            baseline = model(self.src, self.lengths, self.tgt)
            for cutoff in range(1, self.tgt.shape[1]):
                changed = self.tgt.clone()
                changed[:, cutoff:] = 19
                perturbed = model(self.src, self.lengths, changed)
                torch.testing.assert_close(baseline[:, :cutoff], perturbed[:, :cutoff], atol=1e-6, rtol=1e-5)
                self.assertGreater((baseline[:, cutoff:] - perturbed[:, cutoff:]).abs().max().item(), 1e-4)

    def test_appending_source_and_target_pad_preserves_valid_positions(self):
        for kind in ("gru", "transformer", "gru_attention"):
            model = build_model(config(kind), 32, 32).eval()
            with torch.no_grad():
                baseline = model(self.src, self.lengths, self.tgt)
                extended_src = torch.cat([self.src, torch.zeros(2, 3, dtype=torch.long)], dim=1)
                extended_tgt = torch.cat([self.tgt, torch.zeros(2, 2, dtype=torch.long)], dim=1)
                extended = model(extended_src, self.lengths, extended_tgt)
                torch.testing.assert_close(baseline, extended[:, :self.tgt.shape[1]], atol=2e-6, rtol=2e-5)

    def test_memory_padding_cannot_change_cross_attention_output(self):
        model = build_model(config("transformer"), 32, 32).eval()
        with torch.no_grad():
            memory = model.encode(self.src, self.lengths)
            baseline = model._decode(self.tgt, memory)
            changed = {key: value.clone() for key, value in memory.items()}
            changed["outputs"][changed["padding_mask"]] = 999.0
            actual = model._decode(self.tgt, changed)
            torch.testing.assert_close(baseline, actual, atol=1e-6, rtol=1e-5)
            # A real source change must be able to influence output (cross-attention active).
            changed["outputs"][:, 1, :] += torch.arange(16, dtype=torch.float32)
            actual = model._decode(self.tgt, changed)
            self.assertGreater((baseline - actual).abs().max().item(), 1e-4)

    def test_padding_and_causal_weights_are_zero(self):
        module = MultiHeadAttention(16, 4, dropout=0.0).eval()
        x = torch.randn(2, 4, 16)
        padding = torch.tensor([[False, False, False, True], [False, False, True, True]])
        mask = causal_mask(4)
        _, weights = module(x, x, x, key_padding_mask=padding, attention_mask=mask)
        blocked = padding[:, None, None, :] | mask[None, None, :, :]
        self.assertEqual(weights.masked_select(blocked).abs().sum().item(), 0)
        torch.testing.assert_close(weights.sum(-1), torch.ones(2, 4, 4))
        # Changing masked key/value contents must not affect attention output.
        changed = x.clone()
        changed[padding] = 1e4
        baseline, _ = module(x, x, x, key_padding_mask=padding)
        actual, _ = module(x, changed, changed, key_padding_mask=padding)
        torch.testing.assert_close(baseline, actual)

    def test_fully_masked_primitive_is_finite_and_zero(self):
        q = torch.randn(1, 2, 3, 4, requires_grad=True)
        k = torch.randn(1, 2, 2, 4, requires_grad=True)
        v = torch.randn(1, 2, 2, 4, requires_grad=True)
        blocked = torch.ones(1, 1, 3, 2, dtype=torch.bool)
        context, probabilities = scaled_dot_product_attention(q, k, v, blocked)
        self.assertTrue(torch.isfinite(context).all())
        self.assertEqual(probabilities.abs().sum().item(), 0)
        self.assertEqual(context.abs().sum().item(), 0)
        context.sum().backward()
        for item in (q, k, v):
            self.assertTrue(torch.isfinite(item.grad).all())


if __name__ == "__main__":
    unittest.main()
