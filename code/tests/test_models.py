"""Small synthetic model checks; no corpus download or formal training."""

import inspect
import unittest

import torch
from torch.nn import functional as F

from models import build_model, parameter_counts
from models.attention import MultiHeadAttention, scaled_dot_product_attention
from models.transformer import SinusoidalPositionalEncoding


def tiny_config(kind, dropout=0.0):
    if kind == "transformer":
        return dict(type=kind, d_model=16, heads=4, encoder_layers=2,
                    decoder_layers=2, ff_dim=24, dropout=dropout)
    return dict(type=kind, embedding_dim=12, hidden_dim=16, num_layers=1, dropout=dropout)


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(17)
        # Deliberately unsorted lengths exercise enforce_sorted=False and restoration.
        self.src = torch.tensor([[2, 4, 3, 0, 0], [2, 5, 6, 7, 3]])
        self.lengths = torch.tensor([3, 5])
        self.tgt = torch.tensor([[2, 8, 3, 0], [2, 9, 10, 3]])

    def test_shapes_gradients_and_common_step_interface(self):
        for kind in ("gru", "transformer", "gru_attention"):
            with self.subTest(kind=kind):
                model = build_model(tiny_config(kind), 31, 29)
                output = model(self.src, self.lengths, self.tgt)
                self.assertEqual(output.shape, (2, 4, 29))
                self.assertTrue(torch.isfinite(output).all())
                labels = torch.tensor([[8, 3, 0, 0], [9, 10, 3, 0]])
                loss = F.cross_entropy(output.reshape(-1, 29), labels.reshape(-1), ignore_index=0)
                loss.backward()
                for name, parameter in model.named_parameters():
                    self.assertIsNotNone(parameter.grad, name)
                    self.assertTrue(torch.isfinite(parameter.grad).all(), name)
                self.assertEqual(model.src_embedding.weight.grad[0].abs().sum().item(), 0)
                self.assertEqual(model.tgt_embedding.weight.grad[0].abs().sum().item(), 0)
                if kind == "transformer":
                    for layer in model.decoder_layers:
                        for projection in (layer.cross_attention.q_proj, layer.cross_attention.k_proj,
                                           layer.cross_attention.v_proj):
                            self.assertGreater(projection.weight.grad.abs().sum().item(), 0)
                model.eval()
                with torch.no_grad():
                    reference = model(self.src, self.lengths, self.tgt)
                    memory = model.encode(self.src, self.lengths)
                    state = model.init_decode_state(memory)
                    steps = []
                    for t in range(self.tgt.shape[1]):
                        logits, state, attention = model.decode_step(self.tgt[:, t], state, memory)
                        self.assertEqual(logits.shape, (2, 29))
                        steps.append(logits)
                        if kind == "gru_attention":
                            self.assertEqual(attention.shape, self.src.shape)
                            torch.testing.assert_close(attention.sum(-1), torch.ones(2))
                            self.assertEqual(attention[0, 3:].abs().sum().item(), 0)
                    torch.testing.assert_close(torch.stack(steps, dim=1), reference, atol=2e-6, rtol=2e-5)

    def test_packed_encoder_matches_individual_unpadded_sentences(self):
        for kind in ("gru", "gru_attention"):
            model = build_model(tiny_config(kind), 31, 29).eval()
            with torch.no_grad():
                batched = model.encode(self.src, self.lengths)
                for i, length in enumerate(self.lengths.tolist()):
                    single = model.encode(self.src[i:i+1, :length], self.lengths[i:i+1])
                    torch.testing.assert_close(batched["hidden"][:, i:i+1], single["hidden"])
                    torch.testing.assert_close(batched["outputs"][i:i+1, :length], single["outputs"])

    def test_actual_default_parameter_counts(self):
        expected = {"gru": (3584000, 2365440, 1673328, 7622768),
                    "transformer": (3584000, 2636800, 1542000, 7762800),
                    "gru_attention": (3584000, 2365440, 1804400, 7753840)}
        totals = {}
        for kind, values in expected.items():
            model = build_model({"type": kind}, 8000, 6000)
            counts = parameter_counts(model)
            self.assertEqual(tuple(counts[k] for k in ("embedding", "body", "output", "total")), values)
            self.assertEqual(counts["total"], sum(p.numel() for p in model.parameters() if p.requires_grad))
            self.assertIsNot(model.src_embedding.weight, model.tgt_embedding.weight)
            self.assertIsNot(model.output_layer.weight, model.tgt_embedding.weight)
            totals[kind] = counts["total"]
        self.assertLess(abs(totals["gru"] - totals["transformer"]) / totals["gru"], 0.10)
        self.assertEqual(totals["gru_attention"] - totals["gru"], 131072)

    def test_sinusoidal_positions_are_fixed_and_support_odd_dimensions(self):
        for dimension in (15, 16):
            pe = SinusoidalPositionalEncoding(dimension)
            out = pe(torch.zeros(2, 9, dimension))
            self.assertEqual(out.shape, (2, 9, dimension))
            torch.testing.assert_close(out[0, 0, 0::2], torch.zeros_like(out[0, 0, 0::2]))
            torch.testing.assert_close(out[0, 0, 1::2], torch.ones_like(out[0, 0, 1::2]))
            torch.testing.assert_close(out[0], out[1])
            self.assertEqual(sum(p.numel() for p in pe.parameters()), 0)

    def test_attention_probability_normalization_and_exact_formula(self):
        q = torch.tensor([[[[1., 0.]]]])
        k = torch.tensor([[[[1., 0.], [0., 1.]]]])
        v = torch.tensor([[[[1., 2.], [3., 4.]]]])
        actual, weights = scaled_dot_product_attention(q, k, v)
        expected_weights = torch.softmax(torch.tensor([1. / (2. ** .5), 0.]), dim=-1)
        torch.testing.assert_close(weights[0, 0, 0], expected_weights)
        torch.testing.assert_close(actual[0, 0, 0], expected_weights @ v[0, 0])
        mha = MultiHeadAttention(16, 4, dropout=0.0)
        out, probabilities = mha(torch.randn(2, 3, 16), torch.randn(2, 5, 16), torch.randn(2, 5, 16))
        self.assertEqual(out.shape, (2, 3, 16))
        self.assertEqual(probabilities.shape, (2, 4, 3, 5))
        torch.testing.assert_close(probabilities.sum(-1), torch.ones(2, 4, 3))

    def test_transformer_contains_no_prohibited_core_modules(self):
        model = build_model(tiny_config("transformer"), 31, 29)
        forbidden = (torch.nn.Transformer, torch.nn.TransformerEncoder,
                     torch.nn.TransformerDecoder, torch.nn.MultiheadAttention)
        self.assertFalse(any(isinstance(module, forbidden) for module in model.modules()))
        # The implementation is independent; these checks do not substitute for mask tests.
        self.assertIn("self.q_proj", inspect.getsource(MultiHeadAttention))


if __name__ == "__main__":
    unittest.main()
