"""Hand-built post-LN Transformer encoder-decoder.

Only elementary PyTorch modules are used. Q/K/V projections, head splitting,
scaled attention, causal/padding masks, residuals and FFNs are explicit.
Incremental decoding intentionally recomputes the prefix: no KV cache.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from .attention import MultiHeadAttention, causal_mask


class SinusoidalPositionalEncoding(nn.Module):
    """Fixed sinusoidal positions generated to match any input length."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.d_model = d_model
        inverse_frequency = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        self.register_buffer("inverse_frequency", inverse_frequency, persistent=False)

    def forward(self, x: Tensor) -> Tensor:
        positions = torch.arange(x.shape[1], device=x.device, dtype=torch.float32)
        angles = positions[:, None] * self.inverse_frequency[None, :]
        encoding = torch.empty(x.shape[1], self.d_model, device=x.device, dtype=torch.float32)
        encoding[:, 0::2] = angles.sin()
        encoding[:, 1::2] = angles[:, : self.d_model // 2].cos()
        return x + encoding.to(dtype=x.dtype).unsqueeze(0)


class FeedForward(nn.Module):
    def __init__(self, d_model: int, ff_dim: int, dropout: float) -> None:
        super().__init__()
        self.linear1 = nn.Linear(d_model, ff_dim)
        self.linear2 = nn.Linear(ff_dim, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        return self.linear2(self.dropout(torch.relu(self.linear1(x))))


class EncoderLayer(nn.Module):
    def __init__(self, d_model: int, heads: int, ff_dim: int, dropout: float) -> None:
        super().__init__()
        self.self_attention = MultiHeadAttention(d_model, heads, dropout)
        self.ffn = FeedForward(d_model, ff_dim, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x: Tensor, padding_mask: Tensor) -> Tensor:
        attended, _ = self.self_attention(x, x, x, key_padding_mask=padding_mask)
        x = self.norm1(x + self.dropout1(attended))
        return self.norm2(x + self.dropout2(self.ffn(x)))


class DecoderLayer(nn.Module):
    def __init__(self, d_model: int, heads: int, ff_dim: int, dropout: float) -> None:
        super().__init__()
        self.self_attention = MultiHeadAttention(d_model, heads, dropout)
        self.cross_attention = MultiHeadAttention(d_model, heads, dropout)
        self.ffn = FeedForward(d_model, ff_dim, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

    def forward(self, x: Tensor, memory: Tensor, target_padding_mask: Tensor,
                memory_padding_mask: Tensor, target_causal_mask: Tensor) -> Tensor:
        attended, _ = self.self_attention(x, x, x, key_padding_mask=target_padding_mask,
                                           attention_mask=target_causal_mask)
        x = self.norm1(x + self.dropout1(attended))
        attended, _ = self.cross_attention(x, memory, memory, key_padding_mask=memory_padding_mask)
        x = self.norm2(x + self.dropout2(attended))
        return self.norm3(x + self.dropout3(self.ffn(x)))


class TransformerSeq2Seq(nn.Module):
    model_type = "transformer"

    def __init__(self, src_vocab_size: int, tgt_vocab_size: int, d_model: int = 256,
                 heads: int = 4, encoder_layers: int = 2, decoder_layers: int = 2,
                 ff_dim: int = 512, dropout: float = 0.2, pad_id: int = 0) -> None:
        super().__init__()
        if encoder_layers < 1 or decoder_layers < 1 or ff_dim < 1:
            raise ValueError("Layer counts and FFN dimension must be positive.")
        self.pad_id = pad_id
        self.d_model = d_model
        self.src_embedding = nn.Embedding(src_vocab_size, d_model, padding_idx=pad_id)
        self.tgt_embedding = nn.Embedding(tgt_vocab_size, d_model, padding_idx=pad_id)
        self.position = SinusoidalPositionalEncoding(d_model)
        self.embedding_dropout = nn.Dropout(dropout)
        self.encoder_layers = nn.ModuleList([EncoderLayer(d_model, heads, ff_dim, dropout) for _ in range(encoder_layers)])
        self.decoder_layers = nn.ModuleList([DecoderLayer(d_model, heads, ff_dim, dropout) for _ in range(decoder_layers)])
        # Match the stated architecture: a final LN after each complete stack.
        self.encoder_norm = nn.LayerNorm(d_model)
        self.decoder_norm = nn.LayerNorm(d_model)
        self.output_layer = nn.Linear(d_model, tgt_vocab_size)
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        for parameter in self.parameters():
            if parameter.ndim > 1:
                nn.init.xavier_uniform_(parameter)
        with torch.no_grad():
            self.src_embedding.weight[self.pad_id].zero_()
            self.tgt_embedding.weight[self.pad_id].zero_()

    def _embed(self, tokens: Tensor, embedding: nn.Embedding) -> Tensor:
        return self.embedding_dropout(self.position(embedding(tokens) * math.sqrt(self.d_model)))

    def encode(self, src: Tensor, src_lengths: Tensor) -> dict[str, Tensor]:
        if src.ndim != 2 or src_lengths.shape != (src.shape[0],):
            raise ValueError("Expected src [B,S] and src_lengths [B].")
        if bool((src_lengths <= 0).any()) or bool((src_lengths > src.shape[1]).any()):
            raise ValueError("Invalid source lengths.")
        padding_mask = src.eq(self.pad_id)
        if bool(padding_mask.all(dim=1).any()):
            raise ValueError("Source sequences must contain at least one non-PAD token.")
        x = self._embed(src, self.src_embedding)
        for layer in self.encoder_layers:
            x = layer(x, padding_mask)
        return {"outputs": self.encoder_norm(x), "padding_mask": padding_mask}

    def init_decode_state(self, memory: dict[str, Tensor]) -> None:
        return None

    def _decode(self, tgt_in: Tensor, memory: dict[str, Tensor]) -> Tensor:
        x = self._embed(tgt_in, self.tgt_embedding)
        target_padding = tgt_in.eq(self.pad_id)
        target_causal = causal_mask(tgt_in.shape[1], tgt_in.device)
        for layer in self.decoder_layers:
            x = layer(x, memory["outputs"], target_padding, memory["padding_mask"], target_causal)
        return self.output_layer(self.decoder_norm(x))

    def forward(self, src: Tensor, src_lengths: Tensor, tgt_in: Tensor) -> Tensor:
        return self._decode(tgt_in, self.encode(src, src_lengths))

    def decode_step(self, token: Tensor, state: Tensor | None,
                    memory: dict[str, Tensor]) -> tuple[Tensor, Tensor, None]:
        if token.ndim != 1:
            raise ValueError("decode_step expects the previous token with shape [B].")
        prefix = token.unsqueeze(1) if state is None else torch.cat([state, token.unsqueeze(1)], dim=1)
        return self._decode(prefix, memory)[:, -1], prefix, None
