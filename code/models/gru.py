"""Single-layer GRU encoder-decoder with an explicit output bottleneck."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class GRUSeq2Seq(nn.Module):
    """Teacher-forced forward and incremental generation share the same layers.

    Source batches must be right padded, and ``src_lengths`` includes BOS/EOS.
    Decoder input is the target sequence shifted right by one position.
    """

    model_type = "gru"

    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        embedding_dim: int = 256,
        hidden_dim: int = 512,
        num_layers: int = 1,
        dropout: float = 0.2,
        pad_id: int = 0,
    ) -> None:
        super().__init__()
        if num_layers != 1:
            raise ValueError("This controlled GRU baseline requires num_layers=1.")
        if embedding_dim < 1 or hidden_dim < 1:
            raise ValueError("Embedding and hidden dimensions must be positive.")
        self.pad_id = pad_id
        self.hidden_dim = hidden_dim
        self.embedding_dim = embedding_dim
        self.src_embedding = nn.Embedding(src_vocab_size, embedding_dim, padding_idx=pad_id)
        self.tgt_embedding = nn.Embedding(tgt_vocab_size, embedding_dim, padding_idx=pad_id)
        self.encoder = nn.GRU(embedding_dim, hidden_dim, batch_first=True)
        self.decoder = nn.GRU(embedding_dim, hidden_dim, batch_first=True)
        # Single-layer GRU's built-in dropout has no effect. Apply it explicitly.
        self.embedding_dropout = nn.Dropout(dropout)
        self.output_dropout = nn.Dropout(dropout)
        self.output_projection = nn.Linear(hidden_dim, embedding_dim)
        self.output_layer = nn.Linear(embedding_dim, tgt_vocab_size)

    def encode(self, src: Tensor, src_lengths: Tensor) -> dict[str, Tensor]:
        if src.ndim != 2 or src_lengths.shape != (src.shape[0],):
            raise ValueError("Expected src [B,S] and src_lengths [B].")
        lengths = src_lengths.detach().to(device="cpu", dtype=torch.long)
        if bool((lengths <= 0).any()) or bool((lengths > src.shape[1]).any()):
            raise ValueError("Source lengths must be within [1, padded source length].")
        embedded = self.embedding_dropout(self.src_embedding(src))
        packed = pack_padded_sequence(embedded, lengths, batch_first=True, enforce_sorted=False)
        packed_outputs, hidden = self.encoder(packed)
        outputs, _ = pad_packed_sequence(packed_outputs, batch_first=True, total_length=src.shape[1])
        positions = torch.arange(src.shape[1], device=src.device).unsqueeze(0)
        padding_mask = positions >= lengths.to(src.device).unsqueeze(1)
        return {"outputs": outputs, "hidden": hidden, "padding_mask": padding_mask}

    def init_decode_state(self, memory: dict[str, Tensor]) -> Tensor:
        return memory["hidden"]

    def _project(
        self, decoder_outputs: Tensor, memory: dict[str, Tensor]
    ) -> tuple[Tensor, Tensor | None]:
        features = torch.tanh(self.output_projection(decoder_outputs))
        return self.output_layer(self.output_dropout(features)), None

    def forward(self, src: Tensor, src_lengths: Tensor, tgt_in: Tensor) -> Tensor:
        memory = self.encode(src, src_lengths)
        inputs = self.embedding_dropout(self.tgt_embedding(tgt_in))
        outputs, _ = self.decoder(inputs, self.init_decode_state(memory))
        logits, _ = self._project(outputs, memory)
        return logits

    def decode_step(
        self, token: Tensor, state: Tensor, memory: dict[str, Tensor]
    ) -> tuple[Tensor, Tensor, Tensor | None]:
        if token.ndim != 1:
            raise ValueError("decode_step expects the previous token with shape [B].")
        inputs = self.embedding_dropout(self.tgt_embedding(token)).unsqueeze(1)
        outputs, new_state = self.decoder(inputs, state)
        logits, attention = self._project(outputs, memory)
        return logits[:, 0], new_state, None if attention is None else attention[:, 0]
