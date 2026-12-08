"""A controlled GRU extension with scaled dot-product source attention."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from .gru import GRUSeq2Seq


class GRUAttentionSeq2Seq(GRUSeq2Seq):
    model_type = "gru_attention"

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # Only this projection grows: its extra h*d weights must be reported.
        self.output_projection = nn.Linear(2 * self.hidden_dim, self.embedding_dim)

    def _project(
        self, decoder_outputs: Tensor, memory: dict[str, Tensor]
    ) -> tuple[Tensor, Tensor]:
        scores = torch.bmm(decoder_outputs, memory["outputs"].transpose(1, 2))
        scores = scores / math.sqrt(self.hidden_dim)
        scores = scores.masked_fill(memory["padding_mask"].unsqueeze(1), float("-inf"))
        # encode rejects empty source sequences, so each softmax has valid keys.
        attention = torch.softmax(scores, dim=-1)
        context = torch.bmm(attention, memory["outputs"])
        joined = torch.cat([decoder_outputs, context], dim=-1)
        features = torch.tanh(self.output_projection(joined))
        return self.output_layer(self.output_dropout(features)), attention
