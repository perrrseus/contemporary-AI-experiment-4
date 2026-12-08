"""Attention built from Linear layers and tensor operations (no fused MHA)."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn


def causal_mask(length: int, device: torch.device | str | None = None) -> Tensor:
    """Boolean [T,T] mask: True means that a key is forbidden."""
    return torch.triu(torch.ones(length, length, dtype=torch.bool, device=device), diagonal=1)


def scaled_dot_product_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    blocked: Tensor | None = None,
    dropout: nn.Module | None = None,
) -> tuple[Tensor, Tensor]:
    """Inputs [B,H,Q/K,D]; return context and pre-dropout probabilities.

    A fully masked row returns zero probabilities instead of NaN. This also
    makes the primitive safe to use when padding a batch with empty queries.
    """
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(query.shape[-1])
    if blocked is not None:
        if blocked.dtype != torch.bool:
            raise TypeError("Attention masks must be bool; True means blocked.")
        scores = scores.masked_fill(blocked, float("-inf"))
        scores = scores.masked_fill(torch.isneginf(scores).all(dim=-1, keepdim=True), 0.0)
    probabilities = torch.softmax(scores, dim=-1)
    if blocked is not None:
        probabilities = probabilities.masked_fill(blocked, 0.0)
    used_probabilities = probabilities if dropout is None else dropout(probabilities)
    return torch.matmul(used_probabilities, value), probabilities


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, heads: int, dropout: float = 0.2) -> None:
        super().__init__()
        if heads < 1 or d_model < 1 or d_model % heads:
            raise ValueError("d_model must be positive and divisible by heads.")
        self.heads = heads
        self.head_dim = d_model // heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attention_dropout = nn.Dropout(dropout)

    def _split(self, x: Tensor) -> Tensor:
        return x.reshape(x.shape[0], x.shape[1], self.heads, self.head_dim).transpose(1, 2)

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        key_padding_mask: Tensor | None = None,
        attention_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        blocked = None
        if key_padding_mask is not None:
            if key_padding_mask.shape != key.shape[:2]:
                raise ValueError("key_padding_mask must have shape [B,K].")
            if key_padding_mask.dtype != torch.bool:
                raise TypeError("key_padding_mask must be boolean.")
            blocked = key_padding_mask[:, None, None, :]
        if attention_mask is not None:
            if attention_mask.shape != (query.shape[1], key.shape[1]):
                raise ValueError("attention_mask must have shape [Q,K].")
            if attention_mask.dtype != torch.bool:
                raise TypeError("attention_mask must be boolean.")
            mask = attention_mask[None, None, :, :]
            blocked = mask if blocked is None else blocked | mask
        context, weights = scaled_dot_product_attention(
            self._split(self.q_proj(query)),
            self._split(self.k_proj(key)),
            self._split(self.v_proj(value)),
            blocked,
            self.attention_dropout,
        )
        context = context.transpose(1, 2).contiguous().reshape(query.shape[0], query.shape[1], -1)
        return self.out_proj(context), weights
