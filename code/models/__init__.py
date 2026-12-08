"""Model factory and actual (not estimated) trainable parameter accounting."""

from __future__ import annotations

from torch import nn

from .gru import GRUSeq2Seq
from .gru_attention import GRUAttentionSeq2Seq
from .transformer import TransformerSeq2Seq


def build_model(model_config: dict, src_vocab_size: int, tgt_vocab_size: int,
                pad_id: int = 0) -> nn.Module:
    config = dict(model_config)
    kind = config.pop("type")
    classes = {"gru": GRUSeq2Seq, "transformer": TransformerSeq2Seq,
               "gru_attention": GRUAttentionSeq2Seq}
    if kind not in classes:
        raise ValueError(f"Unknown model type: {kind}")
    return classes[kind](src_vocab_size, tgt_vocab_size, pad_id=pad_id, **config)


def parameter_counts(model: nn.Module) -> dict[str, int]:
    """Disjoint categories: embeddings, body, output projection/classifier.

    nn.Embedding's PAD row belongs to its trainable parameter tensor and is
    counted in the same way as sum(p.numel() for p if p.requires_grad).
    """
    counts = {"embedding": 0, "body": 0, "output": 0}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if name.startswith(("src_embedding.", "tgt_embedding.")):
            category = "embedding"
        elif name.startswith(("output_projection.", "output_layer.")):
            category = "output"
        else:
            category = "body"
        counts[category] += parameter.numel()
    counts["total"] = sum(counts.values())
    return counts


__all__ = ["build_model", "parameter_counts", "GRUSeq2Seq",
           "GRUAttentionSeq2Seq", "TransformerSeq2Seq"]
