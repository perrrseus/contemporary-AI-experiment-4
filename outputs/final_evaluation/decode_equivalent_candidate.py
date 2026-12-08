"""One shared, correctness-first autoregressive decoder for all three models.

Beam search deliberately has no KV cache or cross-sentence batching. Finished
candidates are stored separately and never extended. At the length limit a
finished candidate is preferred; if none exists, the best active prefix is
returned with ``ended=False``. Beam width one is exactly greedy search.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch
from torch import Tensor


@dataclass
class DecodeResult:
    tokens: list[int]
    attention: list[Tensor] | None
    ended: bool
    log_probability: float
    score: float


@dataclass
class _Candidate:
    tokens: list[int]
    state: Any
    log_probability: float
    attention: list[Tensor] | None


def length_normalized_score(log_probability: float, length: int, alpha: float = 0.6) -> float:
    """Length includes a generated EOS, and excludes the initial BOS."""
    return log_probability / (((5.0 + length) / 6.0) ** alpha)


def _copy_state(state: Any) -> Any:
    # Sibling beams must not share mutable hidden states or prefix containers.
    if isinstance(state, Tensor):
        return state.clone()
    if isinstance(state, dict):
        return {key: _copy_state(value) for key, value in state.items()}
    if isinstance(state, list):
        return [_copy_state(value) for value in state]
    if isinstance(state, tuple):
        return tuple(_copy_state(value) for value in state)
    return state


def _ranking(candidate: _Candidate, alpha: float) -> tuple:
    # Lexicographic token order gives a deterministic tie break.
    return (-length_normalized_score(candidate.log_probability, len(candidate.tokens), alpha),
            tuple(candidate.tokens))


def generate(
    model,
    src: Tensor,
    src_lengths: Tensor,
    beam_width: int = 1,
    max_length: int = 80,
    alpha: float = 0.6,
    return_attention: bool = False,
    bos_id: int = 2,
    eos_id: int = 3,
    pad_id: int = 0,
) -> DecodeResult:
    """Generate one sentence. Result tokens omit BOS/PAD, but include EOS.

    Score uses full-vocabulary log probabilities. BOS/PAD are prohibited only
    after log_softmax; probabilities are not renormalized over allowed tokens.
    Attention rows, when available, align one-to-one with result tokens and
    describe predictions made using the *generated* prefix. Rows live on CPU.
    Model training/evaluation mode is restored even if generation raises.
    """
    if src.ndim != 2 or src.shape[0] != 1 or src_lengths.shape != (1,):
        raise ValueError("generate expects exactly one sentence: src [1,S], lengths [1].")
    if beam_width < 1 or max_length < 1:
        raise ValueError("beam_width and max_length must be positive.")
    if not math.isfinite(alpha) or alpha < 0:
        raise ValueError("alpha must be finite and nonnegative.")
    if len({bos_id, eos_id, pad_id}) != 3:
        raise ValueError("BOS, EOS and PAD must have distinct indices.")
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            memory = model.encode(src, src_lengths)
            active = [_Candidate([], model.init_decode_state(memory), 0.0, None)]
            finished: list[_Candidate] = []
            for _ in range(max_length):
                next_active: list[_Candidate] = []
                for candidate in active:
                    previous = bos_id if not candidate.tokens else candidate.tokens[-1]
                    token = torch.tensor([previous], dtype=torch.long, device=src.device)
                    logits, next_state, attention = model.decode_step(token, candidate.state, memory)
                    if logits.ndim != 2 or logits.shape[0] != 1:
                        raise ValueError("decode_step logits must have shape [1,V].")
                    if min(bos_id, eos_id, pad_id) < 0 or max(bos_id, eos_id, pad_id) >= logits.shape[-1]:
                        raise ValueError("Special token indices are outside the vocabulary.")
                    log_probabilities = torch.log_softmax(logits[0].float(), dim=-1)
                    if bool(torch.isnan(log_probabilities).any()) or bool(torch.isposinf(log_probabilities).any()):
                        raise ValueError("Model produced invalid generation probabilities.")
                    log_probabilities[pad_id] = float("-inf")
                    log_probabilities[bos_id] = float("-inf")
                    # Stable ordering makes greedy argmax and beam-width-one identical.
                    indices = torch.argsort(log_probabilities, descending=True, stable=True)
                    indices = indices[torch.isfinite(log_probabilities[indices])][:beam_width]
                    if not indices.numel():
                        raise ValueError("No finite permitted next token exists.")
                    rows = candidate.attention
                    if return_attention and attention is not None:
                        if attention.shape != src.shape:
                            raise ValueError("decode_step attention must have shape [1,S].")
                        rows = ([] if rows is None else rows) + [attention[0].detach().cpu().clone()]
                    for index in indices.tolist():
                        child = _Candidate(
                            candidate.tokens + [index],
                            _copy_state(next_state),
                            candidate.log_probability + log_probabilities[index].item(),
                            rows,
                        )
                        if index == eos_id:
                            finished.append(child)
                        else:
                            next_active.append(child)
                finished.sort(key=lambda candidate: _ranking(candidate, alpha))
                finished = finished[:beam_width]
                next_active.sort(key=lambda candidate: _ranking(candidate, alpha))
                active = next_active[:beam_width]
                if not active:
                    break
                # Every future log probability is <= 0. For alpha >= 0,
                # logp(prefix) / penalty(max_length) bounds every extension.
                # Strict inequality preserves exact-score tie ordering.
                if finished:
                    best_complete = length_normalized_score(finished[0].log_probability, len(finished[0].tokens), alpha)
                    optimistic = max(length_normalized_score(c.log_probability, max_length, alpha) for c in active)
                    if optimistic < best_complete:
                        break
            pool = finished if finished else active
            best = min(pool, key=lambda candidate: _ranking(candidate, alpha))
            return DecodeResult(
                tokens=best.tokens,
                attention=best.attention,
                ended=bool(best.tokens and best.tokens[-1] == eos_id),
                log_probability=best.log_probability,
                score=length_normalized_score(best.log_probability, len(best.tokens), alpha),
            )
    finally:
        model.train(was_training)


def greedy_search(model, src: Tensor, src_lengths: Tensor, **kwargs) -> DecodeResult:
    """Named greedy entry point, with exactly the same scoring/stop rules."""
    if "beam_width" in kwargs:
        raise TypeError("greedy_search does not accept beam_width.")
    return generate(model, src, src_lengths, beam_width=1, **kwargs)
