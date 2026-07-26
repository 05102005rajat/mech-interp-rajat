"""Metrics for the IOI task: logit difference and next-token accuracy."""

from __future__ import annotations

import torch


def logit_diff(logits: torch.Tensor, io_token_ids: torch.Tensor, s_token_ids: torch.Tensor,
                pos: int, per_example: bool = False):
    """logit_diff = logit(IO) - logit(S) at sequence position `pos`.

    logits: [batch, seq, vocab]
    io_token_ids, s_token_ids: [batch]
    Returns the mean (scalar tensor) unless per_example=True, in which case
    the full [batch] tensor is returned instead.
    """
    pos_logits = logits[:, pos, :]  # [batch, vocab]
    io_logits = pos_logits.gather(1, io_token_ids.unsqueeze(1)).squeeze(1)
    s_logits = pos_logits.gather(1, s_token_ids.unsqueeze(1)).squeeze(1)
    diffs = io_logits - s_logits
    return diffs if per_example else diffs.mean()


def io_accuracy(logits: torch.Tensor, io_token_ids: torch.Tensor, s_token_ids: torch.Tensor,
                 pos: int) -> float:
    """Fraction of examples where argmax at `pos` picks IO over S -- i.e. IO
    logit exceeds S logit. (Not full-vocab top-1 accuracy, since GPT-2 will
    rarely put a name literally as the global argmax; this is the standard
    "did it prefer the correct name over the distractor name" metric.)"""
    diffs = logit_diff(logits, io_token_ids, s_token_ids, pos, per_example=True)
    return (diffs > 0).float().mean().item()
