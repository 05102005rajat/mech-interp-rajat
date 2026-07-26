"""Mean-ablation of a specified set of (layer, head, position) triples, plus
a random-control comparison of the same size.

Mean ablation (rather than zero ablation) replaces a head's output at a
given position with the *mean of that same activation across the current
batch*, instead of zero. This keeps the activation on a realistic scale and
is generally considered less likely to knock the model wildly
out-of-distribution than zero-ablation -- that's why it's used here, and
it's the choice this project is committing to for the validation experiment.
"""

from __future__ import annotations

import random
from collections import defaultdict

import torch
from transformer_lens import utils

from src.metrics import logit_diff


def ablate_heads(model, tokens: torch.Tensor, head_position_list, clean_cache, mode: str = "mean"):
    """head_position_list: iterable of (layer, head, position) triples.
    clean_cache: an ActivationCache from a clean run_with_cache call on
    `tokens` (or a representative clean batch) -- used as the source of the
    per-head mean when mode="mean". Returns logits for `tokens` with all
    listed heads ablated simultaneously.
    """
    by_layer = defaultdict(list)
    for layer, head, position in head_position_list:
        by_layer[layer].append((head, position))

    def make_hook(entries, layer):
        def hook_fn(z, hook):
            for head, position in entries:
                if mode == "zero":
                    z[:, position, head, :] = 0.0
                else:
                    mean_val = clean_cache["z", layer][:, position, head, :].mean(dim=0, keepdim=True)
                    z[:, position, head, :] = mean_val
            return z
        return hook_fn

    hooks = [(utils.get_act_name("z", layer), make_hook(entries, layer)) for layer, entries in by_layer.items()]
    return model.run_with_hooks(tokens, fwd_hooks=hooks)


def circuit_ablation_effect(model, tokens, io_token_ids, s_token_ids, end_pos,
                             circuit_specs, clean_cache, mode: str = "mean") -> float:
    """Mean logit-diff after ablating every head in `circuit_specs` at once."""
    logits = ablate_heads(model, tokens, circuit_specs, clean_cache, mode=mode)
    return logit_diff(logits, io_token_ids, s_token_ids, end_pos).item()


def random_control_ablation(model, tokens, io_token_ids, s_token_ids, end_pos,
                             circuit_specs, clean_cache, n_layers: int, n_heads: int,
                             n_draws: int = 20, seed: int = 0, mode: str = "mean"):
    """Draw `n_draws` random head sets of the same size as `circuit_specs`
    (excluding the real circuit heads, matched to the same multiset of
    ablation positions), ablate each, and return the list of resulting mean
    logit-diffs -- one number per random draw."""
    rng = random.Random(seed)
    circuit_lh = {(l, h) for l, h, _ in circuit_specs}
    positions = [p for _, _, p in circuit_specs]
    all_lh = [(l, h) for l in range(n_layers) for h in range(n_heads)]
    pool = [lh for lh in all_lh if lh not in circuit_lh]

    results = []
    for _ in range(n_draws):
        chosen = rng.sample(pool, len(circuit_specs))
        specs = [(l, h, pos) for (l, h), pos in zip(chosen, positions)]
        logits = ablate_heads(model, tokens, specs, clean_cache, mode=mode)
        results.append(logit_diff(logits, io_token_ids, s_token_ids, end_pos).item())
    return results
