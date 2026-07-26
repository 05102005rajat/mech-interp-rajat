"""Activation patching for the IOI circuit.

Methodology (kept consistent throughout, "noising" direction): run the model
once on the clean prompt and once on a matched ABC-corrupted prompt (see
ioi_dataset.py), cache the corrupted run's per-head attention output (`z`,
pre output-projection), then for each (layer, head) re-run the clean prompt
with that one head's `z` at a single sequence position overwritten with the
corrupted run's value. The drop in mean logit-diff, relative to the
uncorrupted clean baseline, is that head's patching effect at that position:
larger drop = that head's clean computation there mattered more for the
correct answer.

We run this sweep at two positions, which is what lets the three
circuit-role categories in the writeup (name movers / S-inhibition,
duplicate-token / induction) actually be distinguishable from one pass of
patching alone:
  - END position: captures every head whose *output* is written into the
    residual stream at the final token (this is where next-token logits are
    read from). Both Name Mover heads and S-Inhibition heads write here.
  - S2 position (the repeated subject-name token): captures heads whose
    output at that earlier position matters for the final answer once the
    rest of the forward pass has run normally afterwards. This is where
    Duplicate Token / induction heads operate.
"""

from __future__ import annotations

import time

import numpy as np
import torch
from transformer_lens import utils

from src.metrics import logit_diff


def get_corrupted_z_cache(model, corrupted_tokens: torch.Tensor):
    """One forward pass on the corrupted prompts, cached, to source patches from."""
    _, cache = model.run_with_cache(
        corrupted_tokens,
        names_filter=lambda name: name.endswith("hook_z"),
    )
    return cache


def _make_patch_hook(corrupted_z_layer: torch.Tensor, head: int, position: int):
    def hook_fn(z, hook):
        z[:, position, head, :] = corrupted_z_layer[:, position, head, :]
        return z
    return hook_fn


def run_patching_sweep(model, clean_tokens: torch.Tensor, corrupted_cache,
                        io_token_ids: torch.Tensor, s_token_ids: torch.Tensor,
                        position: int, end_pos: int, baseline_diff: float,
                        verbose: bool = True) -> np.ndarray:
    """Sweep every (layer, head), patching corrupted `z` into the clean run
    at `position`, reading the resulting logit-diff at `end_pos`.

    Returns an [n_layers, n_heads] numpy array of `baseline_diff - patched_diff`
    (positive = patching this head hurt the clean logit-diff, i.e. this head
    mattered).
    """
    n_layers, n_heads = model.cfg.n_layers, model.cfg.n_heads
    effect = np.zeros((n_layers, n_heads), dtype=np.float64)
    t_start = time.time()

    for layer in range(n_layers):
        corrupted_z_layer = corrupted_cache["z", layer]
        act_name = utils.get_act_name("z", layer)
        for head in range(n_heads):
            hook_fn = _make_patch_hook(corrupted_z_layer, head, position)
            patched_logits = model.run_with_hooks(
                clean_tokens, fwd_hooks=[(act_name, hook_fn)]
            )
            patched_diff = logit_diff(patched_logits, io_token_ids, s_token_ids, end_pos).item()
            effect[layer, head] = baseline_diff - patched_diff
        if verbose:
            elapsed = time.time() - t_start
            print(f"  patching sweep @ pos={position}: layer {layer+1}/{n_layers} done "
                  f"({elapsed:.1f}s elapsed)")
    return effect
