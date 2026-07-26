"""Plotting and utility helpers for mech-interp-rajat.

Add helpers here as the project needs them -- keep functions small and
well-named.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np


def plot_head_heatmap(effect: np.ndarray, title: str, save_path: str, cmap: str = "RdBu_r"):
    """effect: [n_layers, n_heads] array of a per-head scalar (e.g. patching
    effect on logit-diff). Diverging colormap centered at 0 by default, since
    patching/ablation effects can be positive (head helps) or negative (head
    actively hurts, e.g. a "negative name mover")."""
    n_layers, n_heads = effect.shape
    vmax = np.abs(effect).max()
    vmax = vmax if vmax > 0 else 1.0

    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(effect, cmap=cmap, vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(n_heads))
    ax.set_yticks(range(n_layers))
    ax.set_xlabel("head")
    ax.set_ylabel("layer")
    ax.set_title(title)
    for l in range(n_layers):
        for h in range(n_heads):
            val = effect[l, h]
            if abs(val) > 0.4 * vmax:
                ax.text(h, l, f"{val:.2f}", ha="center", va="center", fontsize=6,
                        color="white" if abs(val) > 0.7 * vmax else "black")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="baseline - patched logit diff")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_attention_pattern(pattern, str_tokens, title: str, save_path: str):
    """pattern: [dest, src] attention weights (already indexed to one head).
    Static matplotlib heatmap -- same fallback style as
    notebooks/00_feasibility.ipynb, saved to disk instead of shown inline."""
    pattern = pattern.detach().cpu().numpy() if hasattr(pattern, "detach") else np.asarray(pattern)

    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(pattern, cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks(range(len(str_tokens)))
    ax.set_yticks(range(len(str_tokens)))
    ax.set_xticklabels(str_tokens, rotation=60, ha="right")
    ax.set_yticklabels(str_tokens)
    ax.set_xlabel("source (attended to)")
    ax.set_ylabel("destination (attending from)")
    ax.set_title(title)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
