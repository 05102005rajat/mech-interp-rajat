"""End-to-end IOI circuit reproduction pipeline for GPT-2 small.

Run directly:

    .venv/bin/python3 src/run_experiment.py

Everything below is designed to be re-run from scratch by anyone who clones
the repo: it (1) builds the IOI dataset, (2) measures the baseline logit
difference, (3) runs two activation-patching sweeps (at the END position and
at the repeated-subject / S2 position) across every (layer, head) in GPT-2
small, (4) uses the patched-effect ranking plus a real attention-pattern
check to name candidate circuit roles, (5) validates the identified circuit
with a mean-ablation vs. random-control comparison, and (6) writes every
number and plot to results/.

No numbers in results/summary.json or the printed log are hardcoded from the
Wang et al. (2022) paper -- they come from this run, on this machine, on
this dataset.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.ioi_dataset import generate_dataset  # noqa: E402
from src.metrics import logit_diff, io_accuracy  # noqa: E402
from src.patching import get_corrupted_z_cache, run_patching_sweep  # noqa: E402
from src.ablation import circuit_ablation_effect, random_control_ablation  # noqa: E402
from src.helpers import plot_head_heatmap, plot_attention_pattern  # noqa: E402
from transformer_lens import HookedTransformer  # noqa: E402

RESULTS_DIR = REPO_ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

N_PROMPTS = 200
SEED = 0
DEVICE = "cpu"  # explicit: this whole pipeline is CPU-only, see README/REPORT


def select_significant_heads(effect: np.ndarray, min_count=3, max_count=12):
    """Data-driven selection of heads that stand out from the noise floor of
    a patching sweep, instead of assuming a fixed count in advance. Tries
    progressively looser z-score-style thresholds against the *magnitude*
    distribution of this specific sweep's 144 head effects, falls back to a
    fixed top-K by magnitude if nothing clears any threshold."""
    flat = effect.flatten()
    mu, sigma = flat.mean(), flat.std()
    for k in (3.0, 2.5, 2.0, 1.5):
        idx = np.argwhere(np.abs(effect - mu) > k * sigma)
        if min_count <= len(idx) <= max_count:
            return [(int(x[0]), int(x[1])) for x in idx], k
    # fallback: fixed top-K by absolute magnitude
    flat_idx = np.argsort(-np.abs(flat))[:max_count]
    idx = [(int(i // effect.shape[1]), int(i % effect.shape[1])) for i in flat_idx]
    return idx, None


def main():
    log = []

    def p(*args):
        msg = " ".join(str(a) for a in args)
        print(msg, flush=True)
        log.append(msg)

    t_run_start = time.time()
    p(f"=== IOI circuit reproduction run — {time.strftime('%Y-%m-%d %H:%M:%S')} ===")
    p(f"device={DEVICE}, n_prompts={N_PROMPTS}, seed={SEED}")

    torch.set_grad_enabled(False)
    model = HookedTransformer.from_pretrained("gpt2", device=DEVICE)
    model.eval()
    n_layers, n_heads = model.cfg.n_layers, model.cfg.n_heads
    p(f"Loaded gpt2: n_layers={n_layers}, n_heads={n_heads}, d_model={model.cfg.d_model}, "
      f"d_head={model.cfg.d_head}, n_params~={sum(p_.numel() for p_ in model.parameters())/1e6:.1f}M")

    # ------------------------------------------------------------------
    # 1. Dataset
    # ------------------------------------------------------------------
    t0 = time.time()
    ds = generate_dataset(model, n_prompts=N_PROMPTS, seed=SEED)
    p(f"Dataset built: {len(ds.prompts)} prompts in {time.time()-t0:.1f}s")
    p(f"Example clean prompt:     {ds.prompts[0]!r}")
    p(f"Example corrupted prompt: {ds.corrupted_prompts[0]!r}")
    n_io_first = sum(1 for m in ds.meta if m["io_first"])
    p(f"IO-mentioned-first / IO-mentioned-second split: {n_io_first} / {len(ds.meta) - n_io_first}")

    # ------------------------------------------------------------------
    # 2. Baseline metric
    # ------------------------------------------------------------------
    t0 = time.time()
    clean_logits, clean_cache = model.run_with_cache(ds.clean_tokens)
    baseline_diff = logit_diff(clean_logits, ds.io_token_ids, ds.s_token_ids, ds.end_pos).item()
    baseline_diffs_per_example = logit_diff(
        clean_logits, ds.io_token_ids, ds.s_token_ids, ds.end_pos, per_example=True
    )
    baseline_acc = io_accuracy(clean_logits, ds.io_token_ids, ds.s_token_ids, ds.end_pos)
    p(f"Clean forward+cache pass: {time.time()-t0:.1f}s")
    p(f"BASELINE mean logit-diff (IO - S): {baseline_diff:.4f} "
      f"(std={baseline_diffs_per_example.std().item():.4f})")
    p(f"BASELINE IO>S accuracy: {baseline_acc*100:.1f}%")

    corrupted_logits = model(ds.corrupted_tokens)
    corrupted_diff = logit_diff(corrupted_logits, ds.io_token_ids, ds.s_token_ids, ds.end_pos).item()
    p(f"Corrupted-prompt-only mean logit-diff (sanity check, no patching): {corrupted_diff:.4f}")

    # ------------------------------------------------------------------
    # 3. Activation patching sweeps
    # ------------------------------------------------------------------
    t0 = time.time()
    corrupted_cache = get_corrupted_z_cache(model, ds.corrupted_tokens)
    p(f"Corrupted cache built in {time.time()-t0:.1f}s")

    p(f"--- Patching sweep @ END position ({ds.end_pos}) ---")
    t0 = time.time()
    effect_end = run_patching_sweep(
        model, ds.clean_tokens, corrupted_cache, ds.io_token_ids, ds.s_token_ids,
        position=ds.end_pos, end_pos=ds.end_pos, baseline_diff=baseline_diff,
    )
    p(f"END sweep done in {time.time()-t0:.1f}s")

    p(f"--- Patching sweep @ S2 position ({ds.s2_pos}) ---")
    t0 = time.time()
    effect_s2 = run_patching_sweep(
        model, ds.clean_tokens, corrupted_cache, ds.io_token_ids, ds.s_token_ids,
        position=ds.s2_pos, end_pos=ds.end_pos, baseline_diff=baseline_diff,
    )
    p(f"S2 sweep done in {time.time()-t0:.1f}s")

    np.save(RESULTS_DIR / "patching_effect_end.npy", effect_end)
    np.save(RESULTS_DIR / "patching_effect_s2.npy", effect_s2)
    plot_head_heatmap(effect_end, "Patching effect on logit-diff — corrupted->clean @ END position",
                       str(RESULTS_DIR / "patching_end.png"))
    plot_head_heatmap(effect_s2, "Patching effect on logit-diff — corrupted->clean @ S2 position",
                       str(RESULTS_DIR / "patching_s2.png"))
    p(f"Saved patching heatmaps + raw arrays to {RESULTS_DIR}")

    # ------------------------------------------------------------------
    # 4. Circuit identification
    # ------------------------------------------------------------------
    end_heads, end_thresh = select_significant_heads(effect_end)
    s2_heads, s2_thresh = select_significant_heads(effect_s2)
    p(f"Significant END-position heads (threshold={end_thresh} sigma or top-K fallback): {end_heads}")
    p(f"Significant S2-position heads (threshold={s2_thresh} sigma or top-K fallback): {s2_heads}")

    n = ds.clean_tokens.shape[0]
    idx_arange = torch.arange(n)

    end_head_info = []
    for (l, h) in end_heads:
        pattern = clean_cache["pattern", l][:, h, ds.end_pos, :]  # [n, seq]
        attn_io = pattern[idx_arange, ds.io_pos].mean().item()
        attn_s1 = pattern[idx_arange, ds.s1_pos].mean().item()
        attn_s2 = pattern[:, ds.s2_pos].mean().item()
        eff = float(effect_end[l, h])
        if eff > 0 and attn_io > max(attn_s1, attn_s2):
            role = "name_mover (candidate)"
        elif eff < 0 and attn_io > max(attn_s1, attn_s2):
            role = "negative_name_mover (candidate)"
        elif attn_s1 > attn_io or attn_s2 > attn_io:
            role = "s_inhibition (candidate)"
        else:
            role = "unclear"
        end_head_info.append({
            "layer": l, "head": h, "effect": eff,
            "attn_to_IO": attn_io, "attn_to_S1": attn_s1, "attn_to_S2": attn_s2,
            "role": role,
        })
        p(f"  END head L{l}H{h}: effect={eff:+.4f}  attn->IO={attn_io:.3f}  "
          f"attn->S1={attn_s1:.3f}  attn->S2={attn_s2:.3f}  => {role}")

    s2_head_info = []
    for (l, h) in s2_heads:
        pattern = clean_cache["pattern", l][:, h, ds.s2_pos, :]  # [n, seq]
        attn_s1 = pattern[idx_arange, ds.s1_pos].mean().item()
        eff = float(effect_s2[l, h])
        role = "duplicate_token/induction (candidate)" if attn_s1 > 0.15 else "unclear"
        s2_head_info.append({
            "layer": l, "head": h, "effect": eff, "attn_S2_to_S1": attn_s1, "role": role,
        })
        p(f"  S2 head L{l}H{h}: effect={eff:+.4f}  attn(S2->S1)={attn_s1:.3f}  => {role}")

    # ------------------------------------------------------------------
    # 5. Ablation validation
    # ------------------------------------------------------------------
    circuit_specs = [(info["layer"], info["head"], ds.end_pos) for info in end_head_info]
    circuit_specs += [(info["layer"], info["head"], ds.s2_pos) for info in s2_head_info]
    # de-dup in case a head appears significant in both sweeps
    circuit_specs = list({(l, h, pos) for (l, h, pos) in circuit_specs})
    p(f"Final identified circuit ({len(circuit_specs)} heads): {circuit_specs}")

    t0 = time.time()
    circuit_diff = circuit_ablation_effect(
        model, ds.clean_tokens, ds.io_token_ids, ds.s_token_ids, ds.end_pos,
        circuit_specs, clean_cache, mode="mean",
    )
    p(f"Circuit mean-ablation logit-diff: {circuit_diff:.4f} "
      f"(baseline was {baseline_diff:.4f}) [{time.time()-t0:.1f}s]")

    t0 = time.time()
    random_diffs = random_control_ablation(
        model, ds.clean_tokens, ds.io_token_ids, ds.s_token_ids, ds.end_pos,
        circuit_specs, clean_cache, n_layers, n_heads, n_draws=20, seed=1, mode="mean",
    )
    random_diffs = np.array(random_diffs)
    p(f"Random-control ablation ({len(random_diffs)} draws, same size/position mix) "
      f"[{time.time()-t0:.1f}s]:")
    p(f"  mean={random_diffs.mean():.4f}  std={random_diffs.std():.4f}  "
      f"min={random_diffs.min():.4f}  max={random_diffs.max():.4f}")
    p(f"Circuit ablation drop: {baseline_diff - circuit_diff:.4f} "
      f"({(baseline_diff - circuit_diff)/baseline_diff*100:.1f}% of baseline)")
    p(f"Random ablation mean drop: {baseline_diff - random_diffs.mean():.4f} "
      f"({(baseline_diff - random_diffs.mean())/baseline_diff*100:.1f}% of baseline)")
    z_score = (circuit_diff - random_diffs.mean()) / (random_diffs.std() + 1e-8)
    p(f"Circuit ablation z-score relative to random-control distribution: {z_score:.2f}")

    # ------------------------------------------------------------------
    # 6. A real attention-pattern visualization for the top name-mover head
    # ------------------------------------------------------------------
    name_movers = [info for info in end_head_info if info["role"] == "name_mover (candidate)"]
    if name_movers:
        top = max(name_movers, key=lambda d: d["effect"])
    else:
        top = max(end_head_info, key=lambda d: abs(d["effect"]))
    l, h = top["layer"], top["head"]
    example_idx = 0
    str_tokens = model.to_str_tokens(ds.prompts[example_idx])
    pattern = clean_cache["pattern", l][example_idx, h]  # [dest, src]
    plot_attention_pattern(
        pattern, str_tokens,
        f"GPT-2 small — head L{l}H{h} attention on: {ds.prompts[example_idx]!r}",
        str(RESULTS_DIR / "top_head_attention_pattern.png"),
    )
    p(f"Saved attention-pattern plot for top head L{l}H{h} to {RESULTS_DIR}/top_head_attention_pattern.png")

    # ------------------------------------------------------------------
    # 7. Save everything
    # ------------------------------------------------------------------
    summary = {
        "n_prompts": len(ds.prompts),
        "seed": SEED,
        "device": DEVICE,
        "baseline_logit_diff_mean": baseline_diff,
        "baseline_logit_diff_std": baseline_diffs_per_example.std().item(),
        "baseline_io_gt_s_accuracy": baseline_acc,
        "corrupted_only_logit_diff_mean": corrupted_diff,
        "end_position_significant_heads": end_head_info,
        "s2_position_significant_heads": s2_head_info,
        "circuit_specs": circuit_specs,
        "circuit_mean_ablation_logit_diff": circuit_diff,
        "random_control_ablation_logit_diffs": random_diffs.tolist(),
        "random_control_mean": float(random_diffs.mean()),
        "random_control_std": float(random_diffs.std()),
        "circuit_vs_random_zscore": float(z_score),
        "top_head_for_attention_plot": {"layer": l, "head": h},
        "total_runtime_sec": time.time() - t_run_start,
    }
    with open(RESULTS_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    with open(RESULTS_DIR / "run_log.txt", "w") as f:
        f.write("\n".join(log))

    p(f"=== Done in {time.time()-t_run_start:.1f}s total. "
      f"Results in {RESULTS_DIR} ===")


if __name__ == "__main__":
    main()
