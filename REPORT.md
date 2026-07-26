# Reproducing the IOI Circuit in GPT-2 Small — Report

**Author:** Rajat Choudhary
**Model:** GPT-2 small (`gpt2` via TransformerLens), 12 layers, 12 heads, d_model=768, ~163M params (incl. embeddings)
**Device:** CPU (Apple Silicon, M2 MacBook Air)
**Status:** Reproduction complete. All numbers below come from an actual run of `src/run_experiment.py` — see `results/run_log.txt` for the raw log and `results/summary.json` for the machine-readable output.

---

## 1. Research question

Wang et al. (2022), *"Interpretability in the Wild: A Circuit for Indirect Object Identification in GPT-2 Small"* (arXiv:2211.00593), claims a specific, small circuit of attention heads is responsible for GPT-2 small's ability to solve the Indirect Object Identification (IOI) task — predicting the correct name in sentences like *"When John and Mary went to the store, John gave a drink to ___"* (correct answer: Mary, the Indirect Object; the Subject, John, is a distractor since it's mentioned twice).

This project asks: **does that circuit actually show up if I run the analysis myself, from scratch, on my own dataset and my own implementation of activation patching and ablation** — not by citing the paper's numbers, but by measuring my own?

## 2. Task and dataset

Template: `"When {A} and {B} went to the {place}, {S} gave a {object} to"`, where the model should predict the Indirect Object (IO) name as the next token. The Subject name (S) is mentioned twice — once in the `{A}`/`{B}` pair, once again right before "gave" — while the IO name appears once. Whether the IO name comes first or second in the `{A}, {B}` pair is balanced ~50/50 (107/93 in the actual generated set) so the circuit found isn't just tracking sentence position.

All names/places/objects are drawn from pools pre-filtered to single-GPT-2-token words (verified interactively against the real tokenizer), which keeps every prompt at a fixed 15-token sequence length (including the prepended BOS token) — no padding or attention masking needed anywhere downstream.

For activation patching, a matched **corrupted (ABC) dataset** is built alongside the clean one: the repeated Subject name is swapped for a third, unrelated name, breaking the token-duplication signal while leaving every other token position identical. That position-alignment is what makes patching between clean and corrupted runs valid.

**n = 200 prompts**, seed 0. (An earlier n=12 pilot run gave directionally identical but noisier results — see §6.)

## 3. Baseline metric

Metric: `logit_diff = logit(IO) - logit(S)` at the final sequence position (where the model predicts the next token), averaged across the dataset.

| Quantity | Value |
|---|---|
| Baseline mean logit-diff (clean run) | **3.7323** (std 1.5534) |
| Baseline IO > S accuracy (fraction of examples where the model prefers IO) | **98.5%** |
| Corrupted-prompt-only logit-diff (sanity check — no patching, just running the corrupted sentence) | 0.0585 |

The corrupted-only number is the key sanity check: with the Subject-name duplication removed, the model has essentially no preference between the two names left in the sentence (0.06 vs 3.73) — confirming the task really does hinge on the name-duplication signal, not some other cue.

## 4. Method: activation patching

For every (layer, head) pair, its attention output (`z`) at a fixed position was patched from the **corrupted** run into the **clean** run's forward pass, and the resulting drop in logit-diff (relative to the unpatched clean baseline) was recorded as that head's "effect." Two positions were swept separately:

- **END position** (token 14, "to" — where the final prediction is made): surfaces heads that write directly to the answer.
- **S2 position** (token 10, the repeated Subject-name slot): surfaces heads involved in *detecting* the duplication earlier in the sequence, whose effect only shows up once information propagates to END.

Heads were flagged "significant" at either position using a >3σ threshold over the per-head effect distribution (with a top-K fallback to guarantee at least a few candidates surface even if nothing clears 3σ outright).

### 4.1 Significant heads at END position

| Layer | Head | Effect | Role (candidate) |
|---|---|---|---|
| 7 | 9 | +0.890 | S-inhibition |
| 8 | 6 | +1.328 | S-inhibition |
| 8 | 10 | +1.120 | S-inhibition |
| 10 | 7 | **-1.639** | Negative name mover |
| 11 | 10 | -0.973 | Negative name mover |

The three positive-effect heads attend heavily to the S2 position (attn-to-S2 of 0.44–0.84, versus 0.02–0.10 to the IO/S1 positions) — consistent with the paper's "S-inhibition head" role: heads that suppress attention to the (already-seen) Subject name so the final prediction isn't dragged toward it.

The two negative-effect heads are the more interesting finding: patching them *increases* logit-diff relative to the unpatched clean run, meaning they attend heavily to the IO position (0.61–0.77) but *push the logits away from* the correct answer — a "negative name mover," a real and somewhat counterintuitive phenomenon also reported in the original paper's appendix. This wasn't assumed going in; it fell out of the actual sign of the measured effect.

### 4.2 Significant heads at S2 position

| Layer | Head | Effect | attn(S2→S1) | Role (candidate) |
|---|---|---|---|---|
| 3 | 0 | +0.686 | 0.765 | Duplicate-token / induction |
| 5 | 5 | +1.302 | 0.005 | Unclear |
| 5 | 9 | +0.509 | 0.011 | Unclear |
| 6 | 9 | +0.558 | 0.011 | Unclear |

Only L3H0 shows the attention pattern (high attention from the S2 position back to the first occurrence of the same name, S1) that would mark it as a clean "duplicate-token head" in the paper's sense. The other three heads show a real, sizeable effect on the metric at this position but don't show the expected attention signature — honestly labeled "unclear" rather than force-fit into a role. This is a real limitation of doing single-position attention-pattern inspection as the only secondary signal (see §7).

## 5. Circuit identification and ablation validation

The union of significant heads across both sweeps forms a **9-head candidate circuit**: `(7,9), (11,10), (6,9), (5,9), (8,10), (5,5), (8,6), (10,7), (3,0)` (layer, head), each ablated at its own relevant position (END or S2).

**Validation:** mean-ablate all 9 circuit heads simultaneously (replacing each head's output at its position with the *mean* of that activation across the batch, not zero — a less distribution-shifting intervention than zero-ablation) and compare the resulting logit-diff against 20 random draws of 9-head sets (same position mix, heads outside the identified circuit).

| | Mean logit-diff after ablation | Drop vs. baseline (3.7323) |
|---|---|---|
| **Identified circuit** (9 heads) | **-0.1267** | **103.4%** (flips the model's preference to favor S over IO) |
| Random control (mean of 20 draws) | 3.7421 (std 0.1798) | -0.3% (no meaningful change) |

**z-score of the circuit's ablation effect relative to the random-control distribution: -21.51.** Ablating the identified circuit doesn't just weaken the IOI effect — it *reverses* the model's default preference, while ablating an equal number of random heads does essentially nothing. This is a large, unambiguous signal that the identified heads are doing real, specific work on this task.

## 6. n=12 pilot vs. n=200 final run

An earlier pilot run at n=12 (kept out of the final numbers above, but worth reporting honestly) found the same qualitative circuit — the same three S-inhibition candidates, the same two negative name movers, and one clean duplicate-token head — with baseline logit-diff 3.39 / 91.7% accuracy and an ablation z-score of -22.2. Moving to n=200 tightened the accuracy estimate (91.7% → 98.5%) and the S2-position picture shifted slightly (two heads from the n=12 run, at (0,1) and (0,10), dropped out of the n=200 circuit while (5,9) entered it) — expected sampling variance in which heads clear a 3σ threshold on a noisy per-head statistic, not a contradiction. The core finding — a small set of heads whose ablation reverses the model's IOI preference, versus no effect from random heads — held at both sample sizes.

## 7. Limitations and honest caveats

- **CPU-only, no GPU.** The two full (layer, head) patching sweeps at n=200 took ~311s and ~284s respectively (~10 minutes total for both), which capped how large a dataset and how many random-control draws were practical in one run.
- **Single patching direction.** Only corrupted→clean patching was run (measuring how much of the clean behavior a head can restore). The paper also uses the reverse direction (clean→corrupted) for some analyses; not attempted here.
- **Attention-pattern role labeling is a coarse heuristic.** Three of the four S2-position heads show a real ablation effect but not the "attends S2→S1" pattern expected of a duplicate-token head — honestly labeled "unclear" rather than fit to a preconceived role. A fuller path-patching analysis (patching a specific upstream head's output into a specific downstream head's input, rather than patching straight to the final logits) would be needed to actually determine what these heads compute.
- **3σ threshold + top-K fallback is a heuristic, not a principled significance test** for a within-model, non-independent set of head-effect measurements. It's standard practice in the mech interp community for this kind of exploratory sweep, but it isn't a p-value.
- **Only one model, one task.** No claim is made about how this generalizes to other GPT-2 sizes or other indirect-reference tasks.

## 8. Reproducing this report

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python3 src/run_experiment.py
```

CPU-only, ~11 minutes end to end at n=200 on an M2 MacBook Air (nearly all of it the two patching sweeps). Produces `results/summary.json`, `results/run_log.txt`, and the three plots referenced above. Re-running will reproduce the same numbers (`seed=0`) up to floating-point noise from BLAS thread scheduling.

## 9. References

- Wang et al., *Interpretability in the Wild: a Circuit for Indirect Object Identification in GPT-2 Small*, arXiv:2211.00593
- Anthropic, *A Mathematical Framework for Transformer Circuits*, transformer-circuits.pub (2021)
- Neel Nanda, *200 Concrete Open Problems in Mechanistic Interpretability*
- TransformerLens: github.com/neelnanda-io/TransformerLens
