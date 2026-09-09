# mech-interp-rajat

Reproducing the **Indirect Object Identification circuit** (Wang et al., 2022) in
GPT-2 small with TransformerLens: activation patching to locate the circuit,
attention patterns to assign each head a role, and a random-control ablation to
check the result is real.

| | |
|---|---|
| **Circuit size** | 9 heads |
| **Baseline logit diff** | 3.7323 (std 1.5534), IO-over-S accuracy 98.5% |
| **Circuit mean-ablation** | -0.1267, a **103.4% drop** from baseline |
| **Random control (20 draws)** | -0.3% drop, mean 3.7421 (std 0.1798) |
| **z-score vs. control** | **-21.51** |
| **Dataset** | 200 prompts, seed 0, CPU only |

Full methodology and honest limitations in [`REPORT.md`](REPORT.md).

## Why I built it

Most of what I had built sat on top of models through an API. I wanted one
project where the object of study is the model itself, and where the deliverable
is a claim about internal mechanism rather than a shipped interface.

I picked a published circuit rather than hunting for a new one on purpose. With a
known answer, the thing being tested is whether *my* methodology recovers it,
which is a question I can actually check.

## The interesting problem: how do you know a circuit is real?

Ablating nine attention heads will move almost any metric. That makes a large
effect size close to worthless on its own as evidence, and it is the easiest
place for interpretability work to fool itself.

So the circuit is tested against a null: **20 random head sets, matched to the
circuit on both size and token position.** If the mechanism claim is true, the
identified circuit should destroy the behaviour and matched random sets should
not.

```
Baseline logit diff                 3.7323
Circuit mean-ablation               -0.1267   (drop: 3.8590, 103.4% of baseline)
Random control, 20 draws            mean 3.7421  std 0.1798  min 3.2260  max 4.2063
Random ablation drop                -0.0098   (-0.3% of baseline)
Circuit z-score vs. control dist.   -21.51
```

Ablating the circuit does not merely weaken the model's preference for the
correct name, it **inverts** it. Ablating matched random heads leaves it intact.

## The circuit

Nine heads, with roles read off attention patterns rather than assigned from
effect size alone. Position 14 is END, position 10 is S2.

| Head | Position | Effect | Attention | Role |
|---|---|---|---|---|
| L10H7 | END | -1.639 | 0.773 to IO | negative name mover |
| L11H10 | END | -0.973 | 0.612 to IO | negative name mover |
| L8H6 | END | +1.328 | 0.840 to S2 | S-inhibition |
| L8H10 | END | +1.120 | 0.386 to S2 | S-inhibition |
| L7H9 | END | +0.890 | 0.441 to S2 | S-inhibition |
| L3H0 | S2 | +0.686 | 0.765 S2 to S1 | duplicate-token / induction |
| L5H5 | S2 | +1.302 | 0.005 S2 to S1 | unclear |
| L6H9 | S2 | +0.558 | 0.011 S2 to S1 | unclear |
| L5H9 | S2 | +0.509 | 0.022 S2 to S1 | unclear |

Three heads are labelled **unclear** rather than forced into a role. They have
real patching effects but attention patterns that do not support the
duplicate-token story, and saying so is more useful than a tidy diagram.

## Architecture

```
src/ioi_dataset.py     prompt generation (clean / corrupted pairs)
src/metrics.py         logit difference, IO-over-S accuracy
src/patching.py        (layer, head) activation-patching sweeps
src/ablation.py        mean ablation + random-control sampling
src/run_experiment.py  full pipeline driver, writes results/
```

The pipeline runs dataset generation, then the baseline metric, then two full
`(layer, head)` patching sweeps at the END and S2 positions, then circuit
identification, then ablation validation, then plots. Every run writes
`results/summary.json` and a timestamped `results/run_log.txt`, so a claim in the
report can be traced back to the run that produced it.

## Results

`results/` holds the artifacts from the last full run:

- `summary.json` — every number quoted above, machine-readable
- `run_log.txt` — the full run trace including per-head effects and timings
- `patching_effect_end.npy`, `patching_effect_s2.npy` — raw patching sweeps
- `patching_end.png`, `patching_s2.png` — patching heatmaps by layer and head
- `top_head_attention_pattern.png` — attention pattern for L10H7

## How to run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

.venv/bin/python3 src/run_experiment.py
```

CPU only, roughly 15 minutes on an M2 MacBook Air (8 cores). Nearly all of that
is the two full activation-patching sweeps. No notebook required, though
`notebooks/01_ioi_reproduction.ipynb` walks through the same analysis
interactively and `notebooks/00_feasibility.ipynb` is the initial spike.

For Jupyter:

```bash
python -m ipykernel install --user --name mech-interp-rajat
jupyter lab
```

## References

- Wang et al., *Interpretability in the Wild: a Circuit for Indirect Object Identification in GPT-2 Small*, arXiv:2211.00593
- Anthropic, *A Mathematical Framework for Transformer Circuits*, transformer-circuits.pub (2021)
- Neel Nanda, *200 Concrete Open Problems in Mechanistic Interpretability*
- TransformerLens: github.com/neelnanda-io/TransformerLens
