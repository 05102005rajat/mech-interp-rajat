# mech-interp-rajat

Mechanistic interpretability project: reproducing the IOI circuit (Wang et al., 2022) in GPT-2 small using TransformerLens, then extending the analysis to retrieval-augmented inputs.

> Status: Phase 2 (IOI reproduction) complete — see `REPORT.md` for the full writeup with real numbers. Phase 3 (RAG-circuits extension) not started yet.

## Key result

At n=200 prompts, the model's baseline preference for the correct name is strong (logit-diff 3.73, 98.5% accuracy). Mean-ablating a 9-head circuit identified via activation patching doesn't just weaken that preference — it **reverses** it (logit-diff drops to -0.13), while ablating an equal number of random heads leaves it essentially untouched (z = -21.5 relative to a 20-draw random-control distribution). Full methodology and honest limitations in [`REPORT.md`](REPORT.md).

## Repo layout

```
notebooks/   collaborative analysis notebooks
notes/       author's own observations and paper notes (hand-written)
src/         dataset generation, metrics, patching, ablation, plotting
results/     patching heatmaps, attention plots, and the raw summary.json from the last full run
```

## Setup

**Local (recommended for iteration):**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m ipykernel install --user --name mech-interp-rajat
jupyter lab
```

**Colab:** open any notebook under `notebooks/` and run the first cell — dependencies are installed inline.

**Re-running the IOI reproduction pipeline end to end** (dataset → baseline metric → activation patching → circuit ID → ablation validation → plots), no notebook required:

```bash
.venv/bin/python3 src/run_experiment.py
```

This is CPU-only and takes on the order of 15 minutes on a laptop (M2 MacBook Air, 8 cores) — nearly all of that is the two full (layer, head) activation-patching sweeps over the dataset. See `REPORT.md` for what it actually produced on the last run.

## Phases

- [x] Phase 1 — Feasibility (`notebooks/00_feasibility.ipynb`)
- [x] Phase 2 — IOI reproduction (`src/`, `results/`, `REPORT.md`)
- [ ] Phase 3 — Extension: RAG-circuits (`notebooks/02_extension.ipynb`)
- [ ] Phase 4 — Writeup

## References

- Wang et al., *Interpretability in the Wild: a Circuit for Indirect Object Identification in GPT-2 Small*, arXiv:2211.00593
- Anthropic, *A Mathematical Framework for Transformer Circuits*, transformer-circuits.pub (2021)
- Neel Nanda, *200 Concrete Open Problems in Mechanistic Interpretability*
- TransformerLens: github.com/neelnanda-io/TransformerLens
