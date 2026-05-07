# mech-interp-rajat

Mechanistic interpretability project: reproducing the IOI circuit (Wang et al., 2022) in GPT-2 small using TransformerLens, then extending the analysis to retrieval-augmented inputs.

> Status: in progress. Public-facing project description will be expanded as phases complete.

## Repo layout

```
notebooks/   collaborative analysis notebooks
notes/       author's own observations and paper notes (hand-written)
src/         plotting and utility helpers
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

## Phases

- [ ] Phase 1 — Feasibility (`notebooks/00_feasibility.ipynb`)
- [ ] Phase 2 — IOI reproduction (`notebooks/01_ioi_reproduction.ipynb`)
- [ ] Phase 3 — Extension: RAG-circuits (`notebooks/02_extension.ipynb`)
- [ ] Phase 4 — Writeup

## References

- Wang et al., *Interpretability in the Wild: a Circuit for Indirect Object Identification in GPT-2 Small*, arXiv:2211.00593
- Anthropic, *A Mathematical Framework for Transformer Circuits*, transformer-circuits.pub (2021)
- Neel Nanda, *200 Concrete Open Problems in Mechanistic Interpretability*
- TransformerLens: github.com/neelnanda-io/TransformerLens
