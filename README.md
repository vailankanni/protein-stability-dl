# protein-stability-dl

Predicting the change in folding stability (ΔΔG) caused by single point mutations, built up
step by step in PyTorch: from a one-hot MLP baseline to a fine-tuned protein language model,
ending with a comparison of deep-learning uncertainty against a Gaussian process.

This is a learning project. Each step is written from scratch and kept small enough to read
in one sitting.

## Data

[Tsuboyama et al. 2023, *Nature*](https://www.nature.com/articles/s41586-023-06328-6)
mega-scale cDNA display proteolysis dataset (~776k measurements over hundreds of small
domains), released on [Zenodo](https://zenodo.org/records/7844779) under CC BY 4.0.

**Splits are by protein, not by mutation.** Mutations of the same protein share almost all of
their sequence, so a random split leaks information and inflates scores. Every mutant of a
given wild-type domain lands in exactly one of train / val / test.

```bash
pip install -e ".[dev]"
python scripts/download_data.py     # ~1 GB zip from Zenodo -> data/raw/
python scripts/make_splits.py       # -> data/processed/{train,val,test}.csv
```

## Roadmap

| Step | Model | What it teaches | Status |
|------|-------|-----------------|--------|
| 1 | One-hot MLP | `Dataset`/`DataLoader`, `nn.Module`, training loop, evaluation | 🚧 in progress ([STEP1.md](STEP1.md)) |
| 2 | 1D CNN over a sequence window | Convolutions, padding, local context | ⏳ |
| 3 | Tiny transformer encoder | Embeddings, self-attention, positional encodings, masking | ⏳ |
| 4 | ESM-2 fine-tune | Pretrained protein language models, freezing / LoRA, mixed precision | ⏳ |
| 5 | Uncertainty: deep ensembles & MC dropout vs. GP on ESM embeddings | Calibration, NLL, coverage, when GPs win | ⏳ |

## Results (protein-held-out test set)

| Model | Spearman ρ | Pearson r | RMSE (kcal/mol) | Params | Notes |
|-------|-----------:|----------:|----------------:|-------:|-------|
| Predict train mean | – | – | – | 0 | sanity floor |
| One-hot MLP | – | – | – | – | |
| CNN | – | – | – | – | |
| Tiny transformer | – | – | – | – | |
| ESM-2 (fine-tuned) | – | – | – | – | |
| GP on ESM-2 embeddings | – | – | – | – | |

## Layout

```
scripts/            data download and protein-level splitting
src/stabpred/       package: features, datasets, models, training, metrics
tests/              small shape/behaviour tests (they act as a spec for each step)
data/               raw and processed data (git-ignored)
results/            metrics and plots
```

## License

Code: MIT. Data: CC BY 4.0, Tsuboyama et al. 2023.
