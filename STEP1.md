# Step 1: a one-hot MLP baseline

**Goal:** a complete, honest PyTorch pipeline from CSV to a test-set Spearman, with the simplest
model that could work. Everything later (CNN, transformer, ESM-2, ensembles) reuses this
plumbing, so it's worth getting clean now. The model itself is the least interesting part.

**Done when:** `pytest` passes, `python -m stabpred.train` writes `test_metrics.json`, and the
MLP row of the README results table is filled in next to the mean-predictor baseline.

Work through the tasks in order. Each one has a test file that defines "correct"; run just that
file while you work (`pytest tests/test_features.py -q`). The hints are nudges, not answers;
try first and read them when stuck.

---

## Task 0: get the data and look at it (≈1 h)

```bash
pip install -e ".[dev]"
python scripts/download_data.py
python scripts/make_splits.py
```

`make_splits.py` guesses the column names of the Tsuboyama table (`WT_name`, `aa_seq`,
`mut_type`, `ddG_ML`, `WT_cluster`). If it stops with a "missing column" error, read the header
it prints and pass the right names with `--col-*`. Then, in a notebook:

- How many proteins and mutants are in each split? Plot the ddG histogram. Is it symmetric?
- Confirm the sign convention: are mutations to proline, or of buried hydrophobics to charged
  residues, mostly negative?
- **Compute the baseline:** predict the train-set mean ddG for every test mutant. What RMSE
  does that give? Spearman is undefined for a constant (why?). Put the RMSE in the README.
  Every model from now on has to beat this.

> 💡 Your GP work already gives you the instinct here: a held-out-*protein* split is the
> "extrapolation" regime, much harder than interpolating between mutants of a seen protein.
> Expect numbers well below what random-split papers report.

## Task 1: featurization (`src/stabpred/features.py`)

Implement `one_hot`, `mutation_features`, `feature_dim`. Spec: `tests/test_features.py`.

Start with `window=0` (40 features: wild-type one-hot ⊕ mutant one-hot), get the whole
pipeline running, and only then try `window=3` or `5`.

<details><summary>Hints</summary>

- `np.zeros((len(seq), 20), dtype=np.float32)` then index with a list of
  `AA_TO_IDX[aa]`. Fancy indexing (`x[np.arange(L), idx] = 1`) avoids a Python loop.
- For the window, the cleanest trick is to pad the one-hot matrix with `window` zero rows at
  each end (`np.pad`), after which residue `position-1` sits at row `position-1+window`.
- `np.concatenate([...]).ravel()` to flatten.
- Think about whether the window should be the *wild-type* context or the *mutant* context.
  (They differ at one row. Does it matter, given you already encode wt_aa and mut_aa?)
</details>

## Task 2: `Dataset` and `DataLoader` (`src/stabpred/data.py`)

Implement `MutationDataset` and `make_loaders`. Spec: `tests/test_data.py`.

<details><summary>Hints</summary>

- A `Dataset` only needs `__len__` and `__getitem__`. The `DataLoader` handles batching,
  shuffling and (optionally) worker processes by stacking what `__getitem__` returns.
- Precomputing one big `(N, D)` float32 tensor in `__init__` is fine here
  (300k × 160 × 4 bytes ≈ 200 MB at window=3). Do the arithmetic for window=10 too.
- `torch.from_numpy(arr)` shares memory with the array; `torch.tensor(arr)` copies.
- Iterate a loader once by hand and print `x.shape, y.shape` for one batch. Do it every time
  you write a new loader; it's the cheapest bug-catcher in deep learning.
</details>

## Task 3: the model (`src/stabpred/models/mlp.py`)

Implement `MLP`. Spec: `tests/test_mlp.py`, which includes an **overfit-a-tiny-batch** test.
Keep that habit for every model you build: if it can't memorize 16 points, don't bother
training on 300k.

<details><summary>Hints</summary>

- Loop over `zip([in_dim, *hidden_dims], hidden_dims)` to build `Linear → ReLU → Dropout`
  blocks, then a final `Linear(hidden_dims[-1], 1)`.
- `.squeeze(-1)` at the end of `forward`. Then try removing it and computing
  `mse_loss(pred, y)` with `pred` of shape (B, 1) and `y` of shape (B,): what shape is the
  difference? (PyTorch warns; read the warning.)
- `sum(p.numel() for p in model.parameters())` gives the parameter count for the README.
</details>

## Task 4: metrics (`src/stabpred/metrics.py`)

Implement `regression_metrics`. Spec: `tests/test_metrics.py`.

<details><summary>Hints</summary>

- `scipy.stats.spearmanr(a, b).statistic` (older SciPy: `.correlation` or `[0]`).
- Return `float(...)`, not NumPy scalars, so `json.dumps` works.
- Worth reading: in stability datasets, why do people care about per-protein Spearman averaged
  over proteins, not just one pooled Spearman? (Optional stretch: add a per-protein version.)
</details>

## Task 5: the training loop (`src/stabpred/train.py`)

Fill in `train_one_epoch`, `evaluate`, and the TODOs in `main`. Start with `--epochs 2` to
check it runs end to end, then train for real.

<details><summary>Hints</summary>

- Optimizer: `torch.optim.AdamW(model.parameters(), lr=..., weight_decay=...)`.
  Loss: `nn.MSELoss()` to start. Later, compare `nn.HuberLoss()`; ddG labels have outliers.
- In `train_one_epoch`, weight the running loss by batch size (`loss.item() * len(x)`), then
  divide by the dataset size, so a small last batch doesn't skew the mean.
- In `evaluate`, collect predictions in a list, `torch.cat` them, then `.cpu().numpy()`.
- Model selection uses **val**. Touch **test** exactly once, at the end. If you tune on test,
  the number in the README stops meaning anything.
</details>

## Task 6: experiment and write it up (≈2 h)

Pick a few and record each in the results table or a short notes section:

1. `--window 0` vs `3` vs `7`. Does local context help on held-out proteins?
2. Change `--hidden` and `--dropout`. Where does val stop improving while train keeps improving?
3. Re-run `scripts/make_splits.py` with `--col-group WT_name` and then with a *random* split
   (you'll write that yourself: a few lines). How much does leakage inflate Spearman? This one
   comparison is a strong talking point in an interview.
4. Plot predicted vs. measured ddG on test. Where is the model worst?

---

## Self-check questions (answer them in your own words before Step 2)

- What does `optimizer.zero_grad()` prevent, and why is accumulation the default?
- What changes between `model.train()` and `model.eval()` for this MLP?
- Why does a one-hot MLP with window=0 have at most 20 × 19 = 380 distinct predictions? What
  does that say about what it can learn, and about why Step 2 adds sequence context?
- How would you get an uncertainty estimate out of this model today? (Preview of Step 5.)

**Next:** Step 2 swaps the fixed window for a 1D CNN over the full sequence, which means
padding variable-length inputs and writing a `collate_fn`. Your `Dataset` will change; your
training loop shouldn't.
