import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

splits = {s: pd.read_csv(f"data/processed/{s}.csv") for s in ["train", "val", "test"]}
train, test = splits["train"], splits["test"]

# proline check
print(train.groupby("mut_aa")["ddg"].mean().sort_values().head())

# mean baseline
pred = train["ddg"].mean()
rmse = np.sqrt(((test["ddg"] - pred) ** 2).mean())
print(f"baseline RMSE: {rmse:.3f}")
for name, df in splits.items():
    plt.hist(df["ddg"], bins=100, alpha=0.5, density=True, label=name)
plt.axvline(0, color="k", lw=0.8)
plt.xlabel("ΔΔG (kcal/mol)  (negative = destabilizing)")
plt.ylabel("density")
plt.savefig("ddg_hist.png")
plt.legend()
plt.show()
