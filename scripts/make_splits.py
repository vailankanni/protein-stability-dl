"""Build protein-level train/val/test splits of single-mutant ddG data.

Why by protein: two mutants of the same domain share ~all of their sequence. If they can land
in both train and test, the model is graded on proteins it has already seen, and the test score
says little about new proteins. Here every mutant of a wild-type domain (or of a cluster of
similar domains, if the table provides one) goes to exactly one split.

    python scripts/make_splits.py

Output: data/processed/{train,val,test}.csv with columns
    protein, wt_seq, mut_seq, mutation, position (1-based), wt_aa, mut_aa, ddg

Sign convention (Tsuboyama 2023): dG is unfolding free energy, so higher = more stable and
ddg = dG(mutant) - dG(wild type). Negative ddg = destabilizing. Check this yourself on a few
rows (e.g. proline into a helix should usually be negative) before trusting it.

The column names below are what we expect in the processed table. If the script stops with a
"missing column" error, open the CSV header, then pass the right names with --col-*.
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

SINGLE_MUT = re.compile(r"^([ACDEFGHIKLMNPQRSTVWY])(\d+)([ACDEFGHIKLMNPQRSTVWY])$")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", type=Path, default=Path("data/raw/Tsuboyama2023_Dataset2_Dataset3_20230416.csv"))
    p.add_argument("--out", type=Path, default=Path("data/processed"))
    p.add_argument("--col-protein", default="WT_name")
    p.add_argument("--col-seq", default="aa_seq")
    p.add_argument("--col-mut", default="mut_type")
    p.add_argument("--col-ddg", default="ddG_ML")
    p.add_argument("--col-group", default="WT_cluster",
                   help="Column grouping similar proteins. Falls back to --col-protein if absent.")
    p.add_argument("--val-frac", type=float, default=0.1)
    p.add_argument("--test-frac", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def load_singles(args) -> pd.DataFrame:
    df = pd.read_csv(args.csv, low_memory=False)
    print(f"Loaded {len(df):,} rows, columns: {list(df.columns)}")

    needed = [args.col_protein, args.col_seq, args.col_mut, args.col_ddg]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise SystemExit(f"Missing column(s) {missing}. Pick the right ones from the list above.")
    group_col = args.col_group if args.col_group in df.columns else args.col_protein
    print(f"Grouping proteins by '{group_col}'")

    out = pd.DataFrame({
        "protein": df[args.col_protein].astype(str),
        "group": df[group_col].astype(str),
        "mut_seq": df[args.col_seq].astype(str),
        "mutation": df[args.col_mut].astype(str),
        # unreliable measurements are stored as non-numeric placeholders; coerce them to NaN
        "ddg": pd.to_numeric(df[args.col_ddg], errors="coerce"),
    })

    m = out["mutation"].str.extract(SINGLE_MUT)
    out["wt_aa"], out["position"], out["mut_aa"] = m[0], pd.to_numeric(m[1]), m[2]
    n0 = len(out)
    out = out.dropna(subset=["ddg", "wt_aa"]).copy()  # drops wt rows, indels, doubles, NaN ddG
    out["position"] = out["position"].astype(int)
    print(f"Kept {len(out):,} / {n0:,} rows that are single substitutions with a numeric ddG")

    # Sanity check: the mutant sequence should carry mut_aa at `position` (1-based).
    seq_ok = [
        0 < pos <= len(s) and s[pos - 1] == aa
        for s, pos, aa in zip(out["mut_seq"], out["position"], out["mut_aa"])
    ]
    seq_ok = np.array(seq_ok)
    print(f"Mutation/sequence consistency: {seq_ok.mean():.1%} of rows match")
    if seq_ok.mean() < 0.95:
        raise SystemExit("Too many mismatches: positions may be offset. Inspect a few rows by hand.")
    out = out[seq_ok].copy()

    out["wt_seq"] = [s[: p - 1] + w + s[p:] for s, p, w in zip(out["mut_seq"], out["position"], out["wt_aa"])]
    out = out.drop_duplicates(subset=["protein", "mutation"])
    return out


def split_by_group(df: pd.DataFrame, val_frac: float, test_frac: float, seed: int):
    groups = df["group"].values
    gss = GroupShuffleSplit(n_splits=1, test_size=test_frac, random_state=seed)
    trainval_idx, test_idx = next(gss.split(df, groups=groups))
    trainval = df.iloc[trainval_idx]
    gss = GroupShuffleSplit(n_splits=1, test_size=val_frac / (1 - test_frac), random_state=seed)
    train_idx, val_idx = next(gss.split(trainval, groups=trainval["group"].values))
    return trainval.iloc[train_idx], trainval.iloc[val_idx], df.iloc[test_idx]


def main():
    args = parse_args()
    df = load_singles(args)
    train, val, test = split_by_group(df, args.val_frac, args.test_frac, args.seed)

    # Leakage guard: no protein group may appear in more than one split.
    g = [set(x["group"]) for x in (train, val, test)]
    assert not (g[0] & g[1] or g[0] & g[2] or g[1] & g[2]), "protein leakage between splits"

    args.out.mkdir(parents=True, exist_ok=True)
    cols = ["protein", "wt_seq", "mut_seq", "mutation", "position", "wt_aa", "mut_aa", "ddg"]
    for name, part in [("train", train), ("val", val), ("test", test)]:
        part[cols].to_csv(args.out / f"{name}.csv", index=False)
        print(f"{name:>5}: {len(part):>7,} mutants from {part['protein'].nunique():>4} proteins, "
              f"ddG mean {part['ddg'].mean():+.2f} sd {part['ddg'].std():.2f}")


if __name__ == "__main__":
    main()
