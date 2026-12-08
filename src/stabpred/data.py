"""PyTorch Dataset and DataLoaders over data/processed/*.csv.

Step 1 (see STEP1.md, task 2). tests/test_data.py is the spec.
"""
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from stabpred.features import mutation_features


class MutationDataset(Dataset):
    """One item = one mutant: (features: float32 tensor of shape (D,), ddg: float32 scalar tensor).

    CSV columns: protein, wt_seq, mut_seq, mutation, position, wt_aa, mut_aa, ddg
    """

    def __init__(self, csv_path: str | Path, window: int = 0):
        self.df = pd.read_csv(csv_path)
        self.window = window
        # TODO: decide whether to featurize everything here, once (fast __getitem__, more memory)
        # or lazily in __getitem__ (slow, less memory). With ~few hundred thousand rows and ~100
        # features, which is the better trade? Implement that choice.

    def __len__(self) -> int:
        # TODO
        raise NotImplementedError

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        # TODO: return (x, y) as float32 tensors. Watch the dtype: numpy defaults to float64,
        # nn.Linear expects float32.
        raise NotImplementedError


def make_loaders(data_dir: str | Path, batch_size: int = 256, window: int = 0, num_workers: int = 0):
    """Return train, val and test DataLoaders.

    TODO: implement. Which of the three should shuffle, and why?
    """
    raise NotImplementedError
