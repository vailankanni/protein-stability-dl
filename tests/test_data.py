import pandas as pd
import torch

from stabpred.data import MutationDataset
from stabpred.features import feature_dim


def _tiny_csv(tmp_path):
    df = pd.DataFrame({
        "protein": ["p1", "p1", "p2"],
        "wt_seq": ["MKVL", "MKVL", "GSHE"],
        "mut_seq": ["MAVL", "MKPL", "GSHA"],
        "mutation": ["K2A", "V3P", "E4A"],
        "position": [2, 3, 4],
        "wt_aa": ["K", "V", "E"],
        "mut_aa": ["A", "P", "A"],
        "ddg": [-0.5, -2.1, 0.3],
    })
    path = tmp_path / "tiny.csv"
    df.to_csv(path, index=False)
    return path


def test_dataset_items(tmp_path):
    ds = MutationDataset(_tiny_csv(tmp_path), window=1)
    assert len(ds) == 3
    x, y = ds[1]
    assert x.shape == (feature_dim(1),)
    assert x.dtype == torch.float32 and y.dtype == torch.float32
    assert y.shape == ()
    assert torch.isclose(y, torch.tensor(-2.1))
