"""Training entry point.

    python -m stabpred.train --epochs 20 --window 3

Step 1 (see STEP1.md, task 5). The argument parsing and bookkeeping are done for you; the
training and evaluation logic is yours.
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from stabpred.data import make_loaders
from stabpred.features import feature_dim
from stabpred.metrics import regression_metrics
from stabpred.models.mlp import MLP


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def train_one_epoch(model, loader, optimizer, loss_fn, device) -> float:
    """Run one pass over `loader`, updating `model`. Return the mean training loss.

    TODO: the five lines every PyTorch loop has. Look up what each does, and what goes wrong
    if you forget one: model.train(), optimizer.zero_grad(), loss.backward(), optimizer.step(),
    and moving tensors to `device`.
    """
    raise NotImplementedError


@torch.no_grad()
def evaluate(model, loader, device) -> dict[str, float]:
    """Predict over `loader` and return regression_metrics(y_true, y_pred).

    TODO: implement. Don't forget model.eval(): what does it change for an MLP with dropout?
    """
    raise NotImplementedError


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data/processed")
    p.add_argument("--window", type=int, default=0)
    p.add_argument("--hidden", type=int, nargs="+", default=[128, 64])
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results/runs")
    args = p.parse_args()

    set_seed(args.seed)
    device = get_device()
    run_dir = Path(args.out) / time.strftime("mlp_%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, test_loader = make_loaders(args.data_dir, args.batch_size, args.window)
    model = MLP(feature_dim(args.window), tuple(args.hidden), args.dropout).to(device)

    # TODO: create the optimizer and loss function.
    # TODO: loop over epochs: train_one_epoch, evaluate on val, print both.
    # TODO: keep the weights from the epoch with the best val Spearman (copy.deepcopy of
    #       model.state_dict()), save them to run_dir / "best.pt", and reload them at the end.
    # TODO: evaluate the best model on the test set ONCE and store the result in test_metrics.
    test_metrics: dict[str, float] = {}

    (run_dir / "config.json").write_text(json.dumps(vars(args), indent=2))
    (run_dir / "test_metrics.json").write_text(json.dumps(test_metrics, indent=2))
    print(f"Saved run to {run_dir}")


if __name__ == "__main__":
    main()
