"""Step 1 model: a plain multilayer perceptron. tests/test_mlp.py is the spec."""
from torch import nn


class MLP(nn.Module):
    """Maps (batch, in_dim) features to (batch,) ddG predictions.

    TODO: implement __init__ and forward.
    - Build hidden layers from `hidden_dims`, e.g. (128, 64) means
      in_dim -> 128 -> 64 -> 1, with a nonlinearity (and dropout, if > 0) between layers.
      nn.Sequential keeps this tidy.
    - forward should return shape (batch,), not (batch, 1): the loss will broadcast silently
      and wrongly otherwise. Find out why that is.
    """

    def __init__(self, in_dim: int, hidden_dims: tuple[int, ...] = (128, 64), dropout: float = 0.1):
        super().__init__()
        raise NotImplementedError

    def forward(self, x):
        raise NotImplementedError
