import torch

from stabpred.models.mlp import MLP


def test_output_shape():
    model = MLP(in_dim=40, hidden_dims=(32, 16))
    assert model(torch.randn(8, 40)).shape == (8,)


def test_can_overfit_a_tiny_batch():
    """If a model can't memorize 16 points, something in the model or loop is broken."""
    torch.manual_seed(0)
    x, y = torch.randn(16, 40), torch.randn(16)
    model = MLP(in_dim=40, hidden_dims=(64, 64), dropout=0.0)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    for _ in range(500):
        opt.zero_grad()
        loss = torch.nn.functional.mse_loss(model(x), y)
        loss.backward()
        opt.step()
    assert loss.item() < 1e-2
