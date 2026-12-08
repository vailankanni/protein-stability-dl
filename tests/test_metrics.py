import numpy as np
import pytest

from stabpred.metrics import regression_metrics


def test_perfect_prediction():
    y = np.array([0.1, -1.0, 2.0, 0.5])
    m = regression_metrics(y, y)
    assert m["spearman"] == pytest.approx(1.0)
    assert m["pearson"] == pytest.approx(1.0)
    assert m["rmse"] == pytest.approx(0.0)
    assert m["mae"] == pytest.approx(0.0)


def test_rank_only():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    m = regression_metrics(y, y ** 3)  # same order, different values
    assert m["spearman"] == pytest.approx(1.0)
    assert m["rmse"] > 0
    assert all(isinstance(v, float) for v in m.values())
