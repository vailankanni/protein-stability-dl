"""Regression metrics. Step 1 (see STEP1.md, task 4). tests/test_metrics.py is the spec."""
import numpy as np


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Return {"spearman", "pearson", "rmse", "mae"} as plain Python floats.

    TODO: implement. scipy.stats has the correlations. Spearman is the headline number in
    the stability literature: why might rank correlation matter more than RMSE here?
    """
    raise NotImplementedError
