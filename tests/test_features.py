import numpy as np
import pytest

from stabpred.features import feature_dim, mutation_features, one_hot


def test_one_hot_shape_and_rows():
    x = one_hot("ACDW")
    assert x.shape == (4, 20)
    assert x.dtype == np.float32
    np.testing.assert_array_equal(x.sum(axis=1), np.ones(4))


def test_one_hot_index():
    x = one_hot("C")
    assert x[0, 1] == 1.0  # "C" is the 2nd letter of AMINO_ACIDS


@pytest.mark.parametrize("window", [0, 1, 3])
def test_mutation_features_fixed_length(window):
    short = mutation_features("MKV", 2, "K", "A", window=window)
    long = mutation_features("MKVLAAGGHHPP", 7, "G", "P", window=window)
    assert short.shape == long.shape == (feature_dim(window),)
    assert short.dtype == np.float32


def test_mutation_features_differ_by_mutant():
    a = mutation_features("MKVL", 2, "K", "A")
    b = mutation_features("MKVL", 2, "K", "P")
    assert not np.array_equal(a, b)
