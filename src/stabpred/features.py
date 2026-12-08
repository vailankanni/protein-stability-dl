"""Turning sequences and mutations into numbers.

Step 1 (see STEP1.md, task 1). Write these yourself; tests/test_features.py is the spec.
"""
import numpy as np

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {aa: i for i, aa in enumerate(AMINO_ACIDS)}


def one_hot(seq: str) -> np.ndarray:
    """Encode a protein sequence as a (len(seq), 20) float32 one-hot matrix.

    TODO: implement.
    - Each row has a single 1.0 in the column of that residue (use AA_TO_IDX).
    - Decide what to do with characters outside the 20 standard amino acids (raise? all-zero row?)
      and write that decision down in this docstring.
    """
    raise NotImplementedError


def mutation_features(wt_seq: str, position: int, wt_aa: str, mut_aa: str, window: int = 0) -> np.ndarray:
    """Fixed-length float32 feature vector for one point mutation.

    `position` is 1-based, so wt_seq[position - 1] == wt_aa.

    TODO: implement. An MLP needs the same input size for every example, but proteins have
    different lengths, so you can't feed the whole one-hot sequence. Start with:
        [one_hot(wt_aa), one_hot(mut_aa)]                      -> 40 features
    then try adding local context with `window`:
        one-hot of residues position-window .. position+window  -> (2*window + 1) * 20 more
    (pad past the ends of the sequence with zeros).
    Return a 1-D array whose length depends only on `window`.
    """
    raise NotImplementedError


def feature_dim(window: int = 0) -> int:
    """Length of the vector mutation_features returns for a given window.

    TODO: implement (one line). The model needs this to size its first layer.
    """
    raise NotImplementedError
