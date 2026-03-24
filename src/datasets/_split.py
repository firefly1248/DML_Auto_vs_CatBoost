"""Shared utility for deterministic train/test splits in dataset loaders."""
from __future__ import annotations

import numpy as np


def train_test_split_arrays(
    *arrays: np.ndarray | None,
    test_fraction: float = 0.2,
    random_state: int = 0,
) -> list[tuple[np.ndarray | None, np.ndarray | None]]:
    """Split a set of parallel arrays into train and test portions.

    Returns a list of (train, test) tuples, one per input array.
    None inputs pass through as (None, None).
    """
    n = next(a.shape[0] for a in arrays if a is not None)
    rng = np.random.default_rng(random_state)
    idx = rng.permutation(n)
    n_test = max(1, int(n * test_fraction))
    idx_te = idx[:n_test]
    idx_tr = idx[n_test:]

    result = []
    for a in arrays:
        if a is None:
            result.append((None, None))
        else:
            result.append((a[idx_tr], a[idx_te]))
    return result
