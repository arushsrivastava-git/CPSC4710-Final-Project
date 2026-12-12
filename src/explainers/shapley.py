"""Exact Baseline Shapley values for a complete table of coalition scores."""
from math import comb

import numpy as np


def exact_shapley(values: np.ndarray) -> np.ndarray:
    """Attribute v(full) - v(empty), with bit i indicating the presence of feature i.

    Each possible predecessor set size has probability 1/d in a uniform random
    ordering. Within a size, every subset that excludes i is equally likely.
    See Sundararajan & Najmi (2020), The Many Shapley Values for Model Explanation.
    """
    values = np.asarray(values, dtype=np.float64)
    n = values.size
    if values.ndim != 1 or n < 2 or n & (n - 1) or not np.isfinite(values).all():
        raise ValueError("Expected a finite vector of 2**d coalition scores for d >= 1")

    d = n.bit_length() - 1
    by_size = np.array([1 / (d * comb(d - 1, k)) for k in range(d)])
    ids = np.arange(n)
    sizes = np.bitwise_count(ids)
    attribution = np.empty(d)
    for i in range(d):
        bit = 1 << i
        without = ids[(ids & bit) == 0]
        marginal = values[without | bit] - values[without]
        attribution[i] = by_size[sizes[without]] @ marginal
    return attribution
