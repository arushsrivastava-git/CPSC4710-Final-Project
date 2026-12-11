from itertools import permutations

import numpy as np
import pytest
import torch

from src.metrics.exact_subsets import SubsetGrid
from src.metrics.faithfulness import fid_curves


@pytest.mark.parametrize("bias", [-10.0, 0.0, 10.0])
def test_curves_and_bounds_match_exhaustive_rankings(bias):
    class Interaction(torch.nn.Module):
        def forward(self, x):
            return bias + x[:, 0] * x[:, 1] - x[:, 2] + x[:, 3]

    model = Interaction()
    x = np.array([2.0, 1.0, 3.0, 1.0])
    grid = SubsetGrid(len(x))
    scores, sign = grid.evaluate(model, x)
    assert sign == (1 if bias >= 0 else -1)
    curves = []
    for priorities in permutations(range(len(x))):
        a = np.array(priorities)
        plus, minus = fid_curves(model, x, a)
        expected = np.column_stack([plus, -minus])[1:-1]
        np.testing.assert_allclose(grid.curve(scores, a), expected)
        curves.append(expected)
    per_size, per_order = grid.bounds(scores)
    np.testing.assert_allclose(per_size, np.max(curves, axis=0))
    np.testing.assert_allclose(per_order, np.mean(curves, axis=1).max(axis=0))


def test_optimal_subsets_need_not_be_nested():
    grid = SubsetGrid(3)
    scores = np.zeros((8, 2))
    scores[1, 0] = 4  # {0}
    scores[6, 0] = 6  # {1, 2}
    per_size, per_order = grid.bounds(scores)
    np.testing.assert_array_equal(per_size[:, 0], [4, 6])
    assert per_order[0] == 3
    np.testing.assert_array_equal(grid.curve(scores, np.ones(3))[:, 0], [4, 0])


def test_rejects_high_dimension_before_allocating_grid():
    with pytest.raises(ValueError):
        SubsetGrid(57)
