from itertools import permutations

import numpy as np
import pytest

from scripts.analyze_shapley import evaluate_point
from src.explainers.shapley import exact_shapley
from src.metrics.exact_subsets import SubsetGrid
from src.metrics.faithfulness import absolute_sufficiency_error


def test_shapley_matches_all_permutations():
    grid = SubsetGrid(5)
    values = np.random.default_rng(4710).normal(size=len(grid.masks))
    contributions = []
    for order in permutations(range(grid.d)):
        mask = 0
        marginal = np.empty(grid.d)
        for feature in order:
            following = mask | (1 << feature)
            marginal[feature] = values[following] - values[mask]
            mask = following
        contributions.append(marginal)
    phi = exact_shapley(values)
    np.testing.assert_allclose(phi, np.mean(contributions, axis=0))
    np.testing.assert_allclose(phi.sum(), values[-1] - values[0])


def test_shapley_splits_interactions_and_ignores_dummy_feature():
    grid = SubsetGrid(4)
    a, b, c, _ = grid.masks.T
    values = 8 - 3 * a + 6 * (a & b) + 9 * (a & b & c)
    np.testing.assert_allclose(exact_shapley(values), [3, 6, 3, 0])


@pytest.mark.parametrize("bad", [[0], [1, 2, 3], [[1, 2]], [1, np.nan]])
def test_invalid_coalition_tables(bad):
    with pytest.raises(ValueError):
        exact_shapley(bad)


def test_sufficiency_penalizes_overshoot_before_averaging():
    drops = np.array([0.0, -3.0, 3.0])
    np.testing.assert_array_equal(absolute_sufficiency_error(drops), [0, 3, 3])
    assert absolute_sufficiency_error(drops).mean() == 2


def test_exact_absolute_optima_match_brute_force():
    grid = SubsetGrid(4)
    values = np.random.default_rng(17).normal(size=len(grid.masks))
    _, records, curves = evaluate_point(grid, values, {}, point=4)
    errors = []
    for order in permutations(range(grid.d)):
        mask = 0
        curve = []
        for feature in order[:-1]:
            mask |= 1 << feature
            curve.append(abs(values[-1] - values[mask]))
        errors.append(curve)
    np.testing.assert_allclose(curves["best_subset"], np.min(errors, axis=0))
    assert records[0]["best_order_error"] == pytest.approx(np.mean(errors, axis=1).min())


def test_additive_negative_prediction_and_mask_convention():
    grid = SubsetGrid(3)
    weights = np.array([-4.0, 2.0, -1.0])
    values = 1 + grid.masks @ weights
    phi, records, curves = evaluate_point(grid, values, {}, point=11)
    np.testing.assert_allclose(phi, weights)
    np.testing.assert_allclose(curves["shapley"], [1, 1])
    assert records[0]["overshoot_rate"] == 0.5
    assert records[0]["fid_minus_auc"] == 0
    assert records[0]["absolute_error"] == 1
    assert records[0]["infidelity"] == pytest.approx(0)
    assert records[0]["all_mask_infidelity"] == pytest.approx(0)
