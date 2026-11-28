import numpy as np
import pytest

from src.objectives import ObjectiveData, score_masks
from src.qubo import qboost_div_qubo, qubo_energy
from src.round2 import comparison_metrics, exact_validation_result
from src.run_experiment import load_config, solve_method
from src.solvers import nsga2
from src.solvers.exact import enumerate_masks, solve


def test_runner_routes_distinct_objectives_into_nsga2(monkeypatch):
    rng = np.random.default_rng(23)
    P = rng.integers(0, 2, (25, 8))
    data = ObjectiveData.from_predictions(P, rng.integers(0, 2, 25), k_min=3)
    batches = []

    def record(masks, data, mode):
        F = score_masks(masks, data, mode)
        batches.append((mode, masks.copy(), F.copy()))
        return F

    monkeypatch.setattr(nsga2, "score_masks", record)
    config = dict(load_config("configs/default.yaml"), budget=30, pop_size=30)
    first = [solve_method("nsga2", data, 7, mode, config) for mode in ("surrogate", "true")]
    assert [r.info["objective_mode"] for r in first] == ["surrogate", "true"]
    assert [mode for mode, _, _ in batches] == ["surrogate", "true"]
    np.testing.assert_array_equal(batches[0][1], batches[1][1])
    assert np.any(batches[0][2][:, 0] != batches[1][2][:, 0])
    np.testing.assert_array_equal(batches[0][2][:, 1:], batches[1][2][:, 1:])


def test_qboost_div_energy_matches_weighted_normalized_loss():
    P = np.array([[0, 1, 1, 0], [1, 1, 0, 1], [0, 0, 1, 1], [1, 1, 0, 0]])
    y = np.array([0, 1, 0, 1])
    data = ObjectiveData.from_predictions(P, y)
    Q, offset = qboost_div_qubo(P, y, data.red, 3, 0.6, 0.4, 2)
    for mask in enumerate_masks(4):
        loss = np.mean(((2 * P - 1) @ mask / 3 - (2 * y - 1))**2) / 4
        red = (mask @ np.triu(data.red, 1) @ mask) / 3
        assert qubo_energy(mask, Q, offset) == pytest.approx(
            0.6 * loss + 0.4 * red + 2 * (mask.sum() - 3)**2, abs=1e-10)


def test_chunked_exact_and_grid_hypervolume():
    rng = np.random.default_rng(24)
    data = ObjectiveData.from_predictions(rng.integers(0, 2, (20, 9)),
                                          rng.integers(0, 2, 20), k_min=3)
    result, F = exact_validation_result(data, chunk=31)
    expected = np.unique(np.round(np.asarray(solve(data).info["objectives"]), 12), axis=0)
    np.testing.assert_allclose(np.unique(F, axis=0), expected, atol=1e-12)
    metrics = comparison_metrics(result, data, 5, F)
    assert metrics["igd"] < 1e-10
    assert metrics["exact_coverage"] == 1
    assert 0 < metrics["hv_val_kgrid"] < metrics["hv_val"]


def test_size_constraint_helps_nsga2_find_small_subsets():
    rng = np.random.default_rng(25)
    data = ObjectiveData.from_predictions(rng.integers(0, 2, (20, 100)),
                                          rng.integers(0, 2, 20), k_min=3)
    result = nsga2.solve(data, seed=3, budget=3000, max_size=15)
    assert result and all(3 <= mask.sum() <= 15 for mask in result)
