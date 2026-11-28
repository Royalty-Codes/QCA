import numpy as np
import pytest

from src.evaluate import evaluate_fronts, final_test_access, validation_front
from src.objectives import ObjectiveData
from src.pool import PoolData
from src.solvers.common import SolverResult


def test_selection_precedes_test_access(monkeypatch):
    from src import evaluate
    P = np.array([[0, 1, 0], [1, 1, 0], [0, 0, 1], [1, 0, 1]])
    y = np.array([0, 1, 0, 1])
    pool = PoolData("toy", P, P, y, y, P.copy(), y.copy())
    data = ObjectiveData.from_predictions(pool.P_val, pool.y_val)
    a = SolverResult([np.array([1, 0, 0], bool), np.ones(3, bool)], 2, 0.1)
    b = SolverResult([np.array([0, 1, 1], bool)], 1, 0.1)
    fronts = {"a": validation_front(a, data), "b": validation_front(b, data)}
    original = evaluate.knee_index
    def check_selection(front, union):
        assert not pool._final_evaluation
        with pytest.raises(AssertionError):
            _ = pool.y_test
        return original(front, union)
    monkeypatch.setattr(evaluate, "knee_index", check_selection)
    first = evaluate_fronts(fronts, pool)
    assert not pool._final_evaluation
    pool._y_test = 1 - pool._y_test
    second = evaluate_fronts(fronts, pool)
    for name in fronts:
        assert first[name]["front"]["knee_index"] == second[name]["front"]["knee_index"]
        assert first[name]["front"]["objectives_val"] == second[name]["front"]["objectives_val"]
        assert first[name]["metrics"]["hv_val"] == second[name]["metrics"]["hv_val"]
        assert first[name]["metrics"]["test_err_knee"] + second[name]["metrics"]["test_err_knee"] == 1
    with pytest.raises(RuntimeError):
        with final_test_access(pool):
            assert pool.P_test.shape == (4, 3)
            raise RuntimeError("check cleanup")
    assert not pool._final_evaluation
