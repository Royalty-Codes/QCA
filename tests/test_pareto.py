import numpy as np
import pytest

from src.pareto import _hv_fallback, hypervolume, igd, knee_index, non_dominated


def test_front_and_duplicates():
    F = np.array([[0.2, 0.8], [0.6, 0.3], [0.7, 0.9], [0.2, 0.8], [0.8, 0.8]])
    np.testing.assert_array_equal(non_dominated(F), [True, True, False, False, False])
    assert not non_dominated(np.empty((0, 3))).any()


def test_known_volume():
    F = np.array([[0.2, 0.8], [0.6, 0.3]])
    assert hypervolume(F, [1, 1]) == pytest.approx(0.36)
    assert _hv_fallback(F, np.ones(2)) == pytest.approx(0.36)
    F3 = np.column_stack((F, [0.5, 0.5]))
    assert hypervolume(F3) == pytest.approx(0.18)
    assert hypervolume(np.array([[1, 0, 0]])) == 0


def test_knee_uses_union():
    front = np.array([[0.1, 1, 0.1], [0.3, 0.2, 0.4]])
    union = np.vstack((front, [0.9, 0.1, 1]))
    assert knee_index(front, union) == 1
    assert igd(front, front) == 0
