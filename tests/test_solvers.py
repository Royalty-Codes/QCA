import numpy as np
import pytest

from src.objectives import ObjectiveData, score_masks
from src.pareto import non_dominated
from src.qubo import build_qubo
from src.solvers import annealing, baselines, exact, greedy, nsga2


@pytest.fixture
def data():
    rng = np.random.default_rng(4)
    y = rng.integers(0, 2, 35)
    P = np.where(rng.random((35, 12)) < 0.25, 1 - y[:, None], y[:, None])
    return ObjectiveData.from_predictions(P, y)


def test_all_solvers_and_determinism(data):
    args = dict(seed=11, k_grid=[3, 5], weights=[0, 0.5, 1], budget=60, num_sweeps=200)
    a, b = annealing.solve(data, **args), annealing.solve(data, **args)
    assert a.n_evals == 60
    assert 0 <= a.feasible_rate <= 1
    np.testing.assert_array_equal(a.candidates, b.candidates)
    for mode in ["true", "surrogate"]:
        g = greedy.solve(data, [0, 0.5, 1], mode=mode)
        n = nsga2.solve(data, seed=9, budget=137, pop_size=20, mode=mode)
        again = nsga2.solve(data, seed=9, budget=137, pop_size=20, mode=mode)
        assert n.n_evals == 137  # Deliberately not a multiple of population size.
        np.testing.assert_array_equal(n.candidates, again.candidates)
        for result in [g, n]:
            assert len(result) > 0
    for result in [baselines.best_single(data), baselines.all_models(data),
                   baselines.top_k(data, [3, 5]), baselines.random_subsets(data, 3, [3, 5], 60),
                   baselines.qboost(data, 3, [3, 5], 60, num_sweeps=100)]:
        assert len(result) > 0
        assert all(x.dtype == bool and x.shape == (12,) for x in result)


def test_exact_front_agrees(data):
    reference = exact.solve(data)
    all_masks = exact.enumerate_masks(data.N, include_empty=False)
    F = score_masks(all_masks, data)
    np.testing.assert_array_equal(reference.candidates, all_masks[non_dominated(F)])
    assert reference.n_evals == 2**12 - 1
    Q, offset = build_qubo(data.err, data.red, 3, 0.5, 0.5)
    mask, _ = exact.exact_minimum(Q, offset, data.N)
    assert mask.sum() == 3


def test_annealer_finds_95_percent_exact_minima(data):
    # Strong penalties can freeze single-bit moves. This acceptance check uses
    # 5,000 reads per QUBO; the experiment runner reports gaps at its own budget.
    result = annealing.solve(data, seed=1, k_grid=[3, 5], weights=list(np.linspace(0, 1, 11)),
                             budget=110000, num_sweeps=1000, compute_exact=True)
    gaps = [q["opt_gap"] for q in result.info["qubos"]]
    assert np.mean(np.array(gaps) < 1e-9) >= 0.95


def test_solvers_on_real_dataset(tmp_path):
    from src.pool import build_pool
    pool = build_pool("breast_cancer", seed=0, N=7, cache_dir=tmp_path)
    data = ObjectiveData.from_predictions(pool.P_val, pool.y_val)
    results = [annealing.solve(data, 0, [3, 5], [0, 1], budget=40, num_sweeps=100),
               greedy.solve(data, [0, 1]), nsga2.solve(data, 0, budget=60, pop_size=20),
               baselines.qboost(data, 0, [3, 5], 40, num_sweeps=100), exact.solve(data)]
    assert all(len(result) > 0 for result in results)
    assert not pool._final_evaluation


def test_qpu_limit_is_nonfatal(data):
    from src.solvers.common import BackendUnavailable
    wide = ObjectiveData.from_predictions(np.tile(data.P, (1, 3)), data.y)
    with pytest.raises(BackendUnavailable, match="N must be <= 25"):
        annealing.solve(wide, 0, [3], [1.0], budget=1, use_qpu=True)
