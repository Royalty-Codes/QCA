import dimod
import numpy as np
import pytest

from src.objectives import surrogate_objectives
from src.qubo import build_qubo, qboost_qubo, qubo_energies, qubo_energy, repair, to_ising


def quantities(N=12):
    rng = np.random.default_rng(5)
    err = rng.uniform(0.05, 0.4, N)
    red = rng.uniform(0.2, 1, (N, N))
    red = (red + red.T) / 2
    np.fill_diagonal(red, 1)
    return rng, err, red


def test_feasible_200_and_penalty():
    rng, err, red = quantities()
    k, t, lam = 5, 0.6, 2
    Q, offset = build_qubo(err, red, k, t, 1 - t, lam)
    bqm = dimod.BinaryQuadraticModel.from_qubo(Q, offset)
    for _ in range(200):
        x = np.zeros(len(err), dtype=bool)
        x[rng.choice(len(err), k, replace=False)] = True
        f = surrogate_objectives(x, err, red)
        expected = t * f[0] + (1 - t) * f[1]
        assert qubo_energy(x, Q, offset) == pytest.approx(expected, abs=1e-9)
        assert bqm.energy(dict(enumerate(x.astype(int)))) == pytest.approx(expected, abs=1e-9)
    for _ in range(200):
        x = rng.integers(0, 2, len(err))
        loss = t * (err @ x) / k + 2 * (1 - t) * np.sum(np.triu(red, 1) * np.outer(x, x)) / (k * (k - 1))
        assert qubo_energy(x, Q, offset) - loss == pytest.approx(lam * (x.sum() - k)**2, abs=1e-9)
        assert repair(x, k, Q).sum() == k


def test_n12_exact_minimum_and_ising():
    _, err, red = quantities()
    Q, offset = build_qubo(err, red, 5, 0.5, 0.5)
    masks = ((np.arange(2**12)[:, None] >> np.arange(12)) & 1).astype(bool)
    energy = qubo_energies(masks, Q, offset)
    x = masks[energy.argmin()]
    assert x.sum() == 5
    h, J, ising_offset = to_ising(Q, offset)
    spin = 2 * x.astype(int) - 1
    ising_energy = ising_offset + sum(v * spin[i] for i, v in h.items()) + sum(v * spin[i] * spin[j] for (i, j), v in J.items())
    assert ising_energy == pytest.approx(energy.min(), abs=1e-9)


def test_qboost_matches_squared_loss():
    rng = np.random.default_rng(7)
    P, y = rng.integers(0, 2, (15, 5)), rng.integers(0, 2, 15)
    k, lam = 3, 2
    Q, offset = qboost_qubo(P, y, k, lam)
    for _ in range(50):
        x = rng.integers(0, 2, 5)
        expected = np.sum(((2 * P - 1) @ x / k - (2 * y - 1))**2) + lam * (x.sum() - k)**2
        assert qubo_energy(x, Q, offset) == pytest.approx(expected, abs=1e-9)


def test_singleton_and_invalid_cardinality():
    _, err, red = quantities(3)
    Q, offset = build_qubo(err, red, 1, 0.5, 0.5)
    assert qubo_energy([1, 0, 0], Q, offset) == pytest.approx(0.5 * err[0])
    with pytest.raises(ValueError):
        build_qubo(err, red, 0, 0.5, 0.5)
