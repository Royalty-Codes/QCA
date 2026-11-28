"""Fixed-cardinality QUBOs, QBoost's squared loss, and deterministic repair."""

from collections.abc import Mapping

import numpy as np

Qubo = dict[tuple[int, int], float]


def _validate(N: int, k: int, lam: float) -> None:
    if not 1 <= k <= N:
        raise ValueError("Cardinality k must be between 1 and N")
    if not np.isfinite(lam) or lam <= 0:
        raise ValueError("lam must be finite and positive")


def build_qubo(err: np.ndarray, red: np.ndarray, k: int, w_acc: float,
               w_div: float, lam: float = 2.0) -> tuple[Qubo, float]:
    """Expand the weighted surrogate and lam * (sum(x) - k)**2."""
    err, red = np.asarray(err, dtype=float), np.asarray(red, dtype=float)
    N = len(err)
    _validate(N, k, lam)
    if red.shape != (N, N) or not np.isfinite(red).all() or not np.isfinite(err).all():
        raise ValueError("Invalid error/redundancy dimensions or values")
    if np.any((err < 0) | (err > 1)) or np.any((red < 0) | (red > 1)):
        raise ValueError("Error and redundancy must be normalized to [0, 1]")
    if min(w_acc, w_div) < 0 or not np.isclose(w_acc + w_div, 1):
        raise ValueError("Nonnegative weights must sum to one")
    Q = {(i, i): float(w_acc * err[i] / k + lam * (1 - 2 * k)) for i in range(N)}
    c = 2 * w_div / (k * (k - 1)) if k > 1 else 0.0
    Q.update({(i, j): float(c * red[i, j] + 2 * lam) for i in range(N) for j in range(i + 1, N)})
    return Q, float(lam * k * k)


def qubo_energy(x: np.ndarray, Q: Mapping[tuple[int, int], float], offset: float = 0) -> float:
    """Evaluate an upper-triangular QUBO including its constant offset."""
    return float(offset + sum(value * int(x[i]) * int(x[j]) for (i, j), value in Q.items()))


def qubo_energies(masks: np.ndarray, Q: Qubo, offset: float = 0) -> np.ndarray:
    """Vectorized energy evaluation used in exact comparisons."""
    masks = np.asarray(masks, dtype=float)
    matrix = np.zeros((masks.shape[1], masks.shape[1]))
    for (i, j), value in Q.items():
        matrix[i, j] += value
    return np.einsum("bi,ij,bj->b", masks, matrix, masks, optimize=True) + offset


def repair(mask: np.ndarray, k: int, Q: Qubo) -> np.ndarray:
    """Greedily add/drop the lowest-energy model until cardinality is feasible."""
    x = np.asarray(mask, dtype=bool).copy()
    _validate(len(x), k, 1.0)
    while x.sum() != k:
        choices = np.flatnonzero(x if x.sum() > k else ~x)
        proposals = np.tile(x, (len(choices), 1))
        proposals[np.arange(len(choices)), choices] ^= True
        x = proposals[int(np.argmin(qubo_energies(proposals, Q)))]
    return x


def _qboost_qubo(P: np.ndarray, y: np.ndarray, k: int, lam: float) -> tuple[Qubo, float]:
    P, y = np.asarray(P), np.asarray(y)
    if not np.isin(P, [0, 1]).all() or not np.isin(y, [0, 1]).all():
        raise ValueError("QBoost requires binary labels encoded as 0 and 1")
    h, target = 2.0 * P - 1, 2.0 * y - 1
    C, b = h.T @ h, h.T @ target
    N = P.shape[1]
    Q = {(i, i): float(C[i, i] / k**2 - 2 * b[i] / k + lam * (1 - 2 * k)) for i in range(N)}
    Q.update({(i, j): float(2 * C[i, j] / k**2 + 2 * lam) for i in range(N) for j in range(i + 1, N)})
    return Q, float(len(y) + lam * k**2)


def qboost_qubo(P: np.ndarray, y: np.ndarray, k: int,
                lam: float = 2.0) -> tuple[Qubo, float]:
    """Binary QBoost squared residual (sum over samples) plus cardinality penalty."""
    _validate(np.asarray(P).shape[1], k, lam)
    return _qboost_qubo(P, y, k, lam)


def to_ising(Q: Qubo, offset: float = 0):
    """Return Ising linear/quadratic biases and offset using x=(s+1)/2."""
    import dimod
    return dimod.BinaryQuadraticModel.from_qubo(Q, offset).to_ising()


def qboost_div_qubo(P: np.ndarray, y: np.ndarray, red: np.ndarray, k: int,
                    w_acc: float, w_div: float, lam: float = 2.0) -> tuple[Qubo, float]:
    """Combine mean squared signed-vote loss / 4 with mean redundancy."""
    _validate(P.shape[1], k, lam)
    loss, loss_offset = _qboost_qubo(P, y, k, lam=0)
    redundancy, offset = build_qubo(np.zeros(P.shape[1]), red, k, w_acc, w_div, lam)
    scale = w_acc / (4 * len(y))
    return ({key: value + scale * loss[key] for key, value in redundancy.items()},
            offset + scale * loss_offset)
