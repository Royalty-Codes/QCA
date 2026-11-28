"""Exhaustive reference fronts and QUBO minima, restricted to N <= 16."""

from time import perf_counter

import numpy as np

from ..objectives import ObjectiveData, score_masks
from ..pareto import non_dominated
from ..qubo import Qubo, qubo_energies
from .common import SolverResult


def enumerate_masks(N: int, include_empty: bool = True) -> np.ndarray:
    if not 1 <= N <= 16:
        raise ValueError("Exact enumeration requires 1 <= N <= 16")
    return ((np.arange(0 if include_empty else 1, 2**N)[:, None] >> np.arange(N)) & 1).astype(bool)


def exact_minimum(Q: Qubo, offset: float, N: int) -> tuple[np.ndarray, float]:
    masks = enumerate_masks(N)
    energies = qubo_energies(masks, Q, offset)
    best = int(energies.argmin())
    return masks[best], float(energies[best])


def solve(data: ObjectiveData) -> SolverResult:
    """Return all members of the exact true-objective front."""
    start = perf_counter()
    masks = enumerate_masks(data.N, include_empty=False)
    masks = masks[masks.sum(axis=1) >= data.k_min]
    F = score_masks(masks, data, "true")
    front = non_dominated(F)
    return SolverResult(list(masks[front]), len(masks), perf_counter() - start,
                        info={"objectives": F[front].tolist()})
