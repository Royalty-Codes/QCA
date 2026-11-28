"""Best single, full pool, top-k, random, and QBoost-style candidates."""

from time import perf_counter

import numpy as np

from ..objectives import ObjectiveData
from . import annealing
from .common import SolverResult, unique_masks


def best_single(data: ObjectiveData) -> SolverResult:
    start = perf_counter()
    x = np.zeros(data.N, bool)
    x[int(np.argmin(data.err))] = True
    return SolverResult([x], data.N, perf_counter() - start)


def all_models(data: ObjectiveData) -> SolverResult:
    start = perf_counter()
    return SolverResult([np.ones(data.N, bool)], 1, perf_counter() - start)


def top_k(data: ObjectiveData, k_grid: list[int]) -> SolverResult:
    start = perf_counter()
    order = np.argsort(data.err, kind="stable")
    masks = []
    for k in k_grid:
        x = np.zeros(data.N, bool)
        x[order[:k]] = True
        masks.append(x)
    return SolverResult(masks, len(masks), perf_counter() - start)


def random_subsets(data: ObjectiveData, seed: int, k_grid: list[int], budget: int) -> SolverResult:
    start = perf_counter()
    rng = np.random.default_rng(seed)
    masks = []
    for _ in range(budget):
        x = np.zeros(data.N, bool)
        x[rng.choice(data.N, size=int(rng.choice(k_grid)), replace=False)] = True
        masks.append(x)
    return SolverResult(unique_masks(masks), budget, perf_counter() - start,
                        info={"evaluation_unit": "candidate draws"})


def qboost(data: ObjectiveData, seed: int, k_grid: list[int], budget: int,
           num_sweeps: int = 1000, lam: float = 2.0, compute_exact: bool = False) -> SolverResult:
    return annealing.solve(data, seed, k_grid, [1.0], budget, num_sweeps, lam,
                            qboost=True, compute_exact=compute_exact)
