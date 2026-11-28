"""Forward selection using cached predictions in either objective mode."""

from time import perf_counter
from dataclasses import replace

import numpy as np

from ..objectives import ObjectiveData, score_masks
from .common import SolverResult, unique_masks


def solve(data: ObjectiveData, weights: list[float], K_max: int | None = None,
          mode: str = "surrogate") -> SolverResult:
    start = perf_counter()
    candidates = []
    n_evals = 0
    build_data = replace(data, k_min=1)
    for t in weights:
        mask = np.zeros(data.N, dtype=bool)
        for _ in range(min(data.N, data.K_max if K_max is None else K_max)):
            choices = np.flatnonzero(~mask)
            proposals = np.tile(mask, (len(choices), 1))
            proposals[np.arange(len(choices)), choices] = True
            F = score_masks(proposals, build_data, mode)
            mask = proposals[int(np.argmin(t * F[:, 0] + (1 - t) * F[:, 1]))]
            n_evals += len(proposals)
            if mask.sum() >= data.k_min:
                candidates.append(mask.copy())
    return SolverResult(unique_masks(candidates), n_evals, perf_counter() - start,
                        info={"evaluation_unit": "objective vectors"})
