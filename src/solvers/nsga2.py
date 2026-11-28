"""Binary pymoo NSGA-II, retaining every evaluated individual."""

from time import perf_counter

import numpy as np

from ..objectives import ObjectiveData, score_masks
from .common import BackendUnavailable, SolverResult, unique_masks


def solve(data: ObjectiveData, seed: int, budget: int = 10_000, mode: str = "surrogate",
          pop_size: int = 100) -> SolverResult:
    start = perf_counter()
    try:
        from pymoo.algorithms.moo.nsga2 import NSGA2
        from pymoo.core.callback import Callback
        from pymoo.core.problem import Problem
        from pymoo.operators.crossover.pntx import TwoPointCrossover
        from pymoo.operators.mutation.bitflip import BitflipMutation
        from pymoo.operators.sampling.rnd import BinaryRandomSampling
        from pymoo.optimize import minimize
    except ImportError as exc:
        raise BackendUnavailable(f"NSGA-II skipped: missing pymoo ({exc})") from exc
    if budget < 1 or pop_size < 2:
        raise ValueError("Require budget >= 1 and population >= 2")
    history: list[np.ndarray] = []
    counts = [0]

    class EnsembleProblem(Problem):
        def __init__(self):
            super().__init__(n_var=data.N, n_obj=3, xl=0, xu=1, vtype=bool)

        def _evaluate(self, X, out, *args, **kwargs):
            masks = np.asarray(X, dtype=bool)
            history.extend(masks.copy())
            counts[0] += len(masks)
            out["F"] = score_masks(masks, data, mode)

    class BudgetCallback(Callback):
        def notify(self, algorithm):
            # pymoo terminates at generation boundaries: shrink the final batch.
            algorithm.n_offsprings = min(pop_size, max(1, budget - counts[0]))

    algorithm = NSGA2(pop_size=min(pop_size, budget, 2**data.N), sampling=BinaryRandomSampling(),
        crossover=TwoPointCrossover(), mutation=BitflipMutation(), eliminate_duplicates=True)
    minimize(EnsembleProblem(), algorithm, ("n_eval", budget), seed=seed,
             callback=BudgetCallback(), verbose=False)
    return SolverResult(unique_masks(x for x in history if x.sum() >= data.k_min), counts[0], perf_counter() - start,
        info={"evaluation_unit": "objective vectors", "requested_budget": budget,
              "all_evaluated_retained": True})
