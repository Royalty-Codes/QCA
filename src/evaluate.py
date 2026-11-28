"""One common true-validation scoring path followed by guarded test evaluation."""

from contextlib import contextmanager
from time import perf_counter

import numpy as np

from .objectives import ObjectiveData, majority_vote, score_masks
from .pareto import hypervolume, igd, knee_index, non_dominated
from .pool import PoolData
from .solvers.common import SolverResult, unique_masks


def validation_front(result: SolverResult, data: ObjectiveData) -> dict:
    """Prepare a serializable front without accessing any test data."""
    start = perf_counter()
    masks = np.array(unique_masks(result.candidates))
    if not len(masks):
        raise ValueError("Solver returned no nonempty candidates")
    F = score_masks(masks, data, "true")
    keep = non_dominated(F)
    return {"masks": masks[keep].astype(int).tolist(), "objectives": F[keep].tolist(),
            "n_evals": result.n_evals, "n_candidates_scored": len(masks),
            "runtime_s": result.runtime_s + perf_counter() - start,
            "feasible_rate": result.feasible_rate, "info": result.info}


@contextmanager
def final_test_access(pool: PoolData):
    """Enable held-out access only during final evaluation, including on errors."""
    assert not pool._final_evaluation, "Nested final test access is not permitted"
    pool._final_evaluation = True
    try:
        yield
    finally:
        pool._final_evaluation = False


def evaluate_fronts(fronts: dict[str, dict], pool: PoolData,
                    exact_front: np.ndarray | None = None) -> dict[str, dict]:
    """Choose all knees on validation first; then evaluate front members on test."""
    if not fronts:
        return {}
    union = np.vstack([f["objectives"] for f in fronts.values()])
    # Freeze selection before opening the held-out-data guard.
    knees = {name: knee_index(np.asarray(front["objectives"]), union) for name, front in fronts.items()}
    evaluated = {}
    with final_test_access(pool):
        for name, front in fronts.items():
            start = perf_counter()
            masks, F = np.asarray(front["masks"], dtype=bool), np.asarray(front["objectives"])
            knee = knees[name]
            errors = np.array([np.mean(majority_vote(pool.P_test, m) != pool.y_test) for m in masks])
            sizes = masks.sum(axis=1)
            by_k = {str(k): float(errors[sizes == k].min()) for k in np.unique(sizes)}
            gaps = [q["opt_gap"] for q in front["info"].get("qubos", []) if "opt_gap" in q]
            metrics = {"hv_val": hypervolume(F), "test_err_knee": float(errors[knee]),
                "test_err_by_k": by_k, "size_knee": int(sizes[knee]), "n_front": len(F),
                "n_evals": front["n_evals"], "n_candidates_scored": front["n_candidates_scored"],
                "feasible_rate": front["feasible_rate"],
                "igd": igd(F, exact_front) if exact_front is not None else None,
                "opt_gap": float(np.mean(gaps)) if gaps else None,
                "lam_selected": front["info"].get("lam"),
                "runtime_s": front["runtime_s"] + perf_counter() - start}
            details = {"masks": front["masks"], "objectives_val": front["objectives"],
                       "test_errors": errors.tolist(), "sizes": sizes.tolist(), "knee_index": knee,
                       "info": front["info"]}
            evaluated[name] = {"metrics": metrics, "front": details}
    return evaluated
