"""Pareto filtering, common-reference hypervolume, IGD, and union-scaled knees."""

import numpy as np
from scipy.spatial.distance import cdist


def non_dominated(F: np.ndarray) -> np.ndarray:
    """Boolean minimization-front mask; identical points retain their first row."""
    F = np.asarray(F, dtype=float)
    if F.ndim != 2 or not np.isfinite(F).all():
        raise ValueError("Objectives must be a finite two-dimensional array")
    keep = np.zeros(len(F), dtype=bool)
    if not len(F):
        return keep
    # Lexicographic order means a later point cannot dominate an earlier one.
    order = np.lexsort(tuple(F[:, j] for j in range(F.shape[1] - 1, -1, -1)))
    front: list[int] = []
    for i in order:
        if not front or not np.any(np.all(F[front] <= F[i], axis=1)):
            front.append(int(i))
            keep[i] = True
    return keep


def _hv_fallback(F: np.ndarray, ref: np.ndarray) -> float:
    """Exact recursive box-union volume, also usable without pymoo."""
    if not len(F):
        return 0.0
    if F.shape[1] == 1:
        return float(ref[0] - F[:, 0].min())
    levels = np.unique(np.append(F[:, 0], ref[0]))
    return float(sum((right - left) * _hv_fallback(F[F[:, 0] <= left, 1:], ref[1:])
                     for left, right in zip(levels[:-1], levels[1:])))


def hypervolume(F: np.ndarray, ref=None) -> float:
    """Dominated volume with a fixed reference, default [1, 1, 1]."""
    F = np.asarray(F, dtype=float)
    ref = np.ones(F.shape[1]) if ref is None else np.asarray(ref, dtype=float)
    F = F[np.all(F < ref, axis=1)]
    if not len(F):
        return 0.0
    F = F[non_dominated(F)]
    try:
        from pymoo.indicators.hv import HV
    except ImportError:
        return _hv_fallback(F, ref)
    return float(HV(ref_point=ref)(F))


def knee_index(front: np.ndarray, union: np.ndarray) -> int:
    """Closest point to the ideal after min-max scaling using all methods' fronts."""
    lo, hi = np.min(union, axis=0), np.max(union, axis=0)
    scale = np.where(hi > lo, hi - lo, 1.0)
    return int(np.argmin(np.linalg.norm((front - lo) / scale, axis=1)))


def igd(front: np.ndarray, exact_front: np.ndarray) -> float:
    """Mean distance from the exact front to its closest approximate point."""
    if not len(front):
        return float("inf")
    return float(cdist(exact_front, front).min(axis=1).mean())
