"""Validation-only objective data and vectorized majority-vote scoring."""

from dataclasses import dataclass

import numpy as np


def validation_statistics(P: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return individual error, disagreement, and redundancy matrices."""
    P, y = np.asarray(P), np.asarray(y)
    if P.ndim != 2 or y.shape != (len(P),) or not len(P):
        raise ValueError("Predictions must be (samples, models), with one label per sample")
    err = np.mean(P != y[:, None], axis=0)
    # Avoid allocating a samples x models x models tensor.
    dis = np.empty((P.shape[1], P.shape[1]))
    for i in range(P.shape[1]):
        dis[i] = np.mean(P[:, i, None] != P, axis=0)
    return err, dis, 1.0 - dis


@dataclass(frozen=True)
class ObjectiveData:
    """Only validation data is passed to optimizers."""

    P: np.ndarray
    y: np.ndarray
    err: np.ndarray
    red: np.ndarray
    K_max: int
    k_min: int = 1

    @property
    def N(self) -> int:
        return len(self.err)

    @classmethod
    def from_predictions(cls, P: np.ndarray, y: np.ndarray, K_max: int | None = None,
                         k_min: int = 1):
        err, _, red = validation_statistics(P, y)
        normalizer = P.shape[1] if K_max is None else K_max
        if normalizer < P.shape[1]:
            raise ValueError("K_max must be at least N to normalize the full-pool baseline to [0, 1]")
        if not 1 <= k_min <= P.shape[1]:
            raise ValueError("k_min must be between 1 and N")
        return cls(np.asarray(P), np.asarray(y), err, red, normalizer, k_min)


def _mask(subset_mask: np.ndarray, N: int) -> np.ndarray:
    mask = np.asarray(subset_mask, dtype=bool)
    if mask.shape != (N,):
        raise ValueError(f"Expected a mask of length {N}")
    return mask


def majority_vote(P: np.ndarray, subset_mask: np.ndarray) -> np.ndarray:
    """Count class votes with one-hot arrays; ties select the lowest class label."""
    mask = _mask(subset_mask, P.shape[1])
    if not mask.any():
        raise ValueError("Cannot vote with an empty ensemble")
    classes = np.unique(P)
    counts = (P[:, mask, None] == classes).sum(axis=1)
    return classes[counts.argmax(axis=1)]


def surrogate_objectives(subset_mask: np.ndarray, err: np.ndarray, red: np.ndarray,
                         K_max: int | None = None) -> np.ndarray:
    """Mean individual error, mean redundancy, and normalized cardinality."""
    mask = _mask(subset_mask, len(err))
    k = int(mask.sum())
    if not k:
        return np.ones(3)
    pairs = red[np.ix_(mask, mask)]
    redundancy = float(np.triu(pairs, 1).sum() * 2 / (k * (k - 1))) if k > 1 else 0.0
    return np.array([err[mask].mean(), redundancy, k / (len(err) if K_max is None else K_max)])


def true_objectives(subset_mask: np.ndarray, data: ObjectiveData) -> np.ndarray:
    """Ensemble error, mean redundancy, and normalized cardinality."""
    if np.count_nonzero(_mask(subset_mask, data.N)) < data.k_min:
        return np.ones(3)
    values = surrogate_objectives(subset_mask, data.err, data.red, data.K_max)
    if np.any(subset_mask):
        values[0] = np.mean(majority_vote(data.P, subset_mask) != data.y)
    return values


def score_masks(masks: np.ndarray, data: ObjectiveData, mode: str = "true",
                batch_size: int = 512) -> np.ndarray:
    """Batch objective calculations without touching cached test predictions."""
    if mode not in {"true", "surrogate"}:
        raise ValueError(f"Unknown objective mode: {mode}")
    masks = np.asarray(masks, dtype=bool).reshape(-1, data.N)
    F = np.empty((len(masks), 3))
    classes = np.unique(data.P)
    upper = np.triu(data.red, 1)
    for start in range(0, len(masks), batch_size):
        m = masks[start:start + batch_size].astype(float)
        k = m.sum(axis=1)
        safe = np.maximum(k, 1)
        error = m @ data.err / safe
        if mode == "true":
            counts = np.stack([(data.P == c).astype(float) @ m.T for c in classes], axis=2)
            votes = classes[counts.argmax(axis=2)]
            error = np.mean(votes != data.y[:, None], axis=0)
        red = 2 * np.sum((m @ upper) * m, axis=1) / np.maximum(k * (k - 1), 1)
        values = np.column_stack((error, red, k / data.K_max))
        values[k < data.k_min] = 1.0
        F[start:start + len(m)] = values
    return F
