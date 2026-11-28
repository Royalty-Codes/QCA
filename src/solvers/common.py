"""Shared candidate lists and accounting."""

from dataclasses import dataclass, field
from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np


class BackendUnavailable(RuntimeError):
    """An optional solver cannot run in this environment."""


@dataclass
class SolverResult(Sequence):
    """A sequence of boolean masks with evaluation and runtime metadata."""

    candidates: list[np.ndarray]
    n_evals: int
    runtime_s: float
    feasible_rate: float | None = None
    info: dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.candidates)

    def __getitem__(self, key):
        return self.candidates[key]

    def __iter__(self) -> Iterator[np.ndarray]:
        return iter(self.candidates)


def unique_masks(candidates) -> list[np.ndarray]:
    """Stable de-duplication, excluding the inadmissible empty subset."""
    seen = set()
    result = []
    for x in candidates:
        x = np.asarray(x, dtype=bool)
        key = x.tobytes()
        if x.any() and key not in seen:
            seen.add(key)
            result.append(x.copy())
    return result


def allocate_reads(budget: int, n_qubos: int) -> list[int]:
    if n_qubos < 1 or budget < n_qubos:
        raise ValueError("Budget must provide at least one read per QUBO")
    quotient, remainder = divmod(budget, n_qubos)
    return [quotient + int(i < remainder) for i in range(n_qubos)]
