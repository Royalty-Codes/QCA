"""Seeded dataset loading and stratified train/validation/test splits."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml, load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


class DatasetUnavailable(RuntimeError):
    """A remote or unsupported dataset could not be loaded."""


@dataclass(frozen=True)
class DatasetSplit:
    name: str
    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    train_indices: np.ndarray
    val_indices: np.ndarray
    test_indices: np.ndarray


def load_dataset(name: str, seed: int, cache_dir: str | Path = ".cache/data") -> DatasetSplit:
    """Load a numeric binary dataset; split 60/20/20 without fitting transforms."""
    if name == "breast_cancer":
        dataset = load_breast_cancer()
        X, y = dataset.data, dataset.target
    else:
        try:
            dataset = fetch_openml(
                name=name, version=1, as_frame=True, data_home=str(cache_dir),
                n_retries=1, delay=0.1,
            )
            X = dataset.data.apply(pd.to_numeric, errors="raise").to_numpy(dtype=float)
            y = dataset.target.to_numpy()
        except Exception as exc:
            raise DatasetUnavailable(f"Skipping {name}: {exc}") from exc
    X = np.asarray(X, dtype=float)
    y = LabelEncoder().fit_transform(np.asarray(y))
    if len(np.unique(y)) != 2:
        raise DatasetUnavailable(f"Skipping {name}: the current protocol requires binary labels")
    if np.isinf(X).any():
        raise DatasetUnavailable(f"Skipping {name}: infinite feature values")
    indices = np.arange(len(y))
    train_val, test = train_test_split(indices, test_size=0.2, stratify=y, random_state=seed)
    train, val = train_test_split(
        train_val, test_size=0.25, stratify=y[train_val], random_state=seed,
    )
    return DatasetSplit(name, X[train], X[val], X[test], y[train], y[val], y[test], train, val, test)
