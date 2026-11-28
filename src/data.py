"""Seeded dataset loading and stratified train/validation/test splits."""

from dataclasses import dataclass
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml, load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

LOG = logging.getLogger(__name__)
DatasetEntry = str | dict


def dataset_name(entry: DatasetEntry) -> str:
    return entry if isinstance(entry, str) else entry["name"]


class DatasetUnavailable(RuntimeError):
    """A remote or unsupported dataset could not be loaded."""


@dataclass(frozen=True)
class DatasetSplit:
    name: str
    X_train: np.ndarray | pd.DataFrame
    X_val: np.ndarray | pd.DataFrame
    X_test: np.ndarray | pd.DataFrame
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    train_indices: np.ndarray
    val_indices: np.ndarray
    test_indices: np.ndarray


def _load_csv(path: Path, target: str, positive):
    table = pd.read_csv(path).dropna()
    labels = table[target]
    if labels.nunique() != 2 or not labels.eq(positive).any():
        raise ValueError(f"Expected two labels in {target!r}, including positive label {positive!r}")
    return table.drop(columns=target), labels.eq(positive).to_numpy(dtype=int)


def load_dataset(entry: DatasetEntry, seed: int, cache_dir: str | Path = ".cache/data") -> DatasetSplit:
    """Load a binary dataset and split it 60/20/20 before fitting preprocessing."""
    name = dataset_name(entry)
    options = {} if isinstance(entry, str) else entry
    path = Path(options.get("path") or Path("data") / f"{name}.csv")
    target, positive = options.get("target", "target"), options.get("positive", 1)
    if options.get("path"):
        try:
            X, y = _load_csv(path, target, positive)
        except (OSError, KeyError, ValueError) as exc:
            raise DatasetUnavailable(f"Skipping {name}: CSV {path}: {exc}") from exc
        LOG.info("Loaded %s from local CSV %s", name, path)
    elif name == "breast_cancer":
        dataset = load_breast_cancer()
        X, y = dataset.data, dataset.target
    else:
        try:
            dataset = fetch_openml(
                name=name, version=1, as_frame=True, data_home=str(cache_dir),
                # Spambase's numeric class categories trigger a pandas ARFF parsing error.
                parser="liac-arff" if name == "spambase" else "auto",
                n_retries=1, delay=0.1,
            )
            X = dataset.data.apply(pd.to_numeric, errors="raise").to_numpy(dtype=float)
            y = dataset.target.to_numpy()
        except Exception as exc:
            if not path.is_file():
                raise DatasetUnavailable(f"Skipping {name}: {exc}; CSV fallback {path} unavailable") from exc
            try:
                X, y = _load_csv(path, target, positive)
            except (OSError, KeyError, ValueError) as csv_exc:
                raise DatasetUnavailable(f"Skipping {name}: OpenML: {exc}; CSV {path}: {csv_exc}") from csv_exc
            LOG.warning("OpenML failed for %s (%s). Using local CSV %s", name, exc, path)
    y = LabelEncoder().fit_transform(np.asarray(y))
    if len(np.unique(y)) != 2:
        raise DatasetUnavailable(f"Skipping {name}: the current protocol requires binary labels")
    numeric = X.select_dtypes(include="number").to_numpy() if isinstance(X, pd.DataFrame) else X
    if np.isinf(numeric).any():
        raise DatasetUnavailable(f"Skipping {name}: infinite feature values")
    indices = np.arange(len(y))
    train_val, test = train_test_split(indices, test_size=0.2, stratify=y, random_state=seed)
    train, val = train_test_split(
        train_val, test_size=0.25, stratify=y[train_val], random_state=seed,
    )
    rows = X.iloc if isinstance(X, pd.DataFrame) else X
    return DatasetSplit(name, rows[train], rows[val], rows[test], y[train], y[val], y[test], train, val, test)
