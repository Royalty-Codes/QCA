import numpy as np
import pytest

from src.data import load_dataset
from src.pool import build_pool


@pytest.mark.parametrize("N", [7, 30])
def test_split_and_pool(tmp_path, N):
    split = load_dataset("breast_cancer", 0)
    assert set(split.train_indices).isdisjoint(split.val_indices)
    assert set(split.train_indices).isdisjoint(split.test_indices)
    assert set(split.val_indices).isdisjoint(split.test_indices)
    pool = build_pool(split, seed=0, N=N, cache_dir=tmp_path)
    assert pool.P_train.shape == (len(split.y_train), N)
    assert pool.P_val.shape == (len(split.y_val), N)
    assert np.issubdtype(pool.P_val.dtype, np.integer)
    assert np.all(np.mean(pool.P_val == pool.y_val[:, None], axis=0) > 0.5)
    with pytest.raises(AssertionError, match="final evaluation"):
        _ = pool.P_test
    with pytest.raises(AssertionError):
        _ = pool.y_test
    again = build_pool(split, seed=0, N=N, cache_dir=tmp_path)
    np.testing.assert_array_equal(pool.P_val, again.P_val)
    fresh = build_pool(split, seed=0, N=N, cache_dir=None)
    np.testing.assert_array_equal(pool.P_val, fresh.P_val)


def test_remote_failure_is_explicit(monkeypatch):
    from src import data
    def unavailable(**kwargs):
        raise OSError("offline")
    monkeypatch.setattr(data, "fetch_openml", unavailable)
    with pytest.raises(data.DatasetUnavailable, match="Skipping sonar: offline"):
        load_dataset("sonar", 0)


def test_csv_entry_and_openml_fallback(tmp_path, monkeypatch):
    import pandas as pd
    from src import data

    monkeypatch.chdir(tmp_path)
    local = tmp_path / "data"
    local.mkdir()
    path = local / "example.csv"
    table = pd.DataFrame({
        "category": [f"unique-{i}" for i in range(41)],
        "feature": [i % 2 for i in range(40)] + [None],
        "Outcome": ["yes", "no"] * 20 + ["yes"],
    })
    table.to_csv(path, index=False)
    entry = {"name": "example", "target": "Outcome", "positive": "yes"}

    def offline(**kwargs):
        raise OSError("offline")

    monkeypatch.setattr(data, "fetch_openml", offline)
    fallback = load_dataset(entry, 0)
    explicit = load_dataset(dict(entry, path="data/example.csv"), 0)
    assert len(explicit.y_train) + len(explicit.y_val) + len(explicit.y_test) == 40
    for split in (explicit, fallback):
        np.testing.assert_array_equal(split.y_val, (table.Outcome.iloc[split.val_indices] == "yes").astype(int))
        assert set(split.X_train.category).isdisjoint(split.X_val.category)
    pool = build_pool(explicit, 0, N=7, cache_dir=tmp_path / "pools")
    assert pool.P_val.shape == (8, 7)
    np.testing.assert_array_equal(pool.P_val, build_pool(fallback, 0, N=7, cache_dir=tmp_path / "pools").P_val)
    with pytest.raises(data.DatasetUnavailable, match="positive label"):
        load_dataset(dict(entry, path=path, positive="unknown"), 0)
