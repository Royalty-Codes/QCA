from pathlib import Path

import pytest

from src.io_utils import atomic_text


def test_transient_sync_lock_is_retried(tmp_path, monkeypatch):
    path = tmp_path / "output.json"
    path.write_text("old")
    original = Path.replace
    calls = []
    def locked_once(source, target):
        calls.append(source)
        if len(calls) == 1:
            assert path.read_text() == "old"
            raise PermissionError("OneDrive sync lock")
        return original(source, target)
    monkeypatch.setattr(Path, "replace", locked_once)
    atomic_text(path, "new")
    assert path.read_text() == "new"
    assert len(calls) == 2
    assert list(tmp_path.iterdir()) == [path]


def test_permanent_write_failure_preserves_prior_file(tmp_path, monkeypatch):
    from src import io_utils
    path = tmp_path / "output.json"
    path.write_text("old")
    def locked(*args):
        raise PermissionError("locked")
    monkeypatch.setattr(Path, "replace", locked)
    monkeypatch.setattr(io_utils.time, "sleep", lambda _: None)
    with pytest.raises(PermissionError):
        atomic_text(path, "new")
    assert path.read_text() == "old"
    assert list(tmp_path.iterdir()) == [path]
