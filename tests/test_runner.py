import json

import pandas as pd
import pytest

from src.run_experiment import load_config, run


def config_for(tmp_path):
    config = load_config("configs/smoke.yaml")
    config.update(cache_dir=str(tmp_path / "cache"), generate_plots=False, studies={"enabled": False})
    return config


def test_two_seeds_both_modes_and_resume(tmp_path, monkeypatch):
    from src import run_experiment
    config = config_for(tmp_path)
    run_dir = run(config, tmp_path / "run")
    for name in ["metrics.csv", "fronts.json", "config.yaml", "env.txt", "penalty_ablation.csv"]:
        assert (run_dir / name).is_file()
    metrics = pd.read_csv(run_dir / "metrics.csv")
    assert len(metrics) == 36  # 8 selectors + exact, 2 seeds, 2 modes.
    assert set(metrics.objective_mode) == {"surrogate", "true"}
    assert set(metrics.seed) == {0, 1}
    assert ((metrics.hv_val >= 0) & (metrics.hv_val <= 1)).all()
    assert metrics[metrics.method.isin(["annealing", "random", "nsga2", "qboost"])].n_evals.eq(300).all()
    assert metrics[metrics.method == "exact"].igd.eq(0).all()
    before = (run_dir / "metrics.csv").read_bytes()
    def forbidden(*args, **kwargs):
        raise AssertionError("Completed combinations must not retrain or re-run solvers")
    monkeypatch.setattr(run_experiment, "build_pool", forbidden)
    monkeypatch.setattr(run_experiment, "solve_method", forbidden)
    run(config, run_dir)
    assert (run_dir / "metrics.csv").read_bytes() == before
    changed = dict(config, budget=301)
    with pytest.raises(ValueError, match="differs"):
        run(changed, run_dir)


def test_partial_method_resume(tmp_path, monkeypatch):
    from src import run_experiment
    config = config_for(tmp_path)
    config.update(seeds=[0], objective_mode="surrogate", methods=["best_single", "random"], exact=False)
    directory = tmp_path / "partial"
    original = run_experiment.solve_method
    def interrupt(method, *args, **kwargs):
        if method == "random":
            raise RuntimeError("interrupted")
        return original(method, *args, **kwargs)
    monkeypatch.setattr(run_experiment, "solve_method", interrupt)
    with pytest.raises(RuntimeError, match="interrupted"):
        run(config, directory)
    calls = []
    def track(method, *args, **kwargs):
        calls.append(method)
        return original(method, *args, **kwargs)
    monkeypatch.setattr(run_experiment, "solve_method", track)
    run(config, directory)
    assert calls == ["random"]


def test_failed_dataset_does_not_stop_run(tmp_path, monkeypatch):
    from src import run_experiment
    from src.data import DatasetUnavailable
    config = config_for(tmp_path)
    config.update(datasets=["unavailable", "breast_cancer"], seeds=[0], objective_mode="surrogate",
                  methods=["best_single"], exact=False)
    original = run_experiment.load_dataset
    def load(name, *args):
        if name == "unavailable":
            raise DatasetUnavailable("Skipping unavailable: offline")
        return original(name, *args)
    monkeypatch.setattr(run_experiment, "load_dataset", load)
    run_dir = run(config, tmp_path / "skips")
    assert len(pd.read_csv(run_dir / "metrics.csv")) == 1
    assert json.loads((run_dir / "skipped.json").read_text())[0]["dataset"] == "unavailable"


def test_yaml_true_mode_and_partial_study_settings(tmp_path):
    file = tmp_path / "config.yaml"
    file.write_text("objective_mode: true\nstudies:\n  enabled: false\n", encoding="utf-8")
    config = load_config(file)
    assert config["objective_mode"] == "true"
    assert config["studies"]["N"] == 16


def test_unavailable_qpu_keeps_completed_methods(tmp_path, monkeypatch):
    from src import run_experiment
    from src.solvers.common import BackendUnavailable
    config = config_for(tmp_path)
    config.update(seeds=[0], objective_mode="surrogate", methods=["best_single"], exact=False, use_qpu=True)
    original = run_experiment.solve_method
    def no_qpu(method, *args, **kwargs):
        if method == "qpu":
            raise BackendUnavailable("QPU skipped: no token configured")
        return original(method, *args, **kwargs)
    monkeypatch.setattr(run_experiment, "solve_method", no_qpu)
    directory = run(config, tmp_path / "qpu")
    assert pd.read_csv(directory / "metrics.csv").method.tolist() == ["best_single"]
    assert json.loads((directory / "skipped.json").read_text())[0]["method"] == "qpu"
