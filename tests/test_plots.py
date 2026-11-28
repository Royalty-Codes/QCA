import pandas as pd

from src.plots import generate, paired_statistics
from src.run_experiment import load_config, run
from src.studies import run_studies


def test_studies_and_every_plot(tmp_path, monkeypatch):
    config = load_config("configs/smoke.yaml")
    config.update(seeds=[0, 1], cache_dir=str(tmp_path / "cache"), generate_plots=False,
        studies={"enabled": True, "N": 8, "k_grid": [3, 5], "weight_steps": 3,
                 "sweeps": [10, 20], "reads": [2, 3]})
    run_dir = run(config, tmp_path / "run")
    studies = pd.read_csv(run_dir / "optimality_ablation.csv")
    assert len(studies) == 4
    assert studies.N.eq(8).all()
    assert studies.opt_gap.ge(0).all()
    from src import studies as module
    def forbidden(*args, **kwargs):
        raise AssertionError("Completed studies must resume")
    monkeypatch.setattr(module.annealing, "solve", forbidden)
    run_studies(config, run_dir)
    generate(run_dir)
    for name in ["error_vs_size", "error_vs_redundancy", "pareto_3d", "hypervolume",
                 "test_error_vs_size", "runtime", "penalty_ablation", "optimality_gap"]:
        for suffix in ["png", "pdf"]:
            assert (run_dir / "figures" / f"{name}.{suffix}").stat().st_size > 100
    report = (run_dir / "summary.md").read_text(encoding="utf-8")
    assert "Simulated annealing is quantum-inspired." in report
    assert "mean ± sample standard deviation" in report
    assert "Paired Wilcoxon" in report
    assert (tmp_path / "summary.md").exists()
    statistics = pd.read_csv(run_dir / "statistics.csv")
    assert statistics.n_pairs.eq(2).all()
    assert statistics.p_value.between(0, 1).all()


def test_identical_wilcoxon_pairs():
    metrics = pd.DataFrame([{"dataset": "toy", "objective_mode": "true", "seed": seed,
        "method": method, "hv_val": 0.3, "test_err_knee": 0.1}
        for seed in [0, 1] for method in ["annealing", "random", "best_single", "all_models"]])
    statistics = paired_statistics(metrics)
    assert statistics.p_value.eq(1).all()
    assert set(statistics.comparison) == {"annealing vs random"}
