"""Regenerate all figures, paired statistics, and Markdown summaries from a run."""

import argparse
import json
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from .io_utils import atomic_text, replace_file
from .evaluate import REFERENCES

LOG = logging.getLogger(__name__)


def _save(fig, destination: Path, name: str) -> None:
    fig.tight_layout()
    for suffix in ["png", "pdf"]:
        path = destination / f"{name}.{suffix}"
        temporary = path.with_suffix(f".{suffix}.tmp")
        fig.savefig(temporary, format=suffix, dpi=160, bbox_inches="tight")
        replace_file(temporary, path)
    plt.close(fig)


def _legend(axis) -> None:
    handles, labels = axis.get_legend_handles_labels()
    if handles:
        axis.legend(fontsize=7)


def _example_fronts(groups: list[dict], destination: Path) -> None:
    first = groups[0]
    examples = [g for g in groups if g["dataset"] == first["dataset"] and g["seed"] == first["seed"]]
    for name, x_index, x_label in [("error_vs_size", 2, "Ensemble size"),
                                     ("error_vs_redundancy", 1, "Validation redundancy")]:
        fig, axes = plt.subplots(1, len(examples), figsize=(6 * len(examples), 4), squeeze=False)
        for axis, group in zip(axes.flat, examples):
            for method, front in group["methods"].items():
                if method in REFERENCES:
                    continue
                F = np.asarray(front["objectives_val"])
                x = np.asarray(front["sizes"]) if x_index == 2 else F[:, x_index]
                axis.scatter(x, F[:, 0], s=24, alpha=0.75, label=method)
            axis.set(xlabel=x_label, ylabel="Validation ensemble error",
                     title=f"{group['dataset']} · seed {group['seed']} · {group['objective_mode']}")
            _legend(axis)
        _save(fig, destination, name)
    fig = plt.figure(figsize=(7 * len(examples), 5))
    for index, group in enumerate(examples, 1):
        axis = fig.add_subplot(1, len(examples), index, projection="3d")
        for method, front in group["methods"].items():
            if method in REFERENCES:
                continue
            F = np.asarray(front["objectives_val"])
            axis.scatter(F[:, 0], F[:, 1], front["sizes"], s=20, label=method, alpha=0.7)
        axis.set(xlabel="Validation error", ylabel="Redundancy", zlabel="Size",
                 title=f"{group['dataset']} · {group['objective_mode']}")
        _legend(axis)
    _save(fig, destination, "pareto_3d")


def _metric_panels(metrics: pd.DataFrame, destination: Path) -> None:
    datasets, modes = metrics.dataset.unique(), metrics.objective_mode.unique()
    shape = (len(datasets), len(modes))
    for chart in ["hypervolume", "runtime"]:
        fig, axes = plt.subplots(*shape, figsize=(7 * shape[1], 4 * shape[0]), squeeze=False)
        for i, dataset in enumerate(datasets):
            for j, mode in enumerate(modes):
                axis = axes[i, j]
                frame = metrics[(metrics.dataset == dataset) & (metrics.objective_mode == mode)]
                names = list(frame.method.unique())
                if chart == "hypervolume":
                    names = [name for name in names if name not in REFERENCES]
                    if names:
                        axis.boxplot([frame.loc[frame.method == m, "hv_val"].to_numpy() for m in names],
                                     tick_labels=names, patch_artist=True)
                    axis.set_ylabel("Validation hypervolume (ref = [1, 1, 1])")
                else:
                    means = [frame.loc[frame.method == m, "runtime_s"].mean() for m in names]
                    axis.bar(names, np.maximum(means, 1e-6))
                    axis.set(yscale="log", ylabel="Mean runtime (seconds, log scale)")
                axis.tick_params(axis="x", labelrotation=45)
                axis.set_title(f"{dataset} · {mode}")
        _save(fig, destination, chart)


def _test_curves(metrics: pd.DataFrame, destination: Path) -> None:
    rows = []
    for _, row in metrics.iterrows():
        for k, error in json.loads(row.test_err_by_k).items():
            rows.append({"dataset": row.dataset, "mode": row.objective_mode, "method": row.method,
                         "seed": row.seed, "k": int(k), "error": error})
    curves = pd.DataFrame(rows)
    datasets, modes = metrics.dataset.unique(), metrics.objective_mode.unique()
    fig, axes = plt.subplots(len(datasets), len(modes), figsize=(7 * len(modes), 4 * len(datasets)), squeeze=False)
    for i, dataset in enumerate(datasets):
        for j, mode in enumerate(modes):
            axis = axes[i, j]
            frame = curves[(curves.dataset == dataset) & (curves["mode"] == mode)]
            for method, group in frame.groupby("method", sort=False):
                means = group.groupby("k").error.mean()
                axis.plot(means.index, means.values, marker="o", markersize=3, label=method)
            axis.set(xlabel="Ensemble size", ylabel="Mean best test error on validation front",
                     title=f"{dataset} · {mode} (descriptive)")
            _legend(axis)
    _save(fig, destination, "test_error_vs_size")


def _ablation_plots(run_dir: Path, destination: Path) -> None:
    penalty_path = run_dir / "penalty_ablation.csv"
    penalty = pd.read_csv(penalty_path) if penalty_path.exists() else pd.DataFrame()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    if len(penalty):
        for (dataset, mode), frame in penalty.groupby(["dataset", "objective_mode"]):
            mean = frame.groupby("lam")[["feasible_rate", "hv_val"]].mean()
            for axis, metric in zip(axes, ["feasible_rate", "hv_val"]):
                axis.plot(mean.index, mean[metric], marker="o", label=f"{dataset} · {mode}")
                axis.set_xscale("log")
                _legend(axis)
    else:
        for axis in axes:
            axis.text(0.5, 0.5, "No penalty calibration records", ha="center", transform=axis.transAxes)
    axes[0].set(xlabel="Penalty λ", ylabel="Feasible reads before repair", ylim=(0, 1.05))
    axes[1].set(xlabel="Penalty λ", ylabel="True-validation hypervolume of pilot reads")
    _save(fig, destination, "penalty_ablation")
    study_path = run_dir / "optimality_ablation.csv"
    study = pd.read_csv(study_path) if study_path.exists() else pd.DataFrame()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    if len(study):
        for reads, group in study.groupby("num_reads"):
            group = group.sort_values("num_sweeps")
            axes[0].plot(group.num_sweeps, group.opt_gap, marker="o", label=f"{reads} reads")
        for sweeps, group in study.groupby("num_sweeps"):
            group = group.sort_values("num_reads")
            axes[1].plot(group.num_reads, group.opt_gap, marker="o", label=f"{sweeps} sweeps")
        fig.suptitle(f"Exact comparison: {study.iloc[0].dataset}, N={study.iloc[0].N}, seed={study.iloc[0].seed}")
        for axis in axes:
            _legend(axis)
    else:
        for axis in axes:
            axis.text(0.5, 0.5, "Exact study disabled or unavailable", ha="center", transform=axis.transAxes)
    axes[0].set(xlabel="Sweeps per read", ylabel="Mean QUBO optimality gap")
    axes[1].set(xlabel="Reads per QUBO", ylabel="Mean QUBO optimality gap")
    _save(fig, destination, "optimality_gap")


def paired_statistics(metrics: pd.DataFrame) -> pd.DataFrame:
    """Unadjusted two-sided paired Wilcoxon tests over matching seeds."""
    rows = []
    for (dataset, mode), frame in metrics.groupby(["dataset", "objective_mode"]):
        anneal = frame[frame.method == "annealing"]
        if anneal.empty:
            continue
        for method in frame.method.unique():
            if method == "annealing" or method in REFERENCES:
                continue
            other = frame[frame.method == method]
            paired = anneal.merge(other, on="seed", suffixes=("_annealing", "_other"), validate="one_to_one")
            for metric in ["hv_val", "test_err_knee"]:
                pair = paired[[f"{metric}_annealing", f"{metric}_other"]].dropna()
                p = None
                if len(pair) >= 2:
                    x, y = pair.iloc[:, 0].to_numpy(), pair.iloc[:, 1].to_numpy()
                    p = 1.0 if np.all(x == y) else float(wilcoxon(x, y, alternative="two-sided").pvalue)
                rows.append({"dataset": dataset, "objective_mode": mode, "comparison": f"annealing vs {method}",
                             "metric": metric, "n_pairs": len(pair), "p_value": p})
    return pd.DataFrame(rows, columns=["dataset", "objective_mode", "comparison", "metric", "n_pairs", "p_value"])


def _summary(metrics: pd.DataFrame, statistics: pd.DataFrame, run_dir: Path) -> None:
    wall_time_path = run_dir / "wall_time_s.txt"
    wall_time = (f"Benchmark wall time was {float(wall_time_path.read_text(encoding='utf-8')):.1f} s."
                 if wall_time_path.exists() else "")
    lines = ["# Ensemble selection experiment summary", "",
        f"Run: `{run_dir.name}`. Completed datasets: {', '.join(metrics.dataset.unique())}.", "",
        "Simulated annealing is quantum-inspired. "
        "These experiments test whether annealing-based selection is competitive.", "",
        "The QUBO optimizes surrogate mean individual error and pairwise redundancy. "
        "Size is controlled by a sweep of fixed-cardinality constraints. Greedy and NSGA-II run "
        "in the stated surrogate or true-error mode; final scoring always uses true ensemble validation objectives. "
        "Competitive subsets must meet the configured minimum size. Best single and all models are reference rows "
        "excluded from front comparisons and paired tests. Vote ties choose the lowest class index.", "",
        "Validation fronts select ensembles and knee points before test access. Knee normalization uses "
        "the union of competitive validation fronts for each dataset/seed/mode. Hypervolume always uses [1, 1, 1]. "
        "The test-error-by-size curves show descriptive minima among those validation-front members; "
        "test data never select the knee or tune a parameter.", "",
        "Candidate budgets include all annealing reads, including penalty calibration. Calibration selects "
        "the smallest tested λ with at least the configured target feasibility; every infeasible read is repaired. "
        "Pilot candidates are retained. QUBO energy reads, objective-vector evaluations, and random draws have "
        "different unit costs, so n_evals and wall-clock runtime are both reported. Greedy reports its actual "
        "evaluation count; exact enumeration is an exhaustive reference, outside the matched budget. "
        "Runtime includes common scoring and, for small pools, QUBO reference diagnostics. "
        "Shared data loading and pool training are excluded. Study reference construction is separate from sampling runtime.", "",
        "These results apply to the datasets and seeds listed below. Ten seeds provide limited statistical "
        "evidence. Wilcoxon p-values below are paired over matching seeds, two-sided, exploratory, and unadjusted "
        "for multiple comparisons. Fewer than two pairs are reported as unavailable.", ""]
    if wall_time:
        lines.extend([wall_time, ""])
    execution_notes = run_dir / "execution_notes.md"
    if execution_notes.exists():
        lines.extend([execution_notes.read_text(encoding="utf-8").strip(), ""])
    fields = ["hv_val", "test_err_knee", "size_knee", "runtime_s"]
    for (dataset, mode), frame in metrics.groupby(["dataset", "objective_mode"], sort=False):
        seeds = ", ".join(map(str, sorted(frame.seed.unique())))
        lines.extend([f"## {dataset} · {mode}", "", f"Seeds: {seeds}. Values are mean ± sample standard deviation.", "",
            "| Method | Seeds | hv_val ↑ | test_err_knee ↓ | size_knee | runtime_s |",
            "| --- | ---: | ---: | ---: | ---: | ---: |"])
        for method, group in frame.groupby("method", sort=False):
            values = [f"{group[f].mean():.4f} ± {group[f].std(ddof=1) if len(group) > 1 else 0:.4f}" for f in fields]
            if method in REFERENCES:
                values[0] = "n/a (reference)"
            lines.append(f"| {method} | {group.seed.nunique()} | " + " | ".join(values) + " |")
        lines.append("")
    lines.extend(["## Paired Wilcoxon tests", "", "| Dataset | Mode | Comparison | Metric | Pairs | p-value |",
                  "| --- | --- | --- | --- | ---: | ---: |"])
    for _, row in statistics.iterrows():
        p = "unavailable" if pd.isna(row.p_value) else f"{row.p_value:.4g}"
        lines.append(f"| {row.dataset} | {row.objective_mode} | {row.comparison} | {row.metric} | {row.n_pairs} | {p} |")
    lines.extend(["", "Figures are available in `figures/` as PNG and PDF. "
                  "See `skipped.json` and `run.log` for unavailable datasets or backends.", ""])
    text = "\n".join(lines)
    atomic_text(run_dir / "summary.md", text)
    atomic_text(run_dir.parent / "summary.md", text)


def generate(run_dir: str | Path) -> None:
    """Produce eight figures in PNG/PDF, summary tables, and paired statistics."""
    run_dir = Path(run_dir)
    try:
        metrics = pd.read_csv(run_dir / "metrics.csv")
    except pd.errors.EmptyDataError:
        LOG.warning("No completed metrics; plots cannot be generated")
        return
    if metrics.empty:
        LOG.warning("No completed metrics; plots cannot be generated")
        return
    groups = json.loads((run_dir / "fronts.json").read_text(encoding="utf-8"))
    groups = [group for group in groups if group["methods"]]
    destination = run_dir / "figures"
    destination.mkdir(exist_ok=True)
    _example_fronts(groups, destination)
    _metric_panels(metrics, destination)
    _test_curves(metrics, destination)
    _ablation_plots(run_dir, destination)
    statistics = paired_statistics(metrics)
    atomic_text(run_dir / "statistics.csv", statistics.to_csv(index=False))
    _summary(metrics, statistics, run_dir)
    LOG.info("Generated figures and summary at %s", run_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    generate(args.run)


if __name__ == "__main__":
    main()
