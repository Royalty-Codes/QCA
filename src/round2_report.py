"""Regenerate the additive Round 2 tables, figures, and summary section."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .io_utils import atomic_text
from .pareto import hypervolume
from .plots import _save
from .round2 import SCALING_DATASETS, collect

MARKER = "<!-- Round 2 additive results -->"


def primary_extra_hv(primary, root):
    """Derive the alternate metric from the saved primary validation fronts."""
    import yaml
    config = yaml.safe_load((primary / "config.yaml").read_text(encoding="utf-8"))
    K_max = config["K_max"]
    max_k = max(config["k_grid"])
    groups = json.loads((primary / "fronts.json").read_text(encoding="utf-8"))
    metrics = pd.read_csv(primary / "metrics.csv").set_index(["dataset", "seed", "objective_mode", "method"])
    rows = []
    for group in groups:
        key = {field: group[field] for field in ("dataset", "seed", "objective_mode")}
        for method, front in group["methods"].items():
            F = np.asarray(front["objectives_val"])
            row = metrics.loc[(key["dataset"], key["seed"], key["objective_mode"], method)]
            new_hv = None
            if F.shape[1] == 3:
                F[:, 2] *= K_max / max_k
                new_hv = hypervolume(F)
            rows.append(dict(**key, method=method, hv_val=row.hv_val, hv_val_kgrid=new_hv))
    atomic_text(root / "primary_extra_hv.csv", pd.DataFrame(rows).to_csv(index=False))
    return metrics.reset_index()


def plot_tables(scaling, budget, equal, effort, exact, directory):
    directory.mkdir(exist_ok=True)
    fig, axes = plt.subplots(2, len(SCALING_DATASETS), figsize=(10, 7), squeeze=False)
    for col, dataset in enumerate(SCALING_DATASETS):
        group = scaling[scaling.dataset == dataset]
        for method, frame in group.groupby("method"):
            means = frame.groupby("N")[["hv_val", "runtime_s"]].agg(["mean", "std"])
            for index, key in enumerate(("hv_val", "runtime_s")):
                axes[index, col].errorbar(means.index, means[key]["mean"], yerr=means[key]["std"],
                                          marker="o", label=method, capsize=3)
        axes[0, col].set(title=dataset, ylabel="Validation hypervolume")
        axes[1, col].set(xlabel="Number of pool models", ylabel="Search time (s)", yscale="log")
        axes[0, col].legend(fontsize=8)
    _save(fig, directory, "scaling")

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), squeeze=False)
    for col, dataset in enumerate(SCALING_DATASETS):
        group = effort[effort.dataset == dataset]
        for N, frame in group.groupby("N"):
            frame = frame.sort_values("sweeps")
            label = f"N={N} ({frame.reference.iloc[0]})"
            axes[0, col].plot(frame.sweeps, frame.hv_val, marker="o", label=label)
            axes[1, col].plot(frame.sweeps, frame.opt_gap, marker="o", label=label)
        axes[0, col].set(title=dataset, ylabel="Validation hypervolume")
        axes[1, col].set(xlabel="Sweeps per read (reads: 10, 30, 60)", ylabel="Mean energy gap")
        axes[1, col].axhline(0, color="0.6", linewidth=0.7)
        for axis in axes[:, col]:
            axis.set_xscale("log")
            axis.legend(fontsize=8)
    _save(fig, directory, "annealer_effort")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), squeeze=False)
    for axis, frame, title in zip(axes.flat, (budget, equal), ("QUBO variant", "Equal time")):
        means = frame.groupby(["dataset", "method"]).hv_val.mean().unstack()
        means.plot.bar(ax=axis, rot=20)
        axis.set(title=title, ylabel="Mean validation hypervolume", xlabel="")
        axis.legend(fontsize=8)
    _save(fig, directory, "method_comparisons")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), squeeze=False)
    for axis, metric in zip(axes.flat, ("igd", "exact_coverage")):
        frame = exact[exact[metric].notna()]
        values = frame.pivot(index=["dataset", "N"], columns="method", values=metric)
        values.plot.bar(ax=axis, rot=20)
        axis.set(ylabel="IGD" if metric == "igd" else "Exact-front coverage", xlabel="")
        axis.legend(fontsize=7)
    _save(fig, directory, "exact_fronts")


def mean_table(frame, keys, fields):
    header = "| " + " | ".join([*keys, *(f"{field} (mean ± SD)" for field in fields)]) + " |"
    divider = "| " + " | ".join(["---"] * (len(keys) + len(fields))) + " |"
    lines = [header, divider]
    for labels, group in frame.groupby(keys, sort=True):
        if not isinstance(labels, tuple):
            labels = (labels,)
        values = []
        for field in fields:
            x = group[field].dropna()
            values.append(f"{x.mean():.6g} ± {x.std(ddof=1):.4g}" if len(x) > 1 else
                          f"{x.iloc[0]:.6g}" if len(x) else "n/a")
        lines.append("| " + " | ".join([*map(str, labels), *values]) + " |")
    return "\n".join(lines)


def lead_counts(frame):
    means = frame.groupby(["dataset", "N", "method"]).hv_val.mean().unstack()
    leads = []
    for _, row in means.iterrows():
        tied = row.index[np.isclose(row, row.max(), rtol=0, atol=1e-10)]
        leads.append(" / ".join(tied))
    return ", ".join(f"{method} ({count})" for method, count in pd.Series(leads).value_counts().items())


def make_report(root, primary, summary):
    collect(root)
    run = pd.read_csv(root / "comparison.csv")
    exact = pd.read_csv(root / "exact.csv")
    effort = pd.read_csv(root / "effort.csv")
    old = primary_extra_hv(primary, root)
    variant = run.query("protocol == 'budget' and N == 30 and method in ['annealing', 'annealing_qboost_div']")
    scaling = run.query("protocol == 'budget' and dataset in @SCALING_DATASETS and seed < 5 and method in ['annealing','nsga2','random']")
    equal = run.query("protocol == 'equal_time'")
    # Reference rows have no competitive validation front by benchmark design.
    references = [dict(dataset=d, N=N, seed=seed, method=method)
                  for d, N, seed in exact[["dataset", "N", "seed"]].drop_duplicates().itertuples(index=False, name=None)
                  for method in ("best_single", "all_models")]
    exact = pd.concat([exact, pd.DataFrame(references)], ignore_index=True)
    atomic_text(root / "exact.csv", exact.to_csv(index=False))
    plot_tables(scaling, variant, equal, effort, exact, root / "figures")

    bc = old.query("dataset == 'breast_cancer' and method == 'nsga2'")
    audit = bc.pivot(index="seed", columns="objective_mode",
                     values=["hv_val", "test_err_knee", "size_knee"])
    mode_means = audit["hv_val"].mean()
    audit.columns = ["_".join(column) for column in audit.columns]
    atomic_text(root / "nsga2_mode_audit.csv", audit.to_csv())
    original_annealing = old.query("method == 'annealing' and objective_mode == 'surrogate'")
    replayed = variant[variant.method.eq("annealing")].merge(
        original_annealing[["dataset", "seed", "hv_val"]], on=["dataset", "seed"],
        suffixes=("_round2", "_primary"), validate="one_to_one")
    replay_difference = (replayed.hv_val_round2 - replayed.hv_val_primary).abs().max()
    alt = variant.groupby(["dataset", "method"]).hv_val.mean().unstack()
    variant_wins = int((alt.annealing_qboost_div > alt.annealing).sum())
    timed = equal[equal.method.ne("annealing")]
    overshoot = (timed.runtime_s - timed.target_s).abs().max()
    final_effort = effort[effort.sweeps.eq(effort.sweeps.max())]
    coverage = exact.loc[exact.method.eq("annealing"), "exact_coverage"]
    status = root / "qpu_status.json"
    qpu = json.loads(status.read_text(encoding="utf-8"))["skipped"] if status.exists() else "See qpu.csv."
    lines = [
        "# Round 2 addendum", "",
        "## Findings", "",
        f"- NSGA-II receives the selected objective function. A regression test checks that the same initial "
        f"chromosomes get different accuracy scores in the two modes. In the saved Breast Cancer run, "
        f"mean hypervolume was {mode_means.surrogate:.9f} for surrogate and {mode_means.true:.9f} for true. "
        "Knee test error and size matched seed by seed.",
        f"- The normalized QBoost accuracy variant had higher mean validation hypervolume than primary "
        f"annealing on {variant_wins} of {len(alt)} datasets. The variant is a separate method. "
        f"Across {len(replayed)} primary replays, the largest absolute hypervolume difference "
        f"from the saved benchmark was {replay_difference:.3g}.",
        f"- Scaling comparison leaders by mean validation hypervolume across dataset and pool size "
        f"were {lead_counts(scaling)}. Equal-time leaders by dataset were {lead_counts(equal)}.",
        f"- Primary annealing recovered {coverage.min():.0%} to {coverage.max():.0%} of the exact "
        "objective vectors across the four small-pool cases. Hypervolume, IGD, and exact coverage "
        "measure different properties of the front.",
        f"- At the highest effort, mean energy gaps remained between {final_effort.opt_gap.min():.4g} "
        f"and {final_effort.opt_gap.max():.4g} across study cases. "
        "The N=16 references are exact for the stated QUBOs. The N=30 references are finite runs on six QUBOs. "
        "The study shows residual gaps and provides no convergence certificate. "
        "The findings cover the listed datasets, seeds, and budgets. The experiments do not establish a quantum speedup.",
        "", "## Study protocol", "",
        "The objective for the QBoost variant is mean squared signed-vote loss divided by 4, so both accuracy "
        "and redundancy have feasible ranges within [0, 1]. The variant shares the primary grid, penalty calibration "
        "rule, read count, and sweep budget. All fronts are rescored with true validation objectives. "
        "Round 2 selection, tuning, and reporting use validation predictions only.", "",
        "The additional hypervolume uses size divided by max(k_grid), which is 15, and the same [1, 1, 1] "
        "reference. Larger subsets contribute zero to this column. The original hv_val uses K_max=N. "
        "IGD and coverage use a fully enumerated validation front with k ≥ 3 at N=16 and N=20, "
        "seed 0 on Breast Cancer and Spambase. Coverage counts distinct objective vectors matched within 1e-10. "
        "Best single and all models remain reference rows with unavailable competitive metrics.", "",
        "Scaling uses seeds 0–4 and 10k, 20k, and 40k evaluations for N=30, 60, and 100. "
        "One budget unit is an annealer read at 1,000 sweeps, an NSGA-II objective evaluation, "
        "or a random subset draw, depending on the method. "
        "NSGA-II optimizes the surrogate and uses a size constraint of 15. Random and annealing use the "
        "odd cardinality grid from 3 to 15. For equal time, the freshly measured primary annealing search "
        "time sets the deadline, including penalty calibration. NSGA-II checks its clock each generation and "
        "random checks its clock each batch (128 draws, scored on validation). The largest actual difference "
        f"from target was {overshoot:.3f} s. Timings are search times under shared-worker load.", "",
        "The effort study uses seed 0, fixed λ=2, and a 77-QUBO grid. Budgets were 770, 2,310, and 4,620 reads "
        "at 100, 1,000, and 5,000 sweeps respectively. At N=30, six fixed cells used "
        "300 reads × 10,000 sweeps each for the long-run reference. Signed gaps show when a trial beats "
        "that finite reference.", "",
        f"QPU: {qpu}", "", "## QBoost variant, N=30", "",
        mean_table(variant, ["dataset", "method"], ["hv_val", "hv_val_kgrid", "runtime_s"]), "",
        "## Scaling", "",
        mean_table(scaling, ["dataset", "N", "method"], ["hv_val", "hv_val_kgrid", "runtime_s"]), "",
        "## Equal time, N=30", "",
        mean_table(equal, ["dataset", "method"], ["hv_val", "runtime_s", "target_s", "evals"]), "",
        "## Annealer effort", "",
        mean_table(effort, ["dataset", "N", "sweeps", "reads_per_qubo"], ["hv_val", "opt_gap", "max_gap"]), "",
        "## Exact fronts", "",
        mean_table(exact, ["dataset", "N", "method"], ["hv_val", "hv_val_kgrid", "igd", "exact_coverage"]), "",
    ]
    report = "\n".join(lines)
    atomic_text(root / "report.md", report)
    existing = summary.read_text(encoding="utf-8").split(MARKER, 1)[0]
    atomic_text(summary, f"{existing.rstrip()}\n\n{MARKER}\n\n{report}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("results/round2"))
    parser.add_argument("--primary", type=Path, default=Path("results/full-kmin3"))
    parser.add_argument("--summary", type=Path, default=Path("results/summary.md"))
    args = parser.parse_args()
    make_report(args.run, args.primary, args.summary)


if __name__ == "__main__":
    main()
