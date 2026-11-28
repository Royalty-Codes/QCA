"""Resumable studies for Round 2. Primary result files are read-only."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import logging
import os
from pathlib import Path
from time import perf_counter
import warnings

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

from .evaluate import validation_front
from .io_utils import atomic_text
from .objectives import ObjectiveData, score_masks
from .pareto import hypervolume, igd
from .pool import build_pool
from .run_experiment import atomic_json, load_config, solve_method
from .solvers import annealing, baselines, nsga2
from .solvers.common import BackendUnavailable, SolverResult

DATASETS = ("breast_cancer", "ionosphere", "sonar", "spambase")
SCALING_DATASETS = ("breast_cancer", "spambase")
BUDGETS = {30: 10_000, 60: 20_000, 100: 40_000}
EFFORT = ((100, 10), (1000, 30), (5000, 60))
REFERENCE_CELLS = ((3, 0.0), (3, 1.0), (7, 0.5), (11, 0.5), (15, 0.0), (15, 1.0))
LOG = logging.getLogger(__name__)


def settings(N, budget):
    config = load_config("configs/default.yaml")
    return dict(config, N=N, K_max=N, budget=budget, exact=False)


def comparison_metrics(result, data, max_k, exact_F=None):
    """Score true validation fronts with the original reference and both size scales."""
    front = validation_front(result, data)
    F = np.asarray(front["objectives"])
    grid_F = F.copy()
    grid_F[:, 2] *= data.K_max / max_k
    metrics = dict(hv_val=hypervolume(F), hv_val_kgrid=hypervolume(grid_F),
                   runtime_s=result.runtime_s, evals=result.n_evals,
                   feasible_rate=result.feasible_rate)
    if exact_F is not None:
        metrics.update(igd=igd(F, exact_F),
                       exact_coverage=float(np.mean(cdist(exact_F, F, "chebyshev").min(axis=1) < 1e-10)))
    return metrics


def _merge_front(masks, F, new_masks, new_F):
    from moocore import is_nondominated
    values = np.vstack((F, new_F))
    candidates = np.vstack((masks, new_masks))
    _, first_indices = np.unique(values, axis=0, return_index=True)
    front = first_indices[is_nondominated(values[first_indices])]
    return candidates[front], values[front]


def exact_validation_result(data, max_size=None, chunk=8192):
    """Enumerate admissible subsets through N=20 and merge exact batch fronts."""
    if data.N > 20:
        raise ValueError("Exact study supports N <= 20")
    start = perf_counter()
    masks = np.empty((0, data.N), bool)
    F = np.empty((0, 3))
    evaluated = 0
    for first in range(0, 2**data.N, chunk):
        bits = ((np.arange(first, min(first + chunk, 2**data.N))[:, None] >> np.arange(data.N)) & 1).astype(bool)
        sizes = bits.sum(axis=1)
        bits = bits[(sizes >= data.k_min) & (sizes <= (max_size or data.N))]
        if not len(bits):
            continue
        evaluated += len(bits)
        # Quantize roundoff only, so equivalent rational scores have a single point.
        masks, F = _merge_front(masks, F, bits, np.round(score_masks(bits, data), 12))
    return SolverResult(list(masks), evaluated, perf_counter() - start), F


def timed_random(data, seed, k_grid, seconds):
    """Draw and score uniform random subsets until the deadline, retaining the front."""
    start = perf_counter()
    rng = np.random.default_rng(seed)
    masks = np.empty((0, data.N), bool)
    F = np.empty((0, 3))
    evaluated = 0
    while perf_counter() - start < seconds or not evaluated:
        batch = baselines.random_subsets(data, int(rng.integers(2**31)), k_grid, 128)
        new = np.asarray(batch.candidates)
        masks, F = _merge_front(masks, F, new, score_masks(new, data))
        evaluated += batch.n_evals
    return SolverResult(list(masks), evaluated, perf_counter() - start)


def comparison(pool, data, seed, config):
    """Use the default QUBO grid and budget. Compare the N=30 methods beside it."""
    k_grid, budget = config["k_grid"], config["budget"]
    max_k = max(k_grid)
    primary = solve_method("annealing", data, seed, "surrogate", config)
    budget_results = {"annealing": primary}
    equal_results = {"annealing": primary} if data.N == 30 else {}
    if data.N == 30:
        budget_results["annealing_qboost_div"] = solve_method("annealing_qboost_div", data, seed, "surrogate", config)
    if data.N != 30 or (pool.name in SCALING_DATASETS and seed < 5):
        budget_results["nsga2"] = nsga2.solve(data, seed, budget, "surrogate", max_size=max_k)
        budget_results["random"] = baselines.random_subsets(data, seed, k_grid, budget)
    if equal_results:
        # Same surrogate mode and size cap as the scaling comparison.
        equal_results["nsga2"] = nsga2.solve(data, seed, mode="surrogate", max_size=max_k,
                                             time_limit_s=primary.runtime_s)
        equal_results["random"] = timed_random(data, seed, k_grid, primary.runtime_s)
    rows = []
    for protocol, results in [("budget", budget_results), ("equal_time", equal_results)]:
        for method, result in results.items():
            rows.append(dict(protocol=protocol, method=method, budget=budget,
                target_s=primary.runtime_s if protocol == "equal_time" else None,
                **comparison_metrics(result, data, max_k)))
    return {"comparison": rows}


def exact_study(data, seed, config):
    """All competitive methods against an exhaustive validation front."""
    k_grid, budget = config["k_grid"], config["budget"]
    max_k = max(k_grid)
    exact, F = exact_validation_result(data)
    results = {"exact": exact}
    for method in ("annealing", "annealing_qboost_div", "greedy", "nsga2", "random", "top_k", "qboost"):
        results[method] = solve_method(method, data, seed, "surrogate", config)
    rows = [dict(method=method, **comparison_metrics(result, data, max_k, F))
            for method, result in results.items()]
    return {"exact": rows}


def effort_study(data, seed, config):
    """Use a fixed penalty and independently seeded reads for each grid cell."""
    from .qubo import build_qubo
    from .solvers.exact import exact_minimum
    grid, lam = config["k_grid"], config["lam"]
    weights = np.linspace(0, 1, config["weight_steps"]).tolist()
    reference = {}
    if data.N == 16:
        for k in grid:
            for w in weights:
                Q, offset = build_qubo(data.err, data.red, k, w, 1-w, lam)
                reference[k, w] = exact_minimum(Q, offset, data.N)[1]
    else:
        for k, w in REFERENCE_CELLS:
            result = annealing.solve(data, seed + 1024, [k], [w], 300, 10000, lam)
            reference[k, w] = result.info["qubos"][0]["best_energy"]
    kind = "exact" if data.N == 16 else "long_run"
    rows, cells = [], []
    for sweeps, reads in EFFORT:
        budget = reads * len(grid) * len(weights)
        result = annealing.solve(data, seed, grid, weights, budget, sweeps, lam)
        gaps = []
        for cell in result.info["qubos"]:
            key = cell["k"], cell["w_acc"]
            if key not in reference:
                continue
            gap = cell["best_energy"] - reference[key]
            gaps.append(gap)
            cells.append(dict(**cell, sweeps=sweeps, reads_per_qubo=reads,
                              reference=kind, reference_energy=reference[key], opt_gap=gap))
        rows.append(dict(sweeps=sweeps, reads_per_qubo=reads, budget=budget,
            read_sweeps=budget*sweeps, reference=kind, reference_cells=len(gaps),
            opt_gap=float(np.mean(gaps)), max_gap=float(np.max(gaps)),
            cells_beating_reference=int(np.sum(np.asarray(gaps) < -1e-9)),
            **comparison_metrics(result, data, max(grid))))
    return {"effort": rows, "effort_cells": cells}


def qpu_status():
    """Look for locally configured D-Wave credentials without disclosing them."""
    if any(os.environ.get(key) for key in ("DWAVE_API_TOKEN", "DWAVE_CONFIG_FILE")):
        return None
    appdata = Path(os.environ.get("LOCALAPPDATA", Path.home()))
    paths = [Path.cwd() / "dwave.conf", Path.home() / ".config/dwave/dwave.conf",
             appdata / "dwavesystem/dwave/dwave.conf", Path.home() / "dwave.conf"]
    if not any(p.is_file() for p in paths):
        return "No local D-Wave credentials or configuration found."
    return None


def work(root, job):
    study, name, N, seed = job
    checkpoint = root / "checkpoints" / f"{study}-{name}-{N}-{seed}.json"
    if checkpoint.exists():
        return checkpoint
    start = perf_counter()
    config = settings(N, BUDGETS.get(N, 10_000))
    with warnings.catch_warnings(record=True) as captured, threadpool_limits(limits=1):
        pool = build_pool(name, seed, N=N)
        data = ObjectiveData.from_predictions(pool.P_val, pool.y_val, k_min=config["k_min"])
        if study == "comparison":
            tables = comparison(pool, data, seed, config)
        elif study == "exact":
            tables = exact_study(data, seed, config)
        elif study == "effort":
            tables = effort_study(data, seed, config)
        else:
            try:
                result = solve_method("qpu", data, seed, "surrogate", config)
                tables = {"qpu": result.info["qubos"]}
            except BackendUnavailable as exc:
                tables = {"qpu": [dict(skipped=str(exc))]}
    atomic_json(checkpoint, dict(dataset=name, N=N, seed=seed, tables=tables,
                elapsed_s=perf_counter()-start, warnings=[str(w.message) for w in captured]))
    return checkpoint


def collect(root):
    rows = {}
    for path in sorted((root / "checkpoints").glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        key = {k: record[k] for k in ("dataset", "N", "seed")}
        for table, values in record["tables"].items():
            rows.setdefault(table, []).extend({**key, **value} for value in values)
    for name, records in rows.items():
        atomic_text(root / f"{name}.csv", pd.DataFrame(records).to_csv(index=False))


def save_protocol(root):
    """Guard checkpoint reuse against changes to the study configuration."""
    path = root / "protocol.json"
    protocol = {
        "base_config": load_config("configs/default.yaml"),
        "scaling_budgets": BUDGETS,
        "effort_sweeps_reads": EFFORT,
        "reference_cells": REFERENCE_CELLS,
        "long_run_reads": 300,
        "long_run_sweeps": 10_000,
    }
    protocol = json.loads(json.dumps(protocol))
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != protocol:
        raise ValueError("Round 2 protocol differs from the existing run. Choose a new --output.")
    atomic_json(path, protocol)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/round2"))
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--study", choices=["all", "comparison", "effort", "exact", "qpu"], default="all")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    save_protocol(args.output)
    jobs = [("comparison", name, N, seed) for name in DATASETS for N in BUDGETS
            for seed in range(10 if N == 30 else 5) if N == 30 or name in SCALING_DATASETS]
    jobs += [(study, name, N, 0) for study, sizes in [("effort", (16, 30)), ("exact", (16, 20))]
             for name in SCALING_DATASETS for N in sizes]
    if args.study in ("all", "qpu"):
        skip = qpu_status()
        if skip:
            atomic_json(args.output / "qpu_status.json", {"skipped": skip})
            LOG.info("QPU skipped. %s", skip)
        else:
            jobs += [("qpu", "breast_cancer", 20, seed) for seed in range(3)]
    if args.study != "all":
        jobs = [job for job in jobs if job[0] == args.study]
    # Put expensive sizes and reference studies first to reduce the tail.
    jobs.sort(key=lambda job: (job[0] == "comparison", -job[2], job[1], job[3]))
    start = perf_counter()
    failed = []
    with ProcessPoolExecutor(max_workers=args.jobs) as executor:
        futures = {executor.submit(work, args.output, job): job for job in jobs}
        for future in as_completed(futures):
            try:
                LOG.info("Checkpoint %s (%.1fs)", future.result(), perf_counter()-start)
            except Exception:
                failed.append(futures[future])
                LOG.exception("Study job failed: %s", futures[future])
    collect(args.output)
    if failed:
        raise RuntimeError(f"{len(failed)} study jobs failed. Resume with the same output directory.")
    LOG.info("Study selection %s finished in %.1fs", args.study, perf_counter()-start)


if __name__ == "__main__":
    main()
