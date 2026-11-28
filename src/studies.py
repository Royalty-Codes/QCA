"""Controlled, resumable N <= 16 annealing studies using validation data only."""

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from .data import DatasetUnavailable, dataset_name, load_dataset
from .io_utils import atomic_text
from .objectives import ObjectiveData
from .pool import build_pool
from .qubo import build_qubo
from .solvers import annealing, exact
from .solvers.common import BackendUnavailable

LOG = logging.getLogger(__name__)
STUDY_COLUMNS = ["dataset", "seed", "N", "lam", "num_sweeps", "num_reads", "opt_gap",
                 "max_gap", "exact_hit_rate", "feasible_rate", "runtime_s", "n_evals"]


def run_studies(config: dict, run_dir: Path) -> None:
    """Compare reads and sweeps on the first completed dataset/seed at N=16."""
    from .run_experiment import atomic_json, _seed
    settings = config["studies"]
    groups = json.loads((run_dir / "fronts.json").read_text(encoding="utf-8"))
    if not groups:
        LOG.warning("No completed dataset is available for the exact study")
        atomic_text(run_dir / "optimality_ablation.csv", pd.DataFrame(columns=STUDY_COLUMNS).to_csv(index=False))
        return
    example = groups[0]
    dataset, seed = example["dataset"], example["seed"]
    N = settings["N"]
    if not 1 <= N <= 16:
        raise ValueError("studies.N must be in [1, 16]")
    k_grid = sorted({k for k in settings["k_grid"] if config["k_min"] <= k <= N})
    if not k_grid:
        raise ValueError("No valid study cardinalities")
    weights = np.linspace(0, 1, settings["weight_steps"]).tolist()
    cells = [(sweeps, reads) for sweeps in settings["sweeps"] for reads in settings["reads"]]
    paths = {(s, r): run_dir / "records/studies" / f"s{s}-r{r}.json" for s, r in cells}
    rows = []
    if all(path.exists() for path in paths.values()):
        rows = [json.loads(path.read_text(encoding="utf-8")) for path in paths.values()]
    else:
        try:
            entry = next(item for item in config["datasets"] if dataset_name(item) == dataset)
            split = load_dataset(entry, seed, Path(config["cache_dir"]) / "data")
        except DatasetUnavailable as exc:
            LOG.warning("Exact study skipped: %s", exc)
            atomic_text(run_dir / "optimality_ablation.csv", pd.DataFrame(columns=STUDY_COLUMNS).to_csv(index=False))
            return
        pool = build_pool(split, seed, N, Path(config["cache_dir"]) / "pools")
        data = ObjectiveData.from_predictions(pool.P_val, pool.y_val)
        reference_path = run_dir / "records/studies/reference.json"
        if reference_path.exists():
            reference = json.loads(reference_path.read_text(encoding="utf-8"))
        else:
            LOG.info("Computing exact QUBO reference at N=%s", N)
            reference = []
            for k in k_grid:
                for t in weights:
                    Q, offset = build_qubo(data.err, data.red, k, t, 1 - t, config["lam"])
                    _, energy = exact.exact_minimum(Q, offset, N)
                    reference.append({"k": k, "w_acc": t, "energy": energy})
            atomic_json(reference_path, reference)
        for sweeps, reads in cells:
            path = paths[sweeps, reads]
            if path.exists():
                rows.append(json.loads(path.read_text(encoding="utf-8")))
                continue
            LOG.info("Exact study N=%s sweeps=%s reads=%s", N, sweeps, reads)
            try:
                result = annealing.solve(data, _seed(seed, 200), k_grid, weights,
                    budget=len(k_grid) * len(weights) * reads, num_sweeps=sweeps, lam=config["lam"])
            except BackendUnavailable as exc:
                LOG.warning("Exact study skipped: %s", exc)
                break
            gaps = np.maximum(0, [q["best_energy"] - ref["energy"]
                                  for q, ref in zip(result.info["qubos"], reference)])
            row = {"dataset": dataset, "seed": seed, "N": N, "lam": config["lam"],
                   "num_sweeps": sweeps, "num_reads": reads, "opt_gap": float(gaps.mean()),
                   "max_gap": float(gaps.max()), "exact_hit_rate": float(np.mean(gaps < 1e-9)),
                   "feasible_rate": result.feasible_rate, "runtime_s": result.runtime_s,
                   "n_evals": result.n_evals}
            atomic_json(path, row)
            rows.append(row)
    atomic_text(run_dir / "optimality_ablation.csv", pd.DataFrame(rows, columns=STUDY_COLUMNS).to_csv(index=False))
