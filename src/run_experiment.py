"""Config-driven, resumable ensemble selection experiments."""

import argparse
from datetime import datetime
import hashlib
from importlib import metadata
import json
import logging
from pathlib import Path
import platform
import re
from time import perf_counter
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yaml

from .data import DatasetUnavailable, dataset_name, load_dataset
from .evaluate import REFERENCES, evaluate_fronts, validation_front
from .io_utils import atomic_text
from .objectives import ObjectiveData
from .pool import build_pool
from .solvers import annealing, baselines, exact, greedy, nsga2
from .solvers.common import BackendUnavailable, SolverResult, unique_masks

LOG = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[1]
METHODS = {"annealing", "annealing_qboost_div", "greedy", "nsga2", "best_single",
           "all_models", "top_k", "random", "qboost"}


def load_config(path: str | Path) -> dict:
    """Merge an experiment YAML into the checked-in defaults, then validate."""
    with (ROOT / "configs/default.yaml").open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    with Path(path).open(encoding="utf-8") as handle:
        overrides = yaml.safe_load(handle) or {}
    if not isinstance(overrides, dict):
        raise ValueError("Config must be a YAML mapping")
    unknown = set(overrides) - set(config)
    if unknown:
        raise ValueError(f"Unknown config keys: {sorted(unknown)}")
    if "studies" in overrides:
        overrides["studies"] = {**config["studies"], **overrides["studies"]}
    config.update(overrides)
    return validate_config(config)


def validate_config(config: dict) -> dict:
    config = dict(config)
    for key in ["N", "budget", "num_sweeps", "pop_size", "weight_steps"]:
        if not isinstance(config[key], int) or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if config["weight_steps"] < 2 or config["pop_size"] < 2:
        raise ValueError("weight_steps and pop_size must be >= 2")
    if config["K_max"] is None:
        config["K_max"] = config["N"]
    if not isinstance(config["K_max"], int) or config["K_max"] < config["N"]:
        raise ValueError("K_max must be >= N so every objective, including full-pool size, stays in [0, 1]")
    if any(not isinstance(k, int) or k < 1 for k in config["k_grid"]):
        raise ValueError("k_grid must contain positive integers")
    k_min = config["k_min"]
    if not isinstance(k_min, int) or not 1 <= k_min <= config["N"]:
        raise ValueError("k_min must be an integer between 1 and N")
    config["k_grid"] = sorted(set(k for k in config["k_grid"] if k_min <= k <= config["N"]))
    if not config["k_grid"]:
        raise ValueError("No k_grid entries are between k_min and N")
    if config["objective_mode"] is True:
        config["objective_mode"] = "true"  # YAML's unquoted true scalar.
    if config["objective_mode"] not in {"true", "surrogate", "both"}:
        raise ValueError("objective_mode must be true, surrogate, or both")
    if not config["datasets"] or not config["seeds"]:
        raise ValueError("datasets and seeds must not be empty")
    names = []
    for entry in config["datasets"]:
        if not isinstance(entry, str) and (not isinstance(entry, dict) or
                not isinstance(entry.get("name"), str) or set(entry) - {"name", "path", "target", "positive"}):
            raise ValueError("Dataset entries must be names or mappings with name, path, target and positive")
        names.append(dataset_name(entry))
    if len(set(names)) != len(names):
        raise ValueError("Dataset names must be unique")
    if any(not isinstance(seed, int) or not 0 <= seed < 2**31 for seed in config["seeds"]):
        raise ValueError("Seeds must be integers in [0, 2**31)")
    if not config["methods"] or set(config["methods"]) - METHODS:
        raise ValueError(f"methods must be drawn from {sorted(METHODS)}")
    if len(config["methods"]) != len(set(config["methods"])):
        raise ValueError("Duplicate methods are not allowed")
    if not np.isfinite(config["lam"]) or config["lam"] <= 0:
        raise ValueError("lam must be finite and positive")
    grid_size = len(config["k_grid"]) * config["weight_steps"]
    if config["budget"] < grid_size:
        raise ValueError("budget must cover every cardinality/weight cell")
    if not 0 < config["feasibility_target"] <= 1:
        raise ValueError("feasibility_target must be in (0, 1]")
    if config["calibrate_lam"]:
        if not config["lam_grid"] or not np.isfinite(config["lam_grid"]).all() or min(config["lam_grid"]) <= 0:
            raise ValueError("lam_grid must contain positive penalties")
        reads = config["calibration_reads_per_qubo"]
        if not isinstance(reads, int) or reads < 1:
            raise ValueError("calibration_reads_per_qubo must be positive")
        if config["budget"] < grid_size * (len(config["lam_grid"]) * reads + 1):
            raise ValueError("budget must cover calibration and at least one main read per QUBO")
    settings = config["studies"]
    if not isinstance(settings, dict) or "enabled" not in settings:
        raise ValueError("studies must be a mapping with an enabled flag")
    with (ROOT / "configs/default.yaml").open(encoding="utf-8") as handle:
        config["studies"] = {**yaml.safe_load(handle)["studies"], **settings}
    settings = config["studies"]
    if settings["enabled"]:
        if not isinstance(settings["N"], int) or not 1 <= settings["N"] <= 16:
            raise ValueError("studies.N must be in [1, 16]")
        for key in ["sweeps", "reads", "k_grid"]:
            if not settings[key] or any(not isinstance(x, int) or x < 1 for x in settings[key]):
                raise ValueError(f"studies.{key} must contain positive integers")
        if settings["weight_steps"] < 2 or not any(k_min <= k <= settings["N"] for k in settings["k_grid"]):
            raise ValueError("Study requires >= 2 weight steps and a valid cardinality")
    return config


def atomic_json(path: Path, value) -> None:
    atomic_text(path, json.dumps(value, indent=2, allow_nan=False))


def _slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", value) + "_" + hashlib.sha256(value.encode()).hexdigest()[:6]


def _seed(seed: int, stream: int) -> int:
    return int(np.random.SeedSequence([seed, stream]).generate_state(1)[0] % (2**31 - 1))


def calibrated_annealing(data: ObjectiveData, seed: int, config: dict, *,
                         qboost_div: bool = False) -> SolverResult:
    """Select the smallest feasible penalty; include all pilot reads in budget B."""
    start = perf_counter()
    weights = np.linspace(0, 1, config["weight_steps"]).tolist()
    kwargs = dict(k_grid=config["k_grid"], weights=weights, num_sweeps=config["num_sweeps"])
    if qboost_div:
        kwargs["qboost_div"] = True
    pilots: list[SolverResult] = []
    calibration = []
    selected = config["lam"]
    if config["calibrate_lam"]:
        pilot_budget = len(config["k_grid"]) * len(weights) * config["calibration_reads_per_qubo"]
        for i, lam in enumerate(sorted(set(config["lam_grid"]))):
            result = annealing.solve(data, _seed(seed, 10 + i), budget=pilot_budget, lam=lam, **kwargs)
            pilots.append(result)
            front = validation_front(result, data)
            from .pareto import hypervolume
            calibration.append({"lam": lam, "feasible_rate": result.feasible_rate,
                "hv_val": hypervolume(np.asarray(front["objectives"])), "n_evals": result.n_evals,
                "runtime_s": result.runtime_s})
        eligible = [row["lam"] for row in calibration if row["feasible_rate"] >= config["feasibility_target"]]
        selected = min(eligible) if eligible else max(config["lam_grid"])
        if not eligible:
            LOG.warning("No pilot penalty reached %.0f%% feasibility; using lam=%s and repairing reads",
                        100 * config["feasibility_target"], selected)
    pilot_reads = sum(result.n_evals for result in pilots)
    main = annealing.solve(data, _seed(seed, 99), budget=config["budget"] - pilot_reads, lam=selected,
                            compute_exact=config["exact"] and data.N <= 16, **kwargs)
    results = pilots + [main]
    info = dict(main.info)
    info.update(calibration=calibration, calibration_n_evals=pilot_reads,
                main_feasible_rate=main.feasible_rate,
                qubos=[row for result in results for row in result.info["qubos"]])
    return SolverResult(unique_masks(x for result in results for x in result), config["budget"],
        perf_counter() - start, sum(r.feasible_rate * r.n_evals for r in results) / config["budget"], info)


def solve_method(method: str, data: ObjectiveData, seed: int, mode: str, config: dict) -> SolverResult:
    weights = np.linspace(0, 1, config["weight_steps"]).tolist()
    if method == "annealing":
        return calibrated_annealing(data, seed, config)
    if method == "annealing_qboost_div":
        return calibrated_annealing(data, seed, config, qboost_div=True)
    if method == "qpu":
        return annealing.solve(data, seed, config["k_grid"], weights, config["budget"],
            lam=config["lam"], use_qpu=True, chain_strength=config["chain_strength"])
    if method == "greedy":
        return greedy.solve(data, weights, config["K_max"], mode)
    if method == "nsga2":
        return nsga2.solve(data, seed, config["budget"], mode, config["pop_size"])
    if method == "best_single":
        return baselines.best_single(data)
    if method == "all_models":
        return baselines.all_models(data)
    if method == "top_k":
        return baselines.top_k(data, config["k_grid"])
    if method == "random":
        return baselines.random_subsets(data, seed, config["k_grid"], config["budget"])
    if method == "qboost":
        return baselines.qboost(data, seed, config["k_grid"], config["budget"], config["num_sweeps"],
                                config["lam"], config["exact"] and data.N <= 16)
    if method == "exact":
        return exact.solve(data)
    raise ValueError(f"Unknown method {method}")


def _env_text() -> str:
    lines = [f"Python: {platform.python_version()}", f"Platform: {platform.platform()}"]
    for name in ["numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "pyyaml", "tqdm",
                 "pytest", "dimod", "dwave-samplers", "pymoo", "dwave-system"]:
        try:
            version = metadata.version(name)
        except metadata.PackageNotFoundError:
            version = "not installed (optional backends will be skipped)"
        lines.append(f"{name}=={version}")
    return "\n".join(lines) + "\n"


def _write_artifacts(run_dir: Path) -> None:
    groups = [json.loads(path.read_text(encoding="utf-8")) for path in sorted((run_dir / "records/groups").glob("*.json"))]
    rows, fronts, calibration = [], [], []
    for group in groups:
        key = {k: group[k] for k in ["dataset", "seed", "objective_mode"]}
        methods = {}
        for method, result in group["methods"].items():
            row = {**key, "method": method, **result["metrics"]}
            row["test_err_by_k"] = json.dumps(row["test_err_by_k"], sort_keys=True)
            rows.append(row)
            methods[method] = result["front"]
            for point in result["front"]["info"].get("calibration", []):
                calibration.append({**key, "method": method, **point})
        fronts.append({**key, "methods": methods})
    atomic_text(run_dir / "metrics.csv", pd.DataFrame(rows).to_csv(index=False))
    atomic_json(run_dir / "fronts.json", fronts)
    atomic_text(run_dir / "penalty_ablation.csv", pd.DataFrame(calibration, columns=["dataset", "seed",
        "objective_mode", "method", "lam", "feasible_rate", "hv_val", "n_evals", "runtime_s"]).to_csv(index=False))


def run(config: dict, run_dir: str | Path | None = None) -> Path:
    """Checkpoint validation fronts per method and final results per seed/mode."""
    config = validate_config(config)
    if run_dir is None:
        run_id = config["run_id"] or datetime.now(ZoneInfo("Asia/Calcutta")).strftime("%Y%m%d-%H%M%S-%f")
        if Path(run_id).name != run_id or run_id in {".", ".."}:
            raise ValueError("run_id must be a directory name")
        run_dir = Path(config["output_dir"]) / run_id
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    saved_config = run_dir / "config.yaml"
    if saved_config.exists():
        previous = yaml.safe_load(saved_config.read_text(encoding="utf-8"))
        if previous != config:
            raise ValueError("Resume config differs from saved config; use a new run directory")
    else:
        saved_config.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    with (run_dir / "env.txt").open("a", encoding="utf-8") as handle:
        handle.write(f"\nSession: {datetime.now(ZoneInfo('Asia/Calcutta')).isoformat()}\n{_env_text()}")
    file_log = logging.FileHandler(run_dir / "run.log", encoding="utf-8")
    file_log.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logging.getLogger().addHandler(file_log)
    modes = ["surrogate", "true"] if config["objective_mode"] == "both" else [config["objective_mode"]]
    skips_path = run_dir / "skipped.json"
    skips = json.loads(skips_path.read_text(encoding="utf-8")) if skips_path.exists() else []
    try:
        for entry in config["datasets"]:
            name = dataset_name(entry)
            for seed in config["seeds"]:
                prefix = f"{_slug(name)}-{seed}"
                group_paths = {mode: run_dir / "records/groups" / f"{prefix}-{mode}.json" for mode in modes}
                if all(path.exists() for path in group_paths.values()):
                    LOG.info("Resuming: skipped completed %s seed=%s", name, seed)
                    continue
                try:
                    split = load_dataset(entry, seed, Path(config["cache_dir"]) / "data")
                except DatasetUnavailable as exc:
                    LOG.warning("%s", exc)
                    skips.append({"dataset": name, "seed": seed, "reason": str(exc)})
                    atomic_json(skips_path, skips)
                    continue
                pool = build_pool(split, seed, config["N"], Path(config["cache_dir"]) / "pools")
                data = ObjectiveData.from_predictions(pool.P_val, pool.y_val, config["K_max"], config["k_min"])
                atomic_json(run_dir / "pools" / f"{prefix}.json", {"models": pool.model_specs,
                    "train_indices": split.train_indices.tolist(), "val_indices": split.val_indices.tolist(),
                    "test_indices": split.test_indices.tolist()})
                for mode in modes:
                    if group_paths[mode].exists():
                        continue
                    methods = list(config["methods"])
                    if config["use_qpu"]:
                        methods.append("qpu")
                    if config["exact"] and data.N <= 16:
                        methods.append("exact")
                    fronts = {}
                    for method in methods:
                        checkpoint = run_dir / "records/methods" / f"{prefix}-{mode}-{method}.json"
                        if checkpoint.exists():
                            fronts[method] = json.loads(checkpoint.read_text(encoding="utf-8"))
                            LOG.info("Resuming: %s %s %s seed=%s", method, mode, name, seed)
                            continue
                        LOG.info("Solving %s %s %s seed=%s", method, mode, name, seed)
                        try:
                            result = solve_method(method, data, seed, mode, config)
                        except (BackendUnavailable, ImportError) as exc:
                            LOG.warning("Skipped %s: %s", method, exc)
                            skips.append({"dataset": name, "seed": seed, "objective_mode": mode,
                                          "method": method, "reason": str(exc)})
                            atomic_json(skips_path, skips)
                            continue
                        if method not in REFERENCES and not any(x.sum() >= data.k_min for x in result):
                            reason = "No candidates meeting k_min"
                            LOG.warning("Skipped %s: %s", method, reason)
                            skips.append({"dataset": name, "seed": seed, "objective_mode": mode,
                                          "method": method, "reason": reason})
                            atomic_json(skips_path, skips)
                            continue
                        fronts[method] = validation_front(result, data, reference=method in REFERENCES)
                        atomic_json(checkpoint, fronts[method])
                    exact_F = np.asarray(fronts["exact"]["objectives"]) if "exact" in fronts else None
                    evaluated = evaluate_fronts(fronts, pool, exact_F)
                    atomic_json(group_paths[mode], {"dataset": name, "seed": seed,
                        "objective_mode": mode, "methods": evaluated})
                    _write_artifacts(run_dir)
        _write_artifacts(run_dir)
        atomic_json(skips_path, skips)
        if config["studies"]["enabled"]:
            from .studies import run_studies
            run_studies(config, run_dir)
        if config["generate_plots"]:
            from .plots import generate
            generate(run_dir)
    finally:
        logging.getLogger().removeHandler(file_log)
        file_log.close()
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--resume", type=Path, help="Existing run directory; saved config is authoritative")
    parser.add_argument("--use_qpu", action="store_true", help="Also attempt the optional quantum backend")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    config = load_config(args.resume / "config.yaml" if args.resume else args.config)
    if args.use_qpu:
        config["use_qpu"] = True
    if args.no_plots:
        config["generate_plots"] = False
    destination = run(config, args.resume)
    LOG.info("Results saved to %s", destination.resolve())


if __name__ == "__main__":
    main()
