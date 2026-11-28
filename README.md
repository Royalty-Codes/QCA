# Adiabatic Quantum Optimization for Multi-Objective Ensemble Model Selection

M1–M7 are implemented. The original specification is retained below. The optional
QPU backend is supported behind `--use_qpu`; it is never required.

## Running the implementation

Python 3.12 is the tested environment. The code supports Python 3.10+, with
separate dependency pins for older interpreters in `requirements.txt`.
`requirements-lock.txt` records the complete tested Python 3.12 environment.

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pytest

# Offline end-to-end example: two seeds, both objective modes, exact comparisons.
.venv\Scripts\python.exe -m src.run_experiment --config configs/smoke.yaml

# Full benchmark: four datasets, ten seeds, N=30, budget=10,000 per method.
.venv\Scripts\python.exe -m src.run_experiment --config configs/default.yaml

# Continue a saved run with its original config and completed checkpoints.
.venv\Scripts\python.exe -m src.run_experiment --resume results/smoke

# Regenerate all PNG/PDF figures, statistics, and summary from saved results.
.venv\Scripts\python.exe -m src.plots --run results/smoke
```

On Linux/macOS, use `.venv/bin/python` in those commands. In this workspace,
the Python 3.12 virtual environment and dependencies have already been installed.
If using uv, setup is `uv venv --python 3.12` followed by
`uv pip install --python .venv/Scripts/python.exe -r requirements.txt`.

`configs/default.yaml` contains all experiment settings. Smaller config files
override these defaults. `objective_mode` accepts `surrogate`, `true`, or `both`.
Each new full run gets a timestamped directory. The smoke config uses the stable
name `results/smoke`, so running it again resumes that run. Change `run_id` to
create an independent run. A resume with different experiment settings is
rejected to prevent mixing results.

Each run writes `metrics.csv`, `fronts.json`, `config.yaml`, `env.txt`,
`penalty_ablation.csv`, `optimality_ablation.csv`, `statistics.csv`, `summary.md`,
`figures/`, `skipped.json`, and `run.log`. The latest generated summary is also
copied to `results/summary.md`. Validation-front checkpoints are saved after
every method, and completed dataset/seed/mode groups are skipped on resume.
Temporary writes tolerate brief Windows sync locks without truncating the last
complete result. Download and backend failures are logged and skipped.

Prediction caches live in `.cache/pools`; raw OpenML downloads live in
`.cache/data`. Cache keys include split contents, seed, pool size, recipe version,
and numerical/model-library versions. Model specifications and split indices
are also recorded under each run's `pools/`. Solvers receive only validation
predictions and statistics. Held-out prediction and label properties assert
that access is inside the final evaluation stage.

### Conventions and accounting

- Empty subsets have objectives `[1, 1, 1]` and cannot become final ensembles.
  Singleton redundancy is zero because no pair exists. Vote ties choose the
  lowest class index.
- `K_max: null` resolves to `N`. It is the size normalizer and must be at least
  `N` so the full-pool baseline is also in `[0, 1]`. Greedy visits every size up
  to `N`; annealing, top-k, random, and QBoost use `k_grid`, filtered to `k <= N`.
- Penalty calibration tests every `lam_grid` value on validation data and picks
  the smallest reaching the configured feasibility target. All pilot reads count
  toward the annealing budget and their repaired candidates are retained. If no
  penalty reaches the target, the largest is used with repair and a warning.
  Set `calibrate_lam: false` to use the configured fixed `lam` directly.
- Read allocations distribute the budget's remainder across QUBOs. NSGA-II
  shrinks its final generation to avoid overshooting the budget. A very small
  search space can exhaust unique offspring early; the actual count is reported.
  Greedy and simple baselines report their actual counts. Exact enumeration is
  an exhaustive reference outside the matched budget.
- `n_evals` measures QUBO reads, objective-vector evaluations, or baseline
  candidate attempts, depending on the method. `n_candidates_scored` records
  unique nonempty candidates subsequently scored in the common true-validation
  path. Unit costs differ; runtime is reported as well. Shared pool training is
  excluded, while small-pool exact diagnostics are included in method runtime.
- All front filtering and knee selection use true validation objectives.
  Knees share min/max bounds over all methods' fronts in the same
  dataset/seed/mode group. Test-error-by-size minima are descriptive summaries
  of those frozen fronts; they never select a knee or tune a parameter.
- `studies.enabled` controls a separate exact QUBO comparison at `studies.N`
  (16 by default), using the first completed dataset/seed. It sweeps reads and
  sweeps, checkpoints each cell, and never uses test predictions. The penalty
  plot uses the recorded validation calibration reads. Figures show an explicit
  unavailable-data message when an ablation is disabled or unavailable.
- The acceptance test for finding at least 95% of exact N=12 QUBO minima uses
  5,000 reads per QUBO. A smaller experimental budget is not guaranteed to find
  those minima; measured gaps and feasibility are recorded separately.
- Simulated annealing is quantum-inspired, not quantum. No quantum advantage is
  claimed. Two-seed smoke results validate the pipeline; the four-dataset,
  ten-seed benchmark must be run before drawing comparative conclusions.

For optional hardware runs, install `dwave-system`, configure D-Wave credentials,
and pass `--use_qpu` on a new run with `N <= 25`. `chain_strength` can be supplied
in the config; otherwise the backend uses a BQM-scaled torque-compensation value.
Physical embedding size, chain strength, and available chain-break diagnostics
are recorded. Missing packages, credentials, or QPU access skip that method.

---

Implementation plan for a coding agent. Follow the milestones in order. Each has a Definition of Done (DoD). Do not skip tests.

---

## 1. Project summary

**Problem.** Given a pool of N trained classifiers, choose a subset (an ensemble) that trades off three conflicting objectives:

1. **Accuracy** (low validation error)
2. **Diversity** (members should disagree, i.e. low pairwise redundancy)
3. **Size / cost** (fewer models)

There are 2^N subsets, so this is combinatorial.

**Idea.** Encode selection as a QUBO (equivalently an Ising model), one binary variable per model (`x_i = 1` means selected). Solve many QUBOs with annealing-based optimization (simulated annealing first, quantum annealer optional) and collect the solutions into an approximate **Pareto front**.

**Comparison.** Greedy forward selection, NSGA-II, and simple baselines, on benchmark datasets, under comparable evaluation budgets.

**Base paper.** QBoost (Neven et al.): ensemble selection as a QUBO with one scalarized objective. This project extends it to a multi-objective setting. A QBoost-style baseline is therefore included.

**Honest framing (keep in the final report).** Simulated annealing is *quantum-inspired*, not quantum. No quantum advantage is claimed. The project tests whether annealing-based selection is a competitive alternative.

---

## 2. Workflow (agreed 8 steps)

1. Train a pool of candidate models
2. Evaluate each on a validation set (accuracy, pairwise diversity)
3. Build the multi-objective QUBO/Ising model
4. Sweep weights / size constraints to get a set of QUBOs
5. Solve each with annealing (simulated first, quantum backend if available)
6. Collect solutions into a Pareto front
7. Build ensembles and test on held-out data
8. Compare with greedy selection and NSGA-II

---

## 3. Tech stack

- Python 3.10+
- `numpy`, `pandas`, `scipy`, `scikit-learn`, `matplotlib`, `pyyaml`, `tqdm`, `pytest`
- `dimod`, `dwave-samplers` (simulated annealing, `SimulatedAnnealingSampler`; older name: `dwave-neal`)
- `pymoo>=0.6` (NSGA-II and hypervolume). Check import paths against the installed version.
- Optional: `dwave-ocean-sdk` / `dwave-system` for a real quantum annealer (needs a Leap account and API token). Must be behind a flag and never required.

`requirements.txt` should pin versions after the first successful run.

---

## 4. Repository layout

```
aqo-ensemble/
  README.md
  requirements.txt
  configs/default.yaml
  src/
    data.py            # dataset loading + splits
    pool.py            # build and cache candidate models + predictions
    objectives.py      # accuracy / diversity / size, true and surrogate
    qubo.py            # QUBO construction, energy check, repair
    pareto.py          # non-dominated filter, hypervolume, knee point
    solvers/
      annealing.py     # simulated annealing (+ optional QPU)
      greedy.py        # forward selection
      nsga2.py         # pymoo NSGA-II wrapper
      baselines.py     # all-models, best-single, top-k, random, QBoost-style
      exact.py         # brute force for small N (validation of solvers)
    evaluate.py        # final metrics on val and test
    run_experiment.py  # CLI entry point
    plots.py
  tests/
  results/             # csv, json, figures (git-ignored except summary)
```

---

## 5. Data and protocol

- **Datasets (binary classification first):** `sklearn.datasets.load_breast_cancer`, plus 3 from OpenML via `fetch_openml` (suggested: `ionosphere`, `sonar`, `spambase`, `banknote-authentication`). Cache downloads locally. If a download fails, skip that dataset and log it.
- **Splits:** stratified 60% train / 20% validation / 20% test.
- **Rules:**
  - Train the pool on **train** only.
  - All selection (objectives, QUBO coefficients, Pareto fronts) uses **validation** only.
  - **Test** is touched only in the final evaluation step.
- **Seeds:** 10 repeats (seeds 0 to 9). Each seed gives a new split and a new pool. Every random call takes an explicit seed.
- **Scaling:** standardize features inside a `Pipeline` for scale-sensitive models (SVM, kNN, logistic regression, MLP).

---

## 6. Milestones

### M1. Data and candidate pool (`data.py`, `pool.py`)

Build a heterogeneous pool of **N = 30** (default; configurable) classifiers by sampling model types and hyperparameters with a seeded RNG:

- Decision trees (varied depth, trained on bootstrap samples)
- Logistic regression (varied C)
- SVM (linear and RBF; varied C, gamma)
- kNN (varied k)
- Gaussian naive Bayes
- Shallow gradient boosting
- Small MLP

Cache `P_train`, `P_val`, `P_test`: integer prediction matrices of shape `(n_samples, N)` (class labels). **Everything downstream uses these matrices only. Never retrain or re-predict inside solvers.**

**DoD:** `build_pool(dataset, seed, N)` returns the prediction matrices and labels; a test asserts shapes and that every model's validation accuracy is above chance.

### M2. Objectives (`objectives.py`)

All objectives are **minimized** and normalized to [0, 1].

Per-model and per-pair quantities (computed once on validation):

- `err[i]` = validation error of model i
- `dis[i,j]` = fraction of validation samples where models i and j predict differently
- `red[i,j]` = `1 - dis[i,j]` (pairwise redundancy; the diversity objective is to minimize this)

For a subset S with |S| = k:

| Objective | **True** (used for final evaluation) | **Surrogate** (used inside the QUBO) |
|---|---|---|
| f1 error | majority-vote ensemble error on validation | mean individual error: `(1/k) * sum_i err[i]` |
| f2 redundancy | mean pairwise `red[i,j]` over selected pairs | same, `(2 / (k(k-1))) * sum_{i<j} red[i,j]` |
| f3 size | `k / K_max` | same |

Majority vote: count votes per class per sample, argmax, ties broken by the lowest class index. Make it vectorized (use one-hot vote counts).

Implement `true_objectives(subset_mask, data)` and `surrogate_objectives(subset_mask, err, red)`.

**DoD:** unit tests on a toy 3-model example with hand-computed values.

### M3. QUBO construction (`qubo.py`)

For a fixed size `k` and weights `(w_acc, w_div)` with `w_acc + w_div = 1`:

```
E(x) = w_acc * (1/k) * sum_i err_i x_i
     + w_div * (2/(k(k-1))) * sum_{i<j} red_ij x_i x_j
     + lam * (sum_i x_i - k)^2
```

Expanding the penalty (using `x_i^2 = x_i`):

```
lam*(sum x - k)^2 = sum_i lam*(1-2k) x_i + sum_{i<j} 2*lam x_i x_j + lam*k^2
```

Reference implementation:

```python
def build_qubo(err, red, k, w_acc, w_div, lam):
    N = len(err)
    Q = {}
    for i in range(N):
        Q[(i, i)] = w_acc * err[i] / k + lam * (1 - 2 * k)
    c = 2 * w_div / (k * (k - 1))
    for i in range(N):
        for j in range(i + 1, N):
            Q[(i, j)] = c * red[i, j] + 2 * lam
    offset = lam * k * k
    return Q, offset   # dimod.BinaryQuadraticModel.from_qubo(Q, offset)
```

**Design decision (important).** Size is handled with a **fixed-cardinality constraint** `k`, swept over a grid. This is an epsilon-constraint on size. It is used because a "mean" objective is not quadratic unless `k` is fixed, and because a linear size term plus linear accuracy terms would make the trade-off trivial. The Pareto front is still 3-dimensional (error, redundancy, size).

**Penalty `lam`.** All objective terms lie in [0, 1], so start at `lam = 2`. Ablate `{0.5, 1, 2, 5, 10}`. Choose the smallest value giving at least 90% feasible reads (`sum x == k`). Always **repair** infeasible reads: drop the worst or add the best model greedily until `sum x == k`.

Also implement `qboost_qubo(...)`, the single-objective baseline. With `h_i(s)` in {-1, +1} and labels `y_s` in {-1, +1}:

```
sum_s ( (1/k) sum_i x_i h_i(s) - y_s )^2
  = (1/k^2) sum_{i,j} x_i x_j C_ij  -  (2/k) sum_i x_i b_i  + const
C_ij = sum_s h_i(s) h_j(s),  b_i = sum_s h_i(s) y_s
```

plus the same cardinality penalty. (Binary labels only.)

**DoD (tests):**
1. For 200 random `x` with `sum x == k`, QUBO energy equals `w_acc*f1_surrogate + w_div*f2_surrogate` (tolerance 1e-9).
2. For `sum x != k`, the penalty term matches `lam*(sum x - k)^2`.
3. For N = 12, the brute-force minimizer of the QUBO has `sum x == k`.

### M4. Solvers (`solvers/`)

All solvers return a list of **candidate subsets** (boolean masks). Scoring and Pareto filtering happen outside, in one common place (M5), so all methods are judged identically.

**4a. Annealing (`annealing.py`)**
- Grid: `t` in `linspace(0, 1, 11)` gives `(w_acc, w_div) = (t, 1-t)`; `k` in `{3, 5, 7, 9, 11, 13, 15}` (keep `k <= N`). That is 77 QUBOs.
- For each QUBO: `dimod.BinaryQuadraticModel.from_qubo(Q, offset)`, then `SimulatedAnnealingSampler().sample(bqm, num_reads=R, num_sweeps=S, seed=seed)`. Defaults: `S = 1000`, `R` chosen from the budget (see M6).
- Keep all feasible reads (after repair), de-duplicated.
- Optional flag `--use_qpu`: `EmbeddingComposite(DWaveSampler())`, with `N <= 25` and a tuned `chain_strength`. Record chain breaks and embedding size. If no token is configured, skip with a clear message. **Never fail the run.**

**4b. Greedy forward selection (`greedy.py`)** (Caruana et al., 2004)
- For each `t` in the same weight grid:
  1. Start with the empty ensemble.
  2. Repeat up to `K_max`: add the not-yet-selected model that minimizes `t*f1 + (1-t)*f2` of the new ensemble.
  3. Record the ensemble after **every step**. This gives candidates of every size.
- Run in both objective modes (see M6).

**4c. NSGA-II (`nsga2.py`)** (Deb et al., 2002) via pymoo:
- Chromosome: boolean vector of length N.
- Objectives: `[f1, f2, f3]` (mode-dependent).
- Empty subset: assign worst-case objectives `[1, 1, 1]`.
- `NSGA2(pop_size=100, sampling=BinaryRandomSampling(), crossover=TwoPointCrossover(), mutation=BitflipMutation(), eliminate_duplicates=True)`, terminated by `("n_eval", budget)`.
- Return all individuals ever evaluated (use the history or a callback), not only the final population.

**4d. Baselines (`baselines.py`)**
- Best single model
- All models (full-pool vote)
- Top-k by individual accuracy, for each k in the grid
- Random subsets of size k (budget-matched)
- QBoost-style single-objective QUBO solved with the same annealer

**4e. Exact (`exact.py`)**
- For small pools (`N <= 16`), enumerate all `2^N` subsets (or use `dimod.ExactSolver`), compute true objectives, and return the **exact Pareto front** plus exact QUBO minima. Used to measure the optimality gap of the annealer and to compute IGD for all methods.

**DoD:** each solver runs on one dataset and one seed within a few minutes and returns non-empty candidates; the exact solver agrees with the Pareto filter on a toy case.

### M5. Pareto and metrics (`pareto.py`, `evaluate.py`)

- `non_dominated(F)`: filter for minimization.
- `hypervolume(F, ref=[1,1,1])` via `pymoo.indicators.hv.HV`. Always use the same reference point for all methods.
- **Knee point:** among front members, pick the one closest (Euclidean) to the ideal point after min-max normalization over the union of all methods' fronts for that dataset and seed.
- For every method, take its candidates, compute **true** validation objectives, build its front, then evaluate the front members on **test** (error, size).

Metrics per (dataset, seed, method):

| Metric | Meaning |
|---|---|
| `hv_val` | hypervolume of the validation front (higher is better) |
| `test_err_knee` | test error of the knee-point ensemble |
| `test_err_by_k` | best test error among front members for each size k |
| `size_knee` | ensemble size of the knee point |
| `n_front` | number of points on the front |
| `runtime_s` | wall-clock time for the whole method |
| `n_evals` | number of candidate subsets scored |
| `feasible_rate` | (annealing only) fraction of feasible reads before repair |
| `igd` / `opt_gap` | (only for `N <= 16`) distance to the exact front / gap to the exact minimum |

**DoD:** tests for `non_dominated` on a hand-made point set, and for `hypervolume` against a known 2-point example.

### M6. Experiment runner (`run_experiment.py`)

`python -m src.run_experiment --config configs/default.yaml`

Config keys: datasets, seeds, N, K_max, k_grid, weight_steps, lam, num_sweeps, budget, objective_mode, use_qpu, output_dir.

**Budget matching.** Fix a budget `B = 10,000` candidate-subset evaluations per method per (dataset, seed):
- NSGA-II: `n_eval = B`
- Annealing: `R = B / 77` reads per QUBO
- Greedy: uses roughly `K_max * N * 11` evaluations (much smaller; report as is)
- Random: `B` random subsets

Report **both** `n_evals` and `runtime_s`. State in the report that the unit costs differ (annealing evaluates QUBO energy; NSGA-II and greedy evaluate objectives).

**Two objective modes** (config `objective_mode`):
- `surrogate`: all methods optimize the same surrogate objectives the QUBO uses. This is the like-for-like comparison.
- `true`: NSGA-II and greedy optimize the true ensemble validation error. This shows how much the QUBO surrogate costs.

Run both and report both. Final scoring always uses the true objectives.

Log everything to `results/<run_id>/` as `metrics.csv`, `fronts.json`, `config.yaml` and `env.txt` (library versions). Make runs resumable (skip finished dataset/seed/method combinations).

**DoD:** a full run on one dataset with 2 seeds completes and writes all files.

### M7. Analysis and plots (`plots.py`)

Produce (PNG and PDF):
1. Pareto front projections (error vs size, error vs redundancy) and a 3D scatter, per method, for one example dataset and seed.
2. Boxplots of `hv_val` per method, per dataset.
3. Test error vs ensemble size curves (mean over seeds) per method.
4. Runtime per method (bar chart, log scale).
5. Annealing feasibility rate and `hv_val` vs `lam`.
6. Optimality gap vs sweeps/reads for `N = 16` (exact comparison).
7. A summary table (`results/summary.md`): mean ± std of `hv_val`, `test_err_knee`, `size_knee`, `runtime_s` for each method.

**Statistics:** paired Wilcoxon signed-rank test (annealing vs each baseline) over seeds, per dataset, on `hv_val` and `test_err_knee`; report p-values. With only 10 seeds, say that the evidence is limited.

**DoD:** `python -m src.plots --run results/<run_id>` regenerates every figure and the summary table.

### M8. Optional extensions (only after M1 to M7 pass)

- Quantum annealer run (`--use_qpu`) on `N <= 25`; compare with simulated annealing.
- Full epsilon-constraint on diversity (add slack-variable penalties for `f2 <= delta`).
- Multi-class datasets (wine, digits); the QBoost-style baseline stays binary.
- Different diversity measures (double-fault, Q-statistic).
- Weighted voting after selection.

---

## 7. Testing checklist (`pytest`)

- [x] Objectives match hand-computed toy values
- [x] QUBO energy equals the objective formula for feasible `x`
- [x] Penalty term correct for infeasible `x`
- [x] Brute force on N = 12 agrees with the minimum energy found by annealing (at least 95% of QUBOs; 5,000 reads/QUBO acceptance budget)
- [x] `non_dominated` and `hypervolume` correct on toy data
- [x] Same seed gives identical results (determinism test)
- [x] No test-set data is read by selection before the final evaluation step (assert in code)

---

## 8. Agent rules

1. Work milestone by milestone; run tests before moving on.
2. Config-driven: no magic numbers in code.
3. Never tune anything on the test set.
4. Every random operation must take an explicit seed.
5. Log library versions and the config with every run.
6. Cache the prediction matrices; never retrain inside solvers.
7. If a dependency, dataset download, or the QPU is unavailable, skip with a clear log message and continue.
8. Keep the code readable: type hints, short docstrings, small functions.

---

## 9. Report guidance (for the human)

State clearly:
- Simulated annealing is quantum-inspired; there is no quantum-advantage claim.
- The QUBO uses *surrogate* objectives (mean individual error), while the final evaluation uses true ensemble objectives.
- Size is handled via a fixed-cardinality constraint, swept over `k`.
- Budgets are matched by candidates scored, but unit costs differ, so runtime is also reported.
- Results come from limited datasets and 10 seeds.

---

## 10. Key references

- Neven et al., *Training a Binary Classifier with the Quantum Adiabatic Algorithm* (2008, arXiv:0811.0416); *QBoost* (ACML 2012). Base paper.
- Certo, Vlasic & Beaulieu, *alphaQBoost* (arXiv:2210.07984)
- Zhou, Wu & Tang, *Ensembling neural networks: many could be better than all* (Artificial Intelligence, 2002)
- Caruana et al., *Ensemble selection from libraries of models* (ICML 2004)
- Deb et al., *A fast and elitist multiobjective genetic algorithm: NSGA-II* (IEEE TEVC, 2002)
- Ayodele et al., *Applying Ising Machines to Multi-objective QUBOs* (GECCO Companion 2023, arXiv:2305.11648)
- Kadowaki & Nishimori (1998); Farhi et al. (2000); Lucas, *Ising formulations of many NP problems* (2014)

Verify citation details before use in the report.
