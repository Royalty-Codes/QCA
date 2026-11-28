# Ensemble selection experiment summary

Run: `smoke`. Completed datasets: breast_cancer.

Simulated annealing is quantum-inspired, not quantum. No quantum advantage is claimed. These experiments test whether annealing-based selection is competitive.

The QUBO optimizes surrogate mean individual error and pairwise redundancy. Size is controlled by a sweep of fixed-cardinality constraints. Greedy and NSGA-II run in the stated surrogate or true-error mode; final scoring always uses true ensemble validation objectives. Singleton redundancy is zero; empty subsets have objectives [1, 1, 1]. Vote ties choose the lowest class index.

Validation fronts select ensembles and knee points before test access. Knee normalization uses the union of all methods' validation fronts for each dataset/seed/mode. Hypervolume always uses [1, 1, 1]. The test-error-by-size curves show descriptive minima among those validation-front members; test data never select the knee or tune a parameter.

Candidate budgets include all annealing reads, including penalty calibration. Calibration selects the smallest tested λ with at least the configured target feasibility; every infeasible read is repaired. Pilot candidates are retained. QUBO energy reads, objective-vector evaluations, and random draws have different unit costs, so n_evals and wall-clock runtime are both reported. Greedy reports its actual evaluation count; exact enumeration is an exhaustive reference, outside the matched budget. Runtime includes common scoring and, for small pools, QUBO reference diagnostics. Shared data loading and pool training are excluded. Study reference construction is separate from sampling runtime.

These results cover limited datasets and repeats. Even the planned 10 seeds provide limited statistical evidence. Wilcoxon p-values below are paired over matching seeds, two-sided, exploratory, and unadjusted for multiple comparisons. Fewer than two pairs are reported as unavailable.

## breast_cancer · surrogate

Values are mean ± sample standard deviation over seeds.

| Method | Seeds | hv_val ↑ | test_err_knee ↓ | size_knee | runtime_s |
| --- | ---: | ---: | ---: | ---: | ---: |
| annealing | 2 | 0.0476 ± 0.0061 | 0.0351 ± 0.0000 | 3.0000 ± 0.0000 | 0.4281 ± 0.4943 |
| greedy | 2 | 0.9086 ± 0.0000 | 0.0219 ± 0.0062 | 1.0000 ± 0.0000 | 0.0032 ± 0.0001 |
| nsga2 | 2 | 0.9086 ± 0.0000 | 0.0219 ± 0.0062 | 1.0000 ± 0.0000 | 0.1095 ± 0.1243 |
| best_single | 2 | 0.9086 ± 0.0000 | 0.0219 ± 0.0062 | 1.0000 ± 0.0000 | 0.0003 ± 0.0000 |
| all_models | 2 | 0.0000 ± 0.0000 | 0.0263 ± 0.0000 | 12.0000 ± 0.0000 | 0.0003 ± 0.0000 |
| top_k | 2 | 0.0124 ± 0.0052 | 0.0219 ± 0.0062 | 3.0000 ± 0.0000 | 0.0004 ± 0.0000 |
| random | 2 | 0.0455 ± 0.0090 | 0.0351 ± 0.0000 | 3.0000 ± 0.0000 | 0.0072 ± 0.0005 |
| qboost | 2 | 0.0476 ± 0.0061 | 0.0351 ± 0.0000 | 3.0000 ± 0.0000 | 0.0150 ± 0.0013 |
| exact | 2 | 0.9086 ± 0.0000 | 0.0219 ± 0.0062 | 1.0000 ± 0.0000 | 0.0322 ± 0.0002 |

## breast_cancer · true

Values are mean ± sample standard deviation over seeds.

| Method | Seeds | hv_val ↑ | test_err_knee ↓ | size_knee | runtime_s |
| --- | ---: | ---: | ---: | ---: | ---: |
| annealing | 2 | 0.0476 ± 0.0061 | 0.0351 ± 0.0000 | 3.0000 ± 0.0000 | 0.0696 ± 0.0039 |
| greedy | 2 | 0.9086 ± 0.0000 | 0.0219 ± 0.0062 | 1.0000 ± 0.0000 | 0.0046 ± 0.0004 |
| nsga2 | 2 | 0.9086 ± 0.0000 | 0.0219 ± 0.0062 | 1.0000 ± 0.0000 | 0.0478 ± 0.0341 |
| best_single | 2 | 0.9086 ± 0.0000 | 0.0219 ± 0.0062 | 1.0000 ± 0.0000 | 0.0003 ± 0.0001 |
| all_models | 2 | 0.0000 ± 0.0000 | 0.0263 ± 0.0000 | 12.0000 ± 0.0000 | 0.0004 ± 0.0000 |
| top_k | 2 | 0.0124 ± 0.0052 | 0.0219 ± 0.0062 | 3.0000 ± 0.0000 | 0.0004 ± 0.0000 |
| random | 2 | 0.0455 ± 0.0090 | 0.0351 ± 0.0000 | 3.0000 ± 0.0000 | 0.0069 ± 0.0005 |
| qboost | 2 | 0.0476 ± 0.0061 | 0.0351 ± 0.0000 | 3.0000 ± 0.0000 | 0.0155 ± 0.0022 |
| exact | 2 | 0.9086 ± 0.0000 | 0.0219 ± 0.0062 | 1.0000 ± 0.0000 | 0.0333 ± 0.0034 |

## Paired Wilcoxon tests

| Dataset | Mode | Comparison | Metric | Pairs | p-value |
| --- | --- | --- | --- | ---: | ---: |
| breast_cancer | surrogate | annealing vs greedy | hv_val | 2 | 0.5 |
| breast_cancer | surrogate | annealing vs greedy | test_err_knee | 2 | 0.5 |
| breast_cancer | surrogate | annealing vs nsga2 | hv_val | 2 | 0.5 |
| breast_cancer | surrogate | annealing vs nsga2 | test_err_knee | 2 | 0.5 |
| breast_cancer | surrogate | annealing vs best_single | hv_val | 2 | 0.5 |
| breast_cancer | surrogate | annealing vs best_single | test_err_knee | 2 | 0.5 |
| breast_cancer | surrogate | annealing vs all_models | hv_val | 2 | 0.5 |
| breast_cancer | surrogate | annealing vs all_models | test_err_knee | 2 | 0.5 |
| breast_cancer | surrogate | annealing vs top_k | hv_val | 2 | 0.5 |
| breast_cancer | surrogate | annealing vs top_k | test_err_knee | 2 | 0.5 |
| breast_cancer | surrogate | annealing vs random | hv_val | 2 | 0.5 |
| breast_cancer | surrogate | annealing vs random | test_err_knee | 2 | 1 |
| breast_cancer | surrogate | annealing vs qboost | hv_val | 2 | 1 |
| breast_cancer | surrogate | annealing vs qboost | test_err_knee | 2 | 1 |
| breast_cancer | surrogate | annealing vs exact | hv_val | 2 | 0.5 |
| breast_cancer | surrogate | annealing vs exact | test_err_knee | 2 | 0.5 |
| breast_cancer | true | annealing vs greedy | hv_val | 2 | 0.5 |
| breast_cancer | true | annealing vs greedy | test_err_knee | 2 | 0.5 |
| breast_cancer | true | annealing vs nsga2 | hv_val | 2 | 0.5 |
| breast_cancer | true | annealing vs nsga2 | test_err_knee | 2 | 0.5 |
| breast_cancer | true | annealing vs best_single | hv_val | 2 | 0.5 |
| breast_cancer | true | annealing vs best_single | test_err_knee | 2 | 0.5 |
| breast_cancer | true | annealing vs all_models | hv_val | 2 | 0.5 |
| breast_cancer | true | annealing vs all_models | test_err_knee | 2 | 0.5 |
| breast_cancer | true | annealing vs top_k | hv_val | 2 | 0.5 |
| breast_cancer | true | annealing vs top_k | test_err_knee | 2 | 0.5 |
| breast_cancer | true | annealing vs random | hv_val | 2 | 0.5 |
| breast_cancer | true | annealing vs random | test_err_knee | 2 | 1 |
| breast_cancer | true | annealing vs qboost | hv_val | 2 | 1 |
| breast_cancer | true | annealing vs qboost | test_err_knee | 2 | 1 |
| breast_cancer | true | annealing vs exact | hv_val | 2 | 0.5 |
| breast_cancer | true | annealing vs exact | test_err_knee | 2 | 0.5 |

Figures are available in `figures/` as PNG and PDF. See `skipped.json` and `run.log` for unavailable datasets or backends.
