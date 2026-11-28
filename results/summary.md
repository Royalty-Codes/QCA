# Ensemble selection experiment summary

Run: `full-kmin3`. Completed datasets: breast_cancer, ionosphere, sonar, spambase.

Simulated annealing is quantum-inspired. These experiments test whether annealing-based selection is competitive.

The QUBO optimizes surrogate mean individual error and pairwise redundancy. Size is controlled by a sweep of fixed-cardinality constraints. Greedy and NSGA-II run in the stated surrogate or true-error mode; final scoring always uses true ensemble validation objectives. Competitive subsets must meet the configured minimum size. Best single and all models are reference rows excluded from front comparisons and paired tests. Vote ties choose the lowest class index.

Validation fronts select ensembles and knee points before test access. Knee normalization uses the union of competitive validation fronts for each dataset/seed/mode. Hypervolume always uses [1, 1, 1]. The test-error-by-size curves show descriptive minima among those validation-front members; test data never select the knee or tune a parameter.

Candidate budgets include all annealing reads, including penalty calibration. Calibration selects the smallest tested λ with at least the configured target feasibility; every infeasible read is repaired. Pilot candidates are retained. QUBO energy reads, objective-vector evaluations, and random draws have different unit costs, so n_evals and wall-clock runtime are both reported. Greedy reports its actual evaluation count; exact enumeration is an exhaustive reference, outside the matched budget. Runtime includes common scoring and, for small pools, QUBO reference diagnostics. Shared data loading and pool training are excluded. Study reference construction is separate from sampling runtime.

These results apply to the datasets and seeds listed below. Ten seeds provide limited statistical evidence. Wilcoxon p-values below are paired over matching seeds, two-sided, exploratory, and unadjusted for multiple comparisons. Fewer than two pairs are reported as unavailable.

Benchmark wall time was 434.4 s.

A single Breast Cancer seed took 46.16 s in both modes under the default solver settings. Multiplying by 40 dataset-seed pairs gave a serial estimate of 30 min 46 s before reporting and the N=16 study.

The full run used up to eight concurrent workers with one BLAS thread each. Methods with identical inputs in the two objective modes reused their deterministic candidates and recorded solver time. Greedy and NSGA-II ran separately in each mode. Method timings reflect concurrent execution. The wall time adds the 412.5 s benchmark phase and the resumed study and reporting phase. The latter restarted in a fresh process and reused all completed dataset-seed checkpoints.

All four datasets completed. Scikit-learn reported 26 MLP convergence warnings on Ionosphere, eight on Sonar, and 22 on Spambase. These fits reached the configured 600-iteration limit and remained in their seeded pools. Spambase used scikit-learn's alternate ARFF parser after the default parser failed during preflight. The alternate parser loaded the original OpenML dataset.

## breast_cancer · surrogate

Seeds: 0, 1, 2, 3, 4, 5, 6, 7, 8, 9. Values are mean ± sample standard deviation.

| Method | Seeds | hv_val ↑ | test_err_knee ↓ | size_knee | runtime_s |
| --- | ---: | ---: | ---: | ---: | ---: |
| annealing | 10 | 0.0971 ± 0.0132 | 0.0307 ± 0.0145 | 3.0000 ± 0.0000 | 30.2819 ± 1.9189 |
| greedy | 10 | 0.0876 ± 0.0112 | 0.0281 ± 0.0154 | 3.4000 ± 0.6992 | 0.1659 ± 0.0414 |
| nsga2 | 10 | 0.0983 ± 0.0120 | 0.0316 ± 0.0181 | 3.2000 ± 0.4216 | 3.0688 ± 0.5671 |
| best_single | 10 | n/a (reference) | 0.0228 ± 0.0111 | 1.0000 ± 0.0000 | 0.0004 ± 0.0000 |
| all_models | 10 | n/a (reference) | 0.0228 ± 0.0061 | 30.0000 ± 0.0000 | 0.0005 ± 0.0000 |
| top_k | 10 | 0.0192 ± 0.0075 | 0.0219 ± 0.0095 | 5.0000 ± 2.1082 | 0.0051 ± 0.0045 |
| random | 10 | 0.0961 ± 0.0139 | 0.0325 ± 0.0160 | 3.0000 ± 0.0000 | 1.3519 ± 0.3933 |
| qboost | 10 | 0.0860 ± 0.0082 | 0.0298 ± 0.0150 | 3.0000 ± 0.0000 | 24.3851 ± 1.1141 |

## breast_cancer · true

Seeds: 0, 1, 2, 3, 4, 5, 6, 7, 8, 9. Values are mean ± sample standard deviation.

| Method | Seeds | hv_val ↑ | test_err_knee ↓ | size_knee | runtime_s |
| --- | ---: | ---: | ---: | ---: | ---: |
| annealing | 10 | 0.0971 ± 0.0132 | 0.0307 ± 0.0145 | 3.0000 ± 0.0000 | 30.4207 ± 1.9509 |
| greedy | 10 | 0.0876 ± 0.0112 | 0.0289 ± 0.0160 | 3.5000 ± 0.7071 | 0.2627 ± 0.0575 |
| nsga2 | 10 | 0.0983 ± 0.0120 | 0.0316 ± 0.0181 | 3.2000 ± 0.4216 | 3.0567 ± 0.5560 |
| best_single | 10 | n/a (reference) | 0.0228 ± 0.0111 | 1.0000 ± 0.0000 | 0.0004 ± 0.0001 |
| all_models | 10 | n/a (reference) | 0.0228 ± 0.0061 | 30.0000 ± 0.0000 | 0.0005 ± 0.0001 |
| top_k | 10 | 0.0192 ± 0.0075 | 0.0219 ± 0.0095 | 5.0000 ± 2.1082 | 0.0031 ± 0.0012 |
| random | 10 | 0.0961 ± 0.0139 | 0.0325 ± 0.0160 | 3.0000 ± 0.0000 | 1.3503 ± 0.2123 |
| qboost | 10 | 0.0860 ± 0.0082 | 0.0298 ± 0.0150 | 3.0000 ± 0.0000 | 24.6117 ± 1.1432 |

## ionosphere · surrogate

Seeds: 0, 1, 2, 3, 4, 5, 6, 7, 8, 9. Values are mean ± sample standard deviation.

| Method | Seeds | hv_val ↑ | test_err_knee ↓ | size_knee | runtime_s |
| --- | ---: | ---: | ---: | ---: | ---: |
| annealing | 10 | 0.1920 ± 0.0158 | 0.0789 ± 0.0320 | 3.4000 ± 0.8433 | 26.9993 ± 0.4318 |
| greedy | 10 | 0.1761 ± 0.0153 | 0.0746 ± 0.0240 | 4.1000 ± 0.5676 | 0.1133 ± 0.0278 |
| nsga2 | 10 | 0.1938 ± 0.0176 | 0.0789 ± 0.0190 | 4.2000 ± 0.6325 | 2.2004 ± 0.2486 |
| best_single | 10 | n/a (reference) | 0.0648 ± 0.0405 | 1.0000 ± 0.0000 | 0.0004 ± 0.0000 |
| all_models | 10 | n/a (reference) | 0.0761 ± 0.0388 | 30.0000 ± 0.0000 | 0.0004 ± 0.0002 |
| top_k | 10 | 0.0593 ± 0.0146 | 0.0592 ± 0.0350 | 5.2000 ± 1.9889 | 0.0033 ± 0.0024 |
| random | 10 | 0.1893 ± 0.0152 | 0.0873 ± 0.0288 | 3.0000 ± 0.0000 | 1.1462 ± 0.2389 |
| qboost | 10 | 0.1614 ± 0.0155 | 0.0817 ± 0.0374 | 3.2000 ± 0.6325 | 22.6513 ± 0.8351 |

## ionosphere · true

Seeds: 0, 1, 2, 3, 4, 5, 6, 7, 8, 9. Values are mean ± sample standard deviation.

| Method | Seeds | hv_val ↑ | test_err_knee ↓ | size_knee | runtime_s |
| --- | ---: | ---: | ---: | ---: | ---: |
| annealing | 10 | 0.1920 ± 0.0158 | 0.0789 ± 0.0320 | 3.4000 ± 0.8433 | 27.0353 ± 0.4733 |
| greedy | 10 | 0.1764 ± 0.0152 | 0.0746 ± 0.0332 | 4.2000 ± 0.7888 | 0.2200 ± 0.0409 |
| nsga2 | 10 | 0.1946 ± 0.0160 | 0.0803 ± 0.0188 | 4.2000 ± 0.6325 | 2.3979 ± 0.1912 |
| best_single | 10 | n/a (reference) | 0.0648 ± 0.0405 | 1.0000 ± 0.0000 | 0.0004 ± 0.0001 |
| all_models | 10 | n/a (reference) | 0.0761 ± 0.0388 | 30.0000 ± 0.0000 | 0.0004 ± 0.0000 |
| top_k | 10 | 0.0593 ± 0.0146 | 0.0592 ± 0.0350 | 5.2000 ± 1.9889 | 0.0030 ± 0.0007 |
| random | 10 | 0.1893 ± 0.0152 | 0.0873 ± 0.0288 | 3.0000 ± 0.0000 | 1.1691 ± 0.2104 |
| qboost | 10 | 0.1614 ± 0.0155 | 0.0817 ± 0.0374 | 3.2000 ± 0.6325 | 22.7860 ± 0.8925 |

## sonar · surrogate

Seeds: 0, 1, 2, 3, 4, 5, 6, 7, 8, 9. Values are mean ± sample standard deviation.

| Method | Seeds | hv_val ↑ | test_err_knee ↓ | size_knee | runtime_s |
| --- | ---: | ---: | ---: | ---: | ---: |
| annealing | 10 | 0.3166 ± 0.0240 | 0.2071 ± 0.0762 | 3.4000 ± 0.8433 | 27.1707 ± 0.3589 |
| greedy | 10 | 0.2872 ± 0.0260 | 0.2000 ± 0.0703 | 4.3000 ± 0.9487 | 0.1169 ± 0.0304 |
| nsga2 | 10 | 0.3181 ± 0.0273 | 0.1762 ± 0.0575 | 3.7000 ± 0.8233 | 2.2017 ± 0.2680 |
| best_single | 10 | n/a (reference) | 0.2024 ± 0.0819 | 1.0000 ± 0.0000 | 0.0004 ± 0.0000 |
| all_models | 10 | n/a (reference) | 0.2024 ± 0.0517 | 30.0000 ± 0.0000 | 0.0004 ± 0.0001 |
| top_k | 10 | 0.1100 ± 0.0194 | 0.1833 ± 0.0605 | 4.8000 ± 1.9889 | 0.0029 ± 0.0018 |
| random | 10 | 0.3147 ± 0.0251 | 0.2357 ± 0.0843 | 3.0000 ± 0.0000 | 1.1412 ± 0.1760 |
| qboost | 10 | 0.2576 ± 0.0335 | 0.2190 ± 0.0653 | 3.8000 ± 1.0328 | 23.4547 ± 0.4665 |

## sonar · true

Seeds: 0, 1, 2, 3, 4, 5, 6, 7, 8, 9. Values are mean ± sample standard deviation.

| Method | Seeds | hv_val ↑ | test_err_knee ↓ | size_knee | runtime_s |
| --- | ---: | ---: | ---: | ---: | ---: |
| annealing | 10 | 0.3166 ± 0.0240 | 0.2071 ± 0.0762 | 3.4000 ± 0.8433 | 27.3019 ± 0.4393 |
| greedy | 10 | 0.2918 ± 0.0262 | 0.2024 ± 0.0617 | 4.1000 ± 0.9944 | 0.1887 ± 0.0681 |
| nsga2 | 10 | 0.3195 ± 0.0264 | 0.2000 ± 0.0563 | 3.9000 ± 0.8756 | 2.4226 ± 0.3538 |
| best_single | 10 | n/a (reference) | 0.2024 ± 0.0819 | 1.0000 ± 0.0000 | 0.0004 ± 0.0000 |
| all_models | 10 | n/a (reference) | 0.2024 ± 0.0517 | 30.0000 ± 0.0000 | 0.0004 ± 0.0001 |
| top_k | 10 | 0.1100 ± 0.0194 | 0.1833 ± 0.0605 | 4.8000 ± 1.9889 | 0.0025 ± 0.0010 |
| random | 10 | 0.3147 ± 0.0251 | 0.2357 ± 0.0843 | 3.0000 ± 0.0000 | 1.2049 ± 0.1446 |
| qboost | 10 | 0.2576 ± 0.0335 | 0.2190 ± 0.0653 | 3.8000 ± 1.0328 | 23.5430 ± 0.4189 |

## spambase · surrogate

Seeds: 0, 1, 2, 3, 4, 5, 6, 7, 8, 9. Values are mean ± sample standard deviation.

| Method | Seeds | hv_val ↑ | test_err_knee ↓ | size_knee | runtime_s |
| --- | ---: | ---: | ---: | ---: | ---: |
| annealing | 10 | 0.1740 ± 0.0114 | 0.0622 ± 0.0052 | 3.0000 ± 0.0000 | 27.0868 ± 1.8903 |
| greedy | 10 | 0.1621 ± 0.0155 | 0.0620 ± 0.0071 | 3.0000 ± 0.0000 | 0.3242 ± 0.0628 |
| nsga2 | 10 | 0.1743 ± 0.0119 | 0.0620 ± 0.0057 | 3.0000 ± 0.0000 | 2.5983 ± 0.4960 |
| best_single | 10 | n/a (reference) | 0.0613 ± 0.0067 | 1.0000 ± 0.0000 | 0.0010 ± 0.0002 |
| all_models | 10 | n/a (reference) | 0.0588 ± 0.0074 | 30.0000 ± 0.0000 | 0.0022 ± 0.0005 |
| top_k | 10 | 0.0436 ± 0.0033 | 0.0557 ± 0.0066 | 4.8000 ± 1.4757 | 0.0105 ± 0.0052 |
| random | 10 | 0.1723 ± 0.0114 | 0.0622 ± 0.0053 | 3.0000 ± 0.0000 | 1.6524 ± 0.4127 |
| qboost | 10 | 0.1511 ± 0.0112 | 0.0613 ± 0.0061 | 3.0000 ± 0.0000 | 20.8061 ± 2.8925 |

## spambase · true

Seeds: 0, 1, 2, 3, 4, 5, 6, 7, 8, 9. Values are mean ± sample standard deviation.

| Method | Seeds | hv_val ↑ | test_err_knee ↓ | size_knee | runtime_s |
| --- | ---: | ---: | ---: | ---: | ---: |
| annealing | 10 | 0.1740 ± 0.0114 | 0.0622 ± 0.0052 | 3.0000 ± 0.0000 | 27.0533 ± 1.8692 |
| greedy | 10 | 0.1624 ± 0.0155 | 0.0630 ± 0.0073 | 3.2000 ± 0.4216 | 0.6955 ± 0.1438 |
| nsga2 | 10 | 0.1749 ± 0.0120 | 0.0624 ± 0.0056 | 3.0000 ± 0.0000 | 3.2872 ± 0.7632 |
| best_single | 10 | n/a (reference) | 0.0613 ± 0.0067 | 1.0000 ± 0.0000 | 0.0010 ± 0.0002 |
| all_models | 10 | n/a (reference) | 0.0588 ± 0.0074 | 30.0000 ± 0.0000 | 0.0023 ± 0.0007 |
| top_k | 10 | 0.0436 ± 0.0033 | 0.0557 ± 0.0066 | 4.8000 ± 1.4757 | 0.0090 ± 0.0031 |
| random | 10 | 0.1723 ± 0.0114 | 0.0622 ± 0.0053 | 3.0000 ± 0.0000 | 1.6145 ± 0.3979 |
| qboost | 10 | 0.1511 ± 0.0112 | 0.0613 ± 0.0061 | 3.0000 ± 0.0000 | 20.8166 ± 2.9048 |

## Paired Wilcoxon tests

| Dataset | Mode | Comparison | Metric | Pairs | p-value |
| --- | --- | --- | --- | ---: | ---: |
| breast_cancer | surrogate | annealing vs greedy | hv_val | 10 | 0.003906 |
| breast_cancer | surrogate | annealing vs greedy | test_err_knee | 10 | 0.75 |
| breast_cancer | surrogate | annealing vs nsga2 | hv_val | 10 | 0.001953 |
| breast_cancer | surrogate | annealing vs nsga2 | test_err_knee | 10 | 0.75 |
| breast_cancer | surrogate | annealing vs top_k | hv_val | 10 | 0.001953 |
| breast_cancer | surrogate | annealing vs top_k | test_err_knee | 10 | 0.125 |
| breast_cancer | surrogate | annealing vs random | hv_val | 10 | 0.4961 |
| breast_cancer | surrogate | annealing vs random | test_err_knee | 10 | 0.8125 |
| breast_cancer | surrogate | annealing vs qboost | hv_val | 10 | 0.003906 |
| breast_cancer | surrogate | annealing vs qboost | test_err_knee | 10 | 1 |
| breast_cancer | true | annealing vs greedy | hv_val | 10 | 0.003906 |
| breast_cancer | true | annealing vs greedy | test_err_knee | 10 | 1 |
| breast_cancer | true | annealing vs nsga2 | hv_val | 10 | 0.001953 |
| breast_cancer | true | annealing vs nsga2 | test_err_knee | 10 | 0.75 |
| breast_cancer | true | annealing vs top_k | hv_val | 10 | 0.001953 |
| breast_cancer | true | annealing vs top_k | test_err_knee | 10 | 0.125 |
| breast_cancer | true | annealing vs random | hv_val | 10 | 0.4961 |
| breast_cancer | true | annealing vs random | test_err_knee | 10 | 0.8125 |
| breast_cancer | true | annealing vs qboost | hv_val | 10 | 0.003906 |
| breast_cancer | true | annealing vs qboost | test_err_knee | 10 | 1 |
| ionosphere | surrogate | annealing vs greedy | hv_val | 10 | 0.009766 |
| ionosphere | surrogate | annealing vs greedy | test_err_knee | 10 | 1 |
| ionosphere | surrogate | annealing vs nsga2 | hv_val | 10 | 0.06445 |
| ionosphere | surrogate | annealing vs nsga2 | test_err_knee | 10 | 0.8438 |
| ionosphere | surrogate | annealing vs top_k | hv_val | 10 | 0.001953 |
| ionosphere | surrogate | annealing vs top_k | test_err_knee | 10 | 0.2422 |
| ionosphere | surrogate | annealing vs random | hv_val | 10 | 0.02734 |
| ionosphere | surrogate | annealing vs random | test_err_knee | 10 | 0.5 |
| ionosphere | surrogate | annealing vs qboost | hv_val | 10 | 0.001953 |
| ionosphere | surrogate | annealing vs qboost | test_err_knee | 10 | 0.7188 |
| ionosphere | true | annealing vs greedy | hv_val | 10 | 0.009766 |
| ionosphere | true | annealing vs greedy | test_err_knee | 10 | 1 |
| ionosphere | true | annealing vs nsga2 | hv_val | 10 | 0.001953 |
| ionosphere | true | annealing vs nsga2 | test_err_knee | 10 | 0.625 |
| ionosphere | true | annealing vs top_k | hv_val | 10 | 0.001953 |
| ionosphere | true | annealing vs top_k | test_err_knee | 10 | 0.2422 |
| ionosphere | true | annealing vs random | hv_val | 10 | 0.02734 |
| ionosphere | true | annealing vs random | test_err_knee | 10 | 0.5 |
| ionosphere | true | annealing vs qboost | hv_val | 10 | 0.001953 |
| ionosphere | true | annealing vs qboost | test_err_knee | 10 | 0.7188 |
| sonar | surrogate | annealing vs greedy | hv_val | 10 | 0.001953 |
| sonar | surrogate | annealing vs greedy | test_err_knee | 10 | 0.6719 |
| sonar | surrogate | annealing vs nsga2 | hv_val | 10 | 0.2754 |
| sonar | surrogate | annealing vs nsga2 | test_err_knee | 10 | 0.3125 |
| sonar | surrogate | annealing vs top_k | hv_val | 10 | 0.001953 |
| sonar | surrogate | annealing vs top_k | test_err_knee | 10 | 0.2129 |
| sonar | surrogate | annealing vs random | hv_val | 10 | 0.2324 |
| sonar | surrogate | annealing vs random | test_err_knee | 10 | 0.0625 |
| sonar | surrogate | annealing vs qboost | hv_val | 10 | 0.001953 |
| sonar | surrogate | annealing vs qboost | test_err_knee | 10 | 0.7031 |
| sonar | true | annealing vs greedy | hv_val | 10 | 0.001953 |
| sonar | true | annealing vs greedy | test_err_knee | 10 | 0.875 |
| sonar | true | annealing vs nsga2 | hv_val | 10 | 0.03711 |
| sonar | true | annealing vs nsga2 | test_err_knee | 10 | 0.875 |
| sonar | true | annealing vs top_k | hv_val | 10 | 0.001953 |
| sonar | true | annealing vs top_k | test_err_knee | 10 | 0.2129 |
| sonar | true | annealing vs random | hv_val | 10 | 0.2324 |
| sonar | true | annealing vs random | test_err_knee | 10 | 0.0625 |
| sonar | true | annealing vs qboost | hv_val | 10 | 0.001953 |
| sonar | true | annealing vs qboost | test_err_knee | 10 | 0.7031 |
| spambase | surrogate | annealing vs greedy | hv_val | 10 | 0.001953 |
| spambase | surrogate | annealing vs greedy | test_err_knee | 10 | 1 |
| spambase | surrogate | annealing vs nsga2 | hv_val | 10 | 0.4922 |
| spambase | surrogate | annealing vs nsga2 | test_err_knee | 10 | 1 |
| spambase | surrogate | annealing vs top_k | hv_val | 10 | 0.001953 |
| spambase | surrogate | annealing vs top_k | test_err_knee | 10 | 0.02734 |
| spambase | surrogate | annealing vs random | hv_val | 10 | 0.02734 |
| spambase | surrogate | annealing vs random | test_err_knee | 10 | 1 |
| spambase | surrogate | annealing vs qboost | hv_val | 10 | 0.001953 |
| spambase | surrogate | annealing vs qboost | test_err_knee | 10 | 0.4805 |
| spambase | true | annealing vs greedy | hv_val | 10 | 0.001953 |
| spambase | true | annealing vs greedy | test_err_knee | 10 | 0.5312 |
| spambase | true | annealing vs nsga2 | hv_val | 10 | 0.003906 |
| spambase | true | annealing vs nsga2 | test_err_knee | 10 | 0.75 |
| spambase | true | annealing vs top_k | hv_val | 10 | 0.001953 |
| spambase | true | annealing vs top_k | test_err_knee | 10 | 0.02734 |
| spambase | true | annealing vs random | hv_val | 10 | 0.02734 |
| spambase | true | annealing vs random | test_err_knee | 10 | 1 |
| spambase | true | annealing vs qboost | hv_val | 10 | 0.001953 |
| spambase | true | annealing vs qboost | test_err_knee | 10 | 0.4805 |

Figures are available in `figures/` as PNG and PDF. See `skipped.json` and `run.log` for unavailable datasets or backends.

<!-- Round 2 additive results -->

# Round 2 addendum

## Findings

- NSGA-II receives the selected objective function. A regression test checks that the same initial chromosomes get different accuracy scores in the two modes. In the saved Breast Cancer run, mean hypervolume was 0.098271246 for surrogate and 0.098293150 for true. Knee test error and size matched seed by seed.
- The normalized QBoost accuracy variant had higher mean validation hypervolume than primary annealing on 1 of 4 datasets. The variant is a separate method. Across 40 primary replays, the largest absolute hypervolume difference from the saved benchmark was 0.
- Scaling comparison leaders by mean validation hypervolume across dataset and pool size were nsga2 (5), annealing (1). Equal-time leaders by dataset were nsga2 (3), random (1).
- Primary annealing recovered 30% to 71% of the exact objective vectors across the four small-pool cases. Hypervolume, IGD, and exact coverage measure different properties of the front.
- At the highest effort, mean energy gaps remained between 0.00198 and 0.004538 across study cases. The N=16 references are exact for the stated QUBOs. The N=30 references are finite runs on six QUBOs. The study shows residual gaps and provides no convergence certificate. The findings cover the listed datasets, seeds, and budgets. The experiments do not establish a quantum speedup.

## Study protocol

The objective for the QBoost variant is mean squared signed-vote loss divided by 4, so both accuracy and redundancy have feasible ranges within [0, 1]. The variant shares the primary grid, penalty calibration rule, read count, and sweep budget. All fronts are rescored with true validation objectives. Round 2 selection, tuning, and reporting use validation predictions only.

The additional hypervolume uses size divided by max(k_grid), which is 15, and the same [1, 1, 1] reference. Larger subsets contribute zero to this column. The original hv_val uses K_max=N. IGD and coverage use a fully enumerated validation front with k ≥ 3 at N=16 and N=20, seed 0 on Breast Cancer and Spambase. Coverage counts distinct objective vectors matched within 1e-10. Best single and all models remain reference rows with unavailable competitive metrics.

Scaling uses seeds 0–4 and 10k, 20k, and 40k evaluations for N=30, 60, and 100. One budget unit is an annealer read at 1,000 sweeps, an NSGA-II objective evaluation, or a random subset draw, depending on the method. NSGA-II optimizes the surrogate and uses a size constraint of 15. Random and annealing use the odd cardinality grid from 3 to 15. For equal time, the freshly measured primary annealing search time sets the deadline, including penalty calibration. NSGA-II checks its clock each generation and random checks its clock each batch (128 draws, scored on validation). The largest actual difference from target was 1.007 s. Timings are search times under shared-worker load.

The effort study uses seed 0, fixed λ=2, and a 77-QUBO grid. Budgets were 770, 2,310, and 4,620 reads at 100, 1,000, and 5,000 sweeps respectively. At N=30, six fixed cells used 300 reads × 10,000 sweeps each for the long-run reference. Signed gaps show when a trial beats that finite reference.

QPU: No local D-Wave credentials or configuration found.

## QBoost variant, N=30

| dataset | method | hv_val (mean ± SD) | hv_val_kgrid (mean ± SD) | runtime_s (mean ± SD) |
| --- | --- | --- | --- | --- |
| breast_cancer | annealing | 0.0971137 ± 0.01319 | 0.086323 ± 0.01172 | 19.3182 ± 0.3752 |
| breast_cancer | annealing_qboost_div | 0.0941288 ± 0.01401 | 0.0836695 ± 0.01245 | 20.5007 ± 1.559 |
| ionosphere | annealing | 0.192005 ± 0.01581 | 0.170639 ± 0.01408 | 18.894 ± 0.2871 |
| ionosphere | annealing_qboost_div | 0.191372 ± 0.01745 | 0.170073 ± 0.01555 | 20.5737 ± 2.575 |
| sonar | annealing | 0.316562 ± 0.024 | 0.28121 ± 0.02129 | 18.8965 ± 0.295 |
| sonar | annealing_qboost_div | 0.316365 ± 0.02666 | 0.281054 ± 0.02369 | 19.2223 ± 0.2348 |
| spambase | annealing | 0.173957 ± 0.01141 | 0.154603 ± 0.01014 | 18.7543 ± 0.7698 |
| spambase | annealing_qboost_div | 0.174339 ± 0.01177 | 0.154945 ± 0.01046 | 19.1294 ± 1.635 |

## Scaling

| dataset | N | method | hv_val (mean ± SD) | hv_val_kgrid (mean ± SD) | runtime_s (mean ± SD) |
| --- | --- | --- | --- | --- | --- |
| breast_cancer | 30 | annealing | 0.102068 ± 0.01771 | 0.0907274 ± 0.01574 | 19.3889 ± 0.5426 |
| breast_cancer | 30 | nsga2 | 0.104235 ± 0.01477 | 0.0926485 ± 0.01313 | 1.6055 ± 0.07915 |
| breast_cancer | 30 | random | 0.102055 ± 0.01777 | 0.0907151 ± 0.0158 | 0.442468 ± 0.04661 |
| breast_cancer | 60 | annealing | 0.118625 ± 0.01878 | 0.0998845 ± 0.01581 | 103.53 ± 2.079 |
| breast_cancer | 60 | nsga2 | 0.122276 ± 0.01898 | 0.102956 ± 0.01597 | 3.51066 ± 0.2377 |
| breast_cancer | 60 | random | 0.11875 ± 0.02075 | 0.0999965 ± 0.01747 | 0.892939 ± 0.09274 |
| breast_cancer | 100 | annealing | 0.137172 ± 0.02112 | 0.113128 ± 0.01741 | 433.345 ± 4.547 |
| breast_cancer | 100 | nsga2 | 0.142841 ± 0.02164 | 0.117802 ± 0.01784 | 7.44377 ± 0.33 |
| breast_cancer | 100 | random | 0.134795 ± 0.02006 | 0.111169 ± 0.01655 | 1.73652 ± 0.1495 |
| spambase | 30 | annealing | 0.169 ± 0.01104 | 0.150202 ± 0.009828 | 19.0937 ± 0.4172 |
| spambase | 30 | nsga2 | 0.169124 ± 0.01148 | 0.150299 ± 0.01021 | 1.67124 ± 0.06128 |
| spambase | 30 | random | 0.166776 ± 0.01013 | 0.148226 ± 0.009014 | 0.379799 ± 0.06469 |
| spambase | 60 | annealing | 0.183968 ± 0.01126 | 0.154886 ± 0.009503 | 100.835 ± 0.3667 |
| spambase | 60 | nsga2 | 0.184853 ± 0.01124 | 0.155608 ± 0.009482 | 3.49389 ± 0.1687 |
| spambase | 60 | random | 0.181888 ± 0.01016 | 0.153098 ± 0.008582 | 0.778137 ± 0.09394 |
| spambase | 100 | annealing | 0.198398 ± 0.01262 | 0.163562 ± 0.01041 | 432.613 ± 9.544 |
| spambase | 100 | nsga2 | 0.197543 ± 0.008959 | 0.162847 ± 0.007377 | 8.69407 ± 1.669 |
| spambase | 100 | random | 0.193714 ± 0.01083 | 0.159719 ± 0.008912 | 1.74793 ± 0.1741 |

## Equal time, N=30

| dataset | method | hv_val (mean ± SD) | runtime_s (mean ± SD) | target_s (mean ± SD) | evals (mean ± SD) |
| --- | --- | --- | --- | --- | --- |
| breast_cancer | annealing | 0.0971137 ± 0.01319 | 19.3182 ± 0.3752 | 19.3182 ± 0.3752 | 10000 ± 0 |
| breast_cancer | nsga2 | 0.097798 ± 0.01252 | 20.1061 ± 0.4657 | 19.3182 ± 0.3752 | 107310 ± 1.47e+04 |
| breast_cancer | random | 0.0982465 ± 0.01195 | 19.3215 ± 0.375 | 19.3182 ± 0.3752 | 345766 ± 2.143e+04 |
| ionosphere | annealing | 0.192005 ± 0.01581 | 18.894 ± 0.2871 | 18.894 ± 0.2871 | 10000 ± 0 |
| ionosphere | nsga2 | 0.194611 ± 0.01599 | 19.6407 ± 0.2989 | 18.894 ± 0.2871 | 110110 ± 6779 |
| ionosphere | random | 0.193066 ± 0.01582 | 18.8985 ± 0.2872 | 18.894 ± 0.2871 | 359974 ± 1.046e+04 |
| sonar | annealing | 0.316562 ± 0.024 | 18.8965 ± 0.295 | 18.8965 ± 0.295 | 10000 ± 0 |
| sonar | nsga2 | 0.320206 ± 0.02645 | 19.7094 ± 0.2903 | 18.8965 ± 0.295 | 116250 ± 4724 |
| sonar | random | 0.319698 ± 0.02611 | 18.9003 ± 0.295 | 18.8965 ± 0.295 | 370752 ± 1.476e+04 |
| spambase | annealing | 0.173957 ± 0.01141 | 18.7543 ± 0.7698 | 18.7543 ± 0.7698 | 10000 ± 0 |
| spambase | nsga2 | 0.17519 ± 0.01166 | 19.5689 ± 0.8298 | 18.7543 ± 0.7698 | 126600 ± 1.21e+04 |
| spambase | random | 0.175079 ± 0.01164 | 18.7591 ± 0.7714 | 18.7543 ± 0.7698 | 241638 ± 5.067e+04 |

## Annealer effort

| dataset | N | sweeps | reads_per_qubo | hv_val (mean ± SD) | opt_gap (mean ± SD) | max_gap (mean ± SD) |
| --- | --- | --- | --- | --- | --- | --- |
| breast_cancer | 16 | 100 | 10 | 0.0802067 | 0.00420314 | 0.0233918 |
| breast_cancer | 16 | 1000 | 30 | 0.0847692 | 0.00320298 | 0.0292398 |
| breast_cancer | 16 | 5000 | 60 | 0.0849476 | 0.00197966 | 0.0154971 |
| breast_cancer | 30 | 100 | 10 | 0.0785387 | 0.00668338 | 0.0175439 |
| breast_cancer | 30 | 1000 | 30 | 0.078578 | 0.00491064 | 0.0116959 |
| breast_cancer | 30 | 5000 | 60 | 0.0786242 | 0.00306575 | 0.0116959 |
| spambase | 16 | 100 | 10 | 0.169225 | 0.00681401 | 0.0360248 |
| spambase | 16 | 1000 | 30 | 0.169137 | 0.00404501 | 0.0231304 |
| spambase | 16 | 5000 | 60 | 0.169207 | 0.00267715 | 0.0227536 |
| spambase | 30 | 100 | 10 | 0.157016 | 0.0095613 | 0.026087 |
| spambase | 30 | 1000 | 30 | 0.161604 | 0.00379698 | 0.0138095 |
| spambase | 30 | 5000 | 60 | 0.164105 | 0.00453793 | 0.01294 |

## Exact fronts

| dataset | N | method | hv_val (mean ± SD) | hv_val_kgrid (mean ± SD) | igd (mean ± SD) | exact_coverage (mean ± SD) |
| --- | --- | --- | --- | --- | --- | --- |
| breast_cancer | 16 | all_models | n/a | n/a | n/a | n/a |
| breast_cancer | 16 | annealing | 0.0849582 | 0.0836497 | 0.0269054 | 0.714286 |
| breast_cancer | 16 | annealing_qboost_div | 0.0849541 | 0.0836451 | 0.0099187 | 0.571429 |
| breast_cancer | 16 | best_single | n/a | n/a | n/a | n/a |
| breast_cancer | 16 | exact | 0.0850313 | 0.083721 | 3.1191e-13 | 1 |
| breast_cancer | 16 | greedy | 0.0748844 | 0.0736954 | 0.0218969 | 0 |
| breast_cancer | 16 | nsga2 | 0.0850313 | 0.083721 | 3.11895e-13 | 1 |
| breast_cancer | 16 | qboost | 0.0847846 | 0.0834787 | 0.0286635 | 0.428571 |
| breast_cancer | 16 | random | 0.0849499 | 0.0836412 | 0.010038 | 0.571429 |
| breast_cancer | 16 | top_k | 0.022052 | 0.0203396 | 0.0653767 | 0 |
| breast_cancer | 20 | all_models | n/a | n/a | n/a | n/a |
| breast_cancer | 20 | annealing | 0.0888722 | 0.0836394 | 0.0218334 | 0.571429 |
| breast_cancer | 20 | annealing_qboost_div | 0.0888915 | 0.0836565 | 0.021546 | 0.714286 |
| breast_cancer | 20 | best_single | n/a | n/a | n/a | n/a |
| breast_cancer | 20 | exact | 0.0889622 | 0.083721 | 3.1191e-13 | 1 |
| breast_cancer | 20 | greedy | 0.0784514 | 0.0736954 | 0.0218092 | 0 |
| breast_cancer | 20 | nsga2 | 0.0889556 | 0.0837155 | 0.0142867 | 0.857143 |
| breast_cancer | 20 | qboost | 0.0887093 | 0.0834855 | 0.0230837 | 0.571429 |
| breast_cancer | 20 | random | 0.0888991 | 0.0836628 | 0.00816545 | 0.571429 |
| breast_cancer | 20 | top_k | 0.0228497 | 0.0181191 | 0.064218 | 0 |
| spambase | 16 | all_models | n/a | n/a | n/a | n/a |
| spambase | 16 | annealing | 0.169409 | 0.166797 | 0.00260091 | 0.529412 |
| spambase | 16 | annealing_qboost_div | 0.169398 | 0.166786 | 0.00685395 | 0.470588 |
| spambase | 16 | best_single | n/a | n/a | n/a | n/a |
| spambase | 16 | exact | 0.169433 | 0.166821 | 3.44712e-13 | 1 |
| spambase | 16 | greedy | 0.157941 | 0.155504 | 0.0202459 | 0.0588235 |
| spambase | 16 | nsga2 | 0.169422 | 0.16681 | 0.00833176 | 0.647059 |
| spambase | 16 | qboost | 0.146521 | 0.144263 | 0.0614524 | 0.235294 |
| spambase | 16 | random | 0.169421 | 0.166809 | 0.00834129 | 0.529412 |
| spambase | 16 | top_k | 0.0442011 | 0.0408252 | 0.11959 | 0 |
| spambase | 20 | all_models | n/a | n/a | n/a | n/a |
| spambase | 20 | annealing | 0.17712 | 0.166688 | 0.0196398 | 0.3 |
| spambase | 20 | annealing_qboost_div | 0.177039 | 0.166614 | 0.0156074 | 0.35 |
| spambase | 20 | best_single | n/a | n/a | n/a | n/a |
| spambase | 20 | exact | 0.177288 | 0.166836 | 3.70397e-13 | 1 |
| spambase | 20 | greedy | 0.164094 | 0.154408 | 0.0274634 | 0 |
| spambase | 20 | nsga2 | 0.177239 | 0.166793 | 0.0259544 | 0.45 |
| spambase | 20 | qboost | 0.152662 | 0.143661 | 0.0614646 | 0.1 |
| spambase | 20 | random | 0.177144 | 0.166708 | 0.0242521 | 0.35 |
| spambase | 20 | top_k | 0.0469632 | 0.0389661 | 0.115025 | 0 |
