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
