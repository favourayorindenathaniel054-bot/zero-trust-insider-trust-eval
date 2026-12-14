# Reported results (CERT r4.2, five seeds, mean ± SD)

These tables were transcribed from `results_summary.md`, `v2_results_summary.md` and `tradeoff_summary.csv`, which the three scripts wrote on the authors' machine on 13–14 December 2026.

## Data and split
330,452 user-days and 1,000 users. 986 malicious user-days from 70 insiders (scenarios 1/2/3: 30/30/10).
Training window: 2010-02-01 to 2010-07-14. Calibration: 2010-07-15 to 2010-08-30. Test: 2010-08-31 to 2011-05-17.
The test window has 162,315 user-days, of which 639 are malicious, from 54 insiders. Before the test window there are 26 insiders and 347 malicious user-days.

## Experiment 1 (`run_experiments.py`), 2% step-up / 0.2% deny budget
| Method | ROC-AUC | PR-AUC | Insider coverage | Deny coverage | Median delay (d) | Benign friction /1k | Benign denials /1k | Benign users challenged |
|---|---|---|---|---|---|---|---|---|
| Static-IForest | 0.846 ± 0.007 | 0.018 ± 0.001 | 0.574 ± 0.000 | 0.352 ± 0.039 | 0.0 | 17.654 ± 0.164 | 1.710 ± 0.050 | 0.231 ± 0.009 |
| Static-DenseAE | 0.932 ± 0.007 | 0.123 ± 0.012 | 0.956 ± 0.010 | 0.744 ± 0.027 | 0.0 | 13.868 ± 0.310 | 0.665 ± 0.207 | 0.406 ± 0.011 |
| Static-TemporalAE | 0.860 ± 0.001 | 0.093 ± 0.000 | 0.896 ± 0.010 | 0.500 ± 0.000 | 0.0 | 17.065 ± 0.265 | 2.072 ± 0.056 | 0.529 ± 0.002 |
| Static-Ensemble | 0.861 ± 0.004 | 0.023 ± 0.000 | 0.644 ± 0.024 | 0.396 ± 0.010 | 0.0 | 17.733 ± 0.197 | 2.082 ± 0.072 | 0.339 ± 0.008 |
| EWMA-Ensemble | 0.837 ± 0.003 | 0.014 ± 0.001 | 0.130 ± 0.000 | 0.074 ± 0.000 | 0.0 | 16.280 ± 0.124 | 0.677 ± 0.081 | 0.044 ± 0.002 |
| CTRA-v1 | 0.788 ± 0.007 | 0.012 ± 0.001 | 0.248 ± 0.017 | 0.074 ± 0.000 | 1.2 ± 0.4 | 16.894 ± 0.381 | 0.682 ± 0.086 | 0.068 ± 0.003 |
| CTRA-v1, w=1 | 0.788 ± 0.007 | 0.012 ± 0.001 | 0.248 ± 0.017 | 0.074 ± 0.000 | 1.2 ± 0.4 | 16.894 ± 0.381 | 0.682 ± 0.086 | 0.068 ± 0.003 |
| CTRA-v1, λ=1 | 0.719 ± 0.007 | 0.010 ± 0.000 | 0.074 ± 0.000 | 0.037 ± 0.000 | 0.0 | 17.244 ± 0.434 | 0.054 ± 0.084 | 0.017 ± 0.001 |
| CTRA-v1, p0=0 | 0.837 ± 0.003 | 0.014 ± 0.001 | 0.130 ± 0.000 | 0.074 ± 0.000 | 0.0 | 16.280 ± 0.124 | 0.677 ± 0.081 | 0.044 ± 0.002 |
| CTRA-v1, IForest only | 0.743 ± 0.017 | 0.010 ± 0.000 | 0.133 ± 0.015 | 0.037 ± 0.000 | 0.0 | 17.715 ± 0.267 | 1.070 ± 0.126 | 0.050 ± 0.004 |
| CTRA-v1, TemporalAE only | 0.849 ± 0.003 | 0.015 ± 0.001 | 0.452 ± 0.010 | 0.059 ± 0.015 | 5.9 ± 0.2 | 14.022 ± 0.169 | 0.452 ± 0.074 | 0.076 ± 0.002 |
| CTRA-v1, no deviation features | 0.724 ± 0.006 | 0.010 ± 0.000 | 0.174 ± 0.017 | 0.037 ± 0.000 | 1.6 ± 0.8 | 19.347 ± 0.215 | 0.485 ± 0.090 | 0.063 ± 0.002 |

Sensitivity of insider coverage to λ (identical for w = 1, 2, 4 and 8): 0.7 → 0.556, 0.8 → 0.500, 0.9 → 0.241, 0.95 → 0.130, 1.0 → 0.074.

## Experiment 2 (`run_v2.py`)
| Method | ROC-AUC | PR-AUC | Insider coverage | Deny coverage | Benign friction /1k | Benign denials /1k | Benign users challenged |
|---|---|---|---|---|---|---|---|
| CTRA-v2 (selected on pre-test) | 0.932 ± 0.007 | 0.123 ± 0.012 | 0.900 ± 0.028 | 0.656 ± 0.017 | 8.623 ± 0.988 | 0.385 ± 0.182 | 0.333 ± 0.026 |
| Static-DenseAE | 0.932 ± 0.007 | 0.123 ± 0.012 | 0.956 ± 0.010 | 0.744 ± 0.027 | 13.868 ± 0.310 | 0.665 ± 0.207 | 0.406 ± 0.011 |
| Static-DenseAE+TemporalAE | 0.910 ± 0.003 | 0.100 ± 0.005 | 0.974 ± 0.010 | 0.589 ± 0.008 | 15.310 ± 0.488 | 1.671 ± 0.107 | 0.442 ± 0.010 |
| Static-All three | 0.896 ± 0.003 | 0.034 ± 0.000 | 0.759 ± 0.023 | 0.441 ± 0.015 | 17.157 ± 0.350 | 1.818 ± 0.050 | 0.340 ± 0.007 |
| Random score | 0.504 ± 0.011 | 0.004 ± 0.000 | 0.363 ± 0.028 | 0.037 ± 0.019 | 20.098 ± 0.957 | 2.058 ± 0.279 | 0.958 ± 0.010 |

Configuration selected on pre-test data: DenseAE, λ=0.5, w=1, p0=0.95, share 0.5 (seeds 0, 2, 3 and 4) or 0.75 (seed 1).

## Experiment 3 (`run_tradeoff.py`): coverage against benign friction
| Step budget | CTRA-v2 coverage | CTRA-v2 friction /1k | Static-DenseAE coverage | Static-DenseAE friction /1k |
|---|---|---|---|---|
| 0.50% | 0.767 | 0.997 | 0.837 | 2.286 |
| 0.75% | 0.822 | 1.664 | 0.878 | 4.243 |
| 1.00% | 0.848 | 2.962 | 0.881 | 5.903 |
| 1.25% | 0.863 | 4.490 | 0.907 | 8.017 |
| 1.50% | 0.881 | 5.671 | 0.933 | 9.925 |
| 2.00% | 0.893 | 8.200 | 0.956 | 13.868 |
| 3.00% | 0.941 | 13.436 | 0.981 | 21.799 |
| 5.00% | 0.974 | 21.156 | 0.989 | 40.522 |

Per-scenario coverage at the 2% budget, Static-DenseAE vs CTRA-v2:
- Scenario 1: 1.000 vs 1.000.
- Scenario 2: 0.904 vs 0.768. Deny coverage is 0.560 vs 0.384.
- Scenario 3: 1.000 vs 1.000. Neither method denied these insiders.

Five of the 54 test insiders could not be matched to a scenario in the answer-key index.
