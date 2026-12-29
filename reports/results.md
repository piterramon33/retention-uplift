### Training campaign of 5,000 customers (10 seeds)

| policy | true profit per 1,000 customers | share of best possible | holdout estimate |
|---|---|---|---|
| nobody | 0 ± 0 | 0% | - |
| everybody | -14,658 ± 42 | -642% | -13,879 ± 1,498 |
| random_top20 | -2,947 ± 28 | -129% | - |
| oracle_top20 | 2,221 ± 17 | 97% | - |
| oracle_positive | 2,284 ± 15 | 100% | - |
| risk/top20 | -676 ± 102 | -30% | -481 ± 1,271 |
| s_learner/top20 | 1,182 ± 81 | 52% | 879 ± 711 |
| s_learner/positive | 1,186 ± 124 | 52% | 1,031 ± 613 |
| t_learner/top20 | 43 ± 129 | 2% | 235 ± 903 |
| t_learner/positive | -347 ± 163 | -15% | -351 ± 687 |
| x_learner/top20 | 291 ± 161 | 13% | -41 ± 779 |
| x_learner/positive | 221 ± 158 | 10% | 34 ± 785 |

The holdout picked the truly best policy in 30% of seeds. Profit lost by trusting the holdout's pick: 159 per 1,000 on average. Picks: s_learner/top20 (5), s_learner/positive (4), t_learner/top20 (1).

Share contacted by the 'positive' rule: s_learner 11%, t_learner 26%, x_learner 21%.

### Training campaign of 20,000 customers (10 seeds)

| policy | true profit per 1,000 customers | share of best possible | holdout estimate |
|---|---|---|---|
| nobody | 0 ± 0 | 0% | - |
| everybody | -14,704 ± 46 | -641% | -14,637 ± 1,810 |
| random_top20 | -2,934 ± 19 | -128% | - |
| oracle_top20 | 2,230 ± 14 | 97% | - |
| oracle_positive | 2,294 ± 12 | 100% | - |
| risk/top20 | -654 ± 40 | -28% | -157 ± 1,086 |
| s_learner/top20 | 1,822 ± 48 | 79% | 2,006 ± 712 |
| s_learner/positive | 1,876 ± 48 | 82% | 1,793 ± 480 |
| t_learner/top20 | 989 ± 77 | 43% | 897 ± 642 |
| t_learner/positive | 871 ± 101 | 38% | 1,018 ± 631 |
| x_learner/top20 | 1,227 ± 72 | 53% | 983 ± 435 |
| x_learner/positive | 1,208 ± 80 | 53% | 1,159 ± 426 |

The holdout picked the truly best policy in 30% of seeds. Profit lost by trusting the holdout's pick: 90 per 1,000 on average. Picks: s_learner/top20 (6), s_learner/positive (3), x_learner/positive (1).

Share contacted by the 'positive' rule: s_learner 13%, t_learner 23%, x_learner 20%.

### Training campaign of 80,000 customers (10 seeds)

| policy | true profit per 1,000 customers | share of best possible | holdout estimate |
|---|---|---|---|
| nobody | 0 ± 0 | 0% | - |
| everybody | -14,746 ± 47 | -651% | -15,792 ± 1,245 |
| random_top20 | -2,963 ± 34 | -131% | - |
| oracle_top20 | 2,199 ± 20 | 97% | - |
| oracle_positive | 2,264 ± 18 | 100% | - |
| risk/top20 | -620 ± 37 | -27% | -539 ± 939 |
| s_learner/top20 | 1,997 ± 39 | 88% | 1,578 ± 861 |
| s_learner/positive | 2,046 ± 24 | 90% | 1,933 ± 639 |
| t_learner/top20 | 1,700 ± 53 | 75% | 1,137 ± 576 |
| t_learner/positive | 1,750 ± 56 | 77% | 1,127 ± 658 |
| x_learner/top20 | 1,963 ± 51 | 87% | 1,491 ± 860 |
| x_learner/positive | 2,039 ± 40 | 90% | 1,721 ± 620 |

The holdout picked the truly best policy in 40% of seeds. Profit lost by trusting the holdout's pick: 69 per 1,000 on average. Picks: s_learner/positive (5), s_learner/top20 (3), t_learner/positive (1), x_learner/positive (1).

Share contacted by the 'positive' rule: s_learner 13%, t_learner 18%, x_learner 15%.

### Predicted vs true uplift by decile of prediction (n=20,000, seed 0)

| decile | s_learner predicted / true | t_learner predicted / true | x_learner predicted / true |
|---|---|---|---|
| 1 | -0.5 / -0.5 | -12.3 / -0.0 | -8.9 / -1.0 |
| 2 | +0.0 / -0.8 | -2.5 / +0.6 | -2.2 / +0.2 |
| 3 | +0.2 / -0.8 | +0.3 / +0.4 | +0.1 / +0.4 |
| 4 | +0.5 / -0.2 | +1.7 / +0.5 | +1.6 / +0.6 |
| 5 | +0.9 / +0.9 | +2.8 / +0.9 | +2.9 / +1.2 |
| 6 | +1.5 / +1.3 | +4.3 / +1.9 | +4.3 / +2.2 |
| 7 | +2.5 / +2.9 | +6.4 / +3.5 | +6.1 / +3.4 |
| 8 | +4.4 / +6.1 | +9.5 / +5.8 | +8.6 / +5.7 |
| 9 | +8.3 / +10.7 | +14.4 / +9.7 | +12.7 / +9.6 |
| 10 | +17.2 / +20.2 | +25.5 / +16.6 | +21.9 / +17.5 |

Uplift in percentage points of churn prevented.
