# Best-of-K results (/mnt/lustre/koa/scratch/lmoroz/BEHAVIOR-1K-lukas-testing/predicate_classifier/verifier_v2/bestofk/final/scored/oracle_batch1_20261207_so400m_opt, /mnt/lustre/koa/scratch/lmoroz/BEHAVIOR-1K-lukas-testing/predicate_classifier/verifier_v2/bestofk/final/scored/oracle_batch2_20261207_so400m_opt, /mnt/lustre/koa/scratch/lmoroz/BEHAVIOR-1K-lukas-testing/predicate_classifier/verifier_v2/bestofk/final/scored/oracle_trash_att4_20261208_so400m_opt, /mnt/lustre/koa/scratch/lmoroz/BEHAVIOR-1K-lukas-testing/predicate_classifier/verifier_v2/bestofk/final/scored/oracle_lunch_att4_20261208_so400m_opt, /mnt/lustre/koa/scratch/lmoroz/BEHAVIOR-1K-lukas-testing/predicate_classifier/verifier_v2/bestofk/final/scored/oracle_toys_new_20261208_so400m_opt, /mnt/lustre/koa/scratch/lmoroz/BEHAVIOR-1K-lukas-testing/predicate_classifier/verifier_v2/bestofk/final/scored/oracle_sortcoll_20261209_so400m_opt)

K = 3; attempts = first 3 episodes per scene by start time. True q = evaluator q_score.final.

## collecting_childrens_toys: 10 scenes with 3 attempts
- scenes where all attempts have equal true q: 1 of 10
- Random 0.486 [0.338, 0.610]; Perfect 0.643 [0.457, 0.786]

| estimated-q variant | Classifier | 95% CI | Classifier - Random | 95% CI | picks a max-q attempt | Spearman(est, true) |
|---|---|---|---|---|---|---|
| q_amended_prereg | 0.529 | [0.367, 0.681] | +0.043 | [-0.000, +0.095] | 0.60 | 0.07 |
| q_endonly_prereg | 0.529 | [0.371, 0.681] | +0.043 | [-0.000, +0.095] | 0.60 | 0.07 |
| q_amended_lastvis | 0.621 | [0.429, 0.779] | +0.136 | [+0.083, +0.190] | 0.85 | 0.77 |
| q_endonly_lastvis | 0.621 | [0.429, 0.779] | +0.136 | [+0.083, +0.190] | 0.85 | 0.77 |
| q_amended_proposed | 0.621 | [0.436, 0.779] | +0.136 | [+0.081, +0.190] | 0.85 | 0.77 |
| q_endonly_proposed | 0.621 | [0.436, 0.779] | +0.136 | [+0.086, +0.190] | 0.85 | 0.77 |

## picking_up_toys: 20 scenes with 3 attempts
- scenes where all attempts have equal true q: 5 of 20
- Random 0.292 [0.192, 0.397]; Perfect 0.500 [0.350, 0.642]

| estimated-q variant | Classifier | 95% CI | Classifier - Random | 95% CI | picks a max-q attempt | Spearman(est, true) |
|---|---|---|---|---|---|---|
| q_amended_prereg | 0.381 | [0.253, 0.506] | +0.089 | [+0.019, +0.169] | 0.62 | 0.42 |
| q_endonly_prereg | 0.381 | [0.256, 0.506] | +0.089 | [+0.019, +0.167] | 0.62 | 0.42 |
| q_amended_lastvis | 0.461 | [0.311, 0.608] | +0.169 | [+0.092, +0.256] | 0.82 | 0.65 |
| q_endonly_lastvis | 0.461 | [0.311, 0.606] | +0.169 | [+0.092, +0.256] | 0.82 | 0.56 |
| q_amended_proposed | 0.467 | [0.317, 0.617] | +0.175 | [+0.097, +0.261] | 0.85 | 0.69 |
| q_endonly_proposed | 0.467 | [0.317, 0.617] | +0.175 | [+0.097, +0.258] | 0.85 | 0.59 |

## picking_up_trash: 20 scenes with 3 attempts
- scenes where all attempts have equal true q: 9 of 20
- Random 0.161 [0.094, 0.233]; Perfect 0.333 [0.200, 0.483]

| estimated-q variant | Classifier | 95% CI | Classifier - Random | 95% CI | picks a max-q attempt | Spearman(est, true) |
|---|---|---|---|---|---|---|
| q_amended_prereg | 0.317 | [0.183, 0.450] | +0.156 | [+0.078, +0.239] | 0.95 | 0.72 |
| q_endonly_prereg | 0.317 | [0.183, 0.450] | +0.156 | [+0.078, +0.239] | 0.95 | 0.72 |
| q_amended_lastvis | 0.333 | [0.200, 0.483] | +0.172 | [+0.094, +0.261] | 1.00 | 0.76 |
| q_endonly_lastvis | 0.333 | [0.200, 0.467] | +0.172 | [+0.094, +0.256] | 1.00 | 0.76 |
| q_amended_proposed | 0.333 | [0.200, 0.467] | +0.172 | [+0.094, +0.256] | 1.00 | 0.80 |
| q_endonly_proposed | 0.333 | [0.200, 0.467] | +0.172 | [+0.094, +0.256] | 1.00 | 0.80 |

## preparing_lunch_box: 20 scenes with 3 attempts
- scenes where all attempts have equal true q: 2 of 20
- Random 0.269 [0.203, 0.331]; Perfect 0.425 [0.342, 0.500]

| estimated-q variant | Classifier | 95% CI | Classifier - Random | 95% CI | picks a max-q attempt | Spearman(est, true) |
|---|---|---|---|---|---|---|
| q_amended_prereg | 0.317 | [0.233, 0.400] | +0.047 | [+0.019, +0.075] | 0.68 | 0.45 |
| q_endonly_prereg | 0.317 | [0.233, 0.400] | +0.047 | [+0.019, +0.075] | 0.68 | 0.45 |
| q_amended_lastvis | 0.361 | [0.256, 0.461] | +0.092 | [+0.031, +0.158] | 0.74 | 0.71 |
| q_endonly_lastvis | 0.364 | [0.261, 0.458] | +0.094 | [+0.033, +0.158] | 0.74 | 0.70 |
| q_amended_proposed | 0.361 | [0.258, 0.461] | +0.092 | [+0.031, +0.156] | 0.74 | 0.71 |
| q_endonly_proposed | 0.364 | [0.264, 0.464] | +0.094 | [+0.036, +0.158] | 0.74 | 0.70 |

## sorting_vegetables: 10 scenes with 3 attempts
- scenes where all attempts have equal true q: 1 of 10
- Random 0.190 [0.118, 0.259]; Perfect 0.315 [0.208, 0.415]

| estimated-q variant | Classifier | 95% CI | Classifier - Random | 95% CI | picks a max-q attempt | Spearman(est, true) |
|---|---|---|---|---|---|---|
| q_amended_prereg | 0.223 | [0.110, 0.349] | +0.033 | [-0.046, +0.128] | 0.60 | 0.45 |
| q_endonly_prereg | 0.236 | [0.118, 0.362] | +0.046 | [-0.038, +0.138] | 0.67 | 0.49 |
| q_amended_lastvis | 0.308 | [0.196, 0.415] | +0.118 | [+0.058, +0.188] | 0.90 | 0.80 |
| q_endonly_lastvis | 0.308 | [0.196, 0.412] | +0.118 | [+0.058, +0.186] | 0.90 | 0.80 |
| q_amended_proposed | 0.308 | [0.200, 0.415] | +0.118 | [+0.056, +0.188] | 0.90 | 0.80 |
| q_endonly_proposed | 0.308 | [0.196, 0.415] | +0.118 | [+0.058, +0.188] | 0.90 | 0.80 |

## turning_on_radio: 20 scenes with 3 attempts
- scenes where all attempts have equal true q: 10 of 20
- Random 0.300 [0.167, 0.450]; Perfect 0.550 [0.350, 0.750]

| estimated-q variant | Classifier | 95% CI | Classifier - Random | 95% CI | picks a max-q attempt | Spearman(est, true) |
|---|---|---|---|---|---|---|
| q_amended_prereg | 0.300 | [0.167, 0.433] | +0.000 | [+0.000, +0.000] | 0.75 | nan |
| q_endonly_prereg | 0.300 | [0.167, 0.450] | +0.000 | [+0.000, +0.000] | 0.75 | nan |
| q_amended_lastvis | 0.300 | [0.167, 0.450] | +0.000 | [+0.000, +0.000] | 0.75 | nan |
| q_endonly_lastvis | 0.300 | [0.167, 0.450] | +0.000 | [+0.000, +0.000] | 0.75 | nan |
| q_amended_proposed | 0.300 | [0.167, 0.433] | +0.000 | [+0.000, +0.000] | 0.75 | nan |
| q_endonly_proposed | 0.300 | [0.167, 0.433] | +0.000 | [+0.000, +0.000] | 0.75 | nan |

