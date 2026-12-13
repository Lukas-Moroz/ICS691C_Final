# Best-of-K results (/mnt/lustre/koa/scratch/lmoroz/BEHAVIOR-1K-lukas-testing/predicate_classifier/verifier_v2/bestofk/final/scored/oracle_batch1_20261207_base_opt, /mnt/lustre/koa/scratch/lmoroz/BEHAVIOR-1K-lukas-testing/predicate_classifier/verifier_v2/bestofk/final/scored/oracle_batch2_20261207_base_opt, /mnt/lustre/koa/scratch/lmoroz/BEHAVIOR-1K-lukas-testing/predicate_classifier/verifier_v2/bestofk/final/scored/oracle_trash_att4_20261208_base_opt, /mnt/lustre/koa/scratch/lmoroz/BEHAVIOR-1K-lukas-testing/predicate_classifier/verifier_v2/bestofk/final/scored/oracle_lunch_att4_20261208_base_opt, /mnt/lustre/koa/scratch/lmoroz/BEHAVIOR-1K-lukas-testing/predicate_classifier/verifier_v2/bestofk/final/scored/oracle_toys_new_20261208_base_opt, /mnt/lustre/koa/scratch/lmoroz/BEHAVIOR-1K-lukas-testing/predicate_classifier/verifier_v2/bestofk/final/scored/oracle_sortcoll_20261209_base_opt)

K = 3; attempts = first 3 episodes per scene by start time. True q = evaluator q_score.final.

## collecting_childrens_toys: 10 scenes with 3 attempts
- scenes where all attempts have equal true q: 1 of 10
- Random 0.486 [0.338, 0.610]; Perfect 0.643 [0.457, 0.786]

| estimated-q variant | Classifier | 95% CI | Classifier - Random | 95% CI | picks a max-q attempt | Spearman(est, true) |
|---|---|---|---|---|---|---|
| q_amended_prereg | 0.529 | [0.367, 0.681] | +0.043 | [-0.000, +0.095] | 0.60 | 0.07 |
| q_endonly_prereg | 0.529 | [0.371, 0.681] | +0.043 | [-0.000, +0.095] | 0.60 | 0.07 |
| q_amended_lastvis | 0.576 | [0.405, 0.733] | +0.090 | [+0.019, +0.167] | 0.53 | 0.58 |
| q_endonly_lastvis | 0.576 | [0.405, 0.733] | +0.090 | [+0.019, +0.167] | 0.53 | 0.58 |
| q_amended_proposed | 0.576 | [0.410, 0.733] | +0.090 | [+0.019, +0.167] | 0.53 | 0.58 |
| q_endonly_proposed | 0.576 | [0.405, 0.733] | +0.090 | [+0.019, +0.167] | 0.53 | 0.58 |

## picking_up_toys: 20 scenes with 3 attempts
- scenes where all attempts have equal true q: 5 of 20
- Random 0.292 [0.192, 0.397]; Perfect 0.500 [0.350, 0.642]

| estimated-q variant | Classifier | 95% CI | Classifier - Random | 95% CI | picks a max-q attempt | Spearman(est, true) |
|---|---|---|---|---|---|---|
| q_amended_prereg | 0.367 | [0.239, 0.492] | +0.075 | [-0.003, +0.161] | 0.63 | 0.43 |
| q_endonly_prereg | 0.367 | [0.242, 0.492] | +0.075 | [-0.006, +0.158] | 0.63 | 0.43 |
| q_amended_lastvis | 0.463 | [0.317, 0.608] | +0.171 | [+0.101, +0.251] | 0.85 | 0.80 |
| q_endonly_lastvis | 0.457 | [0.306, 0.603] | +0.165 | [+0.094, +0.247] | 0.82 | 0.70 |
| q_amended_proposed | 0.463 | [0.312, 0.608] | +0.171 | [+0.100, +0.250] | 0.85 | 0.79 |
| q_endonly_proposed | 0.457 | [0.308, 0.604] | +0.165 | [+0.093, +0.244] | 0.82 | 0.70 |

## picking_up_trash: 20 scenes with 3 attempts
- scenes where all attempts have equal true q: 9 of 20
- Random 0.161 [0.094, 0.233]; Perfect 0.333 [0.200, 0.483]

| estimated-q variant | Classifier | 95% CI | Classifier - Random | 95% CI | picks a max-q attempt | Spearman(est, true) |
|---|---|---|---|---|---|---|
| q_amended_prereg | 0.283 | [0.150, 0.428] | +0.122 | [+0.039, +0.211] | 0.85 | 0.65 |
| q_endonly_prereg | 0.283 | [0.150, 0.428] | +0.122 | [+0.039, +0.217] | 0.85 | 0.65 |
| q_amended_lastvis | 0.300 | [0.161, 0.450] | +0.139 | [+0.056, +0.233] | 0.90 | 0.71 |
| q_endonly_lastvis | 0.300 | [0.161, 0.444] | +0.139 | [+0.056, +0.228] | 0.90 | 0.71 |
| q_amended_proposed | 0.303 | [0.167, 0.444] | +0.142 | [+0.061, +0.231] | 0.91 | 0.78 |
| q_endonly_proposed | 0.303 | [0.169, 0.447] | +0.142 | [+0.061, +0.228] | 0.91 | 0.78 |

## preparing_lunch_box: 20 scenes with 3 attempts
- scenes where all attempts have equal true q: 2 of 20
- Random 0.269 [0.203, 0.331]; Perfect 0.425 [0.342, 0.500]

| estimated-q variant | Classifier | 95% CI | Classifier - Random | 95% CI | picks a max-q attempt | Spearman(est, true) |
|---|---|---|---|---|---|---|
| q_amended_prereg | 0.314 | [0.231, 0.397] | +0.044 | [+0.017, +0.072] | 0.67 | 0.45 |
| q_endonly_prereg | 0.314 | [0.231, 0.397] | +0.044 | [+0.017, +0.075] | 0.67 | 0.45 |
| q_amended_lastvis | 0.374 | [0.275, 0.471] | +0.104 | [+0.050, +0.164] | 0.77 | 0.75 |
| q_endonly_lastvis | 0.379 | [0.275, 0.471] | +0.110 | [+0.051, +0.171] | 0.78 | 0.75 |
| q_amended_proposed | 0.374 | [0.274, 0.469] | +0.104 | [+0.050, +0.164] | 0.77 | 0.75 |
| q_endonly_proposed | 0.379 | [0.279, 0.475] | +0.110 | [+0.053, +0.171] | 0.78 | 0.75 |

## sorting_vegetables: 10 scenes with 3 attempts
- scenes where all attempts have equal true q: 1 of 10
- Random 0.190 [0.118, 0.259]; Perfect 0.315 [0.208, 0.415]

| estimated-q variant | Classifier | 95% CI | Classifier - Random | 95% CI | picks a max-q attempt | Spearman(est, true) |
|---|---|---|---|---|---|---|
| q_amended_prereg | 0.238 | [0.123, 0.362] | +0.049 | [-0.033, +0.141] | 0.70 | 0.51 |
| q_endonly_prereg | 0.238 | [0.123, 0.362] | +0.049 | [-0.033, +0.141] | 0.70 | 0.52 |
| q_amended_lastvis | 0.312 | [0.204, 0.415] | +0.122 | [+0.065, +0.190] | 0.95 | 0.75 |
| q_endonly_lastvis | 0.312 | [0.204, 0.415] | +0.122 | [+0.064, +0.187] | 0.95 | 0.75 |
| q_amended_proposed | 0.312 | [0.208, 0.415] | +0.122 | [+0.064, +0.190] | 0.95 | 0.75 |
| q_endonly_proposed | 0.312 | [0.204, 0.415] | +0.122 | [+0.065, +0.190] | 0.95 | 0.75 |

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

