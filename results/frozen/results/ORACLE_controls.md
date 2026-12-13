# Best-of-K results (/mnt/lustre/koa/scratch/lmoroz/BEHAVIOR-1K-lukas-testing/predicate_classifier/verifier_v2/bestofk/final/scored/oracle_batch1_20261207_controls_opt, /mnt/lustre/koa/scratch/lmoroz/BEHAVIOR-1K-lukas-testing/predicate_classifier/verifier_v2/bestofk/final/scored/oracle_batch2_20261207_controls_opt, /mnt/lustre/koa/scratch/lmoroz/BEHAVIOR-1K-lukas-testing/predicate_classifier/verifier_v2/bestofk/final/scored/oracle_trash_att4_20261208_controls_opt, /mnt/lustre/koa/scratch/lmoroz/BEHAVIOR-1K-lukas-testing/predicate_classifier/verifier_v2/bestofk/final/scored/oracle_lunch_att4_20261208_controls_opt, /mnt/lustre/koa/scratch/lmoroz/BEHAVIOR-1K-lukas-testing/predicate_classifier/verifier_v2/bestofk/final/scored/oracle_toys_new_20261208_controls_opt, /mnt/lustre/koa/scratch/lmoroz/BEHAVIOR-1K-lukas-testing/predicate_classifier/verifier_v2/bestofk/final/scored/oracle_sortcoll_20261209_controls_opt)

K = 3; attempts = first 3 episodes per scene by start time. True q = evaluator q_score.final.

## collecting_childrens_toys: 10 scenes with 3 attempts
- scenes where all attempts have equal true q: 1 of 10
- Random 0.486 [0.338, 0.610]; Perfect 0.643 [0.457, 0.786]

| estimated-q variant | Classifier | 95% CI | Classifier - Random | 95% CI | picks a max-q attempt | Spearman(est, true) |
|---|---|---|---|---|---|---|
| q_amended_prereg__vis | 0.498 | [0.336, 0.660] | +0.012 | [-0.062, +0.086] | 0.53 | -0.12 |
| q_endonly_prereg__vis | 0.498 | [0.338, 0.660] | +0.012 | [-0.062, +0.083] | 0.53 | -0.12 |
| q_amended_lastvis__vis | 0.560 | [0.402, 0.686] | +0.074 | [+0.019, +0.136] | 0.62 | 0.77 |
| q_endonly_lastvis__vis | 0.560 | [0.400, 0.683] | +0.074 | [+0.019, +0.138] | 0.62 | 0.77 |
| q_amended_proposed__vis | 0.560 | [0.405, 0.686] | +0.074 | [+0.019, +0.136] | 0.62 | 0.77 |
| q_endonly_proposed__vis | 0.560 | [0.400, 0.686] | +0.074 | [+0.019, +0.136] | 0.62 | 0.77 |
| q_amended_prereg__geom | 0.514 | [0.348, 0.676] | +0.029 | [-0.000, +0.076] | 0.53 | 0.16 |
| q_endonly_prereg__geom | 0.514 | [0.343, 0.671] | +0.029 | [-0.000, +0.076] | 0.53 | 0.16 |
| q_amended_lastvis__geom | 0.631 | [0.445, 0.786] | +0.145 | [+0.086, +0.202] | 0.92 | 0.97 |
| q_endonly_lastvis__geom | 0.631 | [0.443, 0.786] | +0.145 | [+0.086, +0.202] | 0.92 | 0.97 |
| q_amended_proposed__geom | 0.631 | [0.445, 0.786] | +0.145 | [+0.086, +0.205] | 0.92 | 0.97 |
| q_endonly_proposed__geom | 0.631 | [0.440, 0.788] | +0.145 | [+0.086, +0.205] | 0.92 | 0.97 |

## picking_up_toys: 20 scenes with 3 attempts
- scenes where all attempts have equal true q: 5 of 20
- Random 0.292 [0.192, 0.394]; Perfect 0.500 [0.350, 0.642]

| estimated-q variant | Classifier | 95% CI | Classifier - Random | 95% CI | picks a max-q attempt | Spearman(est, true) |
|---|---|---|---|---|---|---|
| q_amended_prereg__vis | 0.300 | [0.199, 0.400] | +0.008 | [-0.062, +0.078] | 0.53 | 0.39 |
| q_endonly_prereg__vis | 0.325 | [0.212, 0.435] | +0.033 | [-0.054, +0.124] | 0.55 | 0.43 |
| q_amended_lastvis__vis | 0.386 | [0.254, 0.517] | +0.094 | [+0.028, +0.178] | 0.62 | 0.40 |
| q_endonly_lastvis__vis | 0.386 | [0.254, 0.517] | +0.094 | [+0.026, +0.178] | 0.62 | 0.25 |
| q_amended_proposed__vis | 0.386 | [0.254, 0.517] | +0.094 | [+0.028, +0.176] | 0.62 | 0.40 |
| q_endonly_proposed__vis | 0.386 | [0.250, 0.517] | +0.094 | [+0.026, +0.178] | 0.62 | 0.25 |
| q_amended_prereg__geom | 0.358 | [0.233, 0.486] | +0.067 | [-0.008, +0.153] | 0.58 | 0.43 |
| q_endonly_prereg__geom | 0.358 | [0.233, 0.481] | +0.067 | [-0.011, +0.153] | 0.58 | 0.42 |
| q_amended_lastvis__geom | 0.469 | [0.322, 0.617] | +0.178 | [+0.106, +0.256] | 0.84 | 0.90 |
| q_endonly_lastvis__geom | 0.453 | [0.303, 0.603] | +0.161 | [+0.086, +0.247] | 0.77 | 0.88 |
| q_amended_proposed__geom | 0.469 | [0.319, 0.617] | +0.178 | [+0.106, +0.258] | 0.84 | 0.90 |
| q_endonly_proposed__geom | 0.453 | [0.300, 0.603] | +0.161 | [+0.086, +0.244] | 0.77 | 0.88 |

## picking_up_trash: 20 scenes with 3 attempts
- scenes where all attempts have equal true q: 9 of 20
- Random 0.161 [0.094, 0.233]; Perfect 0.333 [0.200, 0.467]

| estimated-q variant | Classifier | 95% CI | Classifier - Random | 95% CI | picks a max-q attempt | Spearman(est, true) |
|---|---|---|---|---|---|---|
| q_amended_prereg__vis | 0.219 | [0.114, 0.345] | +0.058 | [-0.011, +0.142] | 0.77 | 0.49 |
| q_endonly_prereg__vis | 0.219 | [0.114, 0.342] | +0.058 | [-0.011, +0.142] | 0.77 | 0.48 |
| q_amended_lastvis__vis | 0.192 | [0.111, 0.278] | +0.031 | [+0.000, +0.081] | 0.72 | 0.34 |
| q_endonly_lastvis__vis | 0.192 | [0.111, 0.275] | +0.031 | [+0.000, +0.078] | 0.72 | 0.34 |
| q_amended_proposed__vis | 0.192 | [0.114, 0.278] | +0.031 | [+0.000, +0.078] | 0.72 | 0.34 |
| q_endonly_proposed__vis | 0.192 | [0.111, 0.281] | +0.031 | [+0.000, +0.081] | 0.72 | 0.34 |
| q_amended_prereg__geom | 0.303 | [0.172, 0.442] | +0.142 | [+0.061, +0.231] | 0.91 | 0.65 |
| q_endonly_prereg__geom | 0.303 | [0.175, 0.442] | +0.142 | [+0.064, +0.228] | 0.91 | 0.65 |
| q_amended_lastvis__geom | 0.319 | [0.183, 0.461] | +0.158 | [+0.078, +0.244] | 0.96 | 0.73 |
| q_endonly_lastvis__geom | 0.319 | [0.183, 0.467] | +0.158 | [+0.078, +0.247] | 0.96 | 0.73 |
| q_amended_proposed__geom | 0.319 | [0.183, 0.461] | +0.158 | [+0.078, +0.244] | 0.96 | 0.73 |
| q_endonly_proposed__geom | 0.319 | [0.183, 0.467] | +0.158 | [+0.078, +0.247] | 0.96 | 0.73 |

## preparing_lunch_box: 20 scenes with 3 attempts
- scenes where all attempts have equal true q: 2 of 20
- Random 0.269 [0.206, 0.331]; Perfect 0.425 [0.350, 0.500]

| estimated-q variant | Classifier | 95% CI | Classifier - Random | 95% CI | picks a max-q attempt | Spearman(est, true) |
|---|---|---|---|---|---|---|
| q_amended_prereg__vis | 0.319 | [0.228, 0.408] | +0.050 | [+0.011, +0.092] | 0.67 | 0.38 |
| q_endonly_prereg__vis | 0.319 | [0.231, 0.408] | +0.050 | [+0.011, +0.092] | 0.67 | 0.38 |
| q_amended_lastvis__vis | 0.315 | [0.228, 0.406] | +0.046 | [-0.004, +0.103] | 0.64 | 0.16 |
| q_endonly_lastvis__vis | 0.315 | [0.229, 0.404] | +0.046 | [-0.004, +0.104] | 0.64 | 0.09 |
| q_amended_proposed__vis | 0.315 | [0.229, 0.401] | +0.046 | [-0.004, +0.106] | 0.64 | 0.16 |
| q_endonly_proposed__vis | 0.315 | [0.228, 0.406] | +0.046 | [-0.006, +0.103] | 0.64 | 0.09 |
| q_amended_prereg__geom | 0.310 | [0.231, 0.393] | +0.040 | [+0.017, +0.068] | 0.64 | 0.46 |
| q_endonly_prereg__geom | 0.310 | [0.229, 0.390] | +0.040 | [+0.017, +0.067] | 0.64 | 0.46 |
| q_amended_lastvis__geom | 0.421 | [0.342, 0.496] | +0.151 | [+0.108, +0.200] | 0.97 | 0.96 |
| q_endonly_lastvis__geom | 0.415 | [0.332, 0.494] | +0.146 | [+0.100, +0.196] | 0.94 | 0.93 |
| q_amended_proposed__geom | 0.421 | [0.342, 0.496] | +0.151 | [+0.108, +0.199] | 0.97 | 0.96 |
| q_endonly_proposed__geom | 0.415 | [0.332, 0.492] | +0.146 | [+0.100, +0.194] | 0.94 | 0.93 |

## sorting_vegetables: 10 scenes with 3 attempts
- scenes where all attempts have equal true q: 1 of 10
- Random 0.190 [0.118, 0.262]; Perfect 0.315 [0.208, 0.415]

| estimated-q variant | Classifier | 95% CI | Classifier - Random | 95% CI | picks a max-q attempt | Spearman(est, true) |
|---|---|---|---|---|---|---|
| q_amended_prereg__vis | 0.173 | [0.058, 0.308] | -0.017 | [-0.096, +0.083] | 0.45 | -0.12 |
| q_endonly_prereg__vis | 0.173 | [0.058, 0.312] | -0.017 | [-0.097, +0.085] | 0.45 | -0.12 |
| q_amended_lastvis__vis | 0.223 | [0.121, 0.341] | +0.033 | [-0.021, +0.114] | 0.53 | 0.43 |
| q_endonly_lastvis__vis | 0.223 | [0.123, 0.338] | +0.033 | [-0.018, +0.113] | 0.53 | 0.43 |
| q_amended_proposed__vis | 0.223 | [0.123, 0.338] | +0.033 | [-0.018, +0.113] | 0.53 | 0.43 |
| q_endonly_proposed__vis | 0.223 | [0.119, 0.338] | +0.033 | [-0.018, +0.113] | 0.53 | 0.43 |
| q_amended_prereg__geom | 0.232 | [0.115, 0.354] | +0.042 | [-0.041, +0.137] | 0.62 | 0.59 |
| q_endonly_prereg__geom | 0.232 | [0.117, 0.354] | +0.042 | [-0.041, +0.133] | 0.62 | 0.59 |
| q_amended_lastvis__geom | 0.312 | [0.204, 0.415] | +0.122 | [+0.064, +0.190] | 0.95 | 0.84 |
| q_endonly_lastvis__geom | 0.312 | [0.204, 0.415] | +0.122 | [+0.063, +0.190] | 0.95 | 0.84 |
| q_amended_proposed__geom | 0.312 | [0.208, 0.415] | +0.122 | [+0.063, +0.190] | 0.95 | 0.84 |
| q_endonly_proposed__geom | 0.312 | [0.204, 0.412] | +0.122 | [+0.063, +0.190] | 0.95 | 0.84 |

## turning_on_radio: 20 scenes with 3 attempts
- scenes where all attempts have equal true q: 10 of 20
- Random 0.300 [0.167, 0.433]; Perfect 0.550 [0.350, 0.750]

| estimated-q variant | Classifier | 95% CI | Classifier - Random | 95% CI | picks a max-q attempt | Spearman(est, true) |
|---|---|---|---|---|---|---|
| q_amended_prereg__vis | 0.300 | [0.167, 0.450] | +0.000 | [+0.000, +0.000] | 0.75 | nan |
| q_endonly_prereg__vis | 0.300 | [0.167, 0.433] | +0.000 | [+0.000, +0.000] | 0.75 | nan |
| q_amended_lastvis__vis | 0.300 | [0.167, 0.433] | +0.000 | [+0.000, +0.000] | 0.75 | nan |
| q_endonly_lastvis__vis | 0.300 | [0.167, 0.433] | +0.000 | [+0.000, +0.000] | 0.75 | nan |
| q_amended_proposed__vis | 0.300 | [0.167, 0.433] | +0.000 | [+0.000, +0.000] | 0.75 | nan |
| q_endonly_proposed__vis | 0.300 | [0.167, 0.450] | +0.000 | [+0.000, +0.000] | 0.75 | nan |
| q_amended_prereg__geom | 0.300 | [0.167, 0.434] | +0.000 | [+0.000, +0.000] | 0.75 | nan |
| q_endonly_prereg__geom | 0.300 | [0.167, 0.433] | +0.000 | [+0.000, +0.000] | 0.75 | nan |
| q_amended_lastvis__geom | 0.300 | [0.167, 0.450] | +0.000 | [+0.000, +0.000] | 0.75 | nan |
| q_endonly_lastvis__geom | 0.300 | [0.167, 0.450] | +0.000 | [+0.000, +0.000] | 0.75 | nan |
| q_amended_proposed__geom | 0.300 | [0.167, 0.433] | +0.000 | [+0.000, +0.000] | 0.75 | nan |
| q_endonly_proposed__geom | 0.300 | [0.167, 0.450] | +0.000 | [+0.000, +0.000] | 0.75 | nan |

