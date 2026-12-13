# Best-of-K results (/mnt/lustre/koa/scratch/lmoroz/BEHAVIOR-1K-lukas-testing/predicate_classifier/verifier_v2/bestofk/final/scored/detall_base)

K = 3; attempts = first 3 episodes per scene by start time. True q = evaluator q_score.final.

## collecting_childrens_toys: 10 scenes with 3 attempts
- scenes where all attempts have equal true q: 1 of 10
- Random 0.486 [0.338, 0.610]; Perfect 0.643 [0.457, 0.786]

| estimated-q variant | Classifier | 95% CI | Classifier - Random | 95% CI | picks a max-q attempt | Spearman(est, true) |
|---|---|---|---|---|---|---|
| q_amended_prereg | 0.521 | [0.336, 0.693] | +0.036 | [-0.040, +0.105] | 0.57 | 0.31 |
| q_endonly_prereg | 0.536 | [0.329, 0.714] | +0.050 | [-0.048, +0.138] | 0.60 | 0.28 |
| q_amended_lastvis | 0.507 | [0.307, 0.686] | +0.021 | [-0.060, +0.098] | 0.53 | 0.19 |
| q_endonly_lastvis | 0.536 | [0.336, 0.714] | +0.050 | [-0.048, +0.140] | 0.60 | 0.24 |
| q_amended_proposed | 0.536 | [0.336, 0.714] | +0.050 | [-0.045, +0.140] | 0.60 | 0.28 |
| q_endonly_proposed | 0.536 | [0.336, 0.714] | +0.050 | [-0.048, +0.140] | 0.60 | 0.30 |
| q_amended_prereg__detvis | 0.493 | [0.350, 0.614] | +0.007 | [-0.000, +0.021] | 0.45 | 0.29 |
| q_endonly_prereg__detvis | 0.493 | [0.345, 0.610] | +0.007 | [-0.000, +0.021] | 0.45 | 0.29 |
| q_amended_lastvis__detvis | 0.486 | [0.338, 0.610] | -0.000 | [-0.000, +0.000] | 0.43 | nan |
| q_endonly_lastvis__detvis | 0.486 | [0.338, 0.614] | -0.000 | [-0.000, +0.000] | 0.43 | nan |
| q_amended_proposed__detvis | 0.486 | [0.338, 0.614] | -0.000 | [-0.000, +0.000] | 0.43 | nan |
| q_endonly_proposed__detvis | 0.486 | [0.333, 0.614] | -0.000 | [-0.000, +0.000] | 0.43 | nan |
| q_amended_prereg__detgeom | 0.490 | [0.300, 0.667] | +0.005 | [-0.052, +0.071] | 0.40 | -0.11 |
| q_endonly_prereg__detgeom | 0.486 | [0.300, 0.662] | -0.000 | [-0.057, +0.067] | 0.37 | -0.05 |
| q_amended_lastvis__detgeom | 0.490 | [0.300, 0.667] | +0.005 | [-0.057, +0.067] | 0.40 | -0.11 |
| q_endonly_lastvis__detgeom | 0.486 | [0.295, 0.662] | -0.000 | [-0.062, +0.067] | 0.37 | -0.05 |
| q_amended_proposed__detgeom | 0.490 | [0.305, 0.667] | +0.005 | [-0.052, +0.071] | 0.40 | -0.20 |
| q_endonly_proposed__detgeom | 0.490 | [0.295, 0.667] | +0.005 | [-0.057, +0.071] | 0.33 | -0.12 |

## picking_up_toys: 20 scenes with 3 attempts
- scenes where all attempts have equal true q: 5 of 20
- Random 0.292 [0.189, 0.394]; Perfect 0.500 [0.350, 0.642]

| estimated-q variant | Classifier | 95% CI | Classifier - Random | 95% CI | picks a max-q attempt | Spearman(est, true) |
|---|---|---|---|---|---|---|
| q_amended_prereg | 0.283 | [0.162, 0.408] | -0.008 | [-0.083, +0.060] | 0.53 | -0.02 |
| q_endonly_prereg | 0.300 | [0.175, 0.433] | +0.008 | [-0.056, +0.069] | 0.50 | 0.03 |
| q_amended_lastvis | 0.275 | [0.150, 0.408] | -0.017 | [-0.089, +0.050] | 0.48 | -0.11 |
| q_endonly_lastvis | 0.300 | [0.175, 0.429] | +0.008 | [-0.056, +0.068] | 0.50 | -0.00 |
| q_amended_proposed | 0.256 | [0.136, 0.382] | -0.036 | [-0.114, +0.038] | 0.44 | -0.15 |
| q_endonly_proposed | 0.297 | [0.168, 0.433] | +0.006 | [-0.056, +0.065] | 0.49 | -0.11 |
| q_amended_prereg__detvis | 0.253 | [0.150, 0.356] | -0.039 | [-0.094, +0.010] | 0.46 | -0.10 |
| q_endonly_prereg__detvis | 0.253 | [0.151, 0.358] | -0.039 | [-0.094, +0.010] | 0.46 | -0.10 |
| q_amended_lastvis__detvis | 0.292 | [0.189, 0.397] | +0.000 | [+0.000, +0.000] | 0.52 | nan |
| q_endonly_lastvis__detvis | 0.292 | [0.192, 0.397] | +0.000 | [+0.000, +0.000] | 0.52 | nan |
| q_amended_proposed__detvis | 0.292 | [0.189, 0.394] | +0.000 | [+0.000, +0.000] | 0.52 | nan |
| q_endonly_proposed__detvis | 0.292 | [0.192, 0.397] | +0.000 | [+0.000, +0.000] | 0.52 | nan |
| q_amended_prereg__detgeom | 0.250 | [0.129, 0.375] | -0.042 | [-0.114, +0.036] | 0.38 | 0.02 |
| q_endonly_prereg__detgeom | 0.271 | [0.154, 0.392] | -0.021 | [-0.096, +0.056] | 0.40 | 0.10 |
| q_amended_lastvis__detgeom | 0.296 | [0.167, 0.433] | +0.004 | [-0.076, +0.094] | 0.47 | 0.20 |
| q_endonly_lastvis__detgeom | 0.296 | [0.162, 0.433] | +0.004 | [-0.075, +0.096] | 0.47 | 0.21 |
| q_amended_proposed__detgeom | 0.296 | [0.167, 0.438] | +0.004 | [-0.078, +0.096] | 0.47 | 0.16 |
| q_endonly_proposed__detgeom | 0.296 | [0.163, 0.438] | +0.004 | [-0.078, +0.097] | 0.47 | 0.16 |

## picking_up_trash: 20 scenes with 3 attempts
- scenes where all attempts have equal true q: 9 of 20
- Random 0.161 [0.094, 0.233]; Perfect 0.333 [0.200, 0.483]

| estimated-q variant | Classifier | 95% CI | Classifier - Random | 95% CI | picks a max-q attempt | Spearman(est, true) |
|---|---|---|---|---|---|---|
| q_amended_prereg | 0.197 | [0.100, 0.306] | +0.036 | [-0.017, +0.097] | 0.71 | 0.07 |
| q_endonly_prereg | 0.197 | [0.100, 0.300] | +0.036 | [-0.017, +0.097] | 0.71 | 0.07 |
| q_amended_lastvis | 0.197 | [0.100, 0.303] | +0.036 | [-0.017, +0.097] | 0.71 | 0.04 |
| q_endonly_lastvis | 0.197 | [0.100, 0.306] | +0.036 | [-0.017, +0.097] | 0.71 | 0.04 |
| q_amended_proposed | 0.192 | [0.100, 0.294] | +0.031 | [-0.014, +0.075] | 0.72 | 0.03 |
| q_endonly_proposed | 0.192 | [0.097, 0.295] | +0.031 | [-0.014, +0.078] | 0.72 | 0.03 |
| q_amended_prereg__detvis | 0.161 | [0.094, 0.228] | +0.000 | [+0.000, +0.000] | 0.67 | 0.09 |
| q_endonly_prereg__detvis | 0.161 | [0.094, 0.228] | +0.000 | [+0.000, +0.000] | 0.67 | 0.09 |
| q_amended_lastvis__detvis | 0.161 | [0.094, 0.228] | +0.000 | [+0.000, +0.000] | 0.67 | nan |
| q_endonly_lastvis__detvis | 0.161 | [0.094, 0.228] | +0.000 | [+0.000, +0.000] | 0.67 | nan |
| q_amended_proposed__detvis | 0.161 | [0.094, 0.228] | +0.000 | [+0.000, +0.000] | 0.67 | nan |
| q_endonly_proposed__detvis | 0.161 | [0.094, 0.233] | +0.000 | [+0.000, +0.000] | 0.67 | nan |
| q_amended_prereg__detgeom | 0.181 | [0.094, 0.275] | +0.019 | [-0.031, +0.081] | 0.68 | 0.15 |
| q_endonly_prereg__detgeom | 0.181 | [0.094, 0.272] | +0.019 | [-0.031, +0.081] | 0.68 | 0.15 |
| q_amended_lastvis__detgeom | 0.181 | [0.092, 0.272] | +0.019 | [-0.031, +0.081] | 0.68 | 0.12 |
| q_endonly_lastvis__detgeom | 0.181 | [0.092, 0.272] | +0.019 | [-0.028, +0.078] | 0.68 | 0.12 |
| q_amended_proposed__detgeom | 0.181 | [0.094, 0.272] | +0.019 | [-0.022, +0.058] | 0.68 | 0.14 |
| q_endonly_proposed__detgeom | 0.181 | [0.094, 0.272] | +0.019 | [-0.022, +0.058] | 0.68 | 0.14 |

## preparing_lunch_box: 20 scenes with 3 attempts
- scenes where all attempts have equal true q: 2 of 20
- Random 0.269 [0.206, 0.331]; Perfect 0.425 [0.342, 0.500]

| estimated-q variant | Classifier | 95% CI | Classifier - Random | 95% CI | picks a max-q attempt | Spearman(est, true) |
|---|---|---|---|---|---|---|
| q_amended_prereg | 0.303 | [0.222, 0.389] | +0.033 | [-0.025, +0.097] | 0.55 | 0.40 |
| q_endonly_prereg | 0.294 | [0.206, 0.386] | +0.025 | [-0.036, +0.092] | 0.52 | 0.34 |
| q_amended_lastvis | 0.306 | [0.219, 0.394] | +0.036 | [-0.025, +0.100] | 0.55 | 0.45 |
| q_endonly_lastvis | 0.300 | [0.208, 0.392] | +0.031 | [-0.039, +0.103] | 0.55 | 0.34 |
| q_amended_proposed | 0.293 | [0.200, 0.389] | +0.024 | [-0.044, +0.093] | 0.52 | 0.44 |
| q_endonly_proposed | 0.296 | [0.200, 0.392] | +0.026 | [-0.046, +0.101] | 0.55 | 0.28 |
| q_amended_prereg__detvis | 0.261 | [0.183, 0.340] | -0.008 | [-0.061, +0.042] | 0.47 | 0.02 |
| q_endonly_prereg__detvis | 0.261 | [0.175, 0.354] | -0.008 | [-0.076, +0.064] | 0.44 | -0.00 |
| q_amended_lastvis__detvis | 0.244 | [0.178, 0.311] | -0.025 | [-0.060, +0.007] | 0.44 | 0.13 |
| q_endonly_lastvis__detvis | 0.243 | [0.176, 0.310] | -0.026 | [-0.060, +0.006] | 0.43 | -0.06 |
| q_amended_proposed__detvis | 0.250 | [0.175, 0.326] | -0.019 | [-0.057, +0.019] | 0.46 | 0.13 |
| q_endonly_proposed__detvis | 0.249 | [0.175, 0.326] | -0.021 | [-0.057, +0.018] | 0.45 | -0.04 |
| q_amended_prereg__detgeom | 0.281 | [0.194, 0.369] | +0.011 | [-0.053, +0.069] | 0.55 | 0.04 |
| q_endonly_prereg__detgeom | 0.274 | [0.187, 0.361] | +0.004 | [-0.058, +0.064] | 0.52 | 0.02 |
| q_amended_lastvis__detgeom | 0.256 | [0.164, 0.347] | -0.014 | [-0.081, +0.050] | 0.50 | -0.15 |
| q_endonly_lastvis__detgeom | 0.260 | [0.165, 0.353] | -0.010 | [-0.076, +0.054] | 0.53 | -0.17 |
| q_amended_proposed__detgeom | 0.251 | [0.157, 0.347] | -0.018 | [-0.082, +0.040] | 0.51 | -0.17 |
| q_endonly_proposed__detgeom | 0.256 | [0.162, 0.354] | -0.014 | [-0.076, +0.047] | 0.53 | -0.18 |

## sorting_vegetables: 10 scenes with 3 attempts
- scenes where all attempts have equal true q: 1 of 10
- Random 0.190 [0.121, 0.259]; Perfect 0.315 [0.208, 0.415]

| estimated-q variant | Classifier | 95% CI | Classifier - Random | 95% CI | picks a max-q attempt | Spearman(est, true) |
|---|---|---|---|---|---|---|
| q_amended_prereg | 0.249 | [0.133, 0.364] | +0.059 | [-0.013, +0.141] | 0.73 | 0.11 |
| q_endonly_prereg | 0.249 | [0.138, 0.369] | +0.059 | [-0.013, +0.144] | 0.73 | 0.12 |
| q_amended_lastvis | 0.256 | [0.146, 0.372] | +0.067 | [-0.003, +0.151] | 0.77 | 0.18 |
| q_endonly_lastvis | 0.249 | [0.136, 0.369] | +0.059 | [-0.015, +0.146] | 0.73 | 0.21 |
| q_amended_proposed | 0.265 | [0.146, 0.377] | +0.076 | [+0.003, +0.159] | 0.78 | 0.13 |
| q_endonly_proposed | 0.258 | [0.146, 0.373] | +0.068 | [-0.009, +0.154] | 0.75 | 0.16 |
| q_amended_prereg__detvis | 0.165 | [0.094, 0.238] | -0.024 | [-0.049, -0.005] | 0.40 | -0.32 |
| q_endonly_prereg__detvis | 0.165 | [0.094, 0.237] | -0.024 | [-0.047, -0.004] | 0.40 | -0.33 |
| q_amended_lastvis__detvis | 0.190 | [0.118, 0.259] | +0.000 | [+0.000, +0.000] | 0.47 | nan |
| q_endonly_lastvis__detvis | 0.190 | [0.121, 0.259] | +0.000 | [+0.000, +0.000] | 0.47 | nan |
| q_amended_proposed__detvis | 0.190 | [0.118, 0.259] | +0.000 | [+0.000, +0.000] | 0.47 | nan |
| q_endonly_proposed__detvis | 0.190 | [0.121, 0.259] | +0.000 | [+0.000, +0.000] | 0.47 | nan |
| q_amended_prereg__detgeom | 0.218 | [0.141, 0.295] | +0.028 | [-0.003, +0.074] | 0.60 | 0.15 |
| q_endonly_prereg__detgeom | 0.218 | [0.141, 0.295] | +0.028 | [-0.003, +0.072] | 0.60 | 0.15 |
| q_amended_lastvis__detgeom | 0.218 | [0.141, 0.295] | +0.028 | [-0.003, +0.072] | 0.60 | 0.15 |
| q_endonly_lastvis__detgeom | 0.218 | [0.141, 0.295] | +0.028 | [-0.003, +0.072] | 0.60 | 0.15 |
| q_amended_proposed__detgeom | 0.236 | [0.123, 0.359] | +0.046 | [-0.015, +0.128] | 0.63 | 0.27 |
| q_endonly_proposed__detgeom | 0.236 | [0.126, 0.354] | +0.046 | [-0.015, +0.131] | 0.63 | 0.27 |

## turning_on_radio: 20 scenes with 3 attempts
- scenes where all attempts have equal true q: 10 of 20
- Random 0.300 [0.167, 0.433]; Perfect 0.550 [0.350, 0.750]

| estimated-q variant | Classifier | 95% CI | Classifier - Random | 95% CI | picks a max-q attempt | Spearman(est, true) |
|---|---|---|---|---|---|---|
| q_amended_prereg | 0.300 | [0.167, 0.433] | +0.000 | [+0.000, +0.000] | 0.75 | -0.09 |
| q_endonly_prereg | 0.300 | [0.167, 0.433] | +0.000 | [+0.000, +0.000] | 0.75 | -0.09 |
| q_amended_lastvis | 0.300 | [0.167, 0.433] | +0.000 | [+0.000, +0.000] | 0.75 | -0.09 |
| q_endonly_lastvis | 0.300 | [0.167, 0.433] | +0.000 | [+0.000, +0.000] | 0.75 | -0.09 |
| q_amended_proposed | 0.300 | [0.167, 0.433] | +0.000 | [+0.000, +0.000] | 0.75 | -0.09 |
| q_endonly_proposed | 0.300 | [0.167, 0.433] | +0.000 | [+0.000, +0.000] | 0.75 | -0.09 |
| q_amended_prereg__detvis | 0.300 | [0.167, 0.433] | +0.000 | [+0.000, +0.000] | 0.75 | -0.09 |
| q_endonly_prereg__detvis | 0.300 | [0.167, 0.450] | +0.000 | [+0.000, +0.000] | 0.75 | -0.09 |
| q_amended_lastvis__detvis | 0.300 | [0.167, 0.450] | +0.000 | [+0.000, +0.000] | 0.75 | -0.09 |
| q_endonly_lastvis__detvis | 0.300 | [0.167, 0.450] | +0.000 | [+0.000, +0.000] | 0.75 | -0.09 |
| q_amended_proposed__detvis | 0.300 | [0.167, 0.433] | +0.000 | [+0.000, +0.000] | 0.75 | -0.09 |
| q_endonly_proposed__detvis | 0.300 | [0.167, 0.433] | +0.000 | [+0.000, +0.000] | 0.75 | -0.09 |
| q_amended_prereg__detgeom | 0.300 | [0.167, 0.433] | +0.000 | [+0.000, +0.000] | 0.75 | -0.09 |
| q_endonly_prereg__detgeom | 0.300 | [0.167, 0.433] | +0.000 | [+0.000, +0.000] | 0.75 | -0.09 |
| q_amended_lastvis__detgeom | 0.300 | [0.167, 0.433] | +0.000 | [+0.000, +0.000] | 0.75 | -0.09 |
| q_endonly_lastvis__detgeom | 0.300 | [0.167, 0.433] | +0.000 | [+0.000, +0.000] | 0.75 | -0.09 |
| q_amended_proposed__detgeom | 0.300 | [0.167, 0.433] | +0.000 | [+0.000, +0.000] | 0.75 | -0.09 |
| q_endonly_proposed__detgeom | 0.300 | [0.167, 0.433] | +0.000 | [+0.000, +0.000] | 0.75 | -0.09 |

