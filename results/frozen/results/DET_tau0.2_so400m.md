# Best-of-K results (/mnt/lustre/koa/scratch/lmoroz/BEHAVIOR-1K-lukas-testing/predicate_classifier/verifier_v2/bestofk/final/scored/detall_tau0.2_so400m)

K = 3; attempts = first 3 episodes per scene by start time. True q = evaluator q_score.final.

## collecting_childrens_toys: 10 scenes with 3 attempts
- scenes where all attempts have equal true q: 1 of 10
- Random 0.486 [0.338, 0.610]; Perfect 0.643 [0.457, 0.786]

| estimated-q variant | Classifier | 95% CI | Classifier - Random | 95% CI | picks a max-q attempt | Spearman(est, true) |
|---|---|---|---|---|---|---|
| q_amended_prereg | 0.538 | [0.371, 0.690] | +0.052 | [+0.010, +0.105] | 0.57 | 0.17 |
| q_endonly_prereg | 0.538 | [0.376, 0.695] | +0.052 | [+0.010, +0.105] | 0.57 | 0.17 |
| q_amended_lastvis | 0.607 | [0.414, 0.757] | +0.121 | [+0.067, +0.179] | 0.80 | 0.83 |
| q_endonly_lastvis | 0.607 | [0.414, 0.757] | +0.121 | [+0.067, +0.179] | 0.80 | 0.84 |
| q_amended_proposed | 0.607 | [0.421, 0.757] | +0.121 | [+0.067, +0.179] | 0.80 | 0.83 |
| q_endonly_proposed | 0.607 | [0.414, 0.757] | +0.121 | [+0.067, +0.179] | 0.80 | 0.84 |
| q_amended_prereg__detvis | 0.500 | [0.333, 0.662] | +0.014 | [-0.067, +0.090] | 0.50 | 0.08 |
| q_endonly_prereg__detvis | 0.500 | [0.333, 0.662] | +0.014 | [-0.067, +0.090] | 0.50 | 0.08 |
| q_amended_lastvis__detvis | 0.590 | [0.419, 0.731] | +0.105 | [+0.048, +0.167] | 0.78 | 0.75 |
| q_endonly_lastvis__detvis | 0.590 | [0.414, 0.729] | +0.105 | [+0.048, +0.167] | 0.78 | 0.79 |
| q_amended_proposed__detvis | 0.590 | [0.421, 0.729] | +0.105 | [+0.048, +0.167] | 0.78 | 0.75 |
| q_endonly_proposed__detvis | 0.590 | [0.412, 0.731] | +0.105 | [+0.048, +0.169] | 0.78 | 0.79 |
| q_amended_prereg__detgeom | 0.514 | [0.343, 0.676] | +0.029 | [-0.000, +0.076] | 0.53 | 0.37 |
| q_endonly_prereg__detgeom | 0.514 | [0.343, 0.671] | +0.029 | [-0.000, +0.081] | 0.53 | 0.37 |
| q_amended_lastvis__detgeom | 0.590 | [0.405, 0.755] | +0.105 | [+0.043, +0.174] | 0.63 | 0.81 |
| q_endonly_lastvis__detgeom | 0.586 | [0.395, 0.750] | +0.100 | [+0.036, +0.169] | 0.60 | 0.79 |
| q_amended_proposed__detgeom | 0.590 | [0.400, 0.752] | +0.105 | [+0.043, +0.174] | 0.63 | 0.79 |
| q_endonly_proposed__detgeom | 0.586 | [0.395, 0.748] | +0.100 | [+0.036, +0.169] | 0.60 | 0.78 |

## picking_up_toys: 20 scenes with 3 attempts
- scenes where all attempts have equal true q: 5 of 20
- Random 0.292 [0.189, 0.394]; Perfect 0.500 [0.350, 0.642]

| estimated-q variant | Classifier | 95% CI | Classifier - Random | 95% CI | picks a max-q attempt | Spearman(est, true) |
|---|---|---|---|---|---|---|
| q_amended_prereg | 0.251 | [0.143, 0.367] | -0.040 | [-0.103, +0.017] | 0.46 | -0.07 |
| q_endonly_prereg | 0.243 | [0.128, 0.367] | -0.049 | [-0.117, +0.017] | 0.44 | -0.02 |
| q_amended_lastvis | 0.394 | [0.250, 0.536] | +0.103 | [+0.031, +0.189] | 0.64 | 0.44 |
| q_endonly_lastvis | 0.421 | [0.279, 0.558] | +0.129 | [+0.058, +0.208] | 0.70 | 0.47 |
| q_amended_proposed | 0.382 | [0.235, 0.532] | +0.090 | [+0.008, +0.182] | 0.64 | 0.48 |
| q_endonly_proposed | 0.392 | [0.242, 0.542] | +0.100 | [+0.013, +0.192] | 0.65 | 0.51 |
| q_amended_prereg__detvis | 0.282 | [0.176, 0.392] | -0.010 | [-0.075, +0.054] | 0.53 | 0.12 |
| q_endonly_prereg__detvis | 0.258 | [0.146, 0.371] | -0.033 | [-0.108, +0.042] | 0.50 | -0.00 |
| q_amended_lastvis__detvis | 0.349 | [0.231, 0.465] | +0.057 | [+0.008, +0.124] | 0.60 | 0.54 |
| q_endonly_lastvis__detvis | 0.349 | [0.233, 0.467] | +0.057 | [+0.008, +0.124] | 0.60 | 0.54 |
| q_amended_proposed__detvis | 0.349 | [0.231, 0.467] | +0.057 | [+0.008, +0.122] | 0.60 | 0.54 |
| q_endonly_proposed__detvis | 0.349 | [0.233, 0.467] | +0.057 | [+0.008, +0.125] | 0.60 | 0.54 |
| q_amended_prereg__detgeom | 0.282 | [0.149, 0.424] | -0.010 | [-0.081, +0.067] | 0.53 | -0.02 |
| q_endonly_prereg__detgeom | 0.279 | [0.150, 0.417] | -0.012 | [-0.086, +0.065] | 0.53 | -0.04 |
| q_amended_lastvis__detgeom | 0.399 | [0.244, 0.549] | +0.107 | [+0.019, +0.200] | 0.64 | 0.51 |
| q_endonly_lastvis__detgeom | 0.400 | [0.250, 0.550] | +0.108 | [+0.024, +0.201] | 0.65 | 0.49 |
| q_amended_proposed__detgeom | 0.390 | [0.238, 0.546] | +0.099 | [+0.007, +0.197] | 0.64 | 0.49 |
| q_endonly_proposed__detgeom | 0.392 | [0.242, 0.542] | +0.100 | [+0.010, +0.197] | 0.65 | 0.46 |

## picking_up_trash: 20 scenes with 3 attempts
- scenes where all attempts have equal true q: 9 of 20
- Random 0.161 [0.094, 0.233]; Perfect 0.333 [0.200, 0.483]

| estimated-q variant | Classifier | 95% CI | Classifier - Random | 95% CI | picks a max-q attempt | Spearman(est, true) |
|---|---|---|---|---|---|---|
| q_amended_prereg | 0.150 | [0.083, 0.222] | -0.011 | [-0.033, +0.000] | 0.65 | -0.09 |
| q_endonly_prereg | 0.150 | [0.083, 0.222] | -0.011 | [-0.033, +0.000] | 0.65 | -0.09 |
| q_amended_lastvis | 0.161 | [0.083, 0.250] | +0.000 | [-0.067, +0.061] | 0.71 | -0.02 |
| q_endonly_lastvis | 0.161 | [0.083, 0.250] | +0.000 | [-0.067, +0.061] | 0.71 | -0.02 |
| q_amended_proposed | 0.161 | [0.083, 0.250] | +0.000 | [-0.067, +0.061] | 0.71 | -0.02 |
| q_endonly_proposed | 0.161 | [0.083, 0.250] | +0.000 | [-0.067, +0.061] | 0.71 | -0.02 |
| q_amended_prereg__detvis | 0.150 | [0.083, 0.217] | -0.011 | [-0.033, +0.000] | 0.65 | -0.13 |
| q_endonly_prereg__detvis | 0.150 | [0.083, 0.222] | -0.011 | [-0.033, +0.000] | 0.65 | -0.13 |
| q_amended_lastvis__detvis | 0.142 | [0.064, 0.231] | -0.019 | [-0.086, +0.042] | 0.67 | -0.05 |
| q_endonly_lastvis__detvis | 0.142 | [0.064, 0.228] | -0.019 | [-0.086, +0.042] | 0.67 | -0.05 |
| q_amended_proposed__detvis | 0.142 | [0.064, 0.228] | -0.019 | [-0.083, +0.042] | 0.67 | -0.05 |
| q_endonly_proposed__detvis | 0.142 | [0.067, 0.228] | -0.019 | [-0.083, +0.042] | 0.67 | -0.05 |
| q_amended_prereg__detgeom | 0.150 | [0.083, 0.222] | -0.011 | [-0.033, +0.000] | 0.65 | -0.09 |
| q_endonly_prereg__detgeom | 0.150 | [0.083, 0.222] | -0.011 | [-0.033, +0.000] | 0.65 | -0.09 |
| q_amended_lastvis__detgeom | 0.144 | [0.067, 0.233] | -0.017 | [-0.083, +0.050] | 0.68 | -0.10 |
| q_endonly_lastvis__detgeom | 0.144 | [0.067, 0.233] | -0.017 | [-0.089, +0.050] | 0.68 | -0.10 |
| q_amended_proposed__detgeom | 0.144 | [0.067, 0.233] | -0.017 | [-0.083, +0.050] | 0.68 | -0.10 |
| q_endonly_proposed__detgeom | 0.144 | [0.067, 0.233] | -0.017 | [-0.089, +0.044] | 0.68 | -0.10 |

## preparing_lunch_box: 20 scenes with 3 attempts
- scenes where all attempts have equal true q: 2 of 20
- Random 0.269 [0.206, 0.331]; Perfect 0.425 [0.342, 0.500]

| estimated-q variant | Classifier | 95% CI | Classifier - Random | 95% CI | picks a max-q attempt | Spearman(est, true) |
|---|---|---|---|---|---|---|
| q_amended_prereg | 0.281 | [0.214, 0.347] | +0.011 | [+0.000, +0.028] | 0.53 | 0.20 |
| q_endonly_prereg | 0.281 | [0.214, 0.344] | +0.011 | [+0.000, +0.028] | 0.53 | 0.20 |
| q_amended_lastvis | 0.400 | [0.312, 0.483] | +0.131 | [+0.079, +0.183] | 0.85 | 0.74 |
| q_endonly_lastvis | 0.401 | [0.311, 0.485] | +0.132 | [+0.085, +0.186] | 0.88 | 0.74 |
| q_amended_proposed | 0.400 | [0.310, 0.485] | +0.131 | [+0.079, +0.185] | 0.85 | 0.74 |
| q_endonly_proposed | 0.401 | [0.311, 0.483] | +0.132 | [+0.085, +0.185] | 0.88 | 0.74 |
| q_amended_prereg__detvis | 0.281 | [0.214, 0.344] | +0.011 | [+0.000, +0.028] | 0.53 | 0.20 |
| q_endonly_prereg__detvis | 0.281 | [0.214, 0.344] | +0.011 | [+0.000, +0.028] | 0.53 | 0.20 |
| q_amended_lastvis__detvis | 0.367 | [0.279, 0.450] | +0.097 | [+0.032, +0.164] | 0.73 | 0.57 |
| q_endonly_lastvis__detvis | 0.372 | [0.283, 0.457] | +0.103 | [+0.040, +0.165] | 0.78 | 0.58 |
| q_amended_proposed__detvis | 0.367 | [0.281, 0.451] | +0.097 | [+0.032, +0.162] | 0.73 | 0.57 |
| q_endonly_proposed__detvis | 0.372 | [0.285, 0.458] | +0.103 | [+0.040, +0.167] | 0.78 | 0.58 |
| q_amended_prereg__detgeom | 0.275 | [0.211, 0.342] | +0.006 | [+0.000, +0.017] | 0.53 | 0.14 |
| q_endonly_prereg__detgeom | 0.275 | [0.208, 0.342] | +0.006 | [+0.000, +0.017] | 0.53 | 0.14 |
| q_amended_lastvis__detgeom | 0.350 | [0.256, 0.447] | +0.081 | [+0.031, +0.139] | 0.70 | 0.47 |
| q_endonly_lastvis__detgeom | 0.361 | [0.267, 0.453] | +0.092 | [+0.036, +0.150] | 0.76 | 0.49 |
| q_amended_proposed__detgeom | 0.350 | [0.253, 0.447] | +0.081 | [+0.031, +0.139] | 0.70 | 0.47 |
| q_endonly_proposed__detgeom | 0.361 | [0.267, 0.453] | +0.092 | [+0.036, +0.153] | 0.76 | 0.49 |

## sorting_vegetables: 10 scenes with 3 attempts
- scenes where all attempts have equal true q: 1 of 10
- Random 0.190 [0.121, 0.259]; Perfect 0.315 [0.208, 0.415]

| estimated-q variant | Classifier | 95% CI | Classifier - Random | 95% CI | picks a max-q attempt | Spearman(est, true) |
|---|---|---|---|---|---|---|
| q_amended_prereg | 0.177 | [0.100, 0.262] | -0.013 | [-0.056, +0.021] | 0.47 | 0.38 |
| q_endonly_prereg | 0.177 | [0.100, 0.264] | -0.013 | [-0.056, +0.021] | 0.47 | 0.38 |
| q_amended_lastvis | 0.292 | [0.192, 0.392] | +0.103 | [+0.033, +0.179] | 0.90 | 0.59 |
| q_endonly_lastvis | 0.292 | [0.192, 0.400] | +0.103 | [+0.036, +0.179] | 0.90 | 0.59 |
| q_amended_proposed | 0.288 | [0.185, 0.392] | +0.099 | [+0.031, +0.178] | 0.85 | 0.57 |
| q_endonly_proposed | 0.288 | [0.188, 0.392] | +0.099 | [+0.031, +0.179] | 0.85 | 0.57 |
| q_amended_prereg__detvis | 0.117 | [0.051, 0.190] | -0.073 | [-0.119, -0.029] | 0.23 | -0.11 |
| q_endonly_prereg__detvis | 0.117 | [0.051, 0.190] | -0.073 | [-0.121, -0.028] | 0.23 | -0.11 |
| q_amended_lastvis__detvis | 0.233 | [0.128, 0.347] | +0.044 | [-0.013, +0.123] | 0.57 | 0.29 |
| q_endonly_lastvis__detvis | 0.233 | [0.128, 0.345] | +0.044 | [-0.013, +0.124] | 0.57 | 0.29 |
| q_amended_proposed__detvis | 0.233 | [0.129, 0.350] | +0.044 | [-0.013, +0.123] | 0.57 | 0.29 |
| q_endonly_proposed__detvis | 0.233 | [0.129, 0.350] | +0.044 | [-0.013, +0.123] | 0.57 | 0.29 |
| q_amended_prereg__detgeom | 0.195 | [0.121, 0.277] | +0.005 | [-0.008, +0.023] | 0.50 | 0.23 |
| q_endonly_prereg__detgeom | 0.195 | [0.118, 0.277] | +0.005 | [-0.008, +0.023] | 0.50 | 0.23 |
| q_amended_lastvis__detgeom | 0.215 | [0.126, 0.303] | +0.026 | [-0.026, +0.077] | 0.60 | 0.36 |
| q_endonly_lastvis__detgeom | 0.215 | [0.123, 0.305] | +0.026 | [-0.026, +0.079] | 0.60 | 0.36 |
| q_amended_proposed__detgeom | 0.215 | [0.126, 0.303] | +0.026 | [-0.026, +0.079] | 0.60 | 0.36 |
| q_endonly_proposed__detgeom | 0.215 | [0.126, 0.303] | +0.026 | [-0.026, +0.079] | 0.60 | 0.36 |

## turning_on_radio: 20 scenes with 3 attempts
- scenes where all attempts have equal true q: 10 of 20
- Random 0.300 [0.167, 0.433]; Perfect 0.550 [0.350, 0.750]

| estimated-q variant | Classifier | 95% CI | Classifier - Random | 95% CI | picks a max-q attempt | Spearman(est, true) |
|---|---|---|---|---|---|---|
| q_amended_prereg | 0.300 | [0.167, 0.433] | +0.000 | [+0.000, +0.000] | 0.75 | nan |
| q_endonly_prereg | 0.300 | [0.167, 0.433] | +0.000 | [+0.000, +0.000] | 0.75 | nan |
| q_amended_lastvis | 0.300 | [0.167, 0.433] | +0.000 | [+0.000, +0.000] | 0.75 | nan |
| q_endonly_lastvis | 0.300 | [0.167, 0.433] | +0.000 | [+0.000, +0.000] | 0.75 | nan |
| q_amended_proposed | 0.300 | [0.167, 0.433] | +0.000 | [+0.000, +0.000] | 0.75 | nan |
| q_endonly_proposed | 0.300 | [0.167, 0.433] | +0.000 | [+0.000, +0.000] | 0.75 | nan |
| q_amended_prereg__detvis | 0.300 | [0.167, 0.433] | +0.000 | [+0.000, +0.000] | 0.75 | nan |
| q_endonly_prereg__detvis | 0.300 | [0.167, 0.450] | +0.000 | [+0.000, +0.000] | 0.75 | nan |
| q_amended_lastvis__detvis | 0.300 | [0.167, 0.450] | +0.000 | [+0.000, +0.000] | 0.75 | nan |
| q_endonly_lastvis__detvis | 0.300 | [0.167, 0.450] | +0.000 | [+0.000, +0.000] | 0.75 | nan |
| q_amended_proposed__detvis | 0.300 | [0.167, 0.433] | +0.000 | [+0.000, +0.000] | 0.75 | nan |
| q_endonly_proposed__detvis | 0.300 | [0.167, 0.433] | +0.000 | [+0.000, +0.000] | 0.75 | nan |
| q_amended_prereg__detgeom | 0.300 | [0.167, 0.433] | +0.000 | [+0.000, +0.000] | 0.75 | nan |
| q_endonly_prereg__detgeom | 0.300 | [0.167, 0.433] | +0.000 | [+0.000, +0.000] | 0.75 | nan |
| q_amended_lastvis__detgeom | 0.300 | [0.167, 0.433] | +0.000 | [+0.000, +0.000] | 0.75 | nan |
| q_endonly_lastvis__detgeom | 0.300 | [0.167, 0.433] | +0.000 | [+0.000, +0.000] | 0.75 | nan |
| q_amended_proposed__detgeom | 0.300 | [0.167, 0.433] | +0.000 | [+0.000, +0.000] | 0.75 | nan |
| q_endonly_proposed__detgeom | 0.300 | [0.167, 0.433] | +0.000 | [+0.000, +0.000] | 0.75 | nan |

