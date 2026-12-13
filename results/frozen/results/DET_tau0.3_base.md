# Best-of-K results (/mnt/lustre/koa/scratch/lmoroz/BEHAVIOR-1K-lukas-testing/predicate_classifier/verifier_v2/bestofk/final/scored/detall_tau0.3_base)

K = 3; attempts = first 3 episodes per scene by start time. True q = evaluator q_score.final.

## collecting_childrens_toys: 10 scenes with 3 attempts
- scenes where all attempts have equal true q: 1 of 10
- Random 0.486 [0.338, 0.610]; Perfect 0.643 [0.457, 0.786]

| estimated-q variant | Classifier | 95% CI | Classifier - Random | 95% CI | picks a max-q attempt | Spearman(est, true) |
|---|---|---|---|---|---|---|
| q_amended_prereg | 0.524 | [0.367, 0.671] | +0.038 | [-0.000, +0.090] | 0.57 | -0.05 |
| q_endonly_prereg | 0.524 | [0.367, 0.676] | +0.038 | [-0.000, +0.090] | 0.57 | -0.05 |
| q_amended_lastvis | 0.600 | [0.407, 0.757] | +0.114 | [+0.055, +0.176] | 0.73 | 0.76 |
| q_endonly_lastvis | 0.600 | [0.407, 0.757] | +0.114 | [+0.055, +0.176] | 0.73 | 0.76 |
| q_amended_proposed | 0.600 | [0.414, 0.757] | +0.114 | [+0.055, +0.176] | 0.73 | 0.76 |
| q_endonly_proposed | 0.600 | [0.414, 0.757] | +0.114 | [+0.055, +0.176] | 0.73 | 0.76 |
| q_amended_prereg__detvis | 0.514 | [0.357, 0.667] | +0.029 | [-0.029, +0.090] | 0.57 | 0.04 |
| q_endonly_prereg__detvis | 0.514 | [0.352, 0.667] | +0.029 | [-0.029, +0.090] | 0.57 | 0.04 |
| q_amended_lastvis__detvis | 0.560 | [0.390, 0.719] | +0.074 | [+0.024, +0.136] | 0.65 | 0.79 |
| q_endonly_lastvis__detvis | 0.560 | [0.390, 0.719] | +0.074 | [+0.014, +0.136] | 0.65 | 0.79 |
| q_amended_proposed__detvis | 0.560 | [0.393, 0.719] | +0.074 | [+0.014, +0.136] | 0.65 | 0.79 |
| q_endonly_proposed__detvis | 0.560 | [0.386, 0.719] | +0.074 | [+0.014, +0.136] | 0.65 | 0.79 |
| q_amended_prereg__detgeom | 0.514 | [0.343, 0.676] | +0.029 | [-0.000, +0.076] | 0.53 | 0.37 |
| q_endonly_prereg__detgeom | 0.514 | [0.343, 0.671] | +0.029 | [-0.000, +0.081] | 0.53 | 0.37 |
| q_amended_lastvis__detgeom | 0.617 | [0.424, 0.779] | +0.131 | [+0.069, +0.193] | 0.82 | 0.91 |
| q_endonly_lastvis__detgeom | 0.617 | [0.421, 0.781] | +0.131 | [+0.067, +0.193] | 0.82 | 0.91 |
| q_amended_proposed__detgeom | 0.617 | [0.421, 0.776] | +0.131 | [+0.069, +0.195] | 0.82 | 0.90 |
| q_endonly_proposed__detgeom | 0.617 | [0.421, 0.779] | +0.131 | [+0.069, +0.195] | 0.82 | 0.90 |

## picking_up_toys: 20 scenes with 3 attempts
- scenes where all attempts have equal true q: 5 of 20
- Random 0.292 [0.189, 0.394]; Perfect 0.500 [0.350, 0.642]

| estimated-q variant | Classifier | 95% CI | Classifier - Random | 95% CI | picks a max-q attempt | Spearman(est, true) |
|---|---|---|---|---|---|---|
| q_amended_prereg | 0.261 | [0.142, 0.383] | -0.031 | [-0.097, +0.033] | 0.49 | 0.08 |
| q_endonly_prereg | 0.267 | [0.153, 0.386] | -0.025 | [-0.094, +0.042] | 0.53 | 0.04 |
| q_amended_lastvis | 0.419 | [0.276, 0.556] | +0.128 | [+0.061, +0.207] | 0.72 | 0.47 |
| q_endonly_lastvis | 0.417 | [0.271, 0.558] | +0.125 | [+0.058, +0.203] | 0.70 | 0.41 |
| q_amended_proposed | 0.419 | [0.276, 0.562] | +0.128 | [+0.063, +0.208] | 0.72 | 0.46 |
| q_endonly_proposed | 0.417 | [0.275, 0.558] | +0.125 | [+0.058, +0.204] | 0.70 | 0.39 |
| q_amended_prereg__detvis | 0.258 | [0.142, 0.381] | -0.033 | [-0.100, +0.031] | 0.48 | 0.12 |
| q_endonly_prereg__detvis | 0.267 | [0.150, 0.392] | -0.025 | [-0.094, +0.042] | 0.51 | 0.07 |
| q_amended_lastvis__detvis | 0.349 | [0.231, 0.465] | +0.057 | [+0.008, +0.124] | 0.60 | 0.54 |
| q_endonly_lastvis__detvis | 0.349 | [0.233, 0.467] | +0.057 | [+0.008, +0.124] | 0.60 | 0.54 |
| q_amended_proposed__detvis | 0.349 | [0.231, 0.467] | +0.057 | [+0.008, +0.122] | 0.60 | 0.54 |
| q_endonly_proposed__detvis | 0.349 | [0.233, 0.467] | +0.057 | [+0.008, +0.125] | 0.60 | 0.54 |
| q_amended_prereg__detgeom | 0.286 | [0.150, 0.428] | -0.006 | [-0.075, +0.061] | 0.55 | 0.09 |
| q_endonly_prereg__detgeom | 0.292 | [0.158, 0.425] | +0.000 | [-0.072, +0.067] | 0.58 | 0.08 |
| q_amended_lastvis__detgeom | 0.403 | [0.250, 0.556] | +0.111 | [+0.033, +0.199] | 0.66 | 0.46 |
| q_endonly_lastvis__detgeom | 0.403 | [0.250, 0.557] | +0.111 | [+0.032, +0.201] | 0.66 | 0.40 |
| q_amended_proposed__detgeom | 0.403 | [0.253, 0.560] | +0.111 | [+0.035, +0.201] | 0.66 | 0.44 |
| q_endonly_proposed__detgeom | 0.403 | [0.251, 0.554] | +0.111 | [+0.032, +0.200] | 0.66 | 0.38 |

## picking_up_trash: 20 scenes with 3 attempts
- scenes where all attempts have equal true q: 9 of 20
- Random 0.161 [0.094, 0.233]; Perfect 0.333 [0.200, 0.483]

| estimated-q variant | Classifier | 95% CI | Classifier - Random | 95% CI | picks a max-q attempt | Spearman(est, true) |
|---|---|---|---|---|---|---|
| q_amended_prereg | 0.161 | [0.094, 0.233] | +0.000 | [+0.000, +0.000] | 0.67 | nan |
| q_endonly_prereg | 0.161 | [0.094, 0.233] | +0.000 | [+0.000, +0.000] | 0.67 | nan |
| q_amended_lastvis | 0.167 | [0.089, 0.256] | +0.006 | [-0.033, +0.050] | 0.68 | 0.03 |
| q_endonly_lastvis | 0.167 | [0.089, 0.256] | +0.006 | [-0.033, +0.050] | 0.68 | 0.03 |
| q_amended_proposed | 0.167 | [0.089, 0.256] | +0.006 | [-0.033, +0.050] | 0.68 | 0.03 |
| q_endonly_proposed | 0.167 | [0.089, 0.256] | +0.006 | [-0.033, +0.050] | 0.68 | 0.03 |
| q_amended_prereg__detvis | 0.161 | [0.094, 0.228] | +0.000 | [+0.000, +0.000] | 0.67 | nan |
| q_endonly_prereg__detvis | 0.161 | [0.094, 0.228] | +0.000 | [+0.000, +0.000] | 0.67 | nan |
| q_amended_lastvis__detvis | 0.161 | [0.083, 0.244] | +0.000 | [-0.039, +0.044] | 0.67 | 0.10 |
| q_endonly_lastvis__detvis | 0.161 | [0.083, 0.244] | +0.000 | [-0.039, +0.044] | 0.67 | 0.10 |
| q_amended_proposed__detvis | 0.161 | [0.083, 0.244] | +0.000 | [-0.039, +0.044] | 0.67 | 0.10 |
| q_endonly_proposed__detvis | 0.161 | [0.089, 0.244] | +0.000 | [-0.039, +0.044] | 0.67 | 0.10 |
| q_amended_prereg__detgeom | 0.161 | [0.094, 0.233] | +0.000 | [+0.000, +0.000] | 0.67 | nan |
| q_endonly_prereg__detgeom | 0.161 | [0.094, 0.228] | +0.000 | [+0.000, +0.000] | 0.67 | nan |
| q_amended_lastvis__detgeom | 0.167 | [0.089, 0.256] | +0.006 | [-0.033, +0.050] | 0.68 | 0.03 |
| q_endonly_lastvis__detgeom | 0.167 | [0.089, 0.256] | +0.006 | [-0.033, +0.050] | 0.68 | 0.03 |
| q_amended_proposed__detgeom | 0.167 | [0.089, 0.256] | +0.006 | [-0.033, +0.050] | 0.68 | 0.03 |
| q_endonly_proposed__detgeom | 0.167 | [0.089, 0.256] | +0.006 | [-0.033, +0.050] | 0.68 | 0.03 |

## preparing_lunch_box: 20 scenes with 3 attempts
- scenes where all attempts have equal true q: 2 of 20
- Random 0.269 [0.206, 0.331]; Perfect 0.425 [0.342, 0.500]

| estimated-q variant | Classifier | 95% CI | Classifier - Random | 95% CI | picks a max-q attempt | Spearman(est, true) |
|---|---|---|---|---|---|---|
| q_amended_prereg | 0.269 | [0.206, 0.333] | +0.000 | [+0.000, +0.000] | 0.52 | nan |
| q_endonly_prereg | 0.269 | [0.206, 0.331] | +0.000 | [+0.000, +0.000] | 0.52 | nan |
| q_amended_lastvis | 0.389 | [0.294, 0.479] | +0.119 | [+0.068, +0.174] | 0.82 | 0.64 |
| q_endonly_lastvis | 0.383 | [0.285, 0.475] | +0.114 | [+0.060, +0.174] | 0.80 | 0.61 |
| q_amended_proposed | 0.389 | [0.296, 0.479] | +0.119 | [+0.068, +0.176] | 0.82 | 0.64 |
| q_endonly_proposed | 0.383 | [0.283, 0.476] | +0.114 | [+0.060, +0.174] | 0.80 | 0.61 |
| q_amended_prereg__detvis | 0.269 | [0.206, 0.331] | +0.000 | [+0.000, +0.000] | 0.52 | nan |
| q_endonly_prereg__detvis | 0.269 | [0.206, 0.331] | +0.000 | [+0.000, +0.000] | 0.52 | nan |
| q_amended_lastvis__detvis | 0.385 | [0.293, 0.472] | +0.115 | [+0.063, +0.171] | 0.79 | 0.67 |
| q_endonly_lastvis__detvis | 0.379 | [0.282, 0.468] | +0.110 | [+0.056, +0.168] | 0.78 | 0.65 |
| q_amended_proposed__detvis | 0.385 | [0.294, 0.471] | +0.115 | [+0.065, +0.169] | 0.79 | 0.67 |
| q_endonly_proposed__detvis | 0.379 | [0.285, 0.469] | +0.110 | [+0.054, +0.168] | 0.78 | 0.65 |
| q_amended_prereg__detgeom | 0.269 | [0.208, 0.333] | +0.000 | [+0.000, +0.000] | 0.52 | nan |
| q_endonly_prereg__detgeom | 0.269 | [0.206, 0.333] | +0.000 | [+0.000, +0.000] | 0.52 | nan |
| q_amended_lastvis__detgeom | 0.353 | [0.261, 0.447] | +0.083 | [+0.028, +0.144] | 0.70 | 0.55 |
| q_endonly_lastvis__detgeom | 0.358 | [0.261, 0.450] | +0.089 | [+0.028, +0.153] | 0.72 | 0.53 |
| q_amended_proposed__detgeom | 0.353 | [0.256, 0.447] | +0.083 | [+0.028, +0.144] | 0.70 | 0.55 |
| q_endonly_proposed__detgeom | 0.358 | [0.261, 0.450] | +0.089 | [+0.031, +0.153] | 0.72 | 0.53 |

## sorting_vegetables: 10 scenes with 3 attempts
- scenes where all attempts have equal true q: 1 of 10
- Random 0.190 [0.121, 0.259]; Perfect 0.315 [0.208, 0.415]

| estimated-q variant | Classifier | 95% CI | Classifier - Random | 95% CI | picks a max-q attempt | Spearman(est, true) |
|---|---|---|---|---|---|---|
| q_amended_prereg | 0.190 | [0.108, 0.274] | -0.000 | [-0.018, +0.021] | 0.43 | -0.05 |
| q_endonly_prereg | 0.190 | [0.108, 0.274] | -0.000 | [-0.018, +0.021] | 0.43 | -0.05 |
| q_amended_lastvis | 0.246 | [0.158, 0.327] | +0.056 | [+0.001, +0.115] | 0.70 | 0.23 |
| q_endonly_lastvis | 0.246 | [0.158, 0.327] | +0.056 | [-0.000, +0.114] | 0.70 | 0.23 |
| q_amended_proposed | 0.246 | [0.154, 0.327] | +0.056 | [-0.001, +0.114] | 0.70 | 0.23 |
| q_endonly_proposed | 0.246 | [0.154, 0.327] | +0.056 | [+0.000, +0.114] | 0.70 | 0.23 |
| q_amended_prereg__detvis | 0.177 | [0.074, 0.303] | -0.013 | [-0.087, +0.082] | 0.32 | -0.00 |
| q_endonly_prereg__detvis | 0.177 | [0.072, 0.300] | -0.013 | [-0.085, +0.085] | 0.32 | -0.00 |
| q_amended_lastvis__detvis | 0.235 | [0.128, 0.350] | +0.045 | [-0.023, +0.132] | 0.55 | 0.23 |
| q_endonly_lastvis__detvis | 0.235 | [0.127, 0.347] | +0.045 | [-0.024, +0.132] | 0.55 | 0.23 |
| q_amended_proposed__detvis | 0.235 | [0.129, 0.353] | +0.045 | [-0.024, +0.132] | 0.55 | 0.23 |
| q_endonly_proposed__detvis | 0.235 | [0.128, 0.353] | +0.045 | [-0.023, +0.132] | 0.55 | 0.23 |
| q_amended_prereg__detgeom | 0.195 | [0.121, 0.277] | +0.005 | [-0.008, +0.023] | 0.50 | 0.23 |
| q_endonly_prereg__detgeom | 0.195 | [0.118, 0.277] | +0.005 | [-0.008, +0.023] | 0.50 | 0.23 |
| q_amended_lastvis__detgeom | 0.226 | [0.141, 0.305] | +0.036 | [-0.005, +0.079] | 0.70 | 0.38 |
| q_endonly_lastvis__detgeom | 0.226 | [0.144, 0.305] | +0.036 | [-0.008, +0.082] | 0.70 | 0.38 |
| q_amended_proposed__detgeom | 0.226 | [0.144, 0.308] | +0.036 | [-0.005, +0.082] | 0.70 | 0.38 |
| q_endonly_proposed__detgeom | 0.226 | [0.144, 0.305] | +0.036 | [-0.005, +0.082] | 0.70 | 0.38 |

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

