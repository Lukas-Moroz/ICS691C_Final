# Best-of-K results (/mnt/lustre/koa/scratch/lmoroz/BEHAVIOR-1K-lukas-testing/predicate_classifier/verifier_v2/bestofk/final/scored/detall_so400m)

K = 3; attempts = first 3 episodes per scene by start time. True q = evaluator q_score.final.

## collecting_childrens_toys: 10 scenes with 3 attempts
- scenes where all attempts have equal true q: 1 of 10
- Random 0.486 [0.338, 0.610]; Perfect 0.643 [0.457, 0.786]

| estimated-q variant | Classifier | 95% CI | Classifier - Random | 95% CI | picks a max-q attempt | Spearman(est, true) |
|---|---|---|---|---|---|---|
| q_amended_prereg | 0.555 | [0.357, 0.721] | +0.069 | [+0.005, +0.131] | 0.72 | 0.53 |
| q_endonly_prereg | 0.583 | [0.367, 0.736] | +0.098 | [+0.024, +0.169] | 0.78 | 0.59 |
| q_amended_lastvis | 0.555 | [0.357, 0.721] | +0.069 | [+0.005, +0.129] | 0.72 | 0.46 |
| q_endonly_lastvis | 0.583 | [0.367, 0.736] | +0.098 | [+0.021, +0.169] | 0.78 | 0.53 |
| q_amended_proposed | 0.548 | [0.355, 0.710] | +0.062 | [-0.000, +0.117] | 0.67 | 0.47 |
| q_endonly_proposed | 0.555 | [0.357, 0.714] | +0.069 | [+0.007, +0.121] | 0.68 | 0.53 |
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
| q_amended_prereg | 0.307 | [0.175, 0.443] | +0.015 | [-0.053, +0.085] | 0.51 | 0.08 |
| q_endonly_prereg | 0.304 | [0.181, 0.436] | +0.013 | [-0.049, +0.067] | 0.51 | 0.13 |
| q_amended_lastvis | 0.294 | [0.157, 0.442] | +0.003 | [-0.072, +0.078] | 0.50 | 0.05 |
| q_endonly_lastvis | 0.294 | [0.164, 0.428] | +0.003 | [-0.065, +0.065] | 0.52 | 0.15 |
| q_amended_proposed | 0.332 | [0.189, 0.482] | +0.040 | [-0.040, +0.129] | 0.53 | 0.06 |
| q_endonly_proposed | 0.315 | [0.181, 0.461] | +0.024 | [-0.050, +0.103] | 0.49 | 0.19 |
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
| q_amended_prereg | 0.175 | [0.100, 0.253] | +0.014 | [-0.014, +0.044] | 0.68 | 0.07 |
| q_endonly_prereg | 0.175 | [0.100, 0.253] | +0.014 | [-0.014, +0.044] | 0.68 | 0.07 |
| q_amended_lastvis | 0.175 | [0.100, 0.253] | +0.014 | [-0.014, +0.044] | 0.68 | 0.05 |
| q_endonly_lastvis | 0.175 | [0.097, 0.253] | +0.014 | [-0.014, +0.044] | 0.68 | 0.05 |
| q_amended_proposed | 0.186 | [0.103, 0.278] | +0.025 | [-0.008, +0.061] | 0.71 | 0.09 |
| q_endonly_proposed | 0.186 | [0.103, 0.275] | +0.025 | [-0.008, +0.061] | 0.71 | 0.09 |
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
| q_amended_prereg | 0.297 | [0.203, 0.394] | +0.028 | [-0.028, +0.083] | 0.51 | 0.28 |
| q_endonly_prereg | 0.311 | [0.206, 0.417] | +0.042 | [-0.028, +0.114] | 0.57 | 0.26 |
| q_amended_lastvis | 0.292 | [0.192, 0.392] | +0.022 | [-0.036, +0.081] | 0.50 | 0.35 |
| q_endonly_lastvis | 0.300 | [0.200, 0.400] | +0.031 | [-0.025, +0.086] | 0.55 | 0.18 |
| q_amended_proposed | 0.292 | [0.200, 0.387] | +0.022 | [-0.029, +0.076] | 0.51 | 0.30 |
| q_endonly_proposed | 0.287 | [0.192, 0.383] | +0.018 | [-0.031, +0.072] | 0.51 | 0.12 |
| q_amended_prereg__detvis | 0.290 | [0.206, 0.375] | +0.021 | [-0.036, +0.078] | 0.53 | 0.05 |
| q_endonly_prereg__detvis | 0.294 | [0.200, 0.389] | +0.025 | [-0.047, +0.100] | 0.53 | 0.07 |
| q_amended_lastvis__detvis | 0.307 | [0.221, 0.392] | +0.038 | [-0.010, +0.090] | 0.60 | 0.17 |
| q_endonly_lastvis__detvis | 0.307 | [0.221, 0.392] | +0.038 | [-0.008, +0.088] | 0.60 | 0.12 |
| q_amended_proposed__detvis | 0.315 | [0.235, 0.390] | +0.046 | [-0.001, +0.094] | 0.64 | 0.16 |
| q_endonly_proposed__detvis | 0.315 | [0.237, 0.392] | +0.046 | [+0.000, +0.094] | 0.64 | 0.09 |
| q_amended_prereg__detgeom | 0.306 | [0.224, 0.390] | +0.036 | [-0.018, +0.087] | 0.61 | 0.16 |
| q_endonly_prereg__detgeom | 0.301 | [0.217, 0.387] | +0.032 | [-0.021, +0.085] | 0.59 | 0.09 |
| q_amended_lastvis__detgeom | 0.276 | [0.186, 0.364] | +0.007 | [-0.051, +0.064] | 0.53 | -0.04 |
| q_endonly_lastvis__detgeom | 0.279 | [0.188, 0.367] | +0.010 | [-0.050, +0.067] | 0.57 | -0.12 |
| q_amended_proposed__detgeom | 0.264 | [0.176, 0.350] | -0.006 | [-0.057, +0.043] | 0.51 | -0.08 |
| q_endonly_proposed__detgeom | 0.279 | [0.192, 0.367] | +0.010 | [-0.049, +0.067] | 0.57 | -0.14 |

## sorting_vegetables: 10 scenes with 3 attempts
- scenes where all attempts have equal true q: 1 of 10
- Random 0.190 [0.121, 0.259]; Perfect 0.315 [0.208, 0.415]

| estimated-q variant | Classifier | 95% CI | Classifier - Random | 95% CI | picks a max-q attempt | Spearman(est, true) |
|---|---|---|---|---|---|---|
| q_amended_prereg | 0.238 | [0.128, 0.356] | +0.049 | [-0.015, +0.133] | 0.60 | 0.43 |
| q_endonly_prereg | 0.238 | [0.128, 0.359] | +0.049 | [-0.018, +0.133] | 0.60 | 0.43 |
| q_amended_lastvis | 0.246 | [0.133, 0.364] | +0.056 | [-0.010, +0.141] | 0.63 | 0.48 |
| q_endonly_lastvis | 0.246 | [0.131, 0.367] | +0.056 | [-0.010, +0.141] | 0.63 | 0.48 |
| q_amended_proposed | 0.209 | [0.113, 0.304] | +0.019 | [-0.044, +0.079] | 0.65 | 0.40 |
| q_endonly_proposed | 0.209 | [0.115, 0.304] | +0.019 | [-0.046, +0.078] | 0.65 | 0.35 |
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
| q_amended_prereg | 0.283 | [0.150, 0.433] | -0.017 | [-0.050, +0.000] | 0.73 | -0.09 |
| q_endonly_prereg | 0.283 | [0.150, 0.433] | -0.017 | [-0.050, +0.000] | 0.73 | -0.09 |
| q_amended_lastvis | 0.283 | [0.150, 0.433] | -0.017 | [-0.050, +0.000] | 0.73 | -0.09 |
| q_endonly_lastvis | 0.283 | [0.150, 0.433] | -0.017 | [-0.050, +0.000] | 0.73 | -0.09 |
| q_amended_proposed | 0.283 | [0.150, 0.433] | -0.017 | [-0.050, +0.000] | 0.73 | -0.09 |
| q_endonly_proposed | 0.283 | [0.150, 0.433] | -0.017 | [-0.050, +0.000] | 0.73 | -0.09 |
| q_amended_prereg__detvis | 0.283 | [0.150, 0.433] | -0.017 | [-0.050, +0.000] | 0.73 | -0.09 |
| q_endonly_prereg__detvis | 0.283 | [0.150, 0.433] | -0.017 | [-0.050, +0.000] | 0.73 | -0.09 |
| q_amended_lastvis__detvis | 0.283 | [0.150, 0.433] | -0.017 | [-0.050, +0.000] | 0.73 | -0.09 |
| q_endonly_lastvis__detvis | 0.283 | [0.150, 0.433] | -0.017 | [-0.050, +0.000] | 0.73 | -0.09 |
| q_amended_proposed__detvis | 0.283 | [0.150, 0.433] | -0.017 | [-0.050, +0.000] | 0.73 | -0.09 |
| q_endonly_proposed__detvis | 0.283 | [0.150, 0.433] | -0.017 | [-0.050, +0.000] | 0.73 | -0.09 |
| q_amended_prereg__detgeom | 0.283 | [0.150, 0.433] | -0.017 | [-0.050, +0.000] | 0.73 | -0.09 |
| q_endonly_prereg__detgeom | 0.283 | [0.150, 0.433] | -0.017 | [-0.050, +0.000] | 0.73 | -0.09 |
| q_amended_lastvis__detgeom | 0.283 | [0.150, 0.433] | -0.017 | [-0.050, +0.000] | 0.73 | -0.09 |
| q_endonly_lastvis__detgeom | 0.283 | [0.150, 0.433] | -0.017 | [-0.050, +0.000] | 0.73 | -0.09 |
| q_amended_proposed__detgeom | 0.283 | [0.150, 0.433] | -0.017 | [-0.050, +0.000] | 0.73 | -0.09 |
| q_endonly_proposed__detgeom | 0.283 | [0.150, 0.433] | -0.017 | [-0.050, +0.000] | 0.73 | -0.09 |

