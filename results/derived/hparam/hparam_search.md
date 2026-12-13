# Classifier hyperparameter search (frozen)

Grid: 20 configurations per encoder (4 linear + 16 MLP), each fitted on 32 leave-one-task-out folds of the 32-task development pool = 640 fits per encoder, 1280 in total.
Fixed: AdamW, learning rate 0.001, batch size 256, seed 0, class-weighted binary cross-entropy (pos_weight = negatives/positives), constant learning rate.
Objective: macro mean over predicates of the mean per-fold balanced accuracy, where each held-out task's threshold is chosen on the out-of-fold predictions of the other tasks only. Predicates with no held-out fold that has both classes in test and calibration rows (`frozen`, `under`) do not enter the mean. Ties within 0.005 go to higher macro AUROC, then to the simpler model.

| Hyperparameter | Values explored | Scale | Selected (so400m) | Selected (base) |
|---|---|---|---|---|
| Head | linear; MLP (one hidden layer, ReLU) | categorical | MLP | MLP |
| Hidden units (MLP) | {64, 256} | discrete | 256 | 256 |
| Dropout (MLP) | {0.2, 0.5} | linear | 0.2 | 0.5 |
| Weight decay (AdamW) | {1e-4, 1e-2} | log | 0.01 | 0.0001 |
| Epochs (no early stopping) | {5, 20} | discrete | 20 | 20 |
| Learning rate | fixed 0.001 | - | 0.001 | 0.001 |
| Batch size | fixed 256 | - | 256 | 256 |
| Image encoder | SigLIP so400m (primary, fixed in advance); base (secondary) | categorical | so400m | base |

## Ranking, SigLIP so400m (google/siglip-so400m-patch14-384)

| Rank | Configuration | Macro bal. acc. | Macro AUROC |
|---:|---|---:|---:|
| 1 | **A_mlp256_do0.2_wd0.01_ep20** | 0.6192 | 0.7231 |
| 2 | A_mlp256_do0.2_wd0.01_ep5 | 0.6151 | 0.6806 |
| 3 | A_mlp256_do0.2_wd0.0001_ep20 | 0.6135 | 0.6896 |
| 4 | A_mlp256_do0.5_wd0.0001_ep20 | 0.6131 | 0.6986 |
| 5 | A_mlp64_do0.2_wd0.0001_ep20 | 0.6110 | 0.6619 |
| 6 | A_linear_wd0.0001_ep20 | 0.6109 | 0.6241 |
| 7 | A_mlp64_do0.2_wd0.01_ep5 | 0.6089 | 0.6695 |
| 8 | A_linear_wd0.01_ep20 | 0.6087 | 0.6212 |
| 9 | A_mlp64_do0.5_wd0.01_ep5 | 0.6085 | 0.6570 |
| 10 | A_mlp64_do0.2_wd0.0001_ep5 | 0.6068 | 0.6670 |
| 11 | A_mlp256_do0.2_wd0.0001_ep5 | 0.6057 | 0.6673 |
| 12 | A_mlp64_do0.5_wd0.0001_ep5 | 0.6053 | 0.6625 |
| 13 | A_mlp256_do0.5_wd0.01_ep20 | 0.6038 | 0.6841 |
| 14 | A_mlp64_do0.2_wd0.01_ep20 | 0.6037 | 0.6779 |
| 15 | A_mlp256_do0.5_wd0.01_ep5 | 0.6018 | 0.6846 |
| 16 | A_linear_wd0.0001_ep5 | 0.6015 | 0.6143 |
| 17 | A_mlp256_do0.5_wd0.0001_ep5 | 0.6005 | 0.6918 |
| 18 | A_linear_wd0.01_ep5 | 0.5990 | 0.6132 |
| 19 | A_mlp64_do0.5_wd0.01_ep20 | 0.5952 | 0.6528 |
| 20 | A_mlp64_do0.5_wd0.0001_ep20 | 0.5945 | 0.6533 |

## Ranking, SigLIP base (google/siglip-base-patch16-384)

| Rank | Configuration | Macro bal. acc. | Macro AUROC |
|---:|---|---:|---:|
| 1 | **A_mlp256_do0.5_wd0.0001_ep20** | 0.5956 | 0.6406 |
| 2 | A_mlp256_do0.2_wd0.01_ep20 | 0.5861 | 0.6790 |
| 3 | A_mlp256_do0.5_wd0.01_ep20 | 0.5821 | 0.6456 |
| 4 | A_linear_wd0.0001_ep20 | 0.5795 | 0.5984 |
| 5 | A_mlp64_do0.5_wd0.0001_ep5 | 0.5787 | 0.6020 |
| 6 | A_mlp64_do0.2_wd0.0001_ep20 | 0.5782 | 0.6267 |
| 7 | A_mlp256_do0.2_wd0.01_ep5 | 0.5745 | 0.6505 |
| 8 | A_mlp256_do0.2_wd0.0001_ep20 | 0.5736 | 0.6533 |
| 9 | A_linear_wd0.01_ep20 | 0.5732 | 0.5950 |
| 10 | A_mlp64_do0.5_wd0.0001_ep20 | 0.5730 | 0.6042 |
| 11 | A_mlp64_do0.5_wd0.01_ep5 | 0.5725 | 0.6015 |
| 12 | A_mlp64_do0.2_wd0.01_ep5 | 0.5721 | 0.6393 |
| 13 | A_mlp256_do0.2_wd0.0001_ep5 | 0.5717 | 0.6384 |
| 14 | A_mlp64_do0.2_wd0.0001_ep5 | 0.5686 | 0.6369 |
| 15 | A_mlp256_do0.5_wd0.01_ep5 | 0.5680 | 0.6256 |
| 16 | A_mlp256_do0.5_wd0.0001_ep5 | 0.5675 | 0.6301 |
| 17 | A_mlp64_do0.2_wd0.01_ep20 | 0.5658 | 0.6201 |
| 18 | A_linear_wd0.01_ep5 | 0.5637 | 0.5825 |
| 19 | A_linear_wd0.0001_ep5 | 0.5633 | 0.5838 |
| 20 | A_mlp64_do0.5_wd0.01_ep20 | 0.5559 | 0.6072 |
