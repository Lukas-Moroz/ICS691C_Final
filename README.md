# Picking the Better Robot Attempt: Best-of-K Selection for a Generative Robot Policy with a BDDL Predicate Classifier

ICS 691C final project · Lukas Moroz · University of Hawaiʻi at Mānoa · Fall 2026

**Report:** [`report/ICS691C_Final_Report.pdf`](report/ICS691C_Final_Report.pdf)

## Summary

π0.5 is a vision-language-action model that generates robot action sequences with a flow-matching action expert.
Running it several times on the same household task gives different attempts of different quality. This project
asks whether a learned verifier can pick the better attempt **without the simulator's success signal**, much like
best-of-N sampling with a reward model.

The verifier is a binary classifier of BDDL goal predicates. It reads an object crop and a sentence such as "the
apple is inside the lunch box" and outputs the probability that the sentence holds. It is trained only on
**1,263,233 labelled (crop, atom) examples from 795 human demonstrations of 56 BEHAVIOR-1K tasks**. The labels come
free from the demonstrations' recorded simulator state. The model is a frozen SigLIP image and text encoder plus a
small MLP (one hidden layer, 256 units), chosen by a 20-configuration grid search with leave-one-task-out
cross-validation. The classifier's calls on an episode's first and last frames give an estimate q̂ of the
benchmark's partial-progress score q, and the attempt with the highest q̂ is submitted.

Results come from 344 π0.5 episodes on six tasks, never used for training or tuning. On the five tasks with
`inside` goals, the classifier's pick beats a random attempt when object crops come from simulator poses: it raises
the mean true q by +0.092 to +0.175 and closes 59–100% of the gap to the best attempt (best of 3; every 95%
bootstrap interval is above zero). Three findings limit this result:

- An image-free 2D box-geometry rule on the same poses does as well.
- The classifier fails on the `toggled_on` (radio) task.
- With challenge-legal crops from the OWLv2 open-vocabulary detector at its pre-selected threshold, the gain falls
  to +0.019 to +0.062 and no interval excludes zero.

Reading predicates from pixels works. Locating the objects without the simulator is the open problem.

```mermaid
flowchart LR
  subgraph T["Training: demonstrations only"]
    D["795 demos +<br/>recorded sim state"] --> L["BDDL predicate labels<br/>per frame"] --> C["projected 3D boxes<br/>→ 384×384 crops"] --> M["frozen SigLIP +<br/>MLP head"] --> H["per-predicate<br/>thresholds"]
  end
  subgraph S["Selection: K attempts of π0.5, no success signal"]
    R["K rollouts<br/>(head camera)"] --> Z["localization:<br/>sim poses or OWLv2"] --> F["per-frame<br/>atom calls"] --> Q["q̂ per attempt"] --> P["submit argmax q̂"]
  end
  H --> F
```

## Results

Best of 3 attempts per scene. Crops come from simulator poses; encoder SigLIP so400m. Mean **true** q of the
submitted attempt; 95% paired bootstrap intervals over scenes (10,000 resamples). *Random* is the expected q of a
random attempt; *Perfect* is the best attempt's q.

| Task (scenes) | Random | Classifier | Perfect | Classifier − Random [95% CI] | Gap closed |
|---|---:|---:|---:|---|---:|
| Lunch box (20) | 0.269 | 0.361 | 0.425 | +0.092 [+0.031, +0.156] | 59% |
| Toys (20) | 0.292 | 0.467 | 0.500 | +0.175 [+0.097, +0.261] | 84% |
| Trash (20) | 0.161 | 0.333 | 0.333 | +0.172 [+0.094, +0.256] | 100% |
| Sorting vegetables (10) | 0.190 | 0.308 | 0.315 | +0.118 [+0.056, +0.188] | 94% |
| Collecting toys (10) | 0.486 | 0.621 | 0.643 | +0.136 [+0.081, +0.190] | 86% |
| Radio (20) | 0.300 | 0.300 | 0.550 | +0.000 | 0% |

The other comparisons are in [`results/frozen/`](results/frozen/):

- the secondary SigLIP base encoder;
- the pre-registered frame rule (the rule above was chosen after seeing preliminary results);
- image-free controls (visibility only, 2D box geometry);
- the gain as a function of K;
- detector crops at τ = 0.01 (pre-selected) and τ ∈ {0.1, 0.2, 0.3} (post hoc).

On held-out demonstration tasks, the classifier's out-of-task balanced accuracy / AUROC is 0.888 / 0.948 for `open`,
0.741 / 0.795 for `inside` and 0.594 / 0.624 for `toggled_on`. These are pooled predictions from 10 task-grouped
folds over the 56 training tasks.

## Reproducing the results

### Quick: every table, figure and number in the report (laptop, about 20 seconds, no GPU)

```bash
conda env create -f environment.yml && conda activate bok-ics691c   # or: pip install -r requirements.txt
bash scripts/reproduce.sh                                            # or: make reproduce
```

The script starts from the frozen per-episode outputs in [`data/frozen/`](data/frozen/). It runs the same analysis
code that produced the report on the cluster and writes everything to `outputs/`:

| Output | Contents |
|---|---|
| `outputs/results/` | Best-of-K arms with bootstrap CIs, controls, K-curves, detector results (`.md` and `.csv`), and `CHECKS.md` with 16 consistency checks. One check reproduces the challenge evaluator's q on all 344 episodes. |
| `outputs/paper/` | LaTeX tables, figures and `numbers.tex` (every number quoted in the report) |
| `outputs/hparam/` | The hyperparameter search table and the full ranking of the 20 configurations per encoder |
| `outputs/dataset/` | Training-data statistics, recomputed from the label tables and checked against the deployed model's record |

Finally, `scripts/check_reproduction.py` compares the outputs with the committed references in
[`results/frozen/`](results/frozen/) and [`results/derived/`](results/derived/). It exits non-zero on any
difference. Expected last line: `OK: every regenerated table, number and check matches the frozen results`.
Tested with Python 3.11 and 3.12.

### Full pipeline (cluster)

Stages 1–7 run from demonstrations to scored rollouts: labelling, feature extraction, grid search and training,
policy rollouts, crop tables, detector crops, and selection. Their code is in [`pipeline/`](pipeline/), with a stage
map in [`pipeline/README.md`](pipeline/README.md). These stages need the BEHAVIOR-1K dataset, the OmniGibson simulator
and a GPU cluster. They ran on the University of Hawaiʻi KOA cluster.

## Model and training

| | |
|---|---|
| Input | RGB crop around the objects of one ground atom (union of projected 3D boxes, padded by max(8 px, 25%), resized to 384 × 384), and a template sentence for the atom |
| Representation | L2-normalized SigLIP image embedding *i* and text embedding *t*; head input [*i*, *t*, *i* ⊙ *t*] |
| Head | Linear(3d → 256) → ReLU → Dropout(0.2) → Linear(256 → 1); one head shared by all 8 predicates. The predicate enters only through the text. |
| Output | logit z; σ(z) is the estimated probability that the atom holds. One threshold per predicate turns it into a call. |
| Training | class-weighted binary cross-entropy, AdamW (lr 10⁻³, weight decay 10⁻², batch 256), 20 epochs, no early stopping, seed 0 |
| Selection | 20 configurations × 32 leave-one-task-out folds per encoder, scored by macro balanced accuracy with thresholds calibrated on the other tasks only ([`results/derived/hparam/hparam_search.md`](results/derived/hparam/hparam_search.md)) |
| Data | [`results/derived/dataset/training_data.md`](results/derived/dataset/training_data.md) and [`data/README.md`](data/README.md) |

No rollout was used to train the classifier, select its configuration or set its thresholds. The rollout episodes
serve only as the test set. Fourteen demonstration tasks were reserved and never used. The policy scored q = 0 on
every attempt of the reserved tasks it was tried on, so the test covers new instances of training tasks, not new
tasks.

## Repository layout

```
├── README.md
├── environment.yml, requirements.txt, Makefile   analysis-tier environment and entry points
├── report/                     the written report (PDF)
├── scripts/                    analysis tier: reproduce.sh, hparam_table.py, dataset_stats.py, check_reproduction.py
├── data/
│   ├── README.md               data sources, sizes and provenance
│   └── frozen/                 frozen inputs: scored episodes, evaluator scores, classifier, grid-search results, label tables
├── results/
│   ├── frozen/                 reference outputs of the final pipeline (what the report quotes)
│   └── derived/                hyperparameter-search and training-data tables
└── pipeline/                   full pipeline as run on the cluster (stages 1–7), with PROVENANCE.tsv
```

## Notes

- Simulator poses localize objects in the main experiment. The 2026 BEHAVIOR Challenge forbids privileged state at
  test time, so only the detector experiment is challenge-legal. The challenge also does not allow choosing among
  attempts. The results measure the verifier, not a challenge submission.
- The study's complete working history, including superseded experiments, is in
  [Predicate_Classifier_BEHAVIOR_Challenge](https://github.com/Lukas-Moroz/Predicate_Classifier_BEHAVIOR_Challenge).
  That repository also accompanied an ECE 605 report on the same study. This repository is the cleaned version.
