# Can a demonstration-trained predicate classifier pick the better robot attempt?

*Best-of-K on BEHAVIOR-1K. Results as of 2026-12-09. Data, code and logs are in `verifier_v2/bestofk/` on KOA.*

## Question
A robot policy gets K = 3 attempts at the same scene, and the system must submit one of them. We ask whether a
classifier trained only on human demonstrations can judge the attempts well enough to submit a better one than chance.

## Setup
- **Policy:** openpi-comet π0.5 (`pi05-b1kpt50-cs32`, replan every 32 steps).
- **Rollouts:** public_test scenes 301–320 (301–310 for sorting and collecting), 3 independent attempts per scene.
- **Tasks and goals:**

  | Task | Goal atoms | Scenes |
  |---|---|---|
  | preparing_lunch_box | 5 × `inside` + not `open`(fridge) | 20 |
  | picking_up_toys | 6 × `inside` | 20 |
  | picking_up_trash | 3 × `inside` | 20 |
  | turning_on_radio | `toggled_on` | 20 |
  | sorting_vegetables | 13 × `inside`; 3 vegetable groups, each in any of 3 bowls (27 ways) | 10 |
  | collecting_childrens_toys | 7 × `inside`, all in either of 2 bookcases (2 ways) | 10 |

- **Classifier:**
  - A small neural network (MLP) on frozen SigLIP image and query-text features.
  - Main encoder: so400m, chosen before any results. base is the secondary row.
  - Training data: demonstration frames from 56 tasks, including new `inside` labels for every task with an `inside` goal.
  - Thresholds: set per predicate on task-grouped out-of-fold predictions.
  - Out-of-task balanced accuracy for so400m: `inside` 0.74, `open` 0.89, `toggled_on` 0.59.
  - Rollouts are never used for training.
- **Score of an attempt (true q):** the evaluator's `q_score`. This is 1 for success; otherwise it is the share of goal atoms that were false at reset and true at the end. When a goal can be met in several ways, the best way counts.
- **Classifier's estimate of q:** the same formula, with every atom judged by the classifier on head-camera crops.
  - Crops and visibility come from simulator object poses ("oracle localization").
  - An atom earns credit if it is called false at the start and true at the end.
  - The end-of-episode call is a majority vote over the atom's last 10 frames in which it is visible, or the call on the final frame when the atom is visible there.
- **Arms:**
  - Random: the mean true q of the 3 attempts.
  - Classifier: the true q of the attempt with the highest estimate; ties are split.
  - Perfect: the best true q.
- **Statistics:** 95% bootstrap confidence intervals over scenes.

## Bottom line
- **With simulator-pose crops:** the classifier picks clearly better attempts on all five `inside` tasks.
- **With crops from a real detector at its pre-chosen setting:** there is no gain on any task.
- **Stricter detector settings (chosen after seeing results):** some gain returns. Mostly it comes from whether the detector finds both objects at the end, not from the classifier.
- **So localization, not the classifier, is the bottleneck** to using this without simulator access.

## Results with simulator-pose crops (so400m)
Each cell is the mean true q of the submitted attempt.

| Task | Random | Classifier | Classifier − Random [95% CI] | Perfect | Gap closed | Picks a best attempt |
|---|---|---|---|---|---|---|
| Lunch box (20) | 0.269 | 0.361 | +0.092 [+0.033, +0.156] | 0.425 | 59% | 74% of scenes |
| Toys (20) | 0.292 | 0.467 | +0.175 [+0.097, +0.258] | 0.500 | 84% | 85% |
| Trash (20) | 0.161 | 0.333 | +0.172 [+0.094, +0.256] | 0.333 | 100% | 100% |
| Sorting vegetables (10) | 0.190 | 0.308 | +0.118 [+0.059, +0.186] | 0.315 | 94% | 90% |
| Collecting toys (10) | 0.486 | 0.621 | +0.136 [+0.081, +0.190] | 0.643 | 87% | 85% |
| Radio (20) | 0.300 | 0.300 | 0 | 0.550 | 0% | (all attempts tie) |

- **base encoder:** similar results. Lunch box +0.104, toys +0.171, trash +0.142, sorting +0.122, collecting +0.090; every CI excludes 0.
- **End-of-episode atom calls versus simulator truth (so400m):**

  | Task | Accuracy | Recall | Specificity |
  |---|---|---|---|
  | Lunch box | 0.81 | 0.76 | 0.84 |
  | Toys (scenes 301–310) | 0.86 | 0.74 | 0.90 |
  | Trash | 0.93 | 0.90 | 0.93 |

  End-call accuracy is 0.94 for sorting and 0.74 for collecting.

- **Gain grows with K.** Lunch box and trash now have a 4th attempt per scene. Arms are averaged over every K-subset of each scene's attempts.

  | Task | K = 2 | K = 3 | K = 4 [95% CI] | Gap closed at K = 4 |
  |---|---|---|---|---|
  | Lunch box (4 attempts) | +0.081 | +0.111 | +0.128 [+0.065, +0.192] | 59% |
  | Toys (3 attempts) | +0.110 | +0.175 | – | – |
  | Trash (4 attempts) | +0.092 | +0.149 | +0.187 [+0.108, +0.275] | 92% |

  - Cells are Classifier − Random.
  - The K = 3 values averaged over all 4 attempts are close to the main table's first-3-attempts results. So the main result is not a lucky draw of attempts.
  - Toys scenes 311–320 were added after the first toys result (+0.194 on scenes 301–310). On those new scenes alone the gain is about +0.156, and end-of-episode atom calls are 0.80 accurate.
  - On the 4th attempts, which are new episodes, the end-of-episode atom calls are 0.875 accurate for lunch box and 0.90 for trash.

## Results with detector crops (no simulator poses)
- **Setup:** an OWLv2 open-vocabulary detector finds the objects. It chooses both the crops and the frames; simulator truth is used only to score.
- **Primary setting:** the detector threshold chosen on the grounding development set (0.01), fixed before these rollouts. All 244 episodes.

| Task | Classifier − Random, simulator crops | Classifier − Random, detector crops | End-call accuracy, detector crops |
|---|---|---|---|
| Lunch box | +0.092 | +0.022 [−0.029, +0.078] | 0.53 |
| Toys (20 scenes) | +0.175 | +0.040 [−0.042, +0.129] | 0.56 |
| Trash | +0.172 | +0.025 [−0.008, +0.061] | 0.47 |
| Radio | 0 | −0.017 | 0.69 |

- **Why the gain disappears:** at that threshold the detector reports both nouns on 79–100% of frames, while the objects are really on camera on only 21–87%. Most crops show the wrong thing.
- **Stricter thresholds (0.1–0.3, exploratory):**
  - The gain returns for lunch box (+0.10 to +0.13, CI excludes 0) and for toys at 0.3 (+0.144 [+0.074, +0.222], 20 scenes).
  - Classifier-free controls on the same frames do about as well. "Both objects detected near the end" gives lunch box 0.390 vs the classifier's 0.385 at 0.3.
  - So for lunch box the restored signal comes from detection, not from the classifier.
  - Toys at 0.3 is the exception. The classifier (0.436) beats "both detected" (0.349) and detector-box geometry (0.403), but the intervals overlap and the threshold was picked after seeing results.
  - Trash stays at about 0. Its 3 cans are identical, so one detector crop serves all three, and the calls can't tell 1, 2 or 3 cans apart.
- **base encoder:** same pattern.

## What limits the claim
1. **Oracle localization.**
   - A heuristic that never looks at the image does as well: an atom counts as true if the item's projected 2D box lies inside the container's box, using simulator poses.
   - On the same frames, this heuristic matches or beats the classifier: lunch box 0.421, toys 0.469, trash 0.319, sorting 0.312, collecting 0.631.
   - Visibility alone does not: lunch box 0.306 (CI includes 0), sorting +0.033 (CI includes 0), collecting +0.074.
   - So the classifier does read the image. But with simulator poses, geometry alone nearly solves attempt selection for `inside`.
   - The result shows the classifier ranks attempts well when crops come from simulator poses. The detector run above shows it does not yet do so without them.
2. **Frame rule changed after the data were seen.**
   - The pre-registered rule voted over the last 10 frames and counted an unseen atom as not satisfied. It cannot work on these rollouts: the robot usually ends away from the container.
     - Lunch-box atoms are visible in the last 10 frames only 18% of the time.
     - Even a perfect classifier would recognise just 41% of the lunch-box atoms that are true at the end.
   - Radio and the final trash can are worse: success ends the episode on the step it happens, so only the last frame shows it.
   - The rule above was adopted after this visibility analysis and after preliminary classifier results.
   - Under the pre-registered rule the classifier still beats Random on lunch box +0.047 [+0.022, +0.075], toys +0.089 [+0.019, +0.172] and trash +0.156 [+0.078, +0.239].
   - On sorting (+0.033 [−0.046, +0.126]) and collecting (+0.043 [−0.000, +0.095]) the pre-registered rule's gain is not distinguishable from 0.
3. **Radio fails.** On the final frame, the classifier's score is almost the same whether this radio ended on or off. It cannot see the radio's state, and no threshold fixes that.
4. **Seen tasks, small samples.**
   - Demonstrations of all five `inside` tasks are in the classifier's training data; the rollouts and their scenes are new.
   - Sorting and collecting were picked from 10 pilot tasks because the policy made progress on them; the other 8 pilots made none.
   - There are 10 to 20 scenes per task, and the attempts come from a single policy.
5. **No unseen-task result is possible with this policy.**
   - The only held-out tasks the policy was trained on are books (23) and dishes (11).
   - It scores q = 0 on every attempt of both: 8 books episodes, and 2 dishes pilots. All arms tie.

## Next steps
- **Better localization:** a detector that knows when an object is absent, or that tracks objects across frames. This is the step that would make the classifier matter without simulator access.
