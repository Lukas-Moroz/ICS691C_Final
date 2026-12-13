# Classifier training data (frozen; equals classifier.json)

- 1,263,233 labelled (crop, atom) rows, 354,187 positive (28.0%); class-weighted loss with pos_weight 2.567.
- 795 human teleoperated demonstrations of 56 BEHAVIOR-1K tasks in 6 house scenes; 735,780 distinct head-camera frames.
- Dropped before training: 227,003 rows flagged occluded or not visible, 146 unlabelled rows; 110,046 rows of held-out demonstration episodes (an earlier protocol's test split) are not used.
- The 14 reserved tasks [11, 23, 52, 76, 79, 82, 83, 84, 85, 86, 87, 88, 89, 96] are absent.

| Predicate | Tasks | Demonstrations | Rows | Positives | Positive share |
|---|---:|---:|---:|---:|---:|
| frozen | 2 | 38 | 54,353 | 6,825 | 0.126 |
| inside | 40 | 340 | 165,817 | 48,809 | 0.294 |
| nextto | 2 | 14 | 18,142 | 13,693 | 0.755 |
| ontop | 2 | 14 | 18,142 | 7,418 | 0.409 |
| open | 25 | 473 | 893,351 | 240,292 | 0.269 |
| toggled_on | 6 | 117 | 77,144 | 29,404 | 0.381 |
| touching | 2 | 14 | 18,142 | 7,583 | 0.418 |
| under | 2 | 14 | 18,142 | 163 | 0.009 |
| **all** | 56 | 795 | 1,263,233 | 354,187 | 0.280 |
