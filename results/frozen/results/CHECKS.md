# Final pipeline checks

- [PASS] no episode scored twice (oracle so400m)
- [PASS] q_true equals evaluator q_score.final on every episode: 344 episodes
- [PASS] multi-option tasks: max over rebuilt options of sim-truth end share (1 if success) equals evaluator q_true: 60 episodes, mismatches 0 (every goal atom of these tasks is false at reset)
- [PASS] all tasks: evaluator q_true <= sim-truth end share (atoms already true at reset earn no credit): differences only on lunch box: ['preparing_lunch_box'] (fridge closed at reset; `not open(fridge)` earns no q credit)
- [PASS] option counts: {'collecting_childrens_toys': {'min': 2, 'max': 2}, 'picking_up_toys': {'min': 1, 'max': 1}, 'picking_up_trash': {'min': 1, 'max': 1}, 'preparing_lunch_box': {'min': 1, 'max': 1}, 'sorting_vegetables': {'min': 27, 'max': 27}, 'turning_on_radio': {'min': 1, 'max': 1}}
- [PASS] no reserved held-out task in classifier training: 56 training tasks
- [PASS] preparing_lunch_box: every scene has 3 primary attempts: 20 scenes
- [PASS] picking_up_toys: every scene has 3 primary attempts: 20 scenes
- [PASS] picking_up_trash: every scene has 3 primary attempts: 20 scenes
- [PASS] sorting_vegetables: every scene has 3 primary attempts: 10 scenes
- [PASS] collecting_childrens_toys: every scene has 3 primary attempts: 10 scenes
- [PASS] turning_on_radio: every scene has 3 primary attempts: 20 scenes
- [PASS] detector results present for all thresholds: 0.01, 0.1, 0.2, 0.3
- [PASS] classifier open: recomputed pooled OOF bacc matches thresholds.json: 0.8876 vs 0.8876
- [PASS] classifier inside: recomputed pooled OOF bacc matches thresholds.json: 0.7410 vs 0.7410
- [PASS] classifier toggled_on: recomputed pooled OOF bacc matches thresholds.json: 0.5942 vs 0.5942
