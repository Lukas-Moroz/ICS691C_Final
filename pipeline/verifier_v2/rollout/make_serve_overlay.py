"""Build rollout/serve_overlay/scripts/task_mapping.json = the team's pi0.5 task_mapping.json (50 trained tasks,
entries copied verbatim) + entries for tasks the checkpoint was NOT trained on, whose prompt comes from the team's
100-task prompt table (og/src/challenge_experiments/quest_teleop/task_prompts.json).

Why: the pi0.5 server's B1KPolicyWrapper reads "scripts/task_mapping.json" relative to its working directory and
raises KeyError for any task outside the 50 (task 67 boxing_food_after_dinner is one of them). serve_shadow.sh runs
the UNCHANGED server from serve_overlay/ as working directory, so no team file is edited.
Stdlib only; run with any python3:  python3 make_serve_overlay.py [extra_task ...]
"""

import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TEAM_MAP = "/mnt/lustre/koa/scratch/lmoroz/og/pi05/openpi-comet-b1k/scripts/task_mapping.json"
PROMPTS = "/mnt/lustre/koa/scratch/lmoroz/og/src/challenge_experiments/quest_teleop/task_prompts.json"
TASK_CSV = "/mnt/lustre/koa/scratch/lmoroz/og/data/2026-challenge-task-instances/metadata/B100_task_misc.csv"
OUT = os.path.join(HERE, "serve_overlay", "scripts", "task_mapping.json")


def task_index(name):
    import csv

    with open(TASK_CSV) as f:
        for row in csv.reader(f):
            if len(row) > 1 and row[1] == name:
                return int(row[0])
    raise KeyError(name)


def main(extra):
    team = json.load(open(TEAM_MAP))
    prompts = json.load(open(PROMPTS))
    out = dict(team)
    added = {}
    for name in extra:
        if name in team:
            continue
        out[name] = {"task_index": task_index(name), "task": prompts[name]["task"], "skill": [],
                     "_note": "added by verifier_v2/rollout/make_serve_overlay.py; NOT a pi0.5 training task"}
        added[name] = out[name]
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(out, f, indent=4)
    prov = {"team_task_mapping": TEAM_MAP, "team_sha256": hashlib.sha256(open(TEAM_MAP, "rb").read()).hexdigest(),
            "prompt_table": PROMPTS, "prompt_table_sha256": hashlib.sha256(open(PROMPTS, "rb").read()).hexdigest(),
            "n_team_entries": len(team), "added": added,
            "overlay_sha256": hashlib.sha256(open(OUT, "rb").read()).hexdigest()}
    with open(os.path.join(HERE, "serve_overlay", "PROVENANCE.json"), "w") as f:
        json.dump(prov, f, indent=1)
    print(json.dumps(prov, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:] or ["boxing_food_after_dinner"])
