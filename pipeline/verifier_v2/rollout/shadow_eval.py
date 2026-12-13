"""Shadow-mode entry point: the team's omnigibson/eval/eval.py, unchanged, plus a read-only logger.

Usage (inside the behavior.sif container, exactly like eval.py; every argument is passed through to eval.py):
    python shadow_eval.py --task-name boxing_food_after_dinner --policy websocket --port 8000 \
        --env-wrapper omnigibson.eval.wrappers.RGBDFullResWrapper \
        --robot-config /behavior-src/OmniGibson/omnigibson/eval/r1pro.yaml \
        --instance-indices 0 --write-video --output-dir <OUT>

What it changes, and nothing else (no file of the team is edited; the patch lives only in this process):
  * Evaluator.load_metrics   -> returns the team's metrics + one ShadowLogger (shadow_logger.py) appended last
  * Evaluator.load_task_instance -> calls the original, then tells the logger the instance id (for file naming)
  * optional SHADOW_NO_VIEWER=1 -> gm.RENDER_VIEWER_CAMERA = False (skips rendering the unused 1280x720 viewer
    camera; a GPU-load mitigation, OFF by default so the run matches the team's working eval exactly)
The policy, its observations, actions, wrapper, step cadence, time limit and scoring are untouched.
"""

import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from shadow_logger import ShadowLogger, output_root_from_argv  # noqa: E402

_INSTALLED = False


def _sha256(path):
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except Exception as e:
        return f"error: {e!r}"


def _arg(argv, flag, default=None):
    for i, a in enumerate(argv):
        if a == flag and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith(flag + "="):
            return a.split("=", 1)[1]
    return default


def install(argv=None):
    """Patch the Evaluator class in this process. Idempotent. Returns the shadow output root."""
    global _INSTALLED
    argv = list(sys.argv[1:] if argv is None else argv)
    import omnigibson.eval.evaluator as ev_mod
    from omnigibson.macros import gm

    out_root = output_root_from_argv(argv)
    task = _arg(argv, "--task-name")
    if _INSTALLED:
        return out_root
    if os.environ.get("SHADOW_NO_VIEWER", "0") == "1":
        gm.RENDER_VIEWER_CAMERA = False
        print("[shadow] SHADOW_NO_VIEWER=1 -> gm.RENDER_VIEWER_CAMERA=False", flush=True)

    Evaluator = ev_mod.Evaluator
    orig_load_metrics = Evaluator.load_metrics
    orig_load_task_instance = Evaluator.load_task_instance

    def load_metrics(self):
        metrics = orig_load_metrics(self)
        self._shadow_logger = ShadowLogger(self, out_root, task or str(self.cfg.task.name))
        return list(metrics) + [self._shadow_logger]

    def load_task_instance(self, instance_id):
        out = orig_load_task_instance(self, instance_id)
        if getattr(self, "_shadow_logger", None) is not None:
            self._shadow_logger.set_instance(instance_id)
        return out

    Evaluator.load_metrics = load_metrics
    Evaluator.load_task_instance = load_task_instance
    _INSTALLED = True

    os.makedirs(out_root, exist_ok=True)
    import omnigibson.eval.eval as eval_mod
    import omnigibson.eval.policies as pol_mod

    files = [eval_mod.__file__, ev_mod.__file__, pol_mod.__file__,
             os.path.join(os.path.dirname(ev_mod.__file__), "utils", "network_utils.py"),
             os.path.join(os.path.dirname(ev_mod.__file__), "wrappers", "rgbd_full_res_wrapper.py"),
             os.path.join(HERE, "shadow_logger.py"), os.path.abspath(__file__), os.path.join(HERE, "predicates.json")]
    manifest = {"argv": argv, "task": task, "out_root": out_root,
                "env": {k: os.environ.get(k) for k in ("SLURM_JOB_ID", "CUDA_VISIBLE_DEVICES", "SHADOW_FRAME_EVERY",
                                                         "SHADOW_STATE_EVERY", "SHADOW_WRIST", "SHADOW_NO_VIEWER",
                                                         "SHADOW_PROMPT", "B1K_Q_SAMPLE_INTERVAL", "OMNIGIBSON_HEADLESS")},
                "sha256": {f: _sha256(f) for f in files}}
    with open(os.path.join(out_root, f"launch_{os.getpid()}.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    print(f"[shadow] installed: shadow logs -> {out_root}", flush=True)
    return out_root


def main():
    install()
    import omnigibson.eval.eval as eval_mod

    eval_mod.main()  # parses sys.argv itself, exactly as `python eval.py ...` would


if __name__ == "__main__":
    main()
