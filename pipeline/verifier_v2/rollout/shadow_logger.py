"""Shadow-mode logger for pi0.5 rollouts in OmniGibson (read-only observer; never controls the robot).

Installed by shadow_eval.py as one extra entry in Evaluator.metrics. The team's Evaluator.step() calls
metric.step(env, action, obs, ...) once per env step AFTER it has applied the policy's action and stored the new,
flattened observation in evaluator.obs. This class only READS evaluator.obs / env state and writes files; it never
changes the observation the policy sees, the action, or the simulator state (object-state get_value() calls are cached
per sim step and are the same calls the BDDL termination check already makes for the goal atoms).

Per episode it writes <out_root>/<task>_<instance>_<rollout>/:
    meta.json        provenance, resolved atoms -> object names, camera intrinsics/projection, joint limits
    steps.jsonl      one JSON line per logged step (canonical; written by a background thread, line-buffered;
                     a hard kill loses at most the SHADOW_QUEUE (512) still-queued items)
    steps.parquet    the same table, written at episode end (convenience)
    frames/<cam>/<t:06d>.jpg   RGB frames every SHADOW_FRAME_EVERY steps (+ first and last step)
    summary.json     per-atom transitions, first-true step, final truth, counts
    DONE             written last; its absence means the episode is partial (crash / kill)

Truth values: 1 = true, 0 = false, null = could not be evaluated (missing object, exception). Never folded into 0.

Environment knobs (all optional):
    SHADOW_FRAME_EVERY (3)   write frames every k steps (30 Hz sim -> 10 Hz frames)
    SHADOW_STATE_EVERY (1)   evaluate atoms / write a jsonl line every k steps
    SHADOW_WRIST (1)         also save the two wrist cameras
    SHADOW_JPEG_QUALITY (90)
    SHADOW_PREDICATES        path to predicates.json (default: next to this file)
    SHADOW_QUEUE (512)       max queued write items (back-pressure, never drops)
"""

from __future__ import annotations

import datetime
import fnmatch
import json
import os
import socket
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

UNARY_STATES = {"open": "Open", "toggled_on": "ToggledOn"}
BINARY_STATES = {"inside": "Inside", "ontop": "OnTop", "nextto": "NextTo", "touching": "Touching", "under": "Under"}


def _now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _to_list(x, nd=5):
    """torch / numpy / sequence -> plain rounded list (None on failure)."""
    try:
        if hasattr(x, "detach"):
            x = x.detach().cpu().numpy()
        a = np.asarray(x, dtype=np.float64).reshape(-1)
        return [round(float(v), nd) for v in a]
    except Exception:
        return None


def _jsonable(x, depth=0):
    if depth > 6:
        return str(x)
    if isinstance(x, dict):
        return {str(k): _jsonable(v, depth + 1) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v, depth + 1) for v in x]
    if isinstance(x, (str, int, float, bool)) or x is None:
        return x
    if hasattr(x, "detach") or isinstance(x, np.ndarray) or isinstance(x, np.generic):
        lst = _to_list(x)
        return lst[0] if lst is not None and len(lst) == 1 else lst
    return str(x)


def output_root_from_argv(argv):
    """<eval --output-dir>/shadow, unless SHADOW_DIR is set."""
    if os.environ.get("SHADOW_DIR"):
        return os.path.expanduser(os.environ["SHADOW_DIR"])
    out = "/tmp/b1k_eval"  # eval.py's default
    for i, a in enumerate(argv):
        if a == "--output-dir" and i + 1 < len(argv):
            out = argv[i + 1]
        elif a.startswith("--output-dir="):
            out = a.split("=", 1)[1]
    return os.path.join(os.path.expanduser(out), "shadow")


def _state_classes():
    from omnigibson import object_states as OS  # imported lazily: the module is only needed inside the sim

    return OS


class _AsyncWriter:
    """One background thread does all file I/O (JPEG encode + write, jsonl lines) in FIFO order, so Lustre
    small-file stalls (measured on KOA: median 8 ms, p99 75 ms, max 1.3 s per 100 KB file create) never block the
    simulator step. The bounded queue gives back-pressure instead of dropping data. drain() waits for all items.
    On a hard kill at most `maxsize` queued items are lost (the episode is then partial anyway)."""

    def __init__(self, maxsize=int(os.environ.get("SHADOW_QUEUE", "512"))):
        import queue
        import threading

        self.q = queue.Queue(maxsize=maxsize)
        self.errors = []
        self.t = threading.Thread(target=self._run, name="shadow-writer", daemon=True)
        self.t.start()

    def _run(self):
        import cv2

        while True:
            item = self.q.get()
            try:
                kind = item[0]
                if kind == "jpg":
                    _, path, rgb, quality = item
                    if not cv2.imwrite(path, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), quality]):
                        self.errors.append(f"imwrite returned False: {path}")
                elif kind == "line":
                    _, fh, text = item
                    fh.write(text)
                elif kind == "close":
                    item[1].close()
            except Exception as e:  # never let a write error kill the thread
                self.errors.append(f"{item[0]}: {e!r}")
            finally:
                self.q.task_done()

    def put(self, *item):
        self.q.put(item)

    def drain(self):
        self.q.join()


class ShadowLogger:
    """Duck-typed Evaluator metric: reset(env), step(env, action, obs, reward, terminated, truncated, info), aggregate(env)."""

    def __init__(self, evaluator, out_root, task_name, predicates_path=None, state_classes=None):
        self.ev = evaluator
        self.out_root = out_root
        self.task_name = task_name
        self.frame_every = max(1, int(os.environ.get("SHADOW_FRAME_EVERY", "3")))
        self.state_every = max(1, int(os.environ.get("SHADOW_STATE_EVERY", "1")))
        self.save_wrist = os.environ.get("SHADOW_WRIST", "1") not in ("0", "false", "False")
        self.jpeg_q = int(os.environ.get("SHADOW_JPEG_QUALITY", "90"))
        path = predicates_path or os.environ.get("SHADOW_PREDICATES") or os.path.join(HERE, "predicates.json")
        with open(path) as f:
            allcfg = json.load(f)
        self.pred_cfg = allcfg.get(task_name, {"unary": {}, "binary": {}, "pose_objects": []})
        self.predicates_path = os.path.abspath(path)
        self._OS = state_classes  # injectable for the CPU dry run
        self.instance_id = None
        self.rollouts_opened = {}  # instance_id -> number of episodes opened
        self.pending = False  # a reset happened; open a new episode on the next step
        self.ep = None  # dict with the open episode's handles
        self.render_checked = False
        self.writer = _AsyncWriter()
        os.makedirs(self.out_root, exist_ok=True)
        print(f"[shadow] logger armed: out={self.out_root} task={task_name} frame_every={self.frame_every} "
              f"state_every={self.state_every} wrist={self.save_wrist} predicates={self.predicates_path}", flush=True)

    # ------------------------------------------------------------------ evaluator hooks
    def set_instance(self, instance_id):
        self.instance_id = int(instance_id)

    def reset(self, env):
        if self.ep is not None:
            self._close(env, reason="reset_before_end")
        self._last_summary = None
        self.pending = True

    def step(self, env, action, obs, reward, terminated, truncated, info):
        if self.ep is None:
            if not self.pending:
                return
            self._open(env)
        ep = self.ep
        ep["t"] += 1
        t = ep["t"]
        last = bool(terminated or truncated)
        write_frames = (t == 1) or (t % self.frame_every == 0) or last
        write_state = (t == 1) or (t % self.state_every == 0) or last or write_frames
        if write_state:
            rec = self._record(env, t, info, write_frames)
            rec["terminated"], rec["truncated"] = bool(terminated), bool(truncated)
            self.writer.put("line", ep["f"], json.dumps(rec, separators=(",", ":")) + "\n")
            ep["n_lines"] += 1
        if last:
            try:
                ep["success"] = bool(info.get("done", {}).get("success"))
            except Exception:
                ep["success"] = None
            self._close(env, reason="terminated" if terminated else "truncated")

    def aggregate(self, env):
        last = getattr(self, "_last_summary", None)
        if self.ep is not None:
            last = self._close(env, reason="aggregate")
        return {"shadow": last} if last else {}

    # ------------------------------------------------------------------ episode lifecycle
    def _open(self, env):
        self.pending = False
        inst = self.instance_id if self.instance_id is not None else -1
        r = self.rollouts_opened.get(inst, 0)
        self.rollouts_opened[inst] = r + 1
        name = f"{self.task_name}_{inst}_{r}"
        d = os.path.join(self.out_root, name)
        if os.path.exists(d):  # an earlier (partial or superseded) attempt: keep it, never delete
            tag = "superseded" if os.path.exists(os.path.join(d, "DONE")) else "partial"
            os.rename(d, f"{d}.{tag}-{datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S')}")
        os.makedirs(d)
        cams = self._camera_roles()
        for role in cams:
            os.makedirs(os.path.join(d, "frames", role), exist_ok=True)
        self.atoms = self._resolve_atoms(env)
        self.pose_objs = self._resolve_pose_objects(env)
        meta = {
            "task": self.task_name, "instance_id": inst, "rollout_id": r, "episode": name,
            "start_utc": _now(), "host": socket.gethostname(), "pid": os.getpid(),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "argv": sys.argv, "prompt": os.environ.get("SHADOW_PROMPT"),
            "knobs": {"frame_every": self.frame_every, "state_every": self.state_every, "wrist": self.save_wrist,
                      "jpeg_quality": self.jpeg_q, "predicates_path": self.predicates_path},
            "step_semantics": "t = env steps completed in this episode (1-based, same counter as eval.py 'steps'); the "
                              "record at t holds the action applied at t and the observation/truth AFTER it",
            "atoms": [{"key": a["key"], "pred": a["pred"], "args": a["args"], "objects": a["objects"],
                       "status": a["status"]} for a in self.atoms],
            "pose_objects": {k: v["info"] for k, v in self.pose_objs.items()},
            "cameras": self._camera_meta(cams),
            "goal_conditions": self._goal_strings(env),
            "server_metadata": self._server_metadata(),
            "robot": getattr(getattr(self.ev, "robot", None), "name", None),
        }
        with open(os.path.join(d, "meta.json"), "w") as f:
            json.dump(_jsonable(meta), f, indent=1)
        self.ep = {"dir": d, "name": name, "t": 0, "n_lines": 0, "n_frames": 0, "cams": cams, "t0": time.time(),
                   "f": open(os.path.join(d, "steps.jsonl"), "w", buffering=1), "success": None,
                   "trans": {a["key"]: [] for a in self.atoms}, "prev": {}, "first_true": {}, "pred_ms": 0.0,
                   "last_pinfo_idx": None, "dark_frames": 0}
        self.render_checked = False
        print(f"[shadow] episode open: {d} ({len(self.atoms)} atoms, cameras {list(cams)})", flush=True)

    def _close(self, env, reason):
        ep, self.ep = self.ep, None
        if ep is None:
            return None
        self.writer.put("close", ep["f"])
        t_drain = time.time()
        self.writer.drain()  # every queued frame / line is on disk before summary + DONE
        write_errors, self.writer.errors = list(self.writer.errors), []
        final = ep["prev"]
        summary = {
            "episode": ep["name"], "dir": ep["dir"], "end_reason": reason, "end_utc": _now(),
            "steps": ep["t"], "lines": ep["n_lines"], "frames": ep["n_frames"] - len(write_errors), "success": ep["success"],
            "write_errors": write_errors[:50], "n_write_errors": len(write_errors),
            "drain_s": round(time.time() - t_drain, 2),
            "wall_s": round(time.time() - ep["t0"], 1),
            "pred_ms_mean": round(ep["pred_ms"] / max(1, ep["n_lines"]), 3),
            "final": final, "first_true_step": ep["first_true"], "transitions": ep["trans"],
        }
        with open(os.path.join(ep["dir"], "summary.json"), "w") as f:
            json.dump(_jsonable(summary), f, indent=1)
        try:  # convenience copy; steps.jsonl stays canonical
            import pandas as pd

            rows = [json.loads(line) for line in open(os.path.join(ep["dir"], "steps.jsonl"))]
            df = pd.json_normalize(rows, max_level=1)
            for c in df.columns:  # nested lists / dicts -> JSON text so pyarrow never chokes on ragged objects
                if df[c].dtype == object and df[c].map(lambda v: isinstance(v, (dict, list))).any():
                    df[c] = df[c].map(lambda v: json.dumps(v) if isinstance(v, (dict, list)) else v)
            df.to_parquet(os.path.join(ep["dir"], "steps.parquet"), index=False)
        except Exception as e:
            print(f"[shadow] parquet conversion skipped: {e!r}", flush=True)
        with open(os.path.join(ep["dir"], "DONE"), "w") as f:
            f.write(reason + "\n")
        print(f"[shadow] episode closed ({reason}): {ep['dir']} steps={ep['t']} frames={ep['n_frames']} "
              f"final={final}", flush=True)
        small = {k: summary[k] for k in ("episode", "dir", "steps", "frames", "end_reason")}
        self._last_summary = small
        return small

    # ------------------------------------------------------------------ resolution
    def _scope(self, env):
        try:
            return env.task.object_scope
        except Exception:
            return {}

    def _expand(self, scope, pattern):
        if any(ch in pattern for ch in "*?["):
            return sorted(k for k in scope if fnmatch.fnmatch(k, pattern))
        return [pattern]

    def _resolve_atoms(self, env):
        OS = self._OS or _state_classes()
        scope = self._scope(env)
        atoms, seen = [], set()

        def add(pred, args):
            key = f"{pred}({','.join(args)})"
            if key in seen:
                return
            seen.add(key)
            objs = [scope.get(a) for a in args]
            cls_name = UNARY_STATES.get(pred) or BINARY_STATES.get(pred)
            cls = getattr(OS, cls_name, None) if cls_name else None
            status = "ok"
            if cls is None:
                status = f"unknown_predicate:{pred}"
            elif any(o is None for o in objs):
                status = "missing_object"
            elif not hasattr(objs[0], "states") or cls not in objs[0].states:
                status = "state_absent"
            atoms.append({"key": key, "pred": pred, "args": list(args), "cls": cls, "objs": objs, "status": status,
                          "objects": [getattr(o, "name", None) for o in objs]})

        for pred, lst in (self.pred_cfg.get("unary") or {}).items():
            for pat in lst:
                for a in self._expand(scope, pat):
                    add(pred, [a])
        for pred, pairs in (self.pred_cfg.get("binary") or {}).items():
            for pa, pb in pairs:
                for a in self._expand(scope, pa):
                    for b in self._expand(scope, pb):
                        if a != b:
                            add(pred, [a, b])
        if self.pred_cfg.get("auto_unary", True):  # every scope object with Open / ToggledOn
            for inst in sorted(scope):
                obj = scope[inst]
                states = getattr(obj, "states", None)
                if not isinstance(states, dict) and not hasattr(states, "__contains__"):
                    continue
                for pred, cls_name in UNARY_STATES.items():
                    cls = getattr(OS, cls_name, None)
                    try:
                        if cls is not None and cls in states:
                            add(pred, [inst])
                    except Exception:
                        pass
        return atoms

    def _resolve_pose_objects(self, env):
        scope = self._scope(env)
        pats = list(self.pred_cfg.get("pose_objects") or [])
        out = {}
        for pat in pats:
            for inst in self._expand(scope, pat):
                obj = scope.get(inst)
                info = {"name": getattr(obj, "name", None), "category": getattr(obj, "category", None),
                        "model": getattr(obj, "model", None), "scale": None, "joint_limits": None}
                try:
                    info["scale"] = _to_list(obj.scale)
                except Exception:
                    pass
                try:
                    info["joint_limits"] = {jn: [float(j.lower_limit), float(j.upper_limit)] for jn, j in obj.joints.items()}
                except Exception:
                    pass
                out[inst] = {"obj": obj, "info": info}
        return out

    def _camera_roles(self):
        names = dict(getattr(self.ev, "robot_camera_names", {}) or {})
        roles = {}
        for role in ("head", "left_wrist", "right_wrist"):
            if role in names and (role == "head" or self.save_wrist):
                roles[role] = names[role]
        return roles

    def _sensor(self, cam_name):
        try:
            return self.ev.robot.sensors[cam_name.split("::", 1)[1]]
        except Exception:
            return None

    def _camera_meta(self, cams):
        out = {}
        for role, cam_name in cams.items():
            s = self._sensor(cam_name)
            m = {"obs_key": cam_name + "::rgb"}
            if s is not None:
                for attr in ("image_height", "image_width", "horizontal_aperture", "focal_length"):
                    try:
                        m[attr] = float(getattr(s, attr))
                    except Exception:
                        pass
                try:
                    m["K"] = _to_list(s.intrinsic_matrix)
                except Exception as e:
                    m["K_error"] = repr(e)
                try:
                    p = s.camera_parameters
                    m["cameraProjection"] = _to_list(p["cameraProjection"], 8)
                    m["renderProductResolution"] = _to_list(p["renderProductResolution"])
                except Exception as e:
                    m["params_error"] = repr(e)
            out[role] = m
        return out

    def _goal_strings(self, env):
        try:
            opts = env.task.ground_goal_state_options
            res = []
            for pred in opts[0]:
                fco = getattr(pred, "flattened_condition_options", None)
                res.append(_jsonable(fco) if fco is not None else str(pred))
            return {"n_options": len(opts), "option0": res}
        except Exception as e:
            return {"error": repr(e)}

    def _server_metadata(self):
        for obj in (getattr(self.ev, "policy", None), getattr(getattr(self.ev, "policy", None), "policy", None)):
            if obj is not None and hasattr(obj, "get_server_metadata"):
                try:
                    md = obj.get_server_metadata()
                    if md:
                        return _jsonable(md)
                except Exception:
                    pass
        return None

    # ------------------------------------------------------------------ per-step record
    def _eval_atom(self, a):
        if a["status"] != "ok":
            return None
        try:
            st = a["objs"][0].states[a["cls"]]
            v = st.get_value(*a["objs"][1:]) if len(a["objs"]) > 1 else st.get_value()
            return int(bool(v))
        except Exception:
            return None

    def _record(self, env, t, info, write_frames):
        ep = self.ep
        obs = getattr(self.ev, "obs", None) or {}
        robot = getattr(self.ev, "robot", None)
        rec = {"t": t, "wall": round(time.time(), 3)}
        rec["action"] = _to_list(getattr(self.ev, "robot_action", None))
        rname = getattr(robot, "name", "robot_r1")
        rec["proprio"] = _to_list(obs.get(f"{rname}::proprio")) if hasattr(obs, "get") else None
        try:
            pos, quat = robot.get_position_orientation()
            rec["base_pos"], rec["base_quat"] = _to_list(pos), _to_list(quat)
        except Exception:
            pass
        # truth
        t0 = time.perf_counter()
        pred = {}
        for a in self.atoms:
            v = self._eval_atom(a)
            pred[a["key"]] = v
            prev = ep["prev"].get(a["key"], "unset")
            if prev != "unset" and prev != v:
                ep["trans"][a["key"]].append([t, prev, v])
            if v == 1 and a["key"] not in ep["first_true"]:
                ep["first_true"][a["key"]] = t
            ep["prev"][a["key"]] = v
        ep["pred_ms"] += (time.perf_counter() - t0) * 1000.0
        rec["pred"] = pred
        joints = {}
        for inst, po in self.pose_objs.items():
            try:
                joints[inst] = _to_list(po["obj"].get_joint_positions(), 5)
            except Exception:
                pass
        if joints:
            rec["joints"] = joints
        held = {}
        ag = getattr(robot, "_ag_obj_in_hand", None)
        if isinstance(ag, dict):
            for arm, o in ag.items():
                held[str(arm)] = getattr(o, "name", None) if o is not None else None
        rec["held"] = held
        try:
            gs = info.get("goal_status") if hasattr(info, "get") else None
            if gs is not None:
                rec["goal_sat"] = _jsonable(gs.get("satisfied"))
                rec["goal_unsat"] = _jsonable(gs.get("unsatisfied"))
        except Exception:
            pass
        pinfo = getattr(getattr(self.ev, "policy", None), "last_policy_info", None)
        if pinfo:
            idx = pinfo.get("inference_idx") if hasattr(pinfo, "get") else None
            if idx is None or idx != ep["last_pinfo_idx"]:
                ep["last_pinfo_idx"] = idx
                rec["policy_info"] = _jsonable(pinfo)
        if write_frames:
            rec["frames"], rec["cam"] = self._write_frames(obs, t)
            poses = {}
            for inst, po in self.pose_objs.items():
                o = po["obj"]
                try:
                    p, q = o.get_position_orientation()
                    lo, hi = o.aabb
                    poses[inst] = {"pos": _to_list(p), "quat": _to_list(q), "aabb": _to_list(lo) + _to_list(hi)}
                except Exception:
                    poses[inst] = None
            rec["obj_pose"] = poses
        return rec

    def _write_frames(self, obs, t):
        ep = self.ep
        frames, cam = {}, {}
        for role, cam_name in ep["cams"].items():
            img = obs.get(cam_name + "::rgb") if hasattr(obs, "get") else None
            if img is None:
                frames[role] = None
                continue
            try:
                a = img.detach().cpu().numpy() if hasattr(img, "detach") else np.asarray(img)
                a = a[..., :3]
                if a.dtype != np.uint8:
                    a = np.clip(a * (255.0 if a.max() <= 1.0 else 1.0), 0, 255).astype(np.uint8)
                a = np.array(a, copy=True, order="C")  # private copy: the writer thread encodes it later
                rel = os.path.join("frames", role, f"{t:06d}.jpg")
                self.writer.put("jpg", os.path.join(ep["dir"], rel), a, self.jpeg_q)
                frames[role] = rel  # write failures are listed in summary.json (write_errors)
                ep["n_frames"] += 1
                if role == "head" and not self.render_checked:
                    ep["dark_frames"] += int(float(a.std()) < 2.0)
                    ep.setdefault("head_checked", 0)
                    ep["head_checked"] += 1
                    if ep["head_checked"] >= 5:
                        self.render_checked = True
                        if ep["dark_frames"] >= 5:
                            open(os.path.join(ep["dir"], "RENDER_SUSPECT"), "w").write("first 5 head frames ~uniform\n")
                            print("[shadow] RENDER_SUSPECT: first 5 head frames are uniform (std<2) -- RGB rendering "
                                  "is probably broken on this node", flush=True)
            except Exception as e:
                frames[role] = None
                print(f"[shadow] frame write failed for {role} at t={t}: {e!r}", flush=True)
            s = self._sensor(cam_name)
            if s is not None:
                c = {}
                try:
                    c["view"] = _to_list(s.camera_parameters["cameraViewTransform"], 6)
                except Exception:
                    pass
                try:
                    p, q = s.get_position_orientation()
                    c["pos"], c["quat"] = _to_list(p), _to_list(q)
                except Exception:
                    pass
                cam[role] = c
        return frames, cam
