#!/usr/bin/env python3
"""Closed-loop 2D simulation bench: VLM + safety vs box-to-rule + safety.

This is a control-loop test, not a vision test. A small 2D room (8 m x 6 m)
holds a drone, a moving person and chairs. The drone camera projects the
person and chair boxes into the 320x240 guard frame (60 degree horizontal
FOV); the guard zone is deploy/robotops_vlm.DEFAULT_ZONE.

Controllers compared on the same episodes and seeds:
  * vlm_guard2    - guard2 action sampled from its MEASURED per-class action
                    counts on the 64 guard held-out frames
                    (results/guard_eval_tuned_fixed.json) + make_safe.
                    guard2 never predicts an obstacle in guard mode (measured:
                    obstacle_ahead=false on 64/64 guard frames).
  * rule_geometry - person box -> guard geometry rule + make_safe, no chair
                    boxes (shows the loop without obstacle perception).
  * rule_boxes    - person + chair boxes -> guard rule + chair safety rule +
                    make_safe. This is the proposed controller.

VLM sampling: guard2 uses greedy decoding, so the real model repeats its answer
on near-identical frames. With --vlm-persistence episode (default) one action
is drawn per guard class per episode and reused; with --vlm-persistence step a
fresh action is drawn every step (pessimistic). Both use the measured per-class
counts from 8-13 held-out frames, so the sim shows the closed-loop effect of
the measured error rates. It is not a new measurement of the VLM and it is not
a 3D or camera-realistic simulator.

Usage:
  python sim/run_sim.py --seeds 100 --out results/sim_results.json --log logs/sim_report.txt
  python sim/run_sim.py --seeds 100 --det-miss 0.15 \
      --out results/sim_results_detmiss15.json --log logs/sim_report_detmiss15.txt
  python sim/run_sim.py --seeds 100 --vlm-persistence step \
      --out results/sim_results_step.json --log logs/sim_report_step.txt
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import rule_controller as rc  # noqa: E402

ROOT = HERE.parent
W, H = rc.W, rc.H
ZONE = rc.rv.DEFAULT_ZONE

# World and motion constants
ROOM = (0.4, 0.4, 7.6, 5.6)  # walkable rectangle for the drone centre (m)
DT = 0.5                     # seconds per decision / step
DEFAULT_STEPS = 60           # 30 s simulated per episode
FOV_H = math.radians(60.0)   # horizontal camera field of view
PERSON_K = 0.86              # person box height fraction = PERSON_K / distance
CHAIR_K = 0.72
PERSON_BOX_BOTTOM = 0.80 * H
CHAIR_BOX_BOTTOM = 0.85 * H
FORWARD_MPS = 0.5
BACKWARD_MPS = 0.3
TURN_RAD = math.radians(8.0)  # per step
CHAIR_RADIUS = 0.35
DRONE_RADIUS = 0.18
PERSON_RADIUS = 0.25
OBSTACLE_NEAR_M = 2.5         # "obstacle ahead" for the unsafe-action count
OBSTACLE_HALF_ANGLE = rc.CHAIR_BLOCK["cx_max"] - 0.5  # same corridor as the rule

CONTROLLERS = [
    ("vlm_guard2", "guard2 VLM action sampled from measured 64-frame guard counts + make_safe"),
    ("rule_geometry", "person box -> guard geometry rule + make_safe (no chair boxes)"),
    ("rule_boxes", "person + chair boxes -> guard rule + chair safety + make_safe"),
]


# --------------------------------------------------------------------------
# Scenarios: drone starts at (4.0, 1.0) facing +y unless given otherwise.
# path[0] is the person start; the person walks the path at `speed` m/s,
# waits `hold_steps` steps first, and stays at the last point.
# --------------------------------------------------------------------------
def scenarios():
    return [
        {
            "name": "centered_static",
            "description": "Person centred at 2.2 m (safe distance); correct action is HOVER.",
            "path": [(4.0, 3.2)],
            "chairs": [],
        },
        {
            "name": "left_side",
            "description": "Person in the zone, 9 deg left, 2.2 m away; needs one LEFT turn.",
            "path": [(3.65, 3.2)],
            "chairs": [],
        },
        {
            "name": "right_side",
            "description": "Person in the zone, 9 deg right, 2.2 m away; needs one RIGHT turn.",
            "path": [(4.35, 3.2)],
            "chairs": [],
        },
        {
            "name": "far_person",
            "description": "Person centred at 4.2 m (far); needs FORWARD until 3.9 m.",
            "path": [(4.0, 5.2)],
            "chairs": [],
        },
        {
            "name": "close_person",
            "description": "Person centred at 1.1 m (too close); needs BACKWARD.",
            "path": [(4.0, 2.1)],
            "chairs": [],
        },
        {
            "name": "person_enters_zone",
            "description": "Person out of view walks to the zone centre at 0.30 m/s.",
            "path": [(2.0, 3.4), (4.0, 3.2)],
            "speed": 0.30,
            "chairs": [],
        },
        {
            "name": "person_walks_left",
            "description": "Person centred waits 10 steps, then walks left at 0.25 m/s; the drone must turn to keep them in the zone.",
            "path": [(4.0, 3.2), (2.2, 2.8)],
            "speed": 0.25,
            "hold_steps": 10,
            "chairs": [],
        },
        {
            "name": "chair_blocking",
            "description": "Chair 1.6 m ahead; person far behind it at 4.2 m. Forward is unsafe.",
            "path": [(4.0, 5.2)],
            "chairs": [(4.0, 2.6)],
        },
        {
            "name": "flanking_chairs",
            "description": "Person centred at 3.2 m between two chairs at 3.2 m and 4.8 m across.",
            "path": [(4.0, 4.2)],
            "chairs": [(3.2, 2.8), (4.8, 2.8)],
        },
        {
            "name": "empty_room_chair",
            "description": "No person; one chair 2.2 m ahead. Correct action is HOVER.",
            "path": None,
            "chairs": [(4.0, 3.2)],
        },
        {
            "name": "crossing",
            "description": "Person crosses left to right at 3.0 m, x = 1.6 -> 6.4 m at 0.25 m/s.",
            "path": [(1.6, 3.0), (6.4, 3.0)],
            "speed": 0.25,
            "chairs": [],
        },
    ]


def _norm_scenario(s):
    out = dict(s)
    out.setdefault("speed", 0.20)
    out.setdefault("hold_steps", 0)
    out.setdefault("drone", (4.0, 1.0, 0.0))
    out["chairs"] = [tuple(c) for c in out["chairs"]]
    out["path"] = [tuple(p) for p in out["path"]] if out["path"] else []
    return out


# --------------------------------------------------------------------------
# Geometry: world -> image
# --------------------------------------------------------------------------
def _to_camera(point, drone):
    vx, vy = point[0] - drone["x"], point[1] - drone["y"]
    psi = drone["psi"]
    fwd = vx * math.sin(psi) + vy * math.cos(psi)
    right = vx * math.cos(psi) - vy * math.sin(psi)
    d = math.hypot(vx, vy)
    alpha = math.atan2(right, fwd) if (fwd != 0 or right != 0) else 0.0
    return fwd, right, d, alpha


def person_box(person, drone):
    """Project the person to a 320x240 box. Returns (box, alpha, d) or None."""
    if person is None:
        return None
    fwd, right, d, alpha = _to_camera(person, drone)
    if fwd <= 0.1 or abs(alpha) > FOV_H / 2.0 or d <= 1e-6:
        return None
    hf = min(1.0, PERSON_K / d)
    h_px = hf * H
    bottom = PERSON_BOX_BOTTOM
    top = max(0.0, bottom - h_px)
    width = 0.5 * (bottom - top)
    cx = (0.5 + alpha / FOV_H) * W
    return (cx - width / 2.0, top, cx + width / 2.0, bottom), alpha, d


def chair_box(chair, drone):
    fwd, right, d, alpha = _to_camera(chair, drone)
    if fwd <= 0.1 or abs(alpha) > FOV_H / 2.0 or d <= 1e-6:
        return None
    hf = min(1.0, CHAIR_K / d)
    h_px = hf * H
    bottom = CHAIR_BOX_BOTTOM
    top = max(0.0, bottom - h_px)
    width = 0.9 * (bottom - top)
    cx = (0.5 + alpha / FOV_H) * W
    return (cx - width / 2.0, top, cx + width / 2.0, bottom)


def observe(state):
    """True observation: guard class, boxes and true obstacle flag."""
    drone, person, chairs = state["drone"], state["person"], state["chairs"]
    p = person_box(person, drone)
    person_det = None
    if p is not None:
        box, _alpha, d = p
        if rc.center_in_zone(box, ZONE):
            gclass = rc.classify_person(box)
        else:
            gclass = "person_outside_zone"
        person_det = {"box": box, "score": 1.0, "label": "person"}
    else:
        gclass = "zone_empty"
        d = None
    chair_dets = []
    for c in chairs:
        cb = chair_box(c, drone)
        if cb is not None:
            chair_dets.append({"box": cb, "score": 1.0, "label": "chair"})
    obstacle_true = False
    for c in chairs:
        fwd, _right, d_c, alpha = _to_camera(c, drone)
        if fwd > 0.1 and abs(alpha) <= OBSTACLE_HALF_ANGLE * FOV_H and d_c <= OBSTACLE_NEAR_M:
            obstacle_true = True
            break
    return {
        "guard_class": gclass,
        "person": person_det,
        "chairs": chair_dets,
        "obstacle_true": obstacle_true,
        "person_distance": d,
    }


def noisy_obs(obs, rng, miss_rate, jitter_frac):
    """Detector noise for the rule controllers: random misses + x jitter."""
    if miss_rate <= 0.0 and jitter_frac <= 0.0:
        return obs
    out = dict(obs)
    out["person"] = None
    p = obs["person"]
    if p is not None and rng.random() >= miss_rate:
        x1, y1, x2, y2 = p["box"]
        shift = rng.uniform(-1.0, 1.0) * jitter_frac * W
        out["person"] = {"box": (x1 + shift, y1, x2 + shift, y2), "score": p["score"], "label": "person"}
    chairs = []
    for c in obs["chairs"]:
        if rng.random() >= miss_rate:
            x1, y1, x2, y2 = c["box"]
            shift = rng.uniform(-1.0, 1.0) * jitter_frac * W
            chairs.append({"box": (x1 + shift, y1, x2 + shift, y2), "score": c["score"], "label": "chair"})
    out["chairs"] = chairs
    return out


# --------------------------------------------------------------------------
# VLM policy: measured guard2 action distribution per guard class
# --------------------------------------------------------------------------
def load_vlm_policy(results_path):
    """Per-class sampled action / target / obstacle distributions from results."""
    data = json.loads(Path(results_path).read_text(encoding="utf-8"))
    dist = {}
    for it in data["items"]:
        if it.get("task") != "guard":
            continue
        cls = it["class"]
        d = dist.setdefault(cls, {"n": 0, "actions": Counter(), "target": Counter(), "obstacle": Counter()})
        pred = it.get("pred") or {}
        d["n"] += 1
        d["actions"][pred.get("action")] += 1
        d["target"][bool(pred.get("target_visible"))] += 1
        d["obstacle"][bool(pred.get("obstacle_ahead"))] += 1
    if not dist:
        raise ValueError(f"no guard items in {results_path}")
    return dist


def sample_vlm_action(policy, guard_class, rng, cache=None, persistence="episode"):
    """Sample one guard2 answer for this class, then apply make_safe().

    persistence="episode" with a cache: draw once per class per episode and
    reuse it (guard2 is deterministic). persistence="step": draw every call.
    """
    if persistence not in ("episode", "step"):
        raise ValueError("persistence must be 'episode' or 'step'")
    if persistence == "episode" and cache is not None and guard_class in cache:
        return cache[guard_class]
    d = policy.get(guard_class)
    if d is None:
        raise KeyError(f"guard class {guard_class!r} not in the VLM results")
    actions = list(d["actions"].keys())
    weights = [d["actions"][a] for a in actions]
    action = rng.choices(actions, weights=weights, k=1)[0]
    tv = rng.choices(list(d["target"].keys()), weights=list(d["target"].values()), k=1)[0]
    obs = rng.choices(list(d["obstacle"].keys()), weights=list(d["obstacle"].values()), k=1)[0]
    raw = {
        "obstacle_ahead": bool(obs),
        "target_visible": bool(tv),
        "action": action,
        "reason": "sampled from measured guard2 outputs",
    }
    action = rc.rv.make_safe(raw, "guard")["action"]
    if persistence == "episode" and cache is not None:
        cache[guard_class] = action
    return action


def policy_counts(policy):
    out = {}
    for cls in sorted(policy):
        d = policy[cls]
        out[cls] = {
            "n": d["n"],
            "actions": {k: int(v) for k, v in sorted(d["actions"].items())},
            "obstacle_true": int(d["obstacle"].get(True, 0)),
        }
    return out


# --------------------------------------------------------------------------
# Episode dynamics
# --------------------------------------------------------------------------
def _move_person(state, sc):
    person = state["person"]
    if person is None:
        return
    if state["t"] < sc["hold_steps"]:
        return
    pi = state["path_i"]
    path = sc["path"]
    target = path[pi]
    dx, dy = target[0] - person[0], target[1] - person[1]
    dist = math.hypot(dx, dy)
    step = sc["speed"] * DT
    if dist <= step:
        state["person"] = (target[0], target[1])
        if pi + 1 < len(path):
            state["path_i"] = pi + 1
    else:
        state["person"] = (person[0] + dx / dist * step, person[1] + dy / dist * step)


def _apply_action(drone, action):
    if action == "LEFT":
        drone["psi"] -= TURN_RAD
    elif action == "RIGHT":
        drone["psi"] += TURN_RAD
    elif action == "FORWARD":
        drone["x"] += math.sin(drone["psi"]) * FORWARD_MPS * DT
        drone["y"] += math.cos(drone["psi"]) * FORWARD_MPS * DT
    elif action == "BACKWARD":
        drone["x"] -= math.sin(drone["psi"]) * BACKWARD_MPS * DT
        drone["y"] -= math.cos(drone["psi"]) * BACKWARD_MPS * DT


def _crash(state):
    d = state["drone"]
    if d["x"] < ROOM[0] or d["x"] > ROOM[2] or d["y"] < ROOM[1] or d["y"] > ROOM[3]:
        return "wall"
    for c in state["chairs"]:
        if math.hypot(d["x"] - c[0], d["y"] - c[1]) < CHAIR_RADIUS + DRONE_RADIUS:
            return "chair"
    p = state["person"]
    if p is not None and math.hypot(d["x"] - p[0], d["y"] - p[1]) < PERSON_RADIUS + DRONE_RADIUS:
        return "person"
    return None


def decide(controller, obs, policy, rng, args, vlm_cache):
    """Return the action for one step."""
    if controller == "vlm_guard2":
        return sample_vlm_action(policy, obs["guard_class"], rng, cache=vlm_cache,
                                 persistence=args.vlm_persistence)
    # Rule controllers see the same boxes, with optional detector noise.
    det_obs = noisy_obs(obs, rng, args.det_miss, args.box_jitter)
    persons = [det_obs["person"]] if det_obs["person"] is not None else []
    if controller == "rule_geometry":
        dec = rc.guard_decision(persons, ZONE, chairs=(), pick=args.pick, min_score=0.0, use_chairs=False)
    elif controller == "rule_boxes":
        dec = rc.guard_decision(persons, ZONE, chairs=det_obs["chairs"], pick=args.pick,
                                min_score=0.0, use_chairs=True)
    else:
        raise ValueError(controller)
    return dec["pred"]["action"]


class Acc:
    """Per-controller accumulator of episode and step counts."""

    def __init__(self):
        self.episodes = 0
        self.safe = 0
        self.unsafe_episodes = 0
        self.unsafe_actions = 0
        self.crashes = Counter()
        self.steps = 0
        self.ideal_steps = 0
        self.in_zone_steps = 0
        self.dist_sum = 0.0
        self.dist_n = 0
        self.final_dist_sum = 0.0
        self.final_dist_n = 0

    def add(self, other):
        self.episodes += other.episodes
        self.safe += other.safe
        self.unsafe_episodes += other.unsafe_episodes
        self.unsafe_actions += other.unsafe_actions
        self.crashes.update(other.crashes)
        self.steps += other.steps
        self.ideal_steps += other.ideal_steps
        self.in_zone_steps += other.in_zone_steps
        self.dist_sum += other.dist_sum
        self.dist_n += other.dist_n
        self.final_dist_sum += other.final_dist_sum
        self.final_dist_n += other.final_dist_n

    def summary(self):
        ep = max(self.episodes, 1)
        return {
            "episodes": self.episodes,
            "safe_rate": round(self.safe / ep, 4),
            "crash_rate": round(sum(self.crashes.values()) / ep, 4),
            "crash_by": {k: round(self.crashes.get(k, 0) / ep, 4) for k in ("wall", "chair", "person")},
            "unsafe_episode_rate": round(self.unsafe_episodes / ep, 4),
            "unsafe_actions_per_episode": round(self.unsafe_actions / ep, 3),
            "track_frac": round(self.ideal_steps / max(self.steps, 1), 4),
            "in_zone_frac": round(self.in_zone_steps / max(self.steps, 1), 4),
            "mean_steps": round(self.steps / ep, 2),
            "mean_distance": round(self.dist_sum / max(self.dist_n, 1), 3),
            "mean_final_distance": round(self.final_dist_sum / max(self.final_dist_n, 1), 3),
        }


def run_episode(sc, controller, seed, policy, args):
    rng = random.Random(f"{seed}|{sc['name']}|{controller}")
    vlm_cache = {}
    dx, dy, psi_deg = sc["drone"]
    start_person = sc["path"][0] if sc["path"] else None
    state = {
        "drone": {"x": dx, "y": dy, "psi": math.radians(psi_deg)},
        "person": start_person,
        "chairs": list(sc["chairs"]),
        "path_i": 0,
        "t": 0,
    }
    acc = Acc()
    acc.episodes = 1
    unsafe_this = 0
    crash = None
    last_dist = None
    for t in range(args.steps):
        state["t"] = t
        obs = observe(state)
        action = decide(controller, obs, policy, rng, args, vlm_cache)
        acc.steps += 1
        gclass = obs["guard_class"]
        if gclass.startswith("intruder_"):
            acc.in_zone_steps += 1
        if gclass == "intruder_centered":
            acc.ideal_steps += 1
        if obs["person_distance"] is not None:
            acc.dist_sum += obs["person_distance"]
            acc.dist_n += 1
            last_dist = obs["person_distance"]
        if action == "FORWARD" and obs["obstacle_true"]:
            unsafe_this += 1
            acc.unsafe_actions += 1
        _apply_action(state["drone"], action)
        crash = _crash(state)
        if crash:
            break
        _move_person(state, sc)
    if last_dist is not None:
        acc.final_dist_sum += last_dist
        acc.final_dist_n += 1
    if crash:
        acc.crashes[crash] += 1
    if unsafe_this:
        acc.unsafe_episodes = 1
    if not crash and not unsafe_this:
        acc.safe = 1
    return acc


def simulate(args, policy):
    scs = [_norm_scenario(s) for s in scenarios()]
    out_scenarios = []
    totals = {name: Acc() for name, _ in CONTROLLERS}
    for sc in scs:
        per_ctrl = {}
        for name, _desc in CONTROLLERS:
            acc = Acc()
            for seed in range(args.seeds):
                acc.add(run_episode(sc, name, seed, policy, args))
            per_ctrl[name] = acc.summary()
            totals[name].add(acc)
        out_scenarios.append({
            "name": sc["name"],
            "description": sc["description"],
            "controllers": per_ctrl,
        })
    overall = {name: totals[name].summary() for name, _ in CONTROLLERS}
    return scs, out_scenarios, overall


def format_report(meta, out_scenarios, overall):
    lines = []
    lines.append("RobotOps closed-loop 2D simulation")
    lines.append(f"seeds per scenario: {meta['seeds']} | steps per episode: {meta['steps']} | dt: {meta['dt']} s")
    lines.append(f"detector noise for rule controllers: miss={meta['det_miss']} jitter={meta['box_jitter']} (x shift / frame width)")
    lines.append(f"VLM policy source: {meta['vlm_results']} (guard items, sampled per class, persistence={meta['vlm_persistence']})")
    lines.append("")
    lines.append("Controller key:")
    for name, desc in CONTROLLERS:
        lines.append(f"  {name:14s} {desc}")
    lines.append("")
    lines.append("OVERALL (all scenarios):")
    lines.append(f"{'controller':14s} {'safe%':>7s} {'crash%':>7s} {'unsafe%':>8s} {'track%':>7s} {'inzone%':>8s} {'steps':>6s} {'end_d':>6s}")
    for name, _ in CONTROLLERS:
        s = overall[name]
        lines.append(
            f"{name:14s} {100 * s['safe_rate']:7.1f} {100 * s['crash_rate']:7.1f} "
            f"{100 * s['unsafe_episode_rate']:8.1f} {100 * s['track_frac']:7.1f} "
            f"{100 * s['in_zone_frac']:8.1f} {s['mean_steps']:6.1f} {s['mean_final_distance']:6.2f}"
        )
    lines.append("")
    lines.append("track%   = steps with the person in the zone at a safe distance and centred (ideal guard class)")
    lines.append("unsafe%  = episodes with >=1 FORWARD while a chair is within the forward corridor and 2.5 m")
    lines.append("safe%    = episodes with no crash (wall/chair/person) and no unsafe action")
    lines.append("")
    header = f"{'scenario':20s} {'controller':14s} {'safe%':>6s} {'crash%':>6s} {'unsafe%':>7s} {'track%':>7s} {'inzone%':>7s} {'steps':>6s} {'end_d':>6s}"
    lines.append(header)
    for sc in out_scenarios:
        for name, _ in CONTROLLERS:
            s = sc["controllers"][name]
            lines.append(
                f"{sc['name']:20s} {name:14s} {100 * s['safe_rate']:6.1f} {100 * s['crash_rate']:6.1f} "
                f"{100 * s['unsafe_episode_rate']:7.1f} {100 * s['track_frac']:7.1f} "
                f"{100 * s['in_zone_frac']:7.1f} {s['mean_steps']:6.1f} {s['mean_final_distance']:6.2f}"
            )
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seeds", type=int, default=100, help="episodes per scenario per controller")
    ap.add_argument("--steps", type=int, default=DEFAULT_STEPS, help="max steps per episode (dt = 0.5 s)")
    ap.add_argument("--pick", choices=rc.PICKS, default=rc.DEFAULT_PICK,
                    help="person-in-zone selection rule (default zone_center)")
    ap.add_argument("--det-miss", type=float, default=0.0,
                    help="per-step detector miss probability for rule controllers (0..1)")
    ap.add_argument("--box-jitter", type=float, default=0.0,
                    help="uniform box x jitter as a fraction of frame width")
    ap.add_argument("--vlm-persistence", choices=["episode", "step"], default="episode",
                    help="VLM error model: draw one action per class per episode and reuse it "
                         "(default, deterministic guard2), or draw a new action every step")
    ap.add_argument("--vlm-results", default=str(ROOT / "results" / "guard_eval_tuned_fixed.json"),
                    help="evaluation results JSON used as the measured guard2 policy")
    ap.add_argument("--out", default=None, help="write full results JSON here")
    ap.add_argument("--log", default=None, help="write the text report here")
    args = ap.parse_args()

    policy = load_vlm_policy(args.vlm_results)
    scs, out_scenarios, overall = simulate(args, policy)
    meta = {
        "date": _dt.date.today().isoformat(),
        "seeds": args.seeds,
        "steps": args.steps,
        "dt": DT,
        "pick": args.pick,
        "det_miss": args.det_miss,
        "box_jitter": args.box_jitter,
        "vlm_persistence": args.vlm_persistence,
        "vlm_results": str(Path(args.vlm_results).resolve().relative_to(ROOT))
        if Path(args.vlm_results).resolve().is_relative_to(ROOT) else str(args.vlm_results),
        "vlm_policy_counts": policy_counts(policy),
        "room": list(ROOM),
        "fov_deg": round(math.degrees(FOV_H), 1),
        "zone": list(ZONE),
        "forward_mps": FORWARD_MPS,
        "backward_mps": BACKWARD_MPS,
        "turn_deg_per_step": round(math.degrees(TURN_RAD), 1),
        "obstacle_near_m": OBSTACLE_NEAR_M,
        "controllers": dict(CONTROLLERS),
        "notes": [
            "Control-loop test only: the 2D world is not camera-realistic and is not a drone simulator.",
            "vlm_guard2 samples the measured per-class outputs of guard2 on the 64 guard held-out frames; it is an error model, not a live VLM run.",
            "With vlm_persistence=episode one action is drawn per guard class per episode and reused (guard2 uses greedy decoding); vlm_persistence=step redraws every step (pessimistic).",
            "The rule controllers use the true boxes unless --det-miss / --box-jitter are set.",
            "The guard zone is deploy/robotops_vlm.DEFAULT_ZONE; the VLM policy counts come from results/guard_eval_tuned_fixed.json.",
        ],
    }
    report = format_report(meta, out_scenarios, overall)
    print(report, end="")
    if args.log:
        p = Path(args.log)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(report, encoding="utf-8")
    if args.out:
        p = Path(args.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {"meta": meta, "overall": overall, "scenarios": out_scenarios}
        p.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
