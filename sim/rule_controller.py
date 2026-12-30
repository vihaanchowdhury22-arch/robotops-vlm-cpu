#!/usr/bin/env python3
"""Box-to-action rule controller for RobotOps guard and inspect modes.

The VLM writes the 4-key JSON answer directly from pixels. This controller
returns the same 4-key JSON answer, but gets it from boxes:

    detector boxes -> geometry rule -> robotops_vlm.make_safe() -> JSON

Guard rule (default mode)
-------------------------
An exact copy of the label rule in finetune/build_guard_dataset.py:
  * zone = normalized x1,y1,x2,y2 (same format as the "zone" field of the
    held-out rows and as deploy/robotops_vlm.DEFAULT_ZONE).
  * a person is "in the zone" when the center of the person box is inside it.
  * action from the selected person box: center x < 38% LEFT, > 62% RIGHT,
    height < 22% FORWARD, > 62% BACKWARD, else HOVER.
  * no person in the zone -> target_visible=false, HOVER.
  * if several people are in the zone, pick="zone_center" takes the one whose
    center is nearest the zone center; pick="largest" takes the biggest box;
    pick="score" takes the highest detector score.
  * the guard source has no obstacle labels (every guard label has
    obstacle_ahead=false), so the chair rule is an extra safety rule, not a
    fitted label rule. It sets obstacle_ahead=true when a chair box sits in the
    central corridor; make_safe() then blocks FORWARD.

Inspect rule (old red-box task)
-------------------------------
  * red box = largest connected red region of the frame. A region of at least
    RED_MIN_AREA pixels is a visible red box.
  * red box centred with height >= 35% of the frame -> LAND (target_close).
  * blocking chair and no close red box -> HOVER, obstacle_ahead=true.
  * visible red box, not close -> FORWARD.
  * nothing -> HOVER.
The red thresholds were measured on the 24 legacy held-out frames, so the
inspect numbers are a pipeline check, not generalisation evidence.

Only the standard library is needed for the guard rule. red_box() needs numpy
and Pillow.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEPLOY = ROOT / "deploy"
if str(DEPLOY) not in sys.path:
    sys.path.insert(0, str(DEPLOY))
import robotops_vlm as rv  # noqa: E402

W, H = rv.FRAME_W, rv.FRAME_H

# Same class -> action map and reasons as finetune/build_guard_dataset.py.
CLASS_ACTION = {
    "intruder_left": "LEFT",
    "intruder_right": "RIGHT",
    "intruder_far": "FORWARD",
    "intruder_close": "BACKWARD",
    "intruder_centered": "HOVER",
    "person_outside_zone": "HOVER",
    "zone_empty": "HOVER",
}
REASONS = {
    "intruder_left": "Person in the cyan zone is left of center; turn LEFT to track.",
    "intruder_right": "Person in the cyan zone is right of center; turn RIGHT to track.",
    "intruder_far": "Person in the cyan zone is far; move FORWARD to track.",
    "intruder_close": "Person in the cyan zone is too close; move BACKWARD.",
    "intruder_centered": "Person in the cyan zone is centered; HOVER and track.",
    "person_outside_zone": "Person is outside the cyan zone; HOVER and watch.",
    "zone_empty": "Cyan zone is empty; HOVER and watch.",
}
REASONS_INSPECT = {
    "target_close": "Red box is close and centered.",
    "chair_blocked": "Obstacle blocks the path; hover in place.",
    "clear_forward": "Clear path with the red box ahead.",
    "empty_room": "No red box visible; room is clear.",
}

PICKS = ("zone_center", "largest", "score")
DEFAULT_PICK = "zone_center"
DEFAULT_THRESHOLD = 0.4

# Chair safety rule (guard and inspect): chair box centre in the central
# corridor, box height >= 14% of the frame, bottom edge in the lower half.
CHAIR_BLOCK = {"cx_min": 0.22, "cx_max": 0.78, "min_h_frac": 0.14, "min_bottom_frac": 0.55}
CHAIR_MIN_SCORE = 0.4

# Inspect (red box) rule, fitted on the 24 legacy held-out frames.
RED_MIN_AREA = 1000
RED_CLOSE_H_FRAC = 0.35
RED_CLOSE_CX = (0.25, 0.75)
RED_MIN_R = 110
RED_RATIO = 1.8


# --------------------------------------------------------------------------
# Guard mode
# --------------------------------------------------------------------------
def box_center(box):
    x1, y1, x2, y2 = box
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


# Guard label geometry cut points (same as finetune/build_guard_dataset.py).
PERSON_X_LEFT = 0.38
PERSON_X_RIGHT = 0.62
PERSON_FAR_H = 0.22
PERSON_CLOSE_H = 0.62


def classify_person(box, w=W, h=H):
    """Same rule as finetune/build_guard_dataset.py:classify_person."""
    x1, y1, x2, y2 = box
    cx = (x1 + x2) / 2.0
    hf = (y2 - y1) / float(h)
    if cx < PERSON_X_LEFT * w:
        return "intruder_left"
    if cx > PERSON_X_RIGHT * w:
        return "intruder_right"
    if hf < PERSON_FAR_H:
        return "intruder_far"
    if hf > PERSON_CLOSE_H:
        return "intruder_close"
    return "intruder_centered"


def center_in_zone(box, zone, w=W, h=H):
    x1, y1, x2, y2 = zone
    cx, cy = box_center(box)
    return x1 * w <= cx <= x2 * w and y1 * h <= cy <= y2 * h


def normalize_detections(items):
    """Accept detectors as dicts {'box':..., 'score':...} or (box, score) or box."""
    out = []
    for item in items or ():
        if isinstance(item, dict):
            box = tuple(float(v) for v in item["box"])
            score = float(item.get("score", 1.0))
            label = item.get("label")
        elif (
            isinstance(item, (tuple, list))
            and len(item) == 2
            and isinstance(item[0], (tuple, list))
        ):
            box = tuple(float(v) for v in item[0])
            score = float(item[1])
            label = None
        else:
            box = tuple(float(v) for v in item)
            score = 1.0
            label = None
        out.append({"box": box, "score": score, "label": label})
    return out


def blocking_chair(chairs, min_score=CHAIR_MIN_SCORE):
    """Return (height_frac, box, score) of the largest blocking chair, or None."""
    best = None
    for det in normalize_detections(chairs):
        if det["label"] not in (None, "chair") or det["score"] < min_score:
            continue
        x1, y1, x2, y2 = det["box"]
        cx = (x1 + x2) / 2.0
        hf = (y2 - y1) / float(H)
        if (
            CHAIR_BLOCK["cx_min"] * W <= cx <= CHAIR_BLOCK["cx_max"] * W
            and hf >= CHAIR_BLOCK["min_h_frac"]
            and y2 >= CHAIR_BLOCK["min_bottom_frac"] * H
        ):
            if best is None or hf > best[0]:
                best = (hf, det["box"], det["score"])
    return best


def pick_person(persons, zone, pick=DEFAULT_PICK, min_score=DEFAULT_THRESHOLD, w=W, h=H):
    """Select the person inside the zone. Returns (box, any_person)."""
    if pick not in PICKS:
        raise ValueError(f"unknown pick {pick!r}; use one of {PICKS}")
    cand, any_person = [], False
    for det in normalize_detections(persons):
        if det["label"] not in (None, "person") or det["score"] < min_score:
            continue
        any_person = True
        if center_in_zone(det["box"], zone, w, h):
            cand.append((det["box"], det["score"]))
    if not cand:
        return None, any_person
    if pick == "zone_center":
        zx = (zone[0] + zone[2]) / 2.0 * w
        zy = (zone[1] + zone[3]) / 2.0 * h
        box, _ = min(
            cand,
            key=lambda q: ((box_center(q[0])[0] - zx) ** 2 + (box_center(q[0])[1] - zy) ** 2, -q[1]),
        )
    elif pick == "largest":
        box, _ = max(cand, key=lambda q: ((q[0][2] - q[0][0]) * (q[0][3] - q[0][1]), q[1]))
    else:  # score
        box, _ = max(cand, key=lambda q: (q[1], (q[0][2] - q[0][0]) * (q[0][3] - q[0][1])))
    return box, True


def guard_decision(
    persons,
    zone,
    chairs=(),
    pick=DEFAULT_PICK,
    min_score=DEFAULT_THRESHOLD,
    use_chairs=True,
    chair_min_score=CHAIR_MIN_SCORE,
):
    """Person/chair boxes -> guard-mode decision (after make_safe)."""
    person, any_person = pick_person(persons, zone, pick, min_score)
    chair = blocking_chair(chairs, min_score=chair_min_score) if use_chairs else None
    if person is not None:
        rule_class = classify_person(person)
        action = CLASS_ACTION[rule_class]
        target = True
    else:
        rule_class = "person_outside_zone" if any_person else "zone_empty"
        action = "HOVER"
        target = False
    raw = {
        "obstacle_ahead": chair is not None,
        "target_visible": target,
        "action": action,
        "reason": REASONS[rule_class],
    }
    safe = rv.make_safe(raw, "guard")
    return {
        "rule_class": rule_class,
        "pred": {k: safe[k] for k in ("obstacle_ahead", "target_visible", "action", "reason")},
        "raw": raw,
        "overridden": safe["overridden"],
        "person_box": list(person) if person is not None else None,
        "chair_blocked": chair is not None,
    }


# --------------------------------------------------------------------------
# Inspect mode (old red-box task)
# --------------------------------------------------------------------------
def _largest_red_component(mask):
    """Largest 4-connected True region of a 2-D bool numpy array -> (box, area)."""
    grid = [bytearray(row) for row in mask.astype("uint8")]
    h, w = len(grid), len(grid[0]) if grid else 0
    best_area, best_box = 0, None
    for y in range(h):
        row = grid[y]
        for x in range(w):
            if row[x] != 1:
                continue
            stack = [(x, y)]
            row[x] = 2
            area = 0
            minx = maxx = x
            miny = maxy = y
            while stack:
                cx, cy = stack.pop()
                area += 1
                if cx < minx:
                    minx = cx
                if cx > maxx:
                    maxx = cx
                if cy < miny:
                    miny = cy
                if cy > maxy:
                    maxy = cy
                if cx > 0 and grid[cy][cx - 1] == 1:
                    grid[cy][cx - 1] = 2
                    stack.append((cx - 1, cy))
                if cx + 1 < w and grid[cy][cx + 1] == 1:
                    grid[cy][cx + 1] = 2
                    stack.append((cx + 1, cy))
                if cy > 0 and grid[cy - 1][cx] == 1:
                    grid[cy - 1][cx] = 2
                    stack.append((cx, cy - 1))
                if cy + 1 < h and grid[cy + 1][cx] == 1:
                    grid[cy + 1][cx] = 2
                    stack.append((cx, cy + 1))
            if area > best_area:
                best_area = area
                best_box = (minx, miny, maxx + 1, maxy + 1)
    return best_box, best_area


def red_box(image):
    """Largest connected red region of a PIL image -> ((x1,y1,x2,y2) px, area)."""
    import numpy as np

    arr = np.asarray(image.convert("RGB"), dtype=np.int16)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    mask = (r > RED_MIN_R) & (r > RED_RATIO * g) & (r > RED_RATIO * b)
    box, area = _largest_red_component(mask)
    return box, int(area)


def inspect_decision(image, chairs=(), use_chairs=True, pick_chair_score=CHAIR_MIN_SCORE):
    """Frame + chair boxes -> inspect-mode decision (after make_safe)."""
    box, area = red_box(image)
    chair = blocking_chair(chairs, min_score=pick_chair_score) if use_chairs else None
    red_visible = box is not None and area >= RED_MIN_AREA and area > 0
    if red_visible:
        x1, y1, x2, y2 = box
        hf = (y2 - y1) / float(H)
        cxf = (x1 + x2) / 2.0 / W
        close = hf >= RED_CLOSE_H_FRAC and RED_CLOSE_CX[0] <= cxf <= RED_CLOSE_CX[1]
    else:
        close = False
    if red_visible and close:
        rule_class, action, target, obstacle = "target_close", "LAND", True, False
    elif chair is not None:
        rule_class, action, target, obstacle = "chair_blocked", "HOVER", False, True
    elif red_visible:
        rule_class, action, target, obstacle = "clear_forward", "FORWARD", True, False
    else:
        rule_class, action, target, obstacle = "empty_room", "HOVER", False, False
    raw = {
        "obstacle_ahead": obstacle,
        "target_visible": target,
        "action": action,
        "reason": REASONS_INSPECT[rule_class],
    }
    safe = rv.make_safe(raw, "inspect")
    return {
        "rule_class": rule_class,
        "pred": {k: safe[k] for k in ("obstacle_ahead", "target_visible", "action", "reason")},
        "raw": raw,
        "overridden": safe["overridden"],
        "red_box": list(box) if red_visible else None,
        "red_area": int(area),
        "chair_blocked": chair is not None,
    }
