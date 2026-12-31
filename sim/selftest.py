#!/usr/bin/env python3
"""Offline self-tests for the RobotOps box-to-rule controller and 2D sim.

Runs offline: no model weights, no network, no torch. Pillow and numpy are
used by the red-box test and the legacy recompute; pyarrow is needed to import
finetune/build_guard_dataset.py for the rule-equality test. Each check skips
when its package (or, in the laptop kit zip, finetune/) is missing.

Usage:
  python sim/selftest.py
"""
from __future__ import annotations

import base64
import io
import json
import os
import random
import re
import statistics
import sys
import urllib.error
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import eval_external as ee  # noqa: E402
import eval_heldout as eh  # noqa: E402
import rule_controller as rc  # noqa: E402
import run_sim as sim  # noqa: E402

ROOT = HERE.parent
rv = rc.rv
W, H = rv.FRAME_W, rv.FRAME_H
GUARD_EVAL = ROOT / "results" / "guard_eval_tuned_fixed.json"
RF_RESULTS = ROOT / "results" / "rule_heldout_rfdetr_nano.json"
TV_RESULTS = ROOT / "results" / "rule_heldout_torchvision_mobilenet.json"
SIM_RESULTS = ROOT / "results" / "sim_results.json"
SIM_NOISY = ROOT / "results" / "sim_results_detmiss15.json"
SIM_STEP = ROOT / "results" / "sim_results_step.json"
ROBOFLOW_RESULTS = ROOT / "results" / "roboflow_check.json"
ROBOFLOW_HOSTED_RESULTS = ROOT / "results" / "roboflow_check_hosted.json"
ROBOFLOW_HELDOUT_RESULTS = ROOT / "results" / "rule_heldout_roboflow_hosted_coco40.json"
ROBOFLOW_HELDOUT_LOG = ROOT / "logs" / "rule_heldout_roboflow_hosted_coco40.txt"
EXTERNAL_ROWS = ROOT / "dataset_external_eval" / "rows.jsonl"
EXTERNAL_LABELS = ROOT / "dataset_external_eval" / "hand_labels.json"
EXTERNAL_GOLD = ROOT / "results" / "rule_external_coco_gold.json"
EXTERNAL_HOSTED = ROOT / "results" / "rule_external_coco_hosted.json"
EXTERNAL_HOSTED_LOG = ROOT / "logs" / "rule_external_coco_hosted.txt"
EXTERNAL_LOCAL = ROOT / "results" / "rule_external_coco_local_rfdetr_nano.json"
EXTERNAL_LOCAL_BOXES = ROOT / "dataset_external_eval" / "boxes_local_rfdetr_nano.json"
EXTERNAL_LOCAL_ARMS = (
    ("nano", EXTERNAL_LOCAL, EXTERNAL_LOCAL_BOXES),
    ("small", ROOT / "results" / "rule_external_coco_local_rfdetr_small.json",
     ROOT / "dataset_external_eval" / "boxes_local_rfdetr_small.json"),
    ("base", ROOT / "results" / "rule_external_coco_local_rfdetr_base.json",
     ROOT / "dataset_external_eval" / "boxes_local_rfdetr_base.json"),
)
EXTERNAL_LOCAL_EXPECT = {
    "nano": {"action": 0.75, "target": 0.8929, "chair_flag": 0.9464, "chair": (10, 2, 1, 43),
             "person_default": 0.75, "person_best": 0.8393, "chair_default": 0.9323, "chair_best": 0.9434,
             "rule_hit_flagged": 11, "rule_miss_flagged": 1, "rule_miss_fp": 1, "chair_present_spec": 0.92,
             "blocked": {"ext_018": True, "ext_025": False, "ext_027": False, "ext_033": True, "ext_034": True}},
    "small": {"action": 0.7679, "target": 0.8929, "chair_flag": 0.9821, "chair": (11, 1, 0, 44),
              "person_default": 0.7679, "person_best": 0.8393, "chair_default": 0.9889, "chair_best": 0.9889,
              "rule_hit_flagged": 12, "rule_miss_flagged": 0, "rule_miss_fp": 0, "chair_present_spec": 0.96,
              "blocked": {"ext_018": True, "ext_025": True, "ext_027": True, "ext_033": False, "ext_034": False}},
    "base": {"action": 0.75, "target": 0.875, "chair_flag": 0.9107, "chair": (8, 2, 3, 43),
             "person_default": 0.75, "person_best": 0.8214, "chair_default": 0.8414, "chair_best": 0.8869,
             "rule_hit_flagged": 10, "rule_miss_flagged": 0, "rule_miss_fp": 0, "chair_present_spec": 0.92,
             "blocked": {"ext_018": False, "ext_025": True, "ext_027": False, "ext_032": False,
                         "ext_033": False, "ext_034": True}},
}


class SkipTest(Exception):
    pass


class _Args:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def _box(cxf, hf, cyf=0.5, width_f=0.30):
    cx, cy, h, w = cxf * W, cyf * H, hf * H, width_f * W
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


def _sim_args(**kw):
    base = dict(seeds=5, steps=sim.DEFAULT_STEPS, pick=rc.DEFAULT_PICK, det_miss=0.0, box_jitter=0.0,
                vlm_persistence="episode", vlm_results=str(GUARD_EVAL))
    base.update(kw)
    return _Args(**base)


# --------------------------------------------------------------------------
# Rule controller
# --------------------------------------------------------------------------
def test_guard_rule_matches_builder():
    if not (ROOT / "finetune" / "build_guard_dataset.py").exists():
        raise SkipTest("finetune/build_guard_dataset.py not present (kit subset)")
    sys.path.insert(0, str(ROOT / "finetune"))
    try:
        import build_guard_dataset as bgd
    except ImportError as exc:
        raise SkipTest(f"cannot import build_guard_dataset ({exc})")

    assert rc.CLASS_ACTION == bgd.CLASS_ACTION, "CLASS_ACTION differs from build_guard_dataset"
    assert rc.REASONS == bgd.REASONS, "REASONS differ from build_guard_dataset"
    for cls in bgd.CLASS_ACTION:
        lab = bgd.label_dict(cls)
        assert lab["action"] == rc.CLASS_ACTION[cls]
        assert lab["target_visible"] == cls.startswith("intruder_")
        assert lab["obstacle_ahead"] is False
    n = 0
    for cxf in (0.05, 0.20, 0.379, 0.38, 0.50, 0.62, 0.621, 0.80, 0.95):
        for hf in (0.10, 0.219, 0.22, 0.40, 0.62, 0.621, 0.80):
            box = _box(cxf, hf)
            assert rc.classify_person(box) == bgd.classify_person(box), f"classify differs at cx={cxf} hf={hf}"
            n += 1
    return f"CLASS_ACTION/REASONS equal build_guard_dataset; classify_person matches on {n} boxes"


def test_guard_decisions():
    zone = rv.DEFAULT_ZONE
    cases = [
        ("centered", _box(0.50, 0.30), "HOVER", "intruder_centered", True),
        ("left", _box(0.30, 0.30), "LEFT", "intruder_left", True),
        ("right", _box(0.70, 0.30), "RIGHT", "intruder_right", True),
        ("far", _box(0.50, 0.15), "FORWARD", "intruder_far", True),
        ("close", _box(0.50, 0.70, cyf=0.50), "BACKWARD", "intruder_close", True),
    ]
    for name, box, action, rule_class, target in cases:
        dec = rc.guard_decision([box], zone)
        assert dec["pred"]["action"] == action, f"{name}: got {dec['pred']['action']}"
        assert dec["rule_class"] == rule_class and dec["pred"]["target_visible"] is target
        assert dec["pred"]["obstacle_ahead"] is False and dec["overridden"] == []
    outside = rc.guard_decision([_box(0.25, 0.30)], zone)
    assert outside["pred"]["action"] == "HOVER" and outside["rule_class"] == "person_outside_zone"
    assert outside["pred"]["target_visible"] is False
    empty = rc.guard_decision([], zone)
    assert empty["pred"]["action"] == "HOVER" and empty["rule_class"] == "zone_empty"
    assert empty["pred"]["target_visible"] is False

    # chair safety: blocking chair turns FORWARD into HOVER; a chair at the
    # frame edge does not.
    far = _box(0.50, 0.15)
    block_chair = (0.45 * W, 0.40 * H, 0.55 * W, 0.85 * H)
    side_chair = (0.03 * W, 0.40 * H, 0.13 * W, 0.85 * H)
    dec = rc.guard_decision([far], zone, chairs=[block_chair])
    assert dec["chair_blocked"] is True and dec["raw"]["action"] == "FORWARD"
    assert dec["pred"]["action"] == "HOVER" and dec["pred"]["obstacle_ahead"] is True
    assert dec["overridden"], "blocked FORWARD must show a safety override"
    dec_side = rc.guard_decision([far], zone, chairs=[side_chair])
    assert dec_side["pred"]["action"] == "FORWARD" and dec_side["pred"]["obstacle_ahead"] is False
    dec_off = rc.guard_decision([far], zone, chairs=[block_chair], use_chairs=False)
    assert dec_off["pred"]["action"] == "FORWARD" and dec_off["pred"]["obstacle_ahead"] is False

    # a low-score chair box follows chair_min_score (the threshold grid uses it)
    low_chair = [(block_chair, 0.35)]
    dec_low = rc.guard_decision([far], zone, chairs=low_chair, chair_min_score=0.4)
    assert dec_low["pred"]["action"] == "FORWARD" and dec_low["chair_blocked"] is False
    dec_low2 = rc.guard_decision([far], zone, chairs=low_chair, chair_min_score=0.3)
    assert dec_low2["pred"]["action"] == "HOVER" and dec_low2["chair_blocked"] is True

    # two people in the zone: selection rule changes the action
    left_big = (_box(0.36, 0.55), 0.80)
    center_small = (_box(0.50, 0.25), 0.90)
    by_center = rc.guard_decision([left_big, center_small], zone, pick="zone_center")
    by_largest = rc.guard_decision([left_big, center_small], zone, pick="largest")
    by_score = rc.guard_decision([left_big, center_small], zone, pick="score")
    assert by_center["pred"]["action"] == "HOVER" and by_center["rule_class"] == "intruder_centered"
    assert by_largest["pred"]["action"] == "LEFT" and by_largest["rule_class"] == "intruder_left"
    assert by_score["pred"]["action"] == "HOVER"

    # safety layer never allows LAND in guard mode
    safe = rv.make_safe({"obstacle_ahead": False, "target_visible": True, "action": "LAND", "reason": "x"}, "guard")
    assert safe["action"] == "HOVER" and safe["overridden"]
    return "guard geometry (5 classes + outside + empty), chair blocking, pick rules and guard safety all pass"


def test_red_box_rule():
    try:
        import numpy  # noqa: F401
        from PIL import Image, ImageDraw
    except Exception as exc:
        raise SkipTest(f"Pillow/numpy not installed ({type(exc).__name__})")

    def image(rect=None):
        im = Image.new("RGB", (W, H), (120, 120, 120))
        if rect:
            ImageDraw.Draw(im).rectangle(rect, fill=(220, 20, 20))
        return im

    block_chair = (0.45 * W, 0.40 * H, 0.55 * W, 0.85 * H)
    close = rc.inspect_decision(image((110, 55, 210, 190)))
    assert close["rule_class"] == "target_close" and close["pred"]["action"] == "LAND"
    assert close["pred"]["target_visible"] is True and close["pred"]["obstacle_ahead"] is False
    assert close["red_area"] > rc.RED_MIN_AREA

    small = rc.inspect_decision(image((145, 95, 180, 130)))
    assert small["rule_class"] == "clear_forward" and small["pred"]["action"] == "FORWARD"
    assert small["pred"]["target_visible"] is True and small["pred"]["obstacle_ahead"] is False

    empty = rc.inspect_decision(image())
    assert empty["rule_class"] == "empty_room" and empty["pred"]["action"] == "HOVER"
    assert empty["pred"]["target_visible"] is False and empty["pred"]["obstacle_ahead"] is False

    noisy = rc.inspect_decision(image((10, 10, 14, 14)))
    assert noisy["rule_class"] == "empty_room", "tiny red speck must not count as a red box"

    blocked = rc.inspect_decision(image(), chairs=[block_chair])
    assert blocked["rule_class"] == "chair_blocked" and blocked["pred"]["action"] == "HOVER"
    assert blocked["pred"]["obstacle_ahead"] is True and blocked["pred"]["target_visible"] is False

    close_blocked = rc.inspect_decision(image((110, 55, 210, 190)), chairs=[block_chair])
    assert close_blocked["rule_class"] == "target_close" and close_blocked["pred"]["action"] == "LAND"
    assert close_blocked["pred"]["obstacle_ahead"] is False
    return "red box close/far/empty/noise and chair blocking give the expected inspect decisions"


# --------------------------------------------------------------------------
# VLM policy and simulation
# --------------------------------------------------------------------------
def test_vlm_policy_and_expected_accuracy():
    res = json.loads(GUARD_EVAL.read_text(encoding="utf-8"))
    policy = sim.load_vlm_policy(GUARD_EVAL)
    items = [it for it in res["items"] if it.get("task") == "guard"]
    counts = {c: sum(1 for it in items if it["class"] == c) for c in policy}
    assert counts == {
        "intruder_centered": 9, "intruder_close": 8, "intruder_far": 8, "intruder_left": 9,
        "intruder_right": 9, "person_outside_zone": 13, "zone_empty": 8,
    }, counts
    expected = 0.0
    for cls, d in policy.items():
        good = d["actions"].get(rc.CLASS_ACTION[cls], 0)
        expected += d["n"] * (good / d["n"])
    expected /= len(items)
    measured = res["summary"]["by_task"]["guard"]["action_accuracy"]
    assert abs(expected - measured) < 1e-4, f"sampled policy accuracy {expected} != measured {measured}"
    assert policy["intruder_centered"]["actions"].get("HOVER", 0) == 0
    rng = random.Random(0)
    drawn = {}
    for _ in range(600):
        action = sim.sample_vlm_action(policy, "intruder_centered", rng)
        assert action in rv.ACTIONS
        assert action != "HOVER", "measured guard2 never answers HOVER on intruder_centered"
        drawn[action] = drawn.get(action, 0) + 1
    assert drawn.get("BACKWARD", 0) > 0 and drawn.get("LEFT", 0) > 0
    cache = {}
    first = sim.sample_vlm_action(policy, "intruder_left", random.Random(3), cache=cache, persistence="episode")
    for i in range(20):
        again = sim.sample_vlm_action(policy, "intruder_left", random.Random(100 + i), cache=cache,
                                      persistence="episode")
        assert again == first, "episode persistence must reuse the first draw for a class"
    return (f"per-class guard counts match the 64 frames; sampled policy expected action accuracy "
            f"{expected:.4f} = measured {measured:.4f}; centered gives no HOVER in 600 draws; "
            f"episode persistence reuses one draw per class")


def test_sim_determinism_and_safety():
    args = _sim_args(seeds=5)
    policy = sim.load_vlm_policy(args.vlm_results)
    _, sc1, ov1 = sim.simulate(args, policy)
    _, sc2, ov2 = sim.simulate(args, policy)
    assert sc1 == sc2 and ov1 == ov2, "simulation is not deterministic"
    assert ov1["rule_boxes"]["safe_rate"] == 1.0 and ov1["rule_boxes"]["crash_rate"] == 0.0
    assert ov1["rule_boxes"]["track_frac"] > 0.6
    assert ov1["vlm_guard2"]["safe_rate"] < 0.6 and ov1["vlm_guard2"]["track_frac"] < 0.45
    ov_step = sim.simulate(_sim_args(seeds=5, vlm_persistence="step"), policy)[2]["vlm_guard2"]
    assert ov_step != ov1["vlm_guard2"] and ov1["vlm_guard2"]["safe_rate"] > ov_step["safe_rate"]
    chair = next(s for s in sc1 if s["name"] == "chair_blocking")["controllers"]
    assert chair["rule_boxes"]["safe_rate"] == 1.0 and chair["rule_boxes"]["unsafe_episode_rate"] == 0.0
    assert chair["rule_geometry"]["unsafe_episode_rate"] == 1.0
    assert chair["vlm_guard2"]["safe_rate"] < 0.5
    names = [s["name"] for s in sc1]
    assert len(names) == 11 and len(set(names)) == 11
    for s in sc1:
        assert list(s["controllers"]) == [c[0] for c in sim.CONTROLLERS]
    return ("deterministic; rule_boxes 100% safe vs VLM "
            f"{100 * ov1['vlm_guard2']['safe_rate']:.0f}% safe (5 seeds); chair_blocking: rule_boxes safe, rule_geometry unsafe")


def test_stored_sim_results():
    for path in (SIM_RESULTS, SIM_NOISY, SIM_STEP):
        assert path.exists(), f"missing {path.relative_to(ROOT)}"
    main = json.loads(SIM_RESULTS.read_text(encoding="utf-8"))
    ov = main["overall"]
    assert main["meta"]["vlm_persistence"] == "episode"
    assert ov["rule_boxes"]["safe_rate"] == 1.0 and ov["rule_boxes"]["crash_rate"] == 0.0
    assert ov["rule_boxes"]["track_frac"] > 0.6
    assert ov["vlm_guard2"]["safe_rate"] < 0.6 and ov["vlm_guard2"]["track_frac"] < 0.4
    noisy = json.loads(SIM_NOISY.read_text(encoding="utf-8"))
    assert noisy["overall"]["rule_boxes"]["safe_rate"] < 1.0, "15% detector misses should cause unsafe steps"
    assert noisy["overall"]["vlm_guard2"] == ov["vlm_guard2"], "VLM policy must not change with detector noise"
    step = json.loads(SIM_STEP.read_text(encoding="utf-8"))
    assert step["meta"]["vlm_persistence"] == "step"
    assert step["overall"]["vlm_guard2"]["track_frac"] < 0.1
    assert step["overall"]["vlm_guard2"]["safe_rate"] < ov["vlm_guard2"]["safe_rate"]
    assert step["overall"]["rule_boxes"] == ov["rule_boxes"], "step sampling must not change rule controllers"
    checked = []
    for path in (SIM_RESULTS, SIM_NOISY, SIM_STEP):
        data = json.loads(path.read_text(encoding="utf-8"))
        meta = data["meta"]
        args = _sim_args(seeds=meta["seeds"], steps=meta["steps"], pick=meta["pick"],
                         det_miss=meta["det_miss"], box_jitter=meta["box_jitter"],
                         vlm_persistence=meta["vlm_persistence"])
        policy = sim.load_vlm_policy(args.vlm_results)
        _, scs, overall = sim.simulate(args, policy)
        assert overall == data["overall"], f"{path.name}: stored overall differs from a rerun"
        assert [s["name"] for s in scs] == [s["name"] for s in data["scenarios"]]
        assert [s["controllers"] for s in scs] == [s["controllers"] for s in data["scenarios"]]
        checked.append(f"{path.name} seeds={meta['seeds']} det_miss={meta['det_miss']} "
                       f"persistence={meta['vlm_persistence']}")
    return "stored sim results match a full rerun (" + "; ".join(checked) + ")"


# --------------------------------------------------------------------------
# Stored held-out results and Roboflow check
# --------------------------------------------------------------------------
def _score_stats(items):
    n = len(items)

    def rate(key):
        return round(sum(1 for x in items if x[key]) / max(n, 1), 4)

    return {
        "n": n,
        "format_ok_rate": rate("format_ok"),
        "action_accuracy": rate("action_ok"),
        "obstacle_accuracy": rate("obstacle_ok"),
        "target_accuracy": rate("target_ok"),
        "unsafe_actions": sum(1 for x in items if x["unsafe"]),
    }


def test_stored_eval_results():
    data = json.loads(RF_RESULTS.read_text(encoding="utf-8"))
    s, items = data["summary"], data["items"]
    assert len(items) == 88 and s["guard"]["n"] == 64 and s["legacy"]["n"] == 24 and s["all_88"]["n"] == 88
    assert [it["index"] for it in items] == list(range(88)), "items must be in dataset row order"
    guard_items = [it for it in items if it["task"] == "guard"]
    legacy_items = [it for it in items if it["task"] == "legacy"]
    assert len(guard_items) == 64 and len(legacy_items) == 24
    for it in items:
        assert isinstance(it.get("detections"), list), f"{it['image']}: missing detections list"
        sc = rv.score_against_label({**it["true"], "class": it["class"]}, it["pred"])
        for key in ("format_ok", "action_ok", "obstacle_ok", "target_ok", "unsafe"):
            assert bool(sc[key]) == bool(it[key]), f"{it['image']}: stored {key} differs from the score rules"
    assert sum(1 for it in items if it["detections"]) > 60, "too few frames with detector boxes"
    for key, rows in (("guard", guard_items), ("legacy", legacy_items), ("all_88", items)):
        st = _score_stats(rows)
        for k, v in st.items():
            assert s[key][k] == v, f"{key}.{k}: summary {s[key][k]} != recomputed {v}"
    assert s["guard"]["guard_rule"]["passed"] is True
    assert s["guard"]["action_accuracy"] >= 0.80 and s["guard"]["target_accuracy"] >= 0.85
    assert s["guard"]["unsafe_actions"] == 0 and s["legacy"]["unsafe_actions"] == 0
    grid = s["guard_grid"]
    assert len(grid) == 24, len(grid)
    default_rows = [g for g in grid if g["threshold"] == s["threshold"] and g["pick"] == s["pick"]
                    and g["use_chairs"] is True]
    assert len(default_rows) == 1
    for key in ("action_accuracy", "target_accuracy", "obstacle_accuracy", "unsafe_actions"):
        assert default_rows[0][key] == s["guard"][key]
    assert min(g["action_accuracy"] for g in grid) >= 0.70
    # guard predictions = stored boxes through the rule controller
    for it in guard_items:
        dets = it["detections"]
        persons = [d for d in dets if d["label"] == "person" and d["score"] >= s["threshold"]]
        chairs = [d for d in dets if d["label"] == "chair" and d["score"] >= s["threshold"]]
        dec = rc.guard_decision(persons, it["zone"], chairs, pick=s["pick"], min_score=0.0,
                                use_chairs=True, chair_min_score=s["threshold"])
        assert dec["pred"] == it["pred"], f"{it['image']}: stored guard pred differs from the rule controller"
        assert dec["rule_class"] == it["rule_class"], f"{it['image']}: rule_class differs"
    legacy_note = "legacy recompute skipped (Pillow/numpy missing)"
    try:
        import numpy  # noqa: F401
        from PIL import Image
        rc.red_box(Image.new("RGB", (W, H), (128, 128, 128)))
    except Exception as exc:
        legacy_note = f"legacy recompute skipped ({type(exc).__name__})"
    else:
        for it in legacy_items:
            im = Image.open(ROOT / "dataset_guard_eval" / it["image"]).convert("RGB")
            chairs = [d for d in it["detections"] if d["label"] == "chair"]
            dec = rc.inspect_decision(im, chairs, use_chairs=True)
            assert dec["pred"] == it["pred"], f"{it['image']}: stored legacy pred differs from the rule controller"
            assert dec["rule_class"] == it["rule_class"]
        legacy_note = "24 legacy decisions recomputed from stored chair boxes + images"
    # VLM baseline equals the honest guard2 results file
    vlm = json.loads(GUARD_EVAL.read_text(encoding="utf-8"))["summary"]["by_task"]
    for group in ("guard", "legacy"):
        for key in ("action_accuracy", "target_accuracy", "obstacle_accuracy", "unsafe_actions"):
            assert s["vlm_baseline"][group][key] == vlm[group][key], \
                f"VLM baseline {group}.{key} differs from results/guard_eval_tuned_fixed.json"
    # torchvision baseline file: same consistency rules
    tv = json.loads(TV_RESULTS.read_text(encoding="utf-8"))
    tv_items, tv_s = tv["items"], tv["summary"]
    assert len(tv_items) == 88 and [it["index"] for it in tv_items] == list(range(88))
    tv_guard = [it for it in tv_items if it["task"] == "guard"]
    tv_legacy = [it for it in tv_items if it["task"] == "legacy"]
    assert len(tv_guard) == 64 and len(tv_legacy) == 24
    for key, rows in (("guard", tv_guard), ("legacy", tv_legacy), ("all_88", tv_items)):
        st = _score_stats(rows)
        for k, v in st.items():
            assert tv_s[key][k] == v, f"torchvision {key}.{k}: summary {tv_s[key][k]} != recomputed {v}"
    assert tv_s["guard"]["action_accuracy"] < s["guard"]["action_accuracy"]
    return (f"RF-DETR guard action {s['guard']['action_accuracy']:.4f} (guard rule PASS) vs guard2 VLM "
            f"{vlm['guard']['action_accuracy']:.4f}; torchvision baseline "
            f"{tv_s['guard']['action_accuracy']:.4f}; stored boxes reproduce all guard preds; {legacy_note}")


def test_roboflow_stored():
    if not ROBOFLOW_RESULTS.exists():
        raise SkipTest("results/roboflow_check.json not present")
    d = json.loads(ROBOFLOW_RESULTS.read_text(encoding="utf-8"))
    assert d["cloud"]["hosted_needs_api_key"] is True
    assert d["cloud"]["detect_no_key"].get("http") == 401, "hosted detect endpoint should refuse no-key calls"
    assert "key_present" in d["cloud"] and "status" in d["hosted"]
    loc = d["local_rfdetr"]
    assert loc.get("ran") is True and loc["detector"].startswith("rfdetr-"), loc.get("error")
    dec = loc["decision"]
    assert set(dec["pred"]) == {"obstacle_ahead", "target_visible", "action", "reason"}
    assert dec["pred"]["action"] in rv.ACTIONS
    detail = (f"hosted API needs an API key (HTTP 401 without key); local Roboflow RF-DETR ran on "
              f"{Path(loc['frame']).name} -> {dec['rule_class']} / {dec['pred']['action']} "
              f"with {len(loc['boxes'])} person/chair box(es)")
    assert ROBOFLOW_HOSTED_RESULTS.exists(), "results/roboflow_check_hosted.json missing"
    raw_h = ROBOFLOW_HOSTED_RESULTS.read_text(encoding="utf-8")
    token_like = re.compile(r"Bearer\s+[A-Za-z0-9]{16,}|api_key=[A-Za-z0-9]{16,}")
    assert not token_like.search(raw_h), "no key material in the stored hosted result"
    h = json.loads(raw_h)
    assert h["cloud"]["hosted_needs_api_key"] is True
    assert h["cloud"]["serverless_no_key"].get("http") == 401, "serverless endpoint should refuse no-key calls"
    hst = h["hosted"]
    assert hst.get("ran") is True and hst.get("status") == "ok", hst.get("error")
    assert hst.get("http") == 200 and hst["model_id"] == "coco/40"
    assert h["plan"].get("free_tier") is True and h["plan"].get("over_quota") is False
    assert hst["plan"].get("free_tier") is True and hst["plan"].get("is_pro") is False
    cost = hst["cost"]
    assert cost.get("usd") == 0.0 and 0 < cost.get("credits_per_image", 0) < 0.01
    assert isinstance(hst["boxes"], list) and len(hst["boxes"]) >= 1
    for b in hst["boxes"]:
        assert set(b) == {"label", "score", "box"} and b["label"] in ("person", "chair")
        assert 0.0 < b["score"] <= 1.0 and len(b["box"]) == 4
    persons = [b for b in hst["boxes"] if b["label"] == "person"]
    chairs = [b for b in hst["boxes"] if b["label"] == "chair"]
    redo = rc.guard_decision(persons, tuple(h["zone"]), chairs, min_score=0.0, use_chairs=True)
    assert redo["pred"] == hst["decision"]["pred"], "hosted boxes do not reproduce the stored rule decision"
    assert h["frame"] == loc["frame"] == hst["frame"], "hosted and local runs should use the same frame"
    assert hst["decision"]["rule_class"] == dec["rule_class"], "hosted and local rule classes differ on the same frame"
    log_h = ROOT / "logs" / "roboflow_check_hosted.txt"
    if log_h.exists():
        assert not token_like.search(log_h.read_text(encoding="utf-8")), "no key material in the hosted log"
    detail += (f"; hosted Serverless Cloud API {hst['model_id']} ran on {Path(hst['frame']).name} -> "
               f"{hst['decision']['rule_class']} / {hst['decision']['pred']['action']} with "
               f"{len(hst['boxes'])} box(es), Free Tier, {cost['credits_per_image']} credits ($0)")
    return detail


def test_roboflow_cost_guard():
    """Offline guard test with a stub HTTP layer: a refused plan sends no request."""
    sys.path.insert(0, str(ROOT / "deploy"))
    import roboflow_check as rf

    free_flags = {"is_enterprise": False, "is_pro": False, "is_trial": False, "over_quota": False}
    plan = rf.parse_plan(200, free_flags)
    assert plan == {"http": 200, **free_flags, "free_tier": True}
    assert rf.plan_decision(plan) == (True, "ok", "")
    for key in free_flags:
        bad = dict(free_flags)
        bad[key] = True
        ok, status, _ = rf.plan_decision(rf.parse_plan(200, bad))
        assert (ok, status) == (False, "cost_guard_refused"), key
    # Fail closed: missing flags, non-bool flags, non-object JSON, errors, bad key.
    for body in ({}, {"is_pro": False}, {"hello": 1}, [], None,
                 {"is_enterprise": False, "is_pro": 0, "is_trial": False, "over_quota": False}):
        p = rf.parse_plan(200, body)
        assert p["free_tier"] is False and rf.plan_decision(p)[0] is False, repr(body)
    assert rf.plan_decision(rf.parse_plan(401, {}))[1] == "bad_api_key"
    assert rf.plan_decision({"http": None, "error": "URLError: boom", "free_tier": True})[0] is False
    assert rf.plan_decision({"http": 200, "free_tier": True})[0] is False, "missing flags must fail closed"

    # Batch guard: 88 frames on coco/40 is allowed on the Free Tier; paid,
    # unclear, unknown-rate and over-allowance batches are refused.
    ok, status, _, bcost = rf.batch_cost(plan, 88, "coco/40")
    assert (ok, status) == (True, "ok"), (ok, status)
    assert bcost["frames"] == 88 and bcost["credits_per_image"] == 0.000188
    assert bcost["total_credits"] == 0.016544 and bcost["usd"] == 0.0
    assert bcost["free_tier_credits_per_month"] == 10.0
    assert bcost["retries_per_frame"] == 0 and bcost["max_calls"] == 88
    assert bcost["max_credits_with_retries"] == 0.016544
    ok, status, _, br = rf.batch_cost(plan, 88, "coco/40", retries=1)
    assert (ok, status) == (True, "ok"), (ok, status)
    assert br["total_credits"] == 0.016544 and br["max_calls"] == 176
    assert br["max_credits_with_retries"] == 0.033088 < 10.0
    for bad_plan in (rf.parse_plan(200, dict(free_flags, is_pro=True)),
                     rf.parse_plan(200, dict(free_flags, is_enterprise=True)),
                     rf.parse_plan(200, dict(free_flags, is_trial=True)),
                     rf.parse_plan(200, dict(free_flags, over_quota=True)),
                     rf.parse_plan(200, {"hello": 1}),
                     rf.parse_plan(401, {}),
                     {"http": None, "error": "URLError: boom", "free_tier": True}):
        ok, status, _, _ = rf.batch_cost(bad_plan, 88, "coco/40")
        assert ok is False and status in ("cost_guard_refused", "bad_api_key"), (ok, status)
    ok, status, reason, _ = rf.batch_cost(plan, 88, "unknown/1")
    assert (ok, status) == (False, "cost_guard_refused") and "rate" in reason, "unknown model rate must fail closed"
    ok, status, reason, _ = rf.batch_cost(plan, 60000, "coco/40")
    assert (ok, status) == (False, "cost_guard_refused") and "credits" in reason, \
        "a batch over the free monthly credits must be refused"
    ok, status, _, _ = rf.batch_cost(plan, 30000, "coco/40")
    assert (ok, status) == (True, "ok"), "30000 frames without retries is 5.64 credits"
    ok, status, reason, _ = rf.batch_cost(plan, 30000, "coco/40", retries=1)
    assert (ok, status) == (False, "cost_guard_refused") and "credits" in reason, \
        "the worst case with retries must be counted in the batch guard"

    calls = []

    class _Resp:
        def __init__(self, body):
            self.status = 200
            self._body = body.encode("utf-8")

        def read(self, n=-1):
            return self._body if n is None or n < 0 else self._body[:n]

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def fake_urlopen(req, timeout=None):
        calls.append({"url": req.full_url, "headers": dict(req.header_items()), "data": req.data})
        preds = {"predictions": [
            {"class": "person", "confidence": 0.9, "x": 100, "y": 100, "width": 30, "height": 60},
            {"class": "person", "confidence": 0.2, "x": 50, "y": 50, "width": 20, "height": 20},
            {"class": "dog", "confidence": 0.99, "x": 5, "y": 5, "width": 5, "height": 5},
            {"class": "chair", "confidence": 0.7, "x": W // 2, "y": 170, "width": 40, "height": 100},
        ]}
        return _Resp(json.dumps(preds))

    args = _Args(hosted_model="coco/40", api_url="https://serverless.roboflow.com", hosted_timeout=5,
                 threshold=0.4)
    old_key = os.environ.get("ROBOFLOW_API_KEY")
    old_open = rf.urllib.request.urlopen
    frame = ROOT / "dataset_guard_eval" / "images" / "guard_heldout_051.jpg"
    zone = tuple(rv.DEFAULT_ZONE)
    try:
        os.environ["ROBOFLOW_API_KEY"] = "unit-test-key-not-real"
        rf.urllib.request.urlopen = fake_urlopen
        # Refused plans never touch the network.
        refused = [
            rf.parse_plan(200, dict(free_flags, is_pro=True)),
            rf.parse_plan(200, dict(free_flags, is_enterprise=True)),
            rf.parse_plan(200, dict(free_flags, is_trial=True)),
            rf.parse_plan(200, dict(free_flags, over_quota=True)),
            rf.parse_plan(200, {"hello": 1}),
            rf.parse_plan(200, []),
            rf.parse_plan(401, {}),
        ]
        for bad_plan in refused:
            res = rf.hosted_infer(frame, zone, args, bad_plan)
            assert res["ran"] is False and res["status"] in ("cost_guard_refused", "bad_api_key"), res
        res_err = rf.hosted_infer(frame, zone, args, {"http": None, "error": "URLError: boom", "free_tier": True})
        assert res_err["status"] == "cost_guard_refused", res_err
        assert calls == [], "a refused plan must not send a hosted request"
        os.environ.pop("ROBOFLOW_API_KEY", None)
        assert rf.hosted_infer(frame, zone, args, plan)["status"] == "needs_api_key"
        assert calls == []
        os.environ["ROBOFLOW_API_KEY"] = "unit-test-key-not-real"
        res = rf.hosted_infer(frame, zone, args, plan)
        assert res["ran"] is True and res["status"] == "ok", res
        assert len(calls) == 1 and calls[0]["url"] == "https://serverless.roboflow.com/coco/40"
        assert calls[0]["headers"].get("Authorization") == "Bearer unit-test-key-not-real"
        assert base64.b64decode(calls[0]["data"]) == frame.read_bytes(), "body must be the base64 image"
        assert [b["label"] for b in res["boxes"]] == ["person", "chair"], res["boxes"]
        assert res["n_predictions"] == 4
        assert res["decision"]["chair_blocked"] is True, "stub chair should block the corridor"
        assert res["decision"]["pred"]["action"] in rv.ACTIONS
        assert "unit-test-key-not-real" not in json.dumps(res), "the key must never be written to the result"
    finally:
        rf.urllib.request.urlopen = old_open
        if old_key is None:
            os.environ.pop("ROBOFLOW_API_KEY", None)
        else:
            os.environ["ROBOFLOW_API_KEY"] = old_key
    return ("plan guard fails closed: Free Tier allowed; pro/enterprise/trial/over-quota/missing flags/plan "
            "errors refused with no hosted request; batch guard allows 88 frames (0.016544 credits; worst case "
            "with 1 retry/frame 0.033088) and refuses paid/unclear/unknown-rate/over-allowance batches; stub "
            "call hits /coco/40 with a Bearer header and base64 body, drops dog and low-score boxes, keeps "
            "person+chair, and never writes the key")


def test_roboflow_hosted_eval_loop():
    """Offline test of eval_heldout's hosted loop: guard first, retry, plan after."""
    sys.path.insert(0, str(ROOT / "deploy"))
    import roboflow_check as rf

    key_env = "ROBOFLOW_API_KEY"
    old_key = os.environ.get(key_env)
    old_open = rf.urllib.request.urlopen
    free_flags = {"is_enterprise": False, "is_pro": False, "is_trial": False, "over_quota": False}
    state = {"posts": 0, "plan_gets": 0, "plan": "free", "fail_first_post": True, "urls": []}

    class _Resp:
        def __init__(self, body):
            self.status = 200
            self._body = body.encode("utf-8")

        def read(self, n=-1):
            return self._body if n is None or n < 0 else self._body[:n]

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def fake_urlopen(req, timeout=None):
        url = req.full_url
        state["urls"].append(url)
        if url.endswith("/usage/plan"):
            state["plan_gets"] += 1
            body = dict(free_flags)
            if state["plan"] == "pro":
                body["is_pro"] = True
            return _Resp(json.dumps(body))
        if url.endswith("/coco/40"):
            state["posts"] += 1
            if state["fail_first_post"]:
                state["fail_first_post"] = False
                raise urllib.error.HTTPError(url, 503, "stub failure once", {},
                                             io.BytesIO(b"stub failure once"))
            preds = {"predictions": [
                {"class": "person", "confidence": 0.8, "x": 160, "y": 150, "width": 30, "height": 100},
                {"class": "chair", "confidence": 0.7, "x": 120, "y": 170, "width": 40, "height": 100},
                {"class": "dog", "confidence": 0.99, "x": 10, "y": 10, "width": 5, "height": 5},
            ]}
            return _Resp(json.dumps(preds))
        raise AssertionError(f"unexpected URL {url}")

    rows = rv.load_jsonl(eh.DEFAULT_DATA)[:2]
    root = ROOT / "dataset_guard_eval"
    args = _Args(detector="roboflow-hosted", hosted_model="coco/40",
                 api_url="https://serverless.roboflow.com", hosted_timeout=5,
                 hosted_retries=1, hosted_retry_wait=0.0, threshold=0.4)
    try:
        rf.urllib.request.urlopen = fake_urlopen
        os.environ.pop(key_env, None)
        try:
            eh.detect_all(rows, root, args)
            raise AssertionError("missing key should stop the hosted loop")
        except SystemExit as exc:
            assert "ROBOFLOW_API_KEY" in str(exc), str(exc)
        assert state["urls"] == [], "missing key must send no request"

        os.environ[key_env] = "unit-test-key-not-real"
        state["plan"] = "pro"
        try:
            eh.detect_all(rows, root, args)
            raise AssertionError("a paid plan should stop the hosted loop")
        except SystemExit as exc:
            assert "cost_guard_refused" in str(exc), str(exc)
        assert state["posts"] == 0 and state["plan_gets"] == 1, state

        state.update({"plan": "free", "posts": 0, "plan_gets": 0, "fail_first_post": True, "urls": []})
        dets, info, times, extra = eh.detect_all(rows, root, args)
        assert state["posts"] == 3 and state["plan_gets"] == 2, state
        assert len(dets) == 2 and all(len(dets[r["image"]]) == 2 for r in rows), dets
        assert all(d["label"] in ("person", "chair") for r in rows for d in dets[r["image"]]), \
            "dog must be dropped"
        assert len(times) == 2 and all(t >= 0 for t in times)
        assert info["name"] == "roboflow-hosted-coco/40" and info["model_id"] == "coco/40"
        assert info["plan"]["free_tier"] is True and info["threshold_floor"] == 0.25
        h = extra["hosted"]
        assert (h["frames_ok"], h["http_200"], h["retries"]) == (2, 2, 1), h
        assert h["plan_after"]["free_tier"] is True and h["plan_after"]["over_quota"] is False
        cost = h["cost"]
        assert cost["frames"] == 2 and cost["total_credits"] == 0.000376
        assert cost["max_calls"] == 4 and cost["max_credits_with_retries"] == 0.000752
        assert cost["retries_per_frame"] == 1 and cost["usd"] == 0.0
        assert set(extra["latency_by_image"]) == {r["image"] for r in rows}
        assert all(v >= 0 for v in extra["latency_by_image"].values())
        blob = json.dumps({"dets": dets, "info": info, "extra": extra})
        assert "unit-test-key-not-real" not in blob, "the key must never be written to outputs"
    finally:
        rf.urllib.request.urlopen = old_open
        if old_key is None:
            os.environ.pop(key_env, None)
        else:
            os.environ[key_env] = old_key
    return ("hosted eval loop: missing key and paid plan stop with 0 hosted POSTs; Free Tier plan runs "
            "2 frames, retries one 503, re-checks the plan after, drops dog, keeps person+chair, counts "
            "the retry in the cost guard, and writes no key material")


def test_roboflow_hosted_eval():
    """88-frame hosted coco/40 run: same frames/pass rule as local Nano, Free Tier only."""
    if not ROBOFLOW_HELDOUT_RESULTS.exists():
        raise SkipTest("results/rule_heldout_roboflow_hosted_coco40.json not present")
    raw = ROBOFLOW_HELDOUT_RESULTS.read_text(encoding="utf-8")
    token_like = re.compile(r"Bearer\s+[A-Za-z0-9]{16,}|api_key=[A-Za-z0-9]{16,}")
    assert not token_like.search(raw), "no key material in the hosted eval result"
    if ROBOFLOW_HELDOUT_LOG.exists():
        assert not token_like.search(ROBOFLOW_HELDOUT_LOG.read_text(encoding="utf-8")), \
            "no key material in the hosted eval log"
    data = json.loads(raw)
    s, items = data["summary"], data["items"]
    assert len(items) == 88 and [it["index"] for it in items] == list(range(88))
    guard_items = [it for it in items if it["task"] == "guard"]
    legacy_items = [it for it in items if it["task"] == "legacy"]
    assert len(guard_items) == 64 and len(legacy_items) == 24

    det = s["detector"]
    assert det["name"] == "roboflow-hosted-coco/40" and det["model_id"] == "coco/40"
    assert det["package"].startswith("Roboflow Serverless Cloud API")
    assert det["threshold_floor"] == 0.25 and det["api_url"].endswith("/coco/40")
    for plan in (det["plan"], s["timing"]["hosted"]["plan_after"]):
        assert plan.get("http") == 200 and plan.get("free_tier") is True, plan
        assert plan.get("is_pro") is False and plan.get("is_enterprise") is False
        assert plan.get("is_trial") is False and plan.get("over_quota") is False
    assert s["threshold"] == rc.DEFAULT_THRESHOLD and s["pick"] == rc.DEFAULT_PICK

    for it in items:
        assert isinstance(it.get("detections"), list), it["image"]
        assert isinstance(it.get("latency_ms"), (int, float)) and it["latency_ms"] > 0, it["image"]
        sc = rv.score_against_label({**it["true"], "class": it["class"]}, it["pred"])
        for key in ("format_ok", "action_ok", "obstacle_ok", "target_ok", "unsafe"):
            assert bool(sc[key]) == bool(it[key]), f"{it['image']}: stored {key} differs from the score rules"
    for key, rows_group in (("guard", guard_items), ("legacy", legacy_items), ("all_88", items)):
        st = _score_stats(rows_group)
        for k, v in st.items():
            assert s[key][k] == v, f"{key}.{k}: summary {s[key][k]} != recomputed {v}"

    g = s["guard"]
    rule = g["guard_rule"]
    assert rule["needs"] == eh.GUARD_RULE_NEEDS, "pass rule differs from eval_heldout.GUARD_RULE_NEEDS"
    assert eh.guard_rule(g) == rule, "stored guard rule differs from eval_heldout.guard_rule"
    assert rule["passed"] is True
    assert g["action_accuracy"] == 0.8594 and g["target_accuracy"] == 0.9375 and g["unsafe_actions"] == 0
    assert s["legacy"]["action_accuracy"] == 1.0 and s["legacy"]["target_accuracy"] == 1.0
    assert s["legacy"]["unsafe_actions"] == 0
    assert s["all_88"]["action_accuracy"] == 0.8977 and s["all_88"]["unsafe_actions"] == 0

    grid = s["guard_grid"]
    assert len(grid) == 24
    default_rows = [x for x in grid if x["threshold"] == s["threshold"] and x["pick"] == s["pick"]
                    and x["use_chairs"] is True]
    assert len(default_rows) == 1
    for key in ("action_accuracy", "target_accuracy", "obstacle_accuracy", "unsafe_actions"):
        assert default_rows[0][key] == g[key]
    assert sum(1 for x in grid if x["guard_rule"]["passed"]) == 18
    assert min(x["action_accuracy"] for x in grid) >= 0.79

    for it in guard_items:
        dets = it["detections"]
        persons = [d for d in dets if d["label"] == "person" and d["score"] >= s["threshold"]]
        chairs = [d for d in dets if d["label"] == "chair" and d["score"] >= s["threshold"]]
        dec = rc.guard_decision(persons, it["zone"], chairs, pick=s["pick"], min_score=0.0,
                                use_chairs=True, chair_min_score=s["threshold"])
        assert dec["pred"] == it["pred"], f"{it['image']}: stored guard pred differs from the rule controller"
        assert dec["rule_class"] == it["rule_class"]

    legacy_note = "legacy recompute skipped (Pillow/numpy missing)"
    try:
        import numpy  # noqa: F401
        from PIL import Image
        rc.red_box(Image.new("RGB", (W, H), (128, 128, 128)))
    except Exception as exc:
        legacy_note = f"legacy recompute skipped ({type(exc).__name__})"
    else:
        for it in legacy_items:
            im = Image.open(ROOT / "dataset_guard_eval" / it["image"]).convert("RGB")
            chairs = [d for d in it["detections"] if d["label"] == "chair"]
            dec = rc.inspect_decision(im, chairs, use_chairs=True)
            assert dec["pred"] == it["pred"], f"{it['image']}: stored legacy pred differs from the rule controller"
            assert dec["rule_class"] == it["rule_class"]
        legacy_note = "24 legacy decisions recomputed from stored chair boxes + images"

    t = s["timing"]
    lat = [it["latency_ms"] for it in items]
    assert t["frames"] == 88 and t["total_seconds"] > 0
    assert abs(t["median_ms"] - statistics.median(lat)) <= 0.15
    assert abs(t["mean_ms"] - statistics.mean(lat)) <= 0.2
    assert abs(t["min_ms"] - min(lat)) <= 0.15 and abs(t["max_ms"] - max(lat)) <= 0.15
    h = t["hosted"]
    assert h["frames_ok"] == 88 and h["http_200"] == 88 and h["retries"] == 0
    cost = h["cost"]
    assert cost["frames"] == 88 and cost["model_id"] == "coco/40"
    assert cost["credits_per_image"] == 0.000188
    assert cost["total_credits"] == 0.016544 == round(88 * 0.000188, 6)
    assert cost["free_tier_credits_per_month"] == 10.0 and cost["total_credits"] < 10.0
    assert cost["usd"] == 0.0
    if "max_credits_with_retries" in cost:
        assert cost["max_credits_with_retries"] >= cost["total_credits"]

    nano_raw = json.loads(RF_RESULTS.read_text(encoding="utf-8"))
    nano = nano_raw["summary"]
    assert nano["data"] == s["data"] and nano["threshold"] == s["threshold"] and nano["pick"] == s["pick"]
    assert nano["detector"]["threshold_floor"] == det["threshold_floor"] == 0.25
    assert [it["image"] for it in items] == [it["image"] for it in nano_raw["items"]]
    assert nano["vlm_baseline"] == s["vlm_baseline"]
    return (f"hosted coco/40 on all 88 frames: guard action {g['action_accuracy']:.4f} / target "
            f"{g['target_accuracy']:.4f} / unsafe {g['unsafe_actions']} -> guard rule PASS; grid "
            f"0.7969-0.8594, 18/24 pass; local Nano {nano['guard']['action_accuracy']:.4f}; hosted median "
            f"{t['median_ms']:.1f} ms/frame (local {nano['timing']['median_ms']:.1f}); 88/88 HTTP 200, 0 retries, "
            f"Free Tier before+after, {cost['total_credits']} credits ($0); boxes reproduce guard preds; {legacy_note}")


def test_external_eval():
    """56-frame hand-labelled COCO val2017 external set: gold, hosted and local Nano results."""
    if not (EXTERNAL_ROWS.exists() and EXTERNAL_LABELS.exists() and EXTERNAL_GOLD.exists()):
        raise SkipTest("dataset_external_eval or results/rule_external_coco_gold.json not present")
    rows, labels, doc = ee.load_set(EXTERNAL_ROWS, EXTERNAL_LABELS)
    assert len(rows) == 56 and len(labels) == 56 and doc["labels"] == labels
    assert ee.is_coco_external(rows) is True and ee.is_coco_external(rows[:1]) is True
    assert "rubric" in doc and "target" in doc["rubric"] and "chair" in doc["rubric"]
    groups = {g: sum(1 for r in rows if r["group"] == g) for g in ("inside", "outside", "empty", "chair_miss_pool")}
    assert groups == {"inside": 24, "outside": 8, "empty": 8, "chair_miss_pool": 16}, groups
    assert sum(1 for r in rows if r["chairs"]) == 36 and sum(1 for r in rows if r["persons"]) == 42
    ids = [r["id"] for r in rows]
    assert ids == [f"ext_{i:03d}" for i in range(1, 57)]
    for r in rows:
        assert r["source"].startswith("hf:LibreYOLO/coco-val2017-mini500@main:images/val2017/"), r["source"]
        assert r["coco_image_id"] and r["coco_license"]
        img = ROOT / "dataset_external_eval" / r["image"]
        assert img.exists()
        try:
            from PIL import Image
            assert Image.open(img).size == (W, H), r["image"]
        except ImportError:
            pass
        # chair_pool is exactly the COCO-box rule outcome on this frame
        pool = (("rule_hit" if any(ee.blocking_chair_params([{"box": c, "score": 1.0}], *ee.CHAIR_DEFAULT)
                                  for c in r["chairs"]) else "rule_miss") if r["chairs"] else "no_chair")
        assert r["chair_pool"] == pool, (r["id"], r["chair_pool"], pool)
    pools = {p: sum(1 for r in rows if r["chair_pool"] == p) for p in ("rule_hit", "rule_miss", "no_chair")}
    assert pools == {"rule_hit": 13, "rule_miss": 23, "no_chair": 20}, pools
    # default grid points equal the live rule controller
    assert ee.PERSON_DEFAULT == (rc.PERSON_X_LEFT, rc.PERSON_X_RIGHT, rc.PERSON_FAR_H, rc.PERSON_CLOSE_H)
    assert ee.CHAIR_DEFAULT == (0.28, 0.14, 0.55)
    for r in rows:
        for c in r["chairs"]:
            assert ee.blocking_chair_params([{"box": c, "score": 1.0}], *ee.CHAIR_DEFAULT) == (
                rc.blocking_chair([{"box": c, "score": 1.0}], min_score=0.0) is not None), r["id"]
        for p in r["persons"]:
            assert ee.classify_person_params(p, *ee.PERSON_DEFAULT) == rc.classify_person(p), r["id"]

    # person_grid must drop person boxes below the run threshold
    fz = [0, 0, W, H]
    f_rows, f_lab = [{"id": "x", "zone": fz}], {"x": {"action": "HOVER"}}
    f_dets = {"x": {"person": [{"label": "person", "score": 0.30, "box": [80, 20, 160, 220]}]}}
    assert ee.person_grid(f_rows, f_lab, f_dets, 0.4)["default"]["action_agreement"] == 1.0
    assert ee.person_grid(f_rows, f_lab, f_dets, 0.25)["default"]["action_agreement"] == 0.0

    # gold arm: stored items/summary equal a fresh run from rows + hand labels
    gold = json.loads(EXTERNAL_GOLD.read_text(encoding="utf-8"))
    gs, gitems = gold["summary"], gold["items"]
    assert [it["id"] for it in gitems] == ids
    dets = ee.gold_dets(rows)
    rec = ee.eval_items(rows, labels, dets, 0.0, rc.DEFAULT_PICK)
    sm = ee.summarize(rec)
    for key in ("action_accuracy", "target_accuracy", "obstacle_accuracy", "unsafe_actions",
                "raw_action_accuracy", "raw_person_action_accuracy",
                "raw_person_action_accuracy_hand_target", "unsafe_without_chair_rule"):
        assert gs[key] == sm[key], f"gold {key}: {gs[key]} != {sm[key]}"
    assert gs["guard_rule"] == sm["guard_rule"] and gs["by_group"] == sm["by_group"]
    assert gs["by_hand_action"] == sm["by_hand_action"]
    assert gs["chair_confusion"] == sm["chair_confusion"] and gs["chair_by_pool"] == sm["chair_by_pool"]
    for it, ri in zip(gitems, rec):
        assert it["pred"] == ri["pred"] and it["rule_class"] == ri["rule_class"], it["id"]
        assert it["chair_blocked"] == ri["chair_blocked"] and it["hand"] == ri["hand"]
        assert it["chair_pool"] == ri["chair_pool"], it["id"]
        for key in ("action_ok", "target_ok", "obstacle_ok", "unsafe"):
            assert bool(it[key]) == bool(ri[key]), (it["id"], key)
    gcc = gs["chair_confusion"]
    assert (gcc["tp"], gcc["fp"], gcc["fn"], gcc["tn"]) == (11, 2, 0, 43)
    gp = gs["chair_by_pool"]
    assert gp["by_pool"]["rule_hit"]["hand_chair_true"] == 11 and gp["by_pool"]["rule_miss"]["hand_chair_true"] == 0
    assert gp["by_pool"]["rule_miss"]["flagged"] == 0 and gp["by_pool"]["no_chair"]["flagged"] == 0
    assert gp["specificity_chair_present"] == 0.92 and gp["chair_present_negatives"] == 25
    assert gs["guard_rule"]["passed"] is False and gs["unsafe_actions"] == 0
    assert gs["hand_composition"]["target_true"] == 30 and gs["hand_composition"]["chair_true"] == 11
    assert not any("was not run on this set" in n for n in gs["notes"]), "stale local-not-run note in gold"
    pg = ee.person_grid(rows, labels, dets, 0.0)
    cg = ee.chair_grid(rows, labels, dets, 0.0)
    for key in ("combos", "default", "best_agreement", "worst_agreement", "n_best_combos"):
        assert gs["person_grid"][key] == pg[key], f"person_grid.{key}"
    for key in ("combos", "default", "best_balanced_accuracy", "worst_balanced_accuracy", "n_best_combos"):
        assert gs["chair_grid"][key] == cg[key], f"chair_grid.{key}"
    assert pg["combos"] == 81 and cg["combos"] == 64
    assert gs["action_accuracy"] == 0.7679 and gs["person_grid"]["default"]["action_agreement"] == 0.7679
    assert gs["person_grid"]["best_agreement"] == 0.875 and gs["person_grid"]["n_best_combos"] == 9
    assert cg["default"]["balanced_accuracy"] == 0.9778
    assert cg["best_balanced_accuracy"] == 1.0 and cg["n_best_combos"] == 1
    best_cg = next(g for g in cg["grid"] if g["balanced_accuracy"] == 1.0)
    assert (best_cg["cx_half"], best_cg["min_h_frac"], best_cg["min_bottom_frac"]) == (0.25, 0.14, 0.6)
    detail = (f"56 frames (24 inside / 8 outside / 8 empty / 16 chair_miss_pool; 36 with chair boxes, 42 with person boxes; "
              f"pools rule_hit 13 / rule_miss 23 / no_chair 20); gold boxes: "
              f"action {gs['action_accuracy']:.4f}, target {gs['target_accuracy']:.4f}, chair TP/FP/FN/TN "
              f"{gcc['tp']}/{gcc['fp']}/{gcc['fn']}/{gcc['tn']}, chair-present spec "
              f"{gp['specificity_chair_present']}, unsafe {gs['unsafe_actions']}; stored gold decisions/grids reproduce")

    if not EXTERNAL_HOSTED.exists():
        raise SkipTest("results/rule_external_coco_hosted.json not present (gold arm checked)")
    raw = EXTERNAL_HOSTED.read_text(encoding="utf-8")
    token_like = re.compile(r"Bearer\s+[A-Za-z0-9]{16,}|api_key=[A-Za-z0-9]{16,}")
    assert not token_like.search(raw), "no key material in the hosted external result"
    if EXTERNAL_HOSTED_LOG.exists():
        assert not token_like.search(EXTERNAL_HOSTED_LOG.read_text(encoding="utf-8")), "no key material in the log"
    hd = json.loads(raw)
    hs, hitems = hd["summary"], hd["items"]
    assert [it["id"] for it in hitems] == ids
    det = hs["detector"]
    assert det["name"] == "roboflow-hosted-coco/40" and det["model_id"] == "coco/40"
    assert det["api_url"].endswith("/coco/40") and det["threshold_floor"] == ee.DET_FLOOR == 0.25
    for plan in (det["plan"], hs["timing"]["hosted"]["plan_after"]):
        assert plan.get("http") == 200 and plan.get("free_tier") is True, plan
        assert plan.get("is_pro") is False and plan.get("over_quota") is False, plan
    assert hs["threshold"] == rc.DEFAULT_THRESHOLD and hs["pick"] == rc.DEFAULT_PICK
    hdets = {}
    for it in hitems:
        d = it["detections"]
        assert set(d) == {"person", "chair"}, it["id"]
        assert isinstance(it["latency_ms"], (int, float)) and it["latency_ms"] > 0, it["id"]
        hdets[it["id"]] = d
        persons = [p for p in d["person"] if p["score"] >= hs["threshold"]]
        chairs = [c for c in d["chair"] if c["score"] >= hs["threshold"]]
        dec = rc.guard_decision(persons, it["zone"], chairs, pick=hs["pick"], min_score=0.0,
                                use_chairs=True, chair_min_score=0.0)
        assert dec["pred"] == it["pred"] and dec["rule_class"] == it["rule_class"], it["id"]
        assert dec["chair_blocked"] == it["chair_blocked"], it["id"]
        sc = rv.score_against_label({"action": it["hand"]["action"], "target_visible": it["hand"]["target"],
                                     "obstacle_ahead": it["hand"]["chair"]}, it["pred"])
        for key in ("format_ok", "action_ok", "obstacle_ok", "target_ok", "unsafe"):
            assert bool(sc[key]) == bool(it[key]), (it["id"], key)
    rec_h = ee.eval_items(rows, labels, hdets, hs["threshold"], hs["pick"])
    smh = ee.summarize(rec_h)
    for key in ("action_accuracy", "target_accuracy", "obstacle_accuracy", "unsafe_actions",
                "raw_action_accuracy", "raw_person_action_accuracy", "unsafe_without_chair_rule"):
        assert hs[key] == smh[key], f"hosted {key}: {hs[key]} != {smh[key]}"
    assert hs["guard_rule"] == smh["guard_rule"] and hs["chair_confusion"] == smh["chair_confusion"]
    assert hs["by_group"] == smh["by_group"] and hs["by_hand_action"] == smh["by_hand_action"]
    assert hs["chair_by_pool"] == smh["chair_by_pool"]
    cc = hs["chair_confusion"]
    assert (cc["tp"], cc["fp"], cc["fn"], cc["tn"]) == (9, 2, 2, 43)
    assert hs["chair_by_pool"]["by_pool"]["rule_miss"]["flagged"] == 0
    assert hs["guard_rule"]["passed"] is True and hs["unsafe_actions"] == 0
    assert not any("was not run on this set" in n for n in hs["notes"]), "stale local-not-run note in hosted"
    t = hs["timing"]
    lat = [it["latency_ms"] for it in hitems]
    assert t["frames"] == 56 and abs(t["median_ms"] - statistics.median(lat)) <= 0.15
    assert abs(t["mean_ms"] - statistics.mean(lat)) <= 0.15
    assert t["p95_ms"] is not None and t["p95_ms"] >= t["median_ms"]
    assert t["hosted"]["frames_ok"] == 56 and t["hosted"]["http_200"] == 56 and t["hosted"]["retries"] == 0
    cost = t["hosted"]["cost"]
    assert cost["frames"] == 56 and cost["credits_per_image"] == 0.000188
    assert cost["total_credits"] == 0.010528 == round(56 * 0.000188, 6)
    assert cost["usd"] == 0.0 and cost["total_credits"] < 10.0
    pg_h = ee.person_grid(rows, labels, hdets, hs["threshold"])
    cg_h = ee.chair_grid(rows, labels, hdets, hs["threshold"])
    for key in ("combos", "default", "best_agreement", "worst_agreement", "n_best_combos"):
        assert hs["person_grid"][key] == pg_h[key], f"hosted person_grid.{key}"
    for key in ("combos", "default", "best_balanced_accuracy", "worst_balanced_accuracy", "n_best_combos"):
        assert hs["chair_grid"][key] == cg_h[key], f"hosted chair_grid.{key}"
    assert pg_h["default"]["action_agreement"] == 0.8036 and pg_h["best_agreement"] == 0.875
    assert cg_h["default"]["balanced_accuracy"] == 0.8869 and cg_h["best_balanced_accuracy"] == 0.898
    assert hs["action_accuracy"] == 0.8036
    detail += (f"; hosted coco/40: action {hs['action_accuracy']:.4f}, target {hs['target_accuracy']:.4f}, "
               f"chair TP/FP/FN/TN {cc['tp']}/{cc['fp']}/{cc['fn']}/{cc['tn']}, unsafe {hs['unsafe_actions']}, "
               f"median {t['median_ms']:.1f} ms / mean {t['mean_ms']:.1f} ms per frame, 56/56 HTTP 200, 0 retries, "
               f"Free Tier before+after, {cost['total_credits']} credits ($0); hosted decisions/grids reproduce")

    local_details = []
    for arm, res_path, boxes_path in EXTERNAL_LOCAL_ARMS:
        if not (res_path.exists() and boxes_path.exists()):
            if arm == "nano":
                raise SkipTest("local Nano external result/boxes not present (gold and hosted arms checked)")
            continue
        exp = EXTERNAL_LOCAL_EXPECT[arm]
        ld = json.loads(res_path.read_text(encoding="utf-8"))
        ls, litems = ld["summary"], ld["items"]
        assert [it["id"] for it in litems] == ids
        assert ls["detector"]["name"] == f"boxes-file:{boxes_path.name}", arm
        assert ls["boxes_file"] == f"dataset_external_eval/{boxes_path.name}", arm
        assert ls["threshold"] == rc.DEFAULT_THRESHOLD == 0.4 and ls["pick"] == rc.DEFAULT_PICK
        raw_doc = json.loads(boxes_path.read_text(encoding="utf-8"))
        meta, raw_boxes = raw_doc["meta"], raw_doc["by_id"]
        assert list(raw_boxes) == ids
        assert meta["tool"] == "sim/export_local_boxes.py" and meta["detector"] == f"rfdetr-{arm}", arm
        assert meta["score_floor"] == ee.DET_FLOOR == 0.25 and meta["threads"] == 4
        n_person = n_chair = 0
        for fid, bl in raw_boxes.items():
            assert isinstance(bl, list), fid
            for b in bl:
                assert set(b) == {"label", "score", "box"} and b["label"] in ("person", "chair"), (fid, b)
                assert b["score"] >= ee.DET_FLOOR and len(b["box"]) == 4, (fid, b)
                n_person += b["label"] == "person"
                n_chair += b["label"] == "chair"
        assert (meta["frames"], meta["person_boxes"], meta["chair_boxes"]) == (56, n_person, n_chair), (arm, n_person, n_chair)
        assert meta["rfdetr_version"] == "1.14.3" and meta["torch_version"].endswith("+cpu"), meta
        assert ls["detector"]["meta"] == meta, arm
        assert any(f"rfdetr-{arm}" in n and "did not re-run the detector" in n for n in ls["notes"]), arm
        assert any(f"Detector in-domain note: rfdetr-{arm}" in n for n in ls["notes"]), arm
        assert not any("was not run on this set" in n for n in ls["notes"]), f"stale local-not-run note in {arm}"
        # the stored boxes on disk reproduce the stored result through the rule
        ldets = {}
        for it in litems:
            d = it["detections"]
            assert set(d) == {"person", "chair"}, it["id"]
            assert d["person"] == [b for b in raw_boxes[it["id"]] if b["label"] == "person"], it["id"]
            assert d["chair"] == [b for b in raw_boxes[it["id"]] if b["label"] == "chair"], it["id"]
            ldets[it["id"]] = d
            persons = [p for p in d["person"] if p["score"] >= ls["threshold"]]
            chairs = [c for c in d["chair"] if c["score"] >= ls["threshold"]]
            dec = rc.guard_decision(persons, it["zone"], chairs, pick=ls["pick"], min_score=0.0,
                                    use_chairs=True, chair_min_score=0.0)
            assert dec["pred"] == it["pred"] and dec["rule_class"] == it["rule_class"], (arm, it["id"])
            assert dec["chair_blocked"] == it["chair_blocked"], (arm, it["id"])
            sc = rv.score_against_label({"action": it["hand"]["action"], "target_visible": it["hand"]["target"],
                                         "obstacle_ahead": it["hand"]["chair"]}, it["pred"])
            for key in ("format_ok", "action_ok", "obstacle_ok", "target_ok", "unsafe"):
                assert bool(sc[key]) == bool(it[key]), (arm, it["id"], key)
        rec_l = ee.eval_items(rows, labels, ldets, ls["threshold"], ls["pick"])
        sml = ee.summarize(rec_l)
        for key in ("action_accuracy", "target_accuracy", "obstacle_accuracy", "unsafe_actions",
                    "raw_action_accuracy", "raw_person_action_accuracy", "raw_person_action_accuracy_hand_target",
                    "unsafe_without_chair_rule"):
            assert ls[key] == sml[key], f"{arm} {key}: {ls[key]} != {sml[key]}"
        assert ls["guard_rule"] == sml["guard_rule"] and ls["chair_confusion"] == sml["chair_confusion"], arm
        assert ls["by_group"] == sml["by_group"] and ls["by_hand_action"] == sml["by_hand_action"], arm
        assert ls["chair_by_pool"] == sml["chair_by_pool"], arm
        lcc = ls["chair_confusion"]
        assert (lcc["tp"], lcc["fp"], lcc["fn"], lcc["tn"]) == exp["chair"], arm
        lp = ls["chair_by_pool"]["by_pool"]
        assert lp["rule_hit"]["flagged"] == exp["rule_hit_flagged"] and lp["rule_miss"]["flagged"] == exp["rule_miss_flagged"], arm
        assert lp["rule_miss"]["fp"] == exp["rule_miss_fp"] and lp["no_chair"]["flagged"] == 0, arm
        assert ls["chair_by_pool"]["specificity_chair_present"] == exp["chair_present_spec"], arm
        assert ls["guard_rule"]["passed"] is False and ls["unsafe_actions"] == 0, arm
        blocked = {it["id"]: it["chair_blocked"] for it in litems}
        for fid, val in exp["blocked"].items():
            assert blocked[fid] is val, (arm, fid, blocked[fid])
        pg_l = ee.person_grid(rows, labels, ldets, ls["threshold"])
        cg_l = ee.chair_grid(rows, labels, ldets, ls["threshold"])
        for key in ("combos", "default", "best_agreement", "worst_agreement", "n_best_combos"):
            assert ls["person_grid"][key] == pg_l[key], f"{arm} person_grid.{key}"
        for key in ("combos", "default", "best_balanced_accuracy", "worst_balanced_accuracy", "n_best_combos"):
            assert ls["chair_grid"][key] == cg_l[key], f"{arm} chair_grid.{key}"
        assert ls["action_accuracy"] == exp["action"] and ls["target_accuracy"] == exp["target"] \
            and ls["obstacle_accuracy"] == exp["chair_flag"], arm
        assert pg_l["default"]["action_agreement"] == exp["person_default"] and pg_l["best_agreement"] == exp["person_best"], arm
        assert cg_l["default"]["balanced_accuracy"] == exp["chair_default"] and cg_l["best_balanced_accuracy"] == exp["chair_best"], arm
        if arm == "nano":
            assert lcc["fn"] == 1 and hs["chair_confusion"]["fn"] == 2  # local Nano catches ext_018; hosted misses it
        if arm == "small":
            assert lcc["fn"] == 0 and lcc["fp"] == 1 and hs["chair_confusion"]["fn"] == 2  # Small catches all 11 blocking chairs
        local_details.append(f"local RF-DETR-{arm.capitalize()}: action {ls['action_accuracy']:.4f}, "
                             f"target {ls['target_accuracy']:.4f}, chair TP/FP/FN/TN "
                             f"{lcc['tp']}/{lcc['fp']}/{lcc['fn']}/{lcc['tn']}, unsafe {ls['unsafe_actions']}, "
                             f"{n_person} person + {n_chair} chair boxes from {boxes_path.name}")
    detail += "; " + "; ".join(local_details) + "; local boxes/decisions/grids reproduce offline (no torch)"
    return detail


def test_external_doc_numbers():
    """Numbers quoted in the external-test docs match the stored result and boxes JSON."""
    import check_doc_numbers as cdn
    missing = cdn.missing_inputs()
    if missing:
        raise AssertionError(f"doc-number check inputs missing ({len(missing)}): "
                             f"{', '.join(missing[:5])}")
    checks, failures = cdn.check()
    if failures:
        raise AssertionError(f"{len(failures)} of {checks} doc-number checks failed; "
                             f"first: {failures[0]}")
    tamper_problems = cdn.tamper_selftest()
    if tamper_problems:
        raise AssertionError(f"doc-number tamper self-test failed: {'; '.join(tamper_problems)}")
    return (f"{checks} checks pass: COCO external and real-clip headline scores, chair counts, "
            f"grids, mismatch ids, timings and provenance quoted in 7 docs match the stored 6 result "
            f"JSONs, 3 boxes JSONs, rows, labels and clip sources; 4 in-memory tamper cases caught")


def test_clip_frames_helper():
    """sim/extract_clip_frames.py: sampling, cyan-zone frame, ffmpeg clip and fake cv2."""
    import subprocess
    import tempfile

    import extract_clip_frames as ecf

    assert ecf.sample_times(3.2, 1.0) == [0.0, 1.0, 2.0, 3.0], ecf.sample_times(3.2, 1.0)
    assert ecf.sample_times(3.2, 0.5, 0.25) == [0.25, 0.75, 1.25, 1.75, 2.25, 2.75]
    assert ecf.sample_times(0.0, 1.0) == []
    try:
        import numpy as np
        from PIL import Image, ImageDraw
    except Exception as exc:
        raise SkipTest(f"Pillow/numpy not installed ({type(exc).__name__})")

    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        (d / "clips").mkdir()
        for name in ("b.MOV", "a.mp4", "notes.txt"):
            (d / "clips" / name).write_bytes(b"x")
        got = [p.name for p in ecf.expand_clips([d / "clips", d / "clips" / "a.mp4"])]
        assert got == ["a.mp4", "b.MOV"], got

        im = Image.new("RGB", (640, 400), (90, 90, 90))
        ImageDraw.Draw(im).rectangle([0, 0, 319, 199], fill=(200, 30, 30))
        zone = (0.25, 0.25, 0.75, 0.75)
        fr = ecf.make_frame(im, zone)
        assert fr.size == (W, H), fr.size
        zx1, zy1, _, _ = rv.zone_rect(zone)
        assert fr.getpixel((zx1, zy1)) == rv.ZONE_COLOR, fr.getpixel((zx1, zy1))
        assert fr.getpixel((zx1 + 8, zy1 + 8)) != rv.ZONE_COLOR

        class FakeCap:
            def __init__(self, path):
                self.i = -1

            def isOpened(self):
                return True

            def get(self, prop):
                return 10.0 if prop == FakeCv2.CAP_PROP_FPS else 0.0

            def read(self):
                self.i += 1
                if self.i >= 32:
                    return False, None
                return True, np.full((40, 60, 3), self.i, dtype=np.uint8)

            def release(self):
                pass

        class FakeCv2:
            CAP_PROP_FPS = 1
            COLOR_BGR2RGB = 2
            VideoCapture = FakeCap

            @staticmethod
            def cvtColor(bgr, code):
                return np.ascontiguousarray(bgr[:, :, ::-1])

        cv_frames = list(ecf.collect_clip_frames("ignored.mp4", 1.0, 0.0, backend="cv2", cv2_mod=FakeCv2))
        assert [t for t, _ in cv_frames] == [0.0, 1.0, 2.0, 3.0], [t for t, _ in cv_frames]
        assert [fim.getpixel((5, 5))[0] for _, fim in cv_frames] == [0, 10, 20, 30]

        ffmpeg = ecf.find_ffmpeg()
        ffmpeg_note = "ffmpeg not found: video decode part skipped"
        if ffmpeg:
            clip = d / "clip.mp4"
            subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi",
                            "-i", "testsrc=size=640x360:rate=10", "-t", "3.2", "-pix_fmt", "yuv420p",
                            str(clip)], check=True, timeout=60)
            out_dir = d / "dataset"
            rows, sheet_files, labels_path0, labels_created = ecf.extract_clips(
                [clip], out_dir, prefix="t", zone=zone, every=1.0,
                backend="ffmpeg", sheets=d / "sheets", say=lambda *a: None)
            assert labels_path0 == out_dir / "hand_labels.json" and labels_created is True
            assert len(rows) == 4, [r["time_s"] for r in rows]
            assert [r["id"] for r in rows] == ["t_001", "t_002", "t_003", "t_004"]
            assert [r["time_s"] for r in rows] == [0.0, 1.0, 2.0, 3.0]
            assert rows[0]["source"] == "clip:clip.mp4@t=0.00s" and rows[0]["group"] == "clip"
            assert rows[0]["zone"] == [0.25, 0.25, 0.75, 0.75]
            assert rows[0]["persons"] == [] and rows[0]["chairs"] == [] and rows[0]["task"] == "guard_external"
            for r in rows:
                img = Image.open(out_dir / r["image"])
                assert img.size == (W, H), r["image"]
                # JPEG chroma subsampling softens the exact corner; sample the 4 px band inside it
                pr, pg, pb = img.getpixel((zx1 + 20, zy1 + 2))
                assert pg > 200 and pb > 200 and pr < 80, (r["image"], (pr, pg, pb))
            assert rv.load_jsonl(out_dir / "rows.jsonl") == rows
            assert len(sheet_files) == 1 and sheet_files[0].exists()

            # hand_labels.json template: rubric + one blank entry per frame id
            labels_path = out_dir / "hand_labels.json"
            assert labels_path.exists(), "missing hand_labels.json template"
            ldoc = json.loads(labels_path.read_text(encoding="utf-8"))
            assert ldoc["rubric"] == ecf.RUBRIC, "template rubric differs from ecf.RUBRIC"
            if EXTERNAL_LABELS.exists():
                ref = json.loads(EXTERNAL_LABELS.read_text(encoding="utf-8"))["rubric"]
                assert ldoc["rubric"] == ref, "template rubric differs from dataset_external_eval/hand_labels.json"
            assert list(ldoc["labels"]) == [r["id"] for r in rows]
            for fid, entry in ldoc["labels"].items():
                assert entry == {"target": None, "action": None, "chair": None, "note": ""}, (fid, entry)
            assert "replace this text" in ldoc["how"] and ldoc["labeller"] == "" and ldoc["date"] == ""
            assert ldoc["source_frames"].endswith("rows.jsonl")
            try:
                ee.load_set(out_dir / "rows.jsonl", labels_path)
                raise AssertionError("a blank labels template must not load for scoring")
            except SystemExit as exc:
                assert "blank" in str(exc) and "t_001" in str(exc), str(exc)
            # hand-editing typos get a clear message, not a bare assert
            bad_doc = json.loads(json.dumps(ldoc))
            bad_doc["labels"] = {r["id"]: {"target": False, "action": "HOVER", "chair": False, "note": ""}
                                 for r in rows}
            bad_doc["labels"]["t_002"] = {"target": "yes", "action": "left", "chair": False, "note": ""}
            bad_path = d / "bad_labels.json"
            bad_path.write_text(json.dumps(bad_doc), encoding="utf-8")
            try:
                ee.load_set(out_dir / "rows.jsonl", bad_path)
                raise AssertionError("invalid labels must not load for scoring")
            except SystemExit as exc:
                assert "invalid" in str(exc) and "t_002" in str(exc) and "FORWARD/BACKWARD" in str(exc), str(exc)

            try:
                ecf.extract_clips([clip], out_dir, prefix="t", zone=zone, every=1.0,
                                  backend="ffmpeg", say=lambda *a: None)
                raise AssertionError("existing rows.jsonl must need --overwrite")
            except SystemExit as exc:
                assert "--overwrite" in str(exc), str(exc)
            # --overwrite rewrites rows.jsonl but never wipes an existing hand_labels.json,
            # and kept filled labels still score.
            filled = json.loads(json.dumps(ldoc))
            filled["how"] = "unit-test labels"
            filled["labels"] = {r["id"]: {"target": False, "action": "HOVER", "chair": False, "note": "test"}
                                for r in rows}
            filled_text = json.dumps(filled, indent=1) + "\n"
            labels_path.write_text(filled_text, encoding="utf-8")
            msgs = []
            _, _, kept_path, kept_created = ecf.extract_clips(
                [clip], out_dir, prefix="t", zone=zone, every=1.0,
                backend="ffmpeg", overwrite=True, say=msgs.append)
            assert kept_path == labels_path and kept_created is False
            assert labels_path.read_text(encoding="utf-8") == filled_text, "overwrite wiped hand_labels.json"
            assert any("kept existing hand_labels.json" in m for m in msgs), msgs
            assert rv.load_jsonl(out_dir / "rows.jsonl") == rows
            k_rows, k_labels, _ = ee.load_set(out_dir / "rows.jsonl", labels_path)
            assert len(k_rows) == 4 and k_labels["t_001"]["action"] == "HOVER"
            # existing labels with other ids are kept too, with a warning
            labels_path.write_text(json.dumps({"labels": {"zzz_999": {"target": False}}}), encoding="utf-8")
            msgs = []
            ecf.extract_clips([clip], out_dir, prefix="t", zone=zone, every=1.0,
                              backend="ffmpeg", overwrite=True, say=msgs.append)
            assert any("WARNING" in m and "reconcile" in m for m in msgs), msgs
            assert "zzz_999" in labels_path.read_text(encoding="utf-8")
            ffmpeg_note = ("ffmpeg decode: 4 frames from a 3.2 s synthetic clip (320x240 + cyan zone), "
                           "rows.jsonl + contact sheet ok, hand_labels.json template (rubric + 4 blank "
                           "ids, refused by load_set with clear blank/invalid messages), filled labels "
                           "kept and loadable after --overwrite, mismatched labels kept with a warning, "
                           "refuses to overwrite rows.jsonl without --overwrite")
    return ("sample_times + expand_clips + cover-crop/cyan zone ok; fake cv2 picks frames 0/10/20/30; "
            + ffmpeg_note)


def test_boxes_export_helper():
    """sim/export_local_boxes.py -> sim/eval_external.py --detector boxes on a custom set."""
    import shutil
    import subprocess
    import tempfile

    import export_local_boxes as elb

    try:
        from PIL import Image  # noqa: F401
    except Exception as exc:
        raise SkipTest(f"Pillow not installed ({type(exc).__name__})")
    src_images = ROOT / "dataset_external_eval" / "images"
    if not (src_images / "ext_001.jpg").exists() or not (src_images / "ext_002.jpg").exists():
        raise SkipTest("dataset_external_eval images not present")

    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        (d / "images").mkdir()
        shutil.copyfile(src_images / "ext_001.jpg", d / "images" / "hs_001.jpg")
        shutil.copyfile(src_images / "ext_002.jpg", d / "images" / "hs_002.jpg")
        rows = [
            {"id": "hs_001", "image": "images/hs_001.jpg", "task": "guard_external", "group": "clip",
             "zone": [0.0, 0.0, 1.0, 1.0], "persons": [], "chairs": [], "source": "clip:test.mp4@t=0.00s"},
            {"id": "hs_002", "image": "images/hs_002.jpg", "task": "guard_external", "group": "clip",
             "zone": [0.0, 0.0, 1.0, 1.0], "persons": [], "chairs": [], "source": "clip:test.mp4@t=1.00s"},
        ]
        data = d / "rows.jsonl"
        data.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        assert elb.load_rows(data) == rows

        def fake_predict(frame):
            if frame.name == "hs_001.jpg":
                return [
                    {"label": "person", "score": 0.9, "box": [20, 80, 60, 200]},
                    {"label": "chair", "score": 0.31, "box": [130, 100, 190, 220]},
                    {"label": "dog", "score": 0.99, "box": [1, 1, 10, 10]},
                    {"label": "person", "score": 0.2, "box": [200, 80, 240, 200]},
                ]
            return [{"label": "chair", "score": 0.24, "box": [130, 100, 190, 220]}]

        by_id, stats = elb.export_boxes(rows, d, fake_predict, score_floor=0.25)
        assert stats["frames"] == 2 and stats["person_boxes"] == 1 and stats["chair_boxes"] == 1, stats
        assert [b["label"] for b in by_id["hs_001"]] == ["person", "chair"], by_id["hs_001"]
        assert by_id["hs_001"][0] == {"label": "person", "score": 0.9, "box": [20.0, 80.0, 60.0, 200.0]}
        assert by_id["hs_002"] == [], by_id["hs_002"]

        boxes_meta = {"tool": "sim/export_local_boxes.py", "detector": "rfdetr-nano", "weights": "test.pth",
                      "score_floor": 0.25, "threads": 4, "frames": 2, "person_boxes": 1, "chair_boxes": 1,
                      "total_ms": 12.3, "median_ms": 5.0, "max_ms": 6.0,
                      "rfdetr_version": "test", "torch_version": "test"}
        boxes_path = d / "boxes.json"
        boxes_path.write_text(json.dumps({"meta": boxes_meta, "by_id": by_id}, indent=1) + "\n", encoding="utf-8")
        labels = {
            "how": "unit-test labels",
            "rubric": {"target": "person in zone", "action": "thirds", "chair": "chair ahead"},
            "labels": {
                "hs_001": {"target": True, "action": "LEFT", "chair": False, "note": "left person"},
                "hs_002": {"target": False, "action": "HOVER", "chair": False, "note": "empty"},
            },
        }
        labels_path = d / "hand_labels.json"
        labels_path.write_text(json.dumps(labels, indent=1), encoding="utf-8")
        out_json, out_log = d / "out.json", d / "out.txt"
        r = subprocess.run([sys.executable, str(HERE / "eval_external.py"), "--data", str(data),
                            "--labels", str(labels_path), "--detector", "boxes", "--boxes", str(boxes_path),
                            "--out", str(out_json), "--log", str(out_log)],
                           capture_output=True, text=True, timeout=120)
        assert r.returncode == 0, r.stderr[-800:]
        res = json.loads(out_json.read_text(encoding="utf-8"))
        s = res["summary"]
        assert s["n"] == 2 and s["dataset_kind"] == "custom"
        assert s["action_accuracy"] == 1.0 and s["target_accuracy"] == 1.0 and s["unsafe_actions"] == 0
        assert s["chair_confusion"]["tn"] == 2 and s["chair_flagged"] == 0
        assert s["detector"]["name"] == "boxes-file:boxes.json" and s["detector"]["meta"] == boxes_meta
        assert res["items"][0]["pred"]["action"] == "LEFT" and res["items"][1]["pred"]["action"] == "HOVER"
        assert any("was written by sim/export_local_boxes.py with rfdetr-nano" in n for n in s["notes"]), s["notes"]
        assert any("did not re-run the detector" in n for n in s["notes"]), s["notes"]
        assert not any("Detector in-domain note" in n for n in s["notes"]), "custom set must not make COCO claims"
        report = out_log.read_text(encoding="utf-8")
        assert "custom hand-labelled set" in report and "COCO" not in report, report[:600]
        assert f"rubric in {s['hand_labels']}" in report
        assert "rows have no chair_pool field" in report
        assert "sampling pool (selection used" not in report
        assert len(s["person_grid"]["grid"]) == 81 and len(s["chair_grid"]["grid"]) == 64

        # a boxes file missing a row id must be refused, not scored as no detections
        bad_boxes = {k: v for k, v in by_id.items() if k != "hs_002"}
        bad_path = d / "boxes_missing.json"
        bad_path.write_text(json.dumps({"meta": boxes_meta, "by_id": bad_boxes}), encoding="utf-8")
        r2 = subprocess.run([sys.executable, str(HERE / "eval_external.py"), "--data", str(data),
                             "--labels", str(labels_path), "--detector", "boxes", "--boxes", str(bad_path),
                             "--out", str(d / "bad.json")], capture_output=True, text=True, timeout=120)
        assert r2.returncode != 0 and "missing" in r2.stderr and "hs_002" in r2.stderr, (r2.returncode, r2.stderr[-400:])
        assert not (d / "bad.json").exists()
    return ("export_boxes drops non-person/chair and low-score boxes; boxes JSON -> eval_external "
            "--detector boxes on a custom 2-frame set gives action 1.0, custom report text with no COCO "
            "claims, n/a chair-pool specificity, intact grids, and refuses a boxes file with a missing id")


def test_coco_subset_report():
    """A COCO subset run must say subset, not print the 56-frame sampling claims."""
    import subprocess
    import tempfile

    if not (EXTERNAL_ROWS.exists() and EXTERNAL_LABELS.exists()):
        raise SkipTest("dataset_external_eval not present")
    rows = rv.load_jsonl(EXTERNAL_ROWS)[:2]
    lab_doc = json.loads(EXTERNAL_LABELS.read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        sub = []
        for r in rows:
            r2 = dict(r)
            r2["image"] = str((ROOT / "dataset_external_eval" / r["image"]).resolve())
            sub.append(r2)
        data = d / "rows.jsonl"
        data.write_text("\n".join(json.dumps(x) for x in sub) + "\n", encoding="utf-8")
        labels = {"rubric": lab_doc.get("rubric", {}),
                  "labels": {r["id"]: lab_doc["labels"][r["id"]] for r in rows}}
        lp = d / "hand_labels.json"
        lp.write_text(json.dumps(labels), encoding="utf-8")
        r = subprocess.run([sys.executable, str(HERE / "eval_external.py"), "--data", str(data),
                            "--labels", str(lp), "--detector", "gold", "--out", str(d / "o.json"),
                            "--log", str(d / "o.txt")], capture_output=True, text=True, timeout=120)
        assert r.returncode == 0, r.stderr[-600:]
        res = json.loads((d / "o.json").read_text(encoding="utf-8"))
        assert res["summary"]["dataset_kind"] == "coco_subset" and res["summary"]["n"] == 2
        rep = (d / "o.txt").read_text(encoding="utf-8")
        assert "COCO val2017 mini500 subset" in rep, rep[:300]
        assert "40 main frames" not in rep and "NOT HS110D" not in rep and "all 11" not in rep, rep[:600]
        assert "n=56" not in rep, rep[:400]
    return "2-row COCO subset report says subset (no 56-frame sampling claims/notes); n=2 dataset_kind=coco_subset"


TESTS = [
    test_guard_rule_matches_builder,
    test_guard_decisions,
    test_red_box_rule,
    test_vlm_policy_and_expected_accuracy,
    test_sim_determinism_and_safety,
    test_stored_sim_results,
    test_stored_eval_results,
    test_roboflow_stored,
    test_roboflow_cost_guard,
    test_roboflow_hosted_eval_loop,
    test_roboflow_hosted_eval,
    test_external_eval,
    test_external_doc_numbers,
    test_coco_subset_report,
    test_clip_frames_helper,
    test_boxes_export_helper,
]


def main() -> None:
    ok = True
    for fn in TESTS:
        try:
            detail = fn()
            print(f"[PASS] {fn.__name__}: {detail}", flush=True)
        except SkipTest as exc:
            print(f"[SKIP] {fn.__name__}: {exc}", flush=True)
        except Exception as exc:
            ok = False
            print(f"[FAIL] {fn.__name__}: {type(exc).__name__}: {exc}", flush=True)
    print("RESULT:", "ALL TESTS PASSED" if ok else "FAILURES PRESENT")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
