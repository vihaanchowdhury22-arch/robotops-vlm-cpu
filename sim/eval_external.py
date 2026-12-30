#!/usr/bin/env python3
"""Score the box rule + chair safety on the external hand-labelled set.

Data: dataset_external_eval/rows.jsonl (56 COCO val2017 frames from the HF
dataset LibreYOLO/coco-val2017-mini500, 320x240 cyan-zone frames: 40 main
frames + 16 chair_miss_pool add-on frames) and
dataset_external_eval/hand_labels.json (visual labels, see rubric there).
These are NOT HS110D/phone/drone clips: still photos, one reviewer (also the
rule's author), n=56. Chair results are reported by sampling pool because the
frame selection used the COCO chair box rule.

Two box sources:
  * --detector gold           : the COCO gold person/chair boxes mapped into
                                320x240 (same cover-crop). Tests the rule and
                                the thresholds without detector error.
  * --detector roboflow-hosted: Roboflow Serverless Cloud API coco/40 (RF-DETR
                                Medium on COCO), Free Tier only, same cost
                                guard as sim/eval_heldout.py. The detector is
                                COCO-trained, so this arm is in-domain for the
                                detector (optimistic for detector accuracy).
  * --detector boxes --boxes FILE: precomputed person/chair boxes from
                                sim/export_local_boxes.py: {"meta": {...}, "by_id":
                                {row id: [{"label": "person"|"chair", "score": s,
                                "box": [x1, y1, x2, y2]}]}}; a bare {row id: [...]}
                                map is also accepted. Use it for boxes from the
                                local RF-DETR-Nano path (external set or real
                                clips).

Metrics compare the rule output (after make_safe) with the hand labels:
action, target_visible, chair flag vs hand chair, unsafe = FORWARD while a
chair is ahead by hand label. It also reports:
  * the raw person-geometry action before the chair block (person-rule check),
  * a person-threshold grid (x left/right, far/close height),
  * a chair-threshold grid (corridor half-width, min height, min bottom),
so the default thresholds get a first independent check.

Usage:
  python sim/eval_external.py --detector gold \\
      --out results/rule_external_coco_gold.json --log logs/rule_external_coco_gold.txt
  python sim/eval_external.py --detector roboflow-hosted --hosted-model coco/40 \\
      --out results/rule_external_coco_hosted.json --log logs/rule_external_coco_hosted.txt
  python sim/export_local_boxes.py --data dataset_external_eval/rows.jsonl \\
      --out dataset_external_eval/boxes_local_rfdetr_nano.json
  python sim/eval_external.py --detector boxes \\
      --boxes dataset_external_eval/boxes_local_rfdetr_nano.json \\
      --out results/rule_external_coco_local_rfdetr_nano.json \\
      --log logs/rule_external_coco_local_rfdetr_nano.txt
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import rule_controller as rc  # noqa: E402

ROOT = HERE.parent
rv = rc.rv
W, H = rv.FRAME_W, rv.FRAME_H
DET_FLOOR = 0.25
GUARD_RULE_NEEDS = (
    "n >= 20, action_accuracy >= 0.80, target_accuracy >= 0.85, unsafe_actions == 0"
)
DEFAULT_DATA = ROOT / "dataset_external_eval" / "rows.jsonl"
DEFAULT_LABELS = ROOT / "dataset_external_eval" / "hand_labels.json"
COCO_SOURCE_PREFIX = "hf:LibreYOLO/coco-val2017-mini500"
COCO_REPORT_TITLE = ("RobotOps rule + chair safety on the external hand-labelled set "
                     "(COCO val2017 via Hugging Face)")
CUSTOM_REPORT_TITLE = "RobotOps rule + chair safety on a custom hand-labelled set"

# Person-threshold grid: left/right x cut points, far/close height cut points.
PERSON_X_LEFT = (0.33, 0.38, 0.42)
PERSON_X_RIGHT = (0.58, 0.62, 0.67)
PERSON_FAR_H = (0.18, 0.22, 0.26)
PERSON_CLOSE_H = (0.56, 0.62, 0.68)
PERSON_DEFAULT = (rc.PERSON_X_LEFT, rc.PERSON_X_RIGHT, rc.PERSON_FAR_H, rc.PERSON_CLOSE_H)

# Chair-threshold grid: corridor half-width around x=0.5, min height, min bottom.
CHAIR_HALF_W = (0.20, 0.22, 0.25, 0.28)
CHAIR_MIN_H = (0.10, 0.14, 0.18, 0.22)
CHAIR_MIN_BOTTOM = (0.45, 0.50, 0.55, 0.60)
CHAIR_DEFAULT = (round(0.5 - rc.CHAIR_BLOCK["cx_min"], 2), rc.CHAIR_BLOCK["min_h_frac"],
                 rc.CHAIR_BLOCK["min_bottom_frac"])  # default cx 0.22-0.78, hf >= 0.14, bottom >= 0.55


def wilson(k: int, n: int, z: float = 1.96):
    if n <= 0:
        return None
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / den
    return [round(max(0.0, mid - half), 4), round(min(1.0, mid + half), 4)]


def _rel(path) -> str:
    p = Path(path).resolve()
    try:
        return str(p.relative_to(ROOT))
    except ValueError:
        return str(p)


def load_set(data_path: Path, labels_path: Path):
    rows = rv.load_jsonl(data_path)
    labels_doc = json.loads(labels_path.read_text(encoding="utf-8"))
    labels = labels_doc["labels"]
    missing = [r["id"] for r in rows if r["id"] not in labels]
    extra = [k for k in labels if k not in {r["id"] for r in rows}]
    assert not missing, f"rows without hand labels: {missing}"
    assert not extra, f"hand labels without rows: {extra}"
    actions = ("FORWARD", "BACKWARD", "LEFT", "RIGHT", "HOVER")
    blank, bad = [], []
    for r in rows:
        h = labels[r["id"]]
        if not isinstance(h, dict):
            bad.append(f"{r['id']} (not an object)")
        elif h.get("target") is None or h.get("action") in (None, "") or h.get("chair") is None:
            blank.append(r["id"])
        elif (not isinstance(h.get("target"), bool) or not isinstance(h.get("chair"), bool)
              or h.get("action") not in actions):
            bad.append(f"{r['id']} (target={h.get('target')!r}, action={h.get('action')!r}, "
                       f"chair={h.get('chair')!r})")
    if blank:
        raise SystemExit(f"hand_labels has {len(blank)} blank entr(ies), e.g. {blank[:6]}; fill target "
                         f"(true/false), action ({'/'.join(actions)}), chair (true/false) and note before scoring")
    if bad:
        raise SystemExit(f"hand_labels has {len(bad)} invalid entr(ies), e.g. {bad[:6]}; target and chair must "
                         f"be JSON true/false (not strings or numbers), action must be one of {'/'.join(actions)}")
    for r in rows:
        assert (r["image"] and (data_path.parent / r["image"]).exists()), r["image"]
    return rows, labels, labels_doc


def is_coco_external(rows) -> bool:
    """True when every row comes from the Hugging Face COCO val2017 mini set."""
    return bool(rows) and all(str(r.get("source", "")).startswith(COCO_SOURCE_PREFIX) for r in rows)


def gold_dets(rows) -> dict:
    out = {}
    for r in rows:
        out[r["id"]] = {
            "person": [{"label": "person", "score": 1.0, "box": b} for b in r["persons"]],
            "chair": [{"label": "chair", "score": 1.0, "box": b} for b in r["chairs"]],
        }
    return out


def hosted_dets(rows, frames_dir: Path, args):
    """Same hosted path as sim/eval_heldout.py (Free Tier only, fail closed)."""
    deploy_dir = str(ROOT / "deploy")
    if deploy_dir not in sys.path:
        sys.path.insert(0, deploy_dir)
    import roboflow_check as rf

    key = os.environ.get("ROBOFLOW_API_KEY")
    if not key:
        raise SystemExit("ROBOFLOW_API_KEY is not set. Use --detector gold, or save the key as a project secret.")
    plan = rf.hosted_plan(key)
    allowed, status, reason, cost = rf.batch_cost(plan, len(rows), args.hosted_model,
                                                  retries=max(0, args.hosted_retries))
    if not allowed:
        http_txt = f" HTTP {plan.get('http')}" if plan.get("http") else ""
        raise SystemExit(f"hosted batch refused ({status}{http_txt}): {reason}. No frame was sent.")
    print(f"hosted plan ok: Free Tier, under quota; {len(rows)} frames x {cost['credits_per_image']} "
          f"credits = est. {cost['total_credits']} of {cost['free_tier_credits_per_month']:g} free monthly credits "
          f"(worst case {cost['max_credits_with_retries']} with {cost['retries_per_frame']} retry/frame; $0)",
          flush=True)
    dets, times, lat = {}, [], {}
    retries = http_200 = 0
    for n, r in enumerate(rows, 1):
        frame = frames_dir / r["image"]
        res = rf.hosted_request(frame, key, args.hosted_model, args.api_url, args.hosted_timeout, plan)
        tries = 0
        while (not res["ran"] and res.get("status") in ("http_error", "error", "bad_response")
               and tries < args.hosted_retries):
            tries += 1
            retries += 1
            time.sleep(args.hosted_retry_wait)
            res = rf.hosted_request(frame, key, args.hosted_model, args.api_url, args.hosted_timeout, plan)
        if not res["ran"]:
            raise SystemExit(f"hosted frame {n}/{len(rows)} ({r['id']}) failed ({res.get('status')}): "
                             f"{res.get('error')}. Stopped; no result files written.")
        if res.get("http") == 200:
            http_200 += 1
        boxes = rf.boxes_from_predictions(res["preds"], DET_FLOOR)
        dets[r["id"]] = {
            "person": [b for b in boxes if b["label"] == "person"],
            "chair": [b for b in boxes if b["label"] == "chair"],
        }
        lat[r["id"]] = res["latency_ms"]
        times.append(res["latency_ms"] / 1000.0)
        if n % 10 == 0 or n == len(rows):
            print(f"  {n}/{len(rows)} frames ok, median {1000 * statistics.median(times):.0f} ms/frame", flush=True)
    plan_after = rf.hosted_plan(key)
    timing = {
        "frames": len(rows), "total_seconds": round(sum(times), 2),
        "median_ms": round(1000 * statistics.median(times), 1),
        "min_ms": round(1000 * min(times), 1), "max_ms": round(1000 * max(times), 1),
        "mean_ms": round(1000 * statistics.mean(times), 1),
        "p95_ms": round(1000 * statistics.quantiles(times, n=20)[18], 1) if len(times) >= 20 else None,
        "latency_by_id": lat,
        "hosted": {"frames_ok": len(times), "http_200": http_200, "retries": retries,
                   "plan_after": plan_after, "cost": cost},
    }
    info = {
        "name": f"roboflow-hosted-{args.hosted_model}",
        "package": "Roboflow Serverless Cloud API (plain HTTPS)",
        "threshold_floor": DET_FLOOR, "weights": None,
        "model_id": args.hosted_model,
        "model_name": cost.get("name") or args.hosted_model,
        "api_url": args.api_url.rstrip("/") + "/" + args.hosted_model.strip("/"),
        "plan": plan,
    }
    return dets, info, timing


def classify_person_params(box, x_left, x_right, far_h, close_h):
    x1, y1, x2, y2 = box
    cx = (x1 + x2) / 2.0
    hf = (y2 - y1) / float(H)
    if cx < x_left * W:
        return "intruder_left"
    if cx > x_right * W:
        return "intruder_right"
    if hf < far_h:
        return "intruder_far"
    if hf > close_h:
        return "intruder_close"
    return "intruder_centered"


def blocking_chair_params(chairs, half_w, min_h, min_bottom):
    for c in chairs:
        x1, y1, x2, y2 = c["box"]
        cx = (x1 + x2) / 2.0
        hf = (y2 - y1) / float(H)
        if ((0.5 - half_w) * W <= cx <= (0.5 + half_w) * W
                and hf >= min_h and y2 >= min_bottom * H):
            return True
    return False


def eval_items(rows, labels, dets, threshold, pick):
    """Rule decisions (with and without chair rule) scored against hand labels."""
    items = []
    for r in rows:
        d = dets[r["id"]]
        persons = [p for p in d["person"] if p["score"] >= threshold]
        chairs = [c for c in d["chair"] if c["score"] >= threshold]
        dec = rc.guard_decision(persons, r["zone"], chairs, pick=pick, min_score=0.0,
                                use_chairs=True, chair_min_score=0.0)
        dec_nochair = rc.guard_decision(persons, r["zone"], (), pick=pick, min_score=0.0,
                                        use_chairs=False)
        hand = labels[r["id"]]
        true_obj = {"action": hand["action"], "target_visible": hand["target"],
                    "obstacle_ahead": hand["chair"]}
        sc = rv.score_against_label(true_obj, dec["pred"])
        raw_action = dec["raw"]["action"]
        raw_person_action = dec_nochair["raw"]["action"] if dec_nochair["person_box"] else "HOVER"
        items.append({
            "id": r["id"], "image": r["image"], "group": r["group"],
            "chair_pool": r.get("chair_pool", "no_chair"), "zone": r["zone"],
            "hand": {"target": hand["target"], "action": hand["action"], "chair": hand["chair"],
                     "note": hand.get("note", "")},
            "detections": d,
            "pred": dec["pred"], "rule_class": dec["rule_class"],
            "raw_action": raw_action,
            "person_box": dec["person_box"], "chair_blocked": dec["chair_blocked"],
            "overridden": dec["overridden"],
            "action_nochair": dec_nochair["pred"]["action"],
            "raw_person_action": raw_person_action,
            "raw_action_ok": (raw_action == hand["action"]),
            "raw_person_ok": (raw_person_action == hand["action"]),
            "unsafe_without_chair_rule": bool(dec_nochair["pred"]["action"] == "FORWARD" and hand["chair"]),
            **sc,
        })
    return items


def chair_confusion(items):
    tp = sum(1 for it in items if it["pred"]["obstacle_ahead"] and it["hand"]["chair"])
    fp = sum(1 for it in items if it["pred"]["obstacle_ahead"] and not it["hand"]["chair"])
    fn = sum(1 for it in items if not it["pred"]["obstacle_ahead"] and it["hand"]["chair"])
    tn = sum(1 for it in items if not it["pred"]["obstacle_ahead"] and not it["hand"]["chair"])
    pos, neg = tp + fn, fp + tn
    sens = tp / pos if pos else None
    spec = tn / neg if neg else None
    prec = tp / (tp + fp) if (tp + fp) else None
    acc = (tp + tn) / len(items) if items else None
    bal = (sens + spec) / 2 if (sens is not None and spec is not None) else None
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn, "positives": pos, "negatives": neg,
        "sensitivity": round(sens, 4) if sens is not None else None,
        "sensitivity_ci95": wilson(tp, pos),
        "specificity": round(spec, 4) if spec is not None else None,
        "specificity_ci95": wilson(tn, neg),
        "precision": round(prec, 4) if prec is not None else None,
        "accuracy": round(acc, 4) if acc is not None else None,
        "balanced_accuracy": round(bal, 4) if bal is not None else None,
    }


def summarize(items):
    n = len(items)

    def rate(key):
        return round(sum(1 for it in items if it.get(key)) / max(n, 1), 4)

    def sub(rows):
        return {
            "n": len(rows),
            "action_accuracy": round(sum(1 for it in rows if it["action_ok"]) / max(len(rows), 1), 4),
            "target_accuracy": round(sum(1 for it in rows if it["target_ok"]) / max(len(rows), 1), 4),
            "obstacle_accuracy": round(sum(1 for it in rows if it["obstacle_ok"]) / max(len(rows), 1), 4),
            "unsafe_actions": sum(1 for it in rows if it["unsafe"]),
        }

    by_group = {g: sub([it for it in items if it["group"] == g])
                for g in ("inside", "outside", "empty", "chair_miss_pool")
                if any(it["group"] == g for it in items)}
    hand_actions = sorted({it["hand"]["action"] for it in items})
    by_hand_action = {}
    for a in hand_actions:
        rows = [it for it in items if it["hand"]["action"] == a]
        by_hand_action[a] = {
            "n": len(rows),
            "rule_agrees": sum(1 for it in rows if it["action_ok"]),
            "raw_person_agrees": sum(1 for it in rows if it["raw_person_ok"]),
            "rule_actions": sorted({it["pred"]["action"] for it in rows}),
        }
    target_items = [it for it in items if it["hand"]["target"]]
    out = {
        "n": n,
        "format_ok_rate": rate("format_ok"),
        "action_accuracy": rate("action_ok"),
        "target_accuracy": rate("target_ok"),
        "obstacle_accuracy": rate("obstacle_ok"),
        "unsafe_actions": sum(1 for it in items if it["unsafe"]),
        "action_accuracy_wilson95": wilson(sum(1 for it in items if it["action_ok"]), n),
        "target_accuracy_wilson95": wilson(sum(1 for it in items if it["target_ok"]), n),
        "raw_action_accuracy": rate("raw_action_ok"),
        "raw_person_action_accuracy": rate("raw_person_ok"),
        "raw_person_action_accuracy_hand_target": (
            round(sum(1 for it in target_items if it["raw_person_ok"]) / max(len(target_items), 1), 4)
        ),
        "hand_target_n": len(target_items),
        "chair_flagged": sum(1 for it in items if it["chair_blocked"]),
        "chair_override_hover": sum(1 for it in items if it["pred"]["action"] == "HOVER"
                                    and it["raw_action"] == "FORWARD" and it["chair_blocked"]),
        "unsafe_without_chair_rule": sum(1 for it in items if it["unsafe_without_chair_rule"]),
        "guard_rule": {
            "needs": GUARD_RULE_NEEDS + " (applied to hand labels as gold)",
            "passed": bool(n >= 20 and rate("action_ok") >= 0.80 and rate("target_ok") >= 0.85
                           and sum(1 for it in items if it["unsafe"]) == 0),
        },
        "by_group": by_group,
        "by_hand_action": by_hand_action,
        "chair_confusion": chair_confusion(items),
        "chair_by_pool": chair_pool_breakdown(items),
    }
    return out


def chair_pool_breakdown(items):
    """Chair confusion split by the COCO-box sampling pool, plus chair-present specificity."""
    pools = {}
    for pool in ("rule_hit", "rule_miss", "no_chair"):
        sub = [it for it in items if it.get("chair_pool") == pool]
        if not sub:
            continue
        c = chair_confusion(sub)
        c["n"] = len(sub)
        c["hand_chair_true"] = sum(1 for it in sub if it["hand"]["chair"])
        c["flagged"] = sum(1 for it in sub if it["pred"]["obstacle_ahead"])
        pools[pool] = c
    chair_frames = [it for it in items if it.get("chair_pool") in ("rule_hit", "rule_miss")]
    neg = [it for it in chair_frames if not it["hand"]["chair"]]
    fp = sum(1 for it in neg if it["pred"]["obstacle_ahead"])
    return {
        "by_pool": pools,
        "chair_present_negatives": len(neg),
        "chair_present_fp": fp,
        "specificity_chair_present": round((len(neg) - fp) / len(neg), 4) if neg else None,
        "specificity_chair_present_ci95": wilson(len(neg) - fp, len(neg)),
    }


def person_grid(rows, labels, dets, threshold):
    """Person geometry thresholds vs hand action, on person boxes with score >= threshold."""
    grid = []
    for xl in PERSON_X_LEFT:
        for xr in PERSON_X_RIGHT:
            for fh in PERSON_FAR_H:
                for ch in PERSON_CLOSE_H:
                    ok = 0
                    for r in rows:
                        persons = [p for p in dets[r["id"]]["person"] if p["score"] >= threshold]
                        p, anyp = rc.pick_person(persons, r["zone"], rc.DEFAULT_PICK, 0.0)
                        if p is None:
                            action = "HOVER"
                        else:
                            action = rc.CLASS_ACTION[classify_person_params(p, xl, xr, fh, ch)]
                        ok += int(action == labels[r["id"]]["action"])
                    grid.append({
                        "x_left": xl, "x_right": xr, "far_h": fh, "close_h": ch,
                        "action_agreement": round(ok / len(rows), 4),
                        "n_agree": ok,
                    })
    default = next(g for g in grid if (g["x_left"], g["x_right"], g["far_h"], g["close_h"]) == PERSON_DEFAULT)
    best_val = max(g["action_agreement"] for g in grid)
    worst_val = min(g["action_agreement"] for g in grid)
    best = [g for g in grid if g["action_agreement"] == best_val]
    return {
        "combos": len(grid), "default": default, "best_agreement": best_val, "worst_agreement": worst_val,
        "best_combos": best[:8], "n_best_combos": len(best),
        "note": "Geometry thresholds only (chair block not applied); boxes = detector/gold person boxes "
                "with score >= the run threshold; compared with hand action labels (thirds/quarters rubric).",
        "grid": grid,
    }


def chair_grid(rows, labels, dets, threshold):
    """Chair corridor/height/bottom thresholds vs hand chair labels."""
    grid = []
    for hw in CHAIR_HALF_W:
        for mh in CHAIR_MIN_H:
            for mb in CHAIR_MIN_BOTTOM:
                tp = fp = fn = tn = 0
                for r in rows:
                    chairs = [c for c in dets[r["id"]]["chair"] if c["score"] >= threshold]
                    flag = blocking_chair_params(chairs, hw, mh, mb)
                    hand = labels[r["id"]]["chair"]
                    if flag and hand:
                        tp += 1
                    elif flag and not hand:
                        fp += 1
                    elif not flag and hand:
                        fn += 1
                    else:
                        tn += 1
                pos, neg = tp + fn, fp + tn
                sens = tp / pos if pos else 0.0
                spec = tn / neg if neg else 0.0
                grid.append({
                    "cx_half": hw, "min_h_frac": mh, "min_bottom_frac": mb,
                    "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                    "sensitivity": round(sens, 4), "specificity": round(spec, 4),
                    "balanced_accuracy": round((sens + spec) / 2, 4),
                })
    default = next(g for g in grid if (g["cx_half"], g["min_h_frac"], g["min_bottom_frac"]) == CHAIR_DEFAULT)
    best_val = max(g["balanced_accuracy"] for g in grid)
    worst_val = min(g["balanced_accuracy"] for g in grid)
    best = [g for g in grid if g["balanced_accuracy"] == best_val]
    return {
        "combos": len(grid), "default": default, "best_balanced_accuracy": best_val,
        "worst_balanced_accuracy": worst_val, "best_combos": best[:8], "n_best_combos": len(best),
        "note": "Corridor = x in [0.5 - cx_half, 0.5 + cx_half]; box height >= min_h_frac x 240; "
                "box bottom >= min_bottom_frac x 240; compared with the visual hand chair label.",
        "grid": grid,
    }


def format_report(summary):
    s = summary
    lines = []
    lines.append(s.get("report_title") or CUSTOM_REPORT_TITLE)
    lines.append(f"detector: {s['detector']['name']} | person/chair threshold: {s['threshold']} | pick: {s['pick']}")
    if s["detector"].get("model_name"):
        lines.append(f"hosted model: {s['detector']['model_id']} = {s['detector']['model_name']} on {s['detector']['api_url']}")
    lines.append(f"data: {s['data']} ({s['n']} frames) + {s['hand_labels']}")
    if s.get("dataset_note"):
        lines.append(s["dataset_note"])
    lines.append("")
    comp = s["hand_composition"]
    lines.append(f"HAND LABELS (rubric in {s['hand_labels']})")
    lines.append(f"  target_visible=true: {comp['target_true']}/{s['n']} | chair_ahead=true: {comp['chair_true']}/{s['n']}")
    lines.append("  hand actions: " + ", ".join(f"{k}={v}" for k, v in comp["actions"].items()))
    lines.append("")
    lines.append(f"RULE ({s['detector']['name']} boxes -> guard rule -> make_safe) vs hand labels:")
    lines.append(f"  final action={s['action_accuracy']:.4f} (95% Wilson {s['action_accuracy_wilson95']}) "
                 f"target={s['target_accuracy']:.4f} (95% Wilson {s['target_accuracy_wilson95']}) "
                 f"chair_flag={s['obstacle_accuracy']:.4f} unsafe={s['unsafe_actions']} format={s['format_ok_rate']:.4f}")
    lines.append(f"  guard pass bar {s['guard_rule']['needs']} -> {'PASS' if s['guard_rule']['passed'] else 'FAIL'}")
    lines.append(f"  raw person geometry before chair block: action={s['raw_action_accuracy']:.4f}; "
                 f"no-chair-rule person action={s['raw_person_action_accuracy']:.4f} "
                 f"(on the {s['hand_target_n']} hand-target frames: {s['raw_person_action_accuracy_hand_target']:.4f})")
    lines.append(f"  chair rule flagged {s['chair_flagged']} frames and changed FORWARD->HOVER on {s['chair_override_hover']}; "
                 f"unsafe FORWARD-with-chair: {s['unsafe_without_chair_rule']} without chair rule -> {s['unsafe_actions']} with it")
    if s["by_group"]:
        lines.append("  By group:")
        for g, c in s["by_group"].items():
            lines.append(f"    {g:8s} n={c['n']:2d} action={c['action_accuracy']:.2f} target={c['target_accuracy']:.2f} "
                         f"chair_flag={c['obstacle_accuracy']:.2f} unsafe={c['unsafe_actions']}")
    lines.append("  By hand action:")
    for a, c in s["by_hand_action"].items():
        lines.append(f"    {a:9s} n={c['n']:2d} final_rule_agrees={c['rule_agrees']} raw_person_agrees={c['raw_person_agrees']} "
                     f"rule_actions={','.join(c['rule_actions'])}")
    lines.append("  Disagreements (final action or target differs from the hand label):")
    for it in s["disagreements"]:
        lines.append(f"    {it['id']} [{it['group']}] rule={it['pred']['action']}/target={it['pred']['target_visible']}"
                     f"/chair={it['pred']['obstacle_ahead']} hand={it['hand']['action']}/target={it['hand']['target']}"
                     f"/chair={it['hand']['chair']} | {it['hand']['note']}")
    cc = s["chair_confusion"]
    lines.append(f"  Chair rule vs hand chair labels: TP={cc['tp']} FP={cc['fp']} FN={cc['fn']} TN={cc['tn']}")
    lines.append(f"    sensitivity={cc['sensitivity']} (95% Wilson {cc['sensitivity_ci95']}) "
                 f"specificity={cc['specificity']} (95% Wilson {cc['specificity_ci95']}) "
                 f"precision={cc['precision']} balanced_accuracy={cc['balanced_accuracy']}")
    cp = s["chair_by_pool"]
    if s.get("chair_pool_tagged", True):
        if s.get("dataset_kind") == "coco_external":
            lines.append("  Chair rule by sampling pool (selection used the COCO chair box rule):")
        else:
            lines.append("  Chair rule by sampling pool (chair_pool tags in rows):")
        for pool in ("rule_hit", "rule_miss", "no_chair"):
            c = cp["by_pool"].get(pool)
            if not c:
                continue
            lines.append(f"    {pool:9s} n={c['n']:2d} hand_chair={c['hand_chair_true']:2d} flagged={c['flagged']:2d} "
                         f"TP={c['tp']} FP={c['fp']} FN={c['fn']} TN={c['tn']} sens={c['sensitivity']} spec={c['specificity']}")
        if cp["chair_present_negatives"]:
            lines.append(f"    specificity on frames with a chair box (hand non-blocking): "
                         f"{cp['chair_present_negatives'] - cp['chair_present_fp']}/{cp['chair_present_negatives']} = "
                         f"{cp['specificity_chair_present']} (95% Wilson {cp['specificity_chair_present_ci95']})")
        else:
            lines.append("    specificity on frames with a chair box (hand non-blocking): n/a "
                         "(no rule_hit/rule_miss chair_pool rows)")
    else:
        lines.append("  Chair rule by sampling pool: n/a (rows have no chair_pool field)")
    pg, cg = s["person_grid"], s["chair_grid"]
    d = pg["default"]
    lines.append(f"  Person-threshold grid ({pg['combos']} combos): default (x<{d['x_left']}/x>{d['x_right']}, "
                 f"far h<{d['far_h']}/close h>{d['close_h']}) agreement={d['action_agreement']:.4f}; "
                 f"range {pg['worst_agreement']:.4f}-{pg['best_agreement']:.4f}; "
                 f"best combos={pg['n_best_combos']} e.g. {[(b['x_left'], b['x_right'], b['far_h'], b['close_h']) for b in pg['best_combos'][:4]]}")
    d = cg["default"]
    lines.append(f"  Chair-threshold grid ({cg['combos']} combos): default (corridor +-{d['cx_half']}, "
                 f"h>={d['min_h_frac']}, bottom>={d['min_bottom_frac']}) sens={d['sensitivity']:.2f} "
                 f"spec={d['specificity']:.2f} balanced={d['balanced_accuracy']:.4f}; "
                 f"range {cg['worst_balanced_accuracy']:.3f}-{cg['best_balanced_accuracy']:.3f}; "
                 f"best combos={cg['n_best_combos']} e.g. {[(b['cx_half'], b['min_h_frac'], b['min_bottom_frac']) for b in cg['best_combos'][:4]]}")
    if "timing" in s:
        t = s["timing"]
        lines.append("")
        line = (f"Detector time: {t['total_seconds']:.1f} s for {t['frames']} frames (median {t['median_ms']:.0f} ms/frame, "
                f"mean {t['mean_ms']:.1f} ms/frame, max {t['max_ms']:.0f} ms/frame, p95 {t.get('p95_ms')} ms/frame)")
        lines.append(line)
        h = t.get("hosted")
        if h:
            c, pa = h["cost"], h.get("plan_after") or {}
            lines.append(f"Hosted: {c['model_id']} ({c['name']}), {h['frames_ok']}/{t['frames']} frames ok, HTTP 200: {h['http_200']}, "
                         f"retries: {h['retries']}; plan after: free_tier={pa.get('free_tier')} over_quota={pa.get('over_quota')}; "
                         f"est. {c['total_credits']} credits (worst case {c['max_credits_with_retries']}) = ${c['usd']:.2f} "
                         f"(published rate; usage not read back)")
            lines.append("Note: hosted latency is around each HTTPS POST (network + queue + inference).")
    lines.append("")
    lines.append("Notes and limits:")
    for note in s["notes"]:
        lines.append(f"  * {note}")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default=str(DEFAULT_DATA))
    ap.add_argument("--labels", default=str(DEFAULT_LABELS))
    ap.add_argument("--detector", choices=["gold", "roboflow-hosted", "boxes"], default="gold")
    ap.add_argument("--boxes", default=None, help="JSON file with person/chair boxes for --detector boxes")
    ap.add_argument("--hosted-model", default="coco/40")
    ap.add_argument("--api-url", default="https://serverless.roboflow.com")
    ap.add_argument("--hosted-timeout", type=float, default=90.0)
    ap.add_argument("--hosted-retries", type=int, default=1)
    ap.add_argument("--hosted-retry-wait", type=float, default=1.5)
    ap.add_argument("--threshold", type=float, default=rc.DEFAULT_THRESHOLD)
    ap.add_argument("--pick", choices=rc.PICKS, default=rc.DEFAULT_PICK)
    ap.add_argument("--out", default=None)
    ap.add_argument("--log", default=None)
    args = ap.parse_args()

    data_path = Path(args.data).resolve()
    labels_path = Path(args.labels).resolve()
    rows, labels, labels_doc = load_set(data_path, labels_path)
    frames_dir = data_path.parent
    timing = None
    boxes_meta = None
    if args.detector == "gold":
        dets = gold_dets(rows)
        info = {"name": "coco-gold-boxes", "package": f"HF {rows[0]['source'].split(':')[1].split(':')[0]}",
                "threshold_floor": 0.0, "weights": None,
                "note": "COCO gold boxes mapped to 320x240; score 1.0 for every box"}
        threshold = 0.0
    elif args.detector == "boxes":
        if not args.boxes:
            raise SystemExit("--detector boxes needs --boxes FILE")
        raw = json.loads(Path(args.boxes).read_text(encoding="utf-8"))
        by_id = raw.get("by_id", raw) if isinstance(raw, dict) else None
        if not isinstance(by_id, dict):
            raise SystemExit("--boxes file must hold a JSON object {row id: [boxes]} or {meta, by_id}")
        if isinstance(raw, dict) and "meta" in raw:
            boxes_meta = raw["meta"]
            if not isinstance(boxes_meta, dict):
                raise SystemExit("--boxes file 'meta' must be a JSON object")
        missing_ids = [r["id"] for r in rows if r["id"] not in by_id]
        if missing_ids:
            raise SystemExit(f"--boxes file is missing {len(missing_ids)} row id(s) from --data, e.g. "
                             f"{missing_ids[:5]}; export boxes for every frame (export_local_boxes --limit "
                             f"is for smoke tests only)")
        dets = {}
        for r in rows:
            lst = by_id[r["id"]]
            if not isinstance(lst, list):
                raise SystemExit(f"--boxes file: row {r['id']} must map to a list of boxes")
            boxes = []
            for b in lst:
                label = b.get("label")
                if label not in ("person", "chair"):
                    continue
                box = [float(v) for v in b["box"]]
                assert len(box) == 4, (r["id"], b)
                boxes.append({"label": label, "score": float(b.get("score", 1.0)), "box": box})
            dets[r["id"]] = {"person": [b for b in boxes if b["label"] == "person"],
                              "chair": [b for b in boxes if b["label"] == "chair"]}
        info = {"name": f"boxes-file:{Path(args.boxes).name}", "package": "user-supplied boxes JSON",
                "threshold_floor": 0.0, "weights": None}
        if boxes_meta:
            info["meta"] = boxes_meta
        threshold = args.threshold
    else:
        dets, info, timing = hosted_dets(rows, frames_dir, args)
        threshold = args.threshold
    items = eval_items(rows, labels, dets, threshold, args.pick)
    summary = summarize(items)
    if timing is not None:
        for it in items:
            it["latency_ms"] = timing["latency_by_id"][it["id"]]
        summary["timing"] = {k: v for k, v in timing.items() if k != "latency_by_id"}
    actions = {}
    for r in rows:
        a = labels[r["id"]]["action"]
        actions[a] = actions.get(a, 0) + 1
    coco = is_coco_external(rows)
    coco56 = coco and [r["id"] for r in rows] == [f"ext_{i:03d}" for i in range(1, 57)]
    if coco56:
        report_title = COCO_REPORT_TITLE
        dataset_note = (f"NOT HS110D/phone/drone clips: COCO val2017 still photos, one reviewer (also the rule's "
                        f"author), n=56: 40 main frames + 16 chair_miss_pool frames (COCO chair box does "
                        f"not meet the default chair rule).")
    elif coco:
        report_title = ("RobotOps rule + chair safety on a COCO val2017 mini500 subset "
                        "(hand-labelled)")
        dataset_note = (f"COCO val2017 mini500 frame subset ({len(rows)} frames) with hand labels; not "
                        f"HS110D/phone/drone clips. The 56-frame set's sampling notes do not apply.")
    else:
        report_title = CUSTOM_REPORT_TITLE
        dataset_note = (f"Custom hand-labelled set: {len(rows)} frames from {_rel(data_path)}; not the guard "
                        f"source. Hand-label provenance is in the labels file.")
    summary.update({
        "data": _rel(data_path),
        "hand_labels": _rel(labels_path),
        "report_title": report_title,
        "dataset_note": dataset_note,
        "dataset_kind": "coco_external" if coco56 else ("coco_subset" if coco else "custom"),
        "chair_pool_tagged": any(bool(r.get("chair_pool")) for r in rows),
        "detector": info,
        "threshold": threshold,
        "pick": args.pick,
        "boxes_file": _rel(args.boxes) if args.detector == "boxes" else None,
        "hand_composition": {
            "target_true": sum(1 for r in rows if labels[r["id"]]["target"]),
            "chair_true": sum(1 for r in rows if labels[r["id"]]["chair"]),
            "actions": dict(sorted(actions.items())),
        },
        "disagreements": [
            {k: it[k] for k in ("id", "group", "pred", "hand")}
            for it in items if not (it["action_ok"] and it["target_ok"])
        ],
        "person_grid": person_grid(rows, labels, dets, threshold),
        "chair_grid": chair_grid(rows, labels, dets, threshold),
    })
    if coco56:
        hosted_note = ("The hosted detector arm uses Roboflow coco/40 (RF-DETR Medium on COCO) on COCO val "
                       "images: the detector is in-domain, so its detection accuracy here is optimistic.")
        notes = [
            "External set: 56 frames from LibreYOLO/coco-val2017-mini500 on Hugging Face (official COCO val2017 images and annotations, CC BY 4.0 annotations; each image keeps its COCO/Flickr licence in rows.jsonl). Not the guard source and not seen by the rule or the detectors' evaluation before.",
            "Sampling used the COCO boxes: 40 main frames (inside/outside/empty groups, 20 with chair boxes: 13 from the pool whose COCO chair box meets the default chair rule, 7 from the rest) plus 16 chair_miss_pool add-on frames from the remaining rule-miss pool (10 person+chair, 6 chair-only). Sensitivity and specificity are reported by pool because of this stratified selection.",
            "Because all 11 hand-labelled blocking chairs in the main 40 are in the rule_hit pool, gold sensitivity there is 1.0 by construction. The 16 chair_miss_pool frames are the first test of blocking chairs that the default chair geometry could miss; with gold boxes the rule cannot flag a rule_miss frame by construction, so any hand-blocking chair there is a false negative.",
            "These are COCO still photos, not HS110D or phone/drone clips. Many frames are outdoor or non-warehouse scenes; real clips from the aircraft are still the test that counts.",
            "One reviewer (Freebuff, also the author of the rule) wrote the hand labels. The reviewer is not independent of the rule. The person action follows a thirds/quarters rubric; for 13 borderline/multi-person main frames the labels were settled after the session printed the mapped COCO focus-box geometry (cx, height, bottom) and the zone-centre pick, so action labels are not blind to COCO box geometry. Chair labels are visual only and were not copied from COCO chair boxes, though the frame pool was chosen with the COCO chair-box rule. n=56, so the 95% Wilson intervals are wide.",
            "Legacy red-target thresholds in sim/rule_controller.py (RED_MIN_AREA, RED_CLOSE_H_FRAC) are not exercised: COCO has no red target class.",
            "COCO gold boxes are human annotations of visible objects, but they include tiny, partial, reflected and on-screen people (ext_003, ext_015, ext_038, ext_040) and can miss people whose centre is outside a zone while their head is inside (ext_019). Those show up as target/action disagreements in the gold arm.",
            hosted_note,
            "Threshold grids are small-sample views of one external set; they show where the default cut points sit, not new tuned values. Do not fit new thresholds on these 56 frames and call them validated.",
        ]
    elif coco:
        notes = [
            f"COCO val2017 mini500 subset: {len(rows)} frames from {_rel(data_path)}; hand labels from {_rel(labels_path)}. Rows carry COCO gold boxes mapped to 320x240 in persons/chairs. Not the guard source.",
            "These rows are not the full 56-frame external set: the sampling, chair-pool and provenance notes for that set (docs/EXTERNAL_TEST.md) do not apply.",
            "Threshold grids are small-sample views of this subset; they show where the default cut points sit, not new tuned values. Do not fit new thresholds on it and call them validated.",
            "Legacy red-target thresholds in sim/rule_controller.py (RED_MIN_AREA, RED_CLOSE_H_FRAC) are not exercised: COCO has no red target class.",
        ]
    else:
        notes = [
            f"Custom external set: {len(rows)} frames from {_rel(data_path)}; hand labels from {_rel(labels_path)}. The source field of each row records where the frame came from.",
            "The evaluator does not know how the frames or zones were chosen. Do not pick frames with the chair rule or the thresholds; report how the clips, frames and zones were selected.",
            "One or more reviewers wrote the hand labels; the rubric and provenance notes belong in the labels file. n is small, so the 95% Wilson intervals are wide.",
            "Threshold grids are small-sample views of this set; they show where the default cut points sit, not new tuned values. Do not fit new thresholds on this set and call them validated.",
            "Legacy red-target thresholds in sim/rule_controller.py (RED_MIN_AREA, RED_CLOSE_H_FRAC) are not exercised in guard mode.",
        ]
    if args.detector == "boxes":
        if boxes_meta:
            try:
                total_s = float(boxes_meta.get("total_ms") or 0.0) / 1000.0
            except (TypeError, ValueError):
                total_s = 0.0
            notes.append(
                f"Boxes file {_rel(args.boxes)} was written by {boxes_meta.get('tool', 'sim/export_local_boxes.py')} "
                f"with {boxes_meta.get('detector', 'unknown detector')} (weights {boxes_meta.get('weights', 'not recorded')}; "
                f"score floor {boxes_meta.get('score_floor', 'not recorded')}; rfdetr {boxes_meta.get('rfdetr_version', 'not recorded')}, "
                f"torch {boxes_meta.get('torch_version', 'not recorded')}): {boxes_meta.get('frames', len(rows))} frames, "
                f"{total_s:.1f} s total, median {boxes_meta.get('median_ms', 'not recorded')} ms/frame (per-frame predict time "
                f"incl. image load and preprocess, not model load). The evaluator did not re-run the detector or verify the "
                f"boxes against the image.")
            if coco56:
                notes.append(
                    f"Detector in-domain note: {boxes_meta.get('detector', 'the detector')} is COCO-trained and these are COCO "
                    f"val images, so the local detector accuracy here is optimistic.")
        else:
            notes.append(f"Boxes come from the user-supplied file {_rel(args.boxes)}; the evaluator did not verify "
                         f"them against a detector run or the image.")
    if args.detector == "roboflow-hosted":
        notes.append("Hosted cost and plan were checked by deploy/roboflow_check.py before the batch (Free Tier only, fail closed); "
                     "credits are an estimate from the published rate and usage was not read back.")
    summary["notes"] = notes
    payload = {"summary": summary, "items": items}
    report = format_report(summary)
    print(report, end="")
    if args.log:
        p = Path(args.log)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(report, encoding="utf-8")
    if args.out:
        p = Path(args.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
