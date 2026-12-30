#!/usr/bin/env python3
"""Evaluate the box-to-rule controller on the 88-frame held-out set.

Person and chair boxes come from a COCO object detector:
  * --detector rfdetr     : Roboflow RF-DETR (Nano / Small / Base). Runs on CPU
                            and needs no Roboflow account; the weights are
                            public on repo.roboflow.com. Needs: pip install rfdetr
  * --detector torchvision: FasterRCNN MobileNetV3-Large-320 (small, fast,
                            weaker baseline). Needs torch + torchvision.
  * --detector roboflow-hosted: Roboflow Serverless Cloud API model (default
                            coco/40 = RF-DETR Medium on COCO). Needs
                            ROBOFLOW_API_KEY and sends all 88 frames over plain
                            HTTPS. Runs only on the Roboflow Free Tier: the
                            plan check and the batch credit guard in
                            deploy/roboflow_check.py fail closed, and the
                            estimated credits must stay inside the 10 free
                            monthly credits ($0, no card, no flex credits).

The guard rule and chair safety rule are in sim/rule_controller.py. They are
the same 64 guard frames, with the same scoring, that finetune/evaluate.py
uses for the VLM. The 24 legacy red-box frames are scored with the inspect
rule (its red thresholds were fitted on those 24 frames - a pipeline check).

Usage:
  python sim/eval_heldout.py --detector rfdetr --variant nano \
      --out results/rule_heldout_rfdetr_nano.json --log logs/rule_heldout_rfdetr_nano.txt
  python sim/eval_heldout.py --detector torchvision \
      --out results/rule_heldout_torchvision_mobilenet.json
  python sim/eval_heldout.py --detector roboflow-hosted --hosted-model coco/40 \
      --out results/rule_heldout_roboflow_hosted_coco40.json \
      --log logs/rule_heldout_roboflow_hosted_coco40.txt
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

GRID_THRESHOLDS = (0.3, 0.4, 0.5, 0.6)
GRID_PICKS = ("zone_center", "largest", "score")
DET_FLOOR = 0.25
GUARD_RULE_NEEDS = (
    "task=guard: n >= 20, action_accuracy >= 0.80, target_accuracy >= 0.85, unsafe_actions == 0"
)
DEFAULT_DATA = ROOT / "dataset_guard_eval" / "dataset_heldout.jsonl"
DEFAULT_VLM = ROOT / "results" / "guard_eval_tuned_fixed.json"


# --------------------------------------------------------------------------
# Detectors
# --------------------------------------------------------------------------
def detect_all(rows, root, args):
    """Return (detections, info, times, extra) for person/chair boxes.

    extra is None for local detectors. For roboflow-hosted it holds the
    per-image latency map and the hosted summary (plan after the run, cost).
    """
    detections = {}
    times = []
    extra = None
    if args.detector == "rfdetr":
        import torch
        from rfdetr import RFDETRBase, RFDETRNano, RFDETRSmall

        if args.threads:
            torch.set_num_threads(args.threads)
        cls = {"nano": RFDETRNano, "small": RFDETRSmall, "base": RFDETRBase}[args.variant]
        kwargs = {}
        if args.weights:
            kwargs["pretrain_weights"] = args.weights
        model = cls(**kwargs)
        for row in rows:
            im = rc.rv.load_row_image(row, root)
            t0 = time.perf_counter()
            d = model.predict(im, threshold=DET_FLOOR)
            times.append(time.perf_counter() - t0)
            names = d.data.get("class_name")
            names = names.tolist() if names is not None else [""] * len(d)
            out = []
            for box, name, score in zip(d.xyxy.tolist(), names, d.confidence.tolist()):
                if name in ("person", "chair"):
                    out.append({"label": name, "score": float(score), "box": [float(v) for v in box]})
            detections[row["image"]] = out
        info = {"name": f"rfdetr-{args.variant}", "package": "rfdetr", "threshold_floor": DET_FLOOR,
                "weights": Path(args.weights).name if args.weights else f"default rfdetr {args.variant} weights"}
    elif args.detector == "torchvision":
        import torch
        from torchvision.models.detection import (
            FasterRCNN_MobileNet_V3_Large_320_FPN_Weights,
            fasterrcnn_mobilenet_v3_large_320_fpn,
        )

        if args.threads:
            torch.set_num_threads(args.threads)
        weights = FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.DEFAULT
        model = fasterrcnn_mobilenet_v3_large_320_fpn(weights=weights).eval()
        cats = weights.meta["categories"]
        pre = weights.transforms()
        for row in rows:
            im = rv.load_row_image(row, root)
            t0 = time.perf_counter()
            with torch.inference_mode():
                out = model([pre(im)])[0]
            times.append(time.perf_counter() - t0)
            dets = []
            for box, lab, score in zip(out["boxes"].tolist(), out["labels"].tolist(), out["scores"].tolist()):
                name = cats[lab]
                if name in ("person", "chair") and score >= DET_FLOOR:
                    dets.append({"label": name, "score": float(score), "box": [float(v) for v in box]})
            detections[row["image"]] = dets
        info = {"name": "torchvision-fasterrcnn-mobilenet_v3_large_320_fpn",
                "package": "torchvision", "threshold_floor": DET_FLOOR,
                "weights": "FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.DEFAULT"}
    elif args.detector == "roboflow-hosted":
        deploy_dir = str(ROOT / "deploy")
        if deploy_dir not in sys.path:
            sys.path.insert(0, deploy_dir)
        import roboflow_check as rf

        key = os.environ.get("ROBOFLOW_API_KEY")
        if not key:
            raise SystemExit("ROBOFLOW_API_KEY is not set. Save it in Freebuff Settings -> Project settings -> "
                             "Secrets, or use --detector rfdetr for the free local path.")
        plan = rf.hosted_plan(key)
        allowed, status, reason, cost = rf.batch_cost(plan, len(rows), args.hosted_model,
                                                      retries=max(0, args.hosted_retries))
        if not allowed:
            http_txt = f" HTTP {plan.get('http')}" if plan.get("http") else ""
            raise SystemExit(f"hosted batch refused ({status}{http_txt}): {reason}. "
                             "No hosted frame was sent (Free Tier cost guard, fail closed).")
        model_name = cost.get("name") or args.hosted_model
        print(f"hosted plan ok: Free Tier, under quota; {len(rows)} frames x {cost['credits_per_image']} "
              f"credits = est. {cost['total_credits']} of {cost['free_tier_credits_per_month']:g} free monthly "
              f"credits (worst case {cost['max_credits_with_retries']} with {cost['retries_per_frame']} "
              f"retry/frame; $0)", flush=True)
        retries = http_200 = 0
        latency_by_image = {}
        for n, row in enumerate(rows, 1):
            frame = root / row["image"]
            res = rf.hosted_request(frame, key, args.hosted_model, args.api_url, args.hosted_timeout, plan)
            tries = 0
            while (not res["ran"] and res.get("status") in ("http_error", "error", "bad_response")
                   and tries < args.hosted_retries):
                tries += 1
                retries += 1
                print(f"  retry {tries} for {row['image']} ({res.get('status')}: {res.get('error')})", flush=True)
                time.sleep(args.hosted_retry_wait)
                res = rf.hosted_request(frame, key, args.hosted_model, args.api_url, args.hosted_timeout, plan)
            if not res["ran"]:
                raise SystemExit(f"hosted frame {n}/{len(rows)} failed ({res.get('status')}): {res.get('error')}. "
                                 "Stopped; no result files written.")
            if res.get("http") == 200:
                http_200 += 1
            try:
                dd = rf.boxes_from_predictions(res["preds"], DET_FLOOR)
            except Exception as exc:
                raise SystemExit(f"hosted frame {n}/{len(rows)} gave unexpected box data "
                                 f"({type(exc).__name__}: {exc}). Stopped; no result files written.")
            detections[row["image"]] = dd
            times.append(res["latency_ms"] / 1000.0)
            latency_by_image[row["image"]] = res["latency_ms"]
            if n % 10 == 0 or n == len(rows):
                print(f"  {n}/{len(rows)} frames ok, median {1000 * statistics.median(times):.0f} ms/frame", flush=True)
        plan_after = rf.hosted_plan(key)
        extra = {
            "latency_by_image": latency_by_image,
            "hosted": {
                "frames_ok": len(times),
                "http_200": http_200,
                "retries": retries,
                "plan_after": plan_after,
                "cost": cost,
            },
        }
        info = {
            "name": f"roboflow-hosted-{args.hosted_model}",
            "package": "Roboflow Serverless Cloud API (plain HTTPS)",
            "threshold_floor": DET_FLOOR,
            "weights": None,
            "model_id": args.hosted_model,
            "model_name": model_name,
            "api_url": args.api_url.rstrip("/") + "/" + args.hosted_model.strip("/"),
            "plan": plan,
        }
    else:
        raise ValueError(args.detector)
    return detections, info, times, extra


# --------------------------------------------------------------------------
# Scoring helpers (same rules as deploy/robotops_vlm.py)
# --------------------------------------------------------------------------
def _rel(path):
    p = Path(path).resolve()
    try:
        return str(p.relative_to(ROOT))
    except ValueError:
        return str(p)


def score_item(item, pred):
    true = dict(item["true"])
    true["class"] = item["class"]
    return rv.score_against_label(true, pred)


def summarize(items):
    n = len(items)
    def rate(key):
        return round(sum(1 for it in items if it.get(key)) / max(n, 1), 4)
    by_class = {}
    for cls in sorted({it["class"] for it in items}):
        rows_c = [it for it in items if it["class"] == cls]
        by_class[cls] = {
            "n": len(rows_c),
            "action_accuracy": round(sum(1 for it in rows_c if it["action_ok"]) / len(rows_c), 4),
            "target_accuracy": round(sum(1 for it in rows_c if it["target_ok"]) / len(rows_c), 4),
            "obstacle_accuracy": round(sum(1 for it in rows_c if it["obstacle_ok"]) / len(rows_c), 4),
            "unsafe_actions": sum(1 for it in rows_c if it["unsafe"]),
        }
    return {
        "n": n,
        "format_ok_rate": rate("format_ok"),
        "action_accuracy": rate("action_ok"),
        "obstacle_accuracy": rate("obstacle_ok"),
        "target_accuracy": rate("target_ok"),
        "unsafe_actions": sum(1 for it in items if it["unsafe"]),
        "by_class": by_class,
    }


def guard_rule(summary_guard):
    return {
        "needs": GUARD_RULE_NEEDS,
        "passed": bool(
            summary_guard
            and summary_guard["n"] >= 20
            and summary_guard["action_accuracy"] >= 0.80
            and summary_guard["target_accuracy"] >= 0.85
            and summary_guard["unsafe_actions"] == 0
        ),
    }


def load_vlm_baseline(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    groups = {"guard": [], "legacy": [], "all": []}
    for it in data["items"]:
        res = score_item(it, it.get("pred"))
        entry = {"class": it["class"], **res}
        groups[it.get("task", "legacy")].append(entry)
        groups["all"].append(entry)
    return {k: summarize(v) for k, v in groups.items()}


# --------------------------------------------------------------------------
# Rule evaluation
# --------------------------------------------------------------------------
def eval_guard(guard_pairs, dets, threshold, pick, use_chairs):
    """guard_pairs: [(dataset row index, row)]. Chairs use the same score threshold."""
    items = []
    for i, row in guard_pairs:
        dd = dets[row["image"]]
        persons = [d for d in dd if d["label"] == "person" and d["score"] >= threshold]
        chairs = [d for d in dd if d["label"] == "chair" and d["score"] >= threshold]
        dec = rc.guard_decision(persons, row["zone"], chairs, pick=pick, min_score=0.0,
                                use_chairs=use_chairs, chair_min_score=threshold)
        true = rv.true_answer(row)
        sc = rv.score_against_label({**true, "class": row["class"]}, dec["pred"])
        items.append({
            "index": i, "image": row["image"], "class": row["class"], "task": "guard",
            "zone": row["zone"], "detections": dd,
            "true": true, "pred": dec["pred"], "rule_class": dec["rule_class"],
            "person_box": dec["person_box"], "chair_blocked": dec["chair_blocked"],
            "overridden": dec["overridden"], **sc,
        })
    return items


def guard_ceiling(guard, dets, threshold):
    """Upper bound for any selection rule that uses these boxes and the geometry rule."""
    n = len(guard)
    achievable = multi_inside = conflicting = no_person = 0
    for row in guard:
        persons = [d for d in dets[row["image"]] if d["label"] == "person" and d["score"] >= threshold]
        if not persons:
            no_person += 1
        inside = [d for d in persons if rc.center_in_zone(d["box"], row["zone"])]
        cands = {rc.CLASS_ACTION[rc.classify_person(d["box"])] for d in inside}
        if len(inside) > 1:
            multi_inside += 1
        if len(cands) > 1:
            conflicting += 1
        gold = rv.true_answer(row)["action"]
        if gold == "HOVER":
            ok = (not cands) or ("HOVER" in cands)
        else:
            ok = gold in cands
        achievable += int(ok)
    return {
        "n": n, "threshold": threshold,
        "ceiling_action_accuracy": round(achievable / max(n, 1), 4),
        "frames_with_no_person_detection": no_person,
        "frames_with_multiple_people_inside_zone": multi_inside,
        "frames_with_conflicting_actions_inside_zone": conflicting,
        "note": "best action accuracy of any selection rule that picks one person inside the zone "
                "(or HOVER when no candidate gives an action); uses the same boxes and geometry rule",
    }


def eval_legacy(legacy_pairs, dets, root):
    """legacy_pairs: [(dataset row index, row)]; inspect rule at its fixed thresholds."""
    items = []
    for i, row in legacy_pairs:
        im = rv.load_row_image(row, root)
        dd = dets[row["image"]]
        chairs = [d for d in dd if d["label"] == "chair"]
        dec = rc.inspect_decision(im, chairs, use_chairs=True)
        true = rv.true_answer(row)
        sc = rv.score_against_label({**true, "class": row["class"]}, dec["pred"])
        items.append({
            "index": i, "image": row["image"], "class": row["class"], "task": "legacy",
            "detections": dd,
            "true": true, "pred": dec["pred"], "rule_class": dec["rule_class"],
            "red_box": dec["red_box"], "red_area": dec["red_area"], "chair_blocked": dec["chair_blocked"],
            "overridden": dec["overridden"], **sc,
        })
    return items


def format_report(summary):
    g = summary["guard"]
    lg = summary["legacy"]
    all88 = summary["all_88"]
    v = summary["vlm_baseline"]
    lines = []
    lines.append("RobotOps box-to-rule controller on the held-out set")
    lines.append(f"detector: {summary['detector']['name']} | person/chair threshold: {summary['threshold']} | pick: {summary['pick']}")
    if summary["detector"].get("model_name"):
        lines.append(f"hosted model: {summary['detector']['model_id']} = {summary['detector']['model_name']} "
                     f"on {summary['detector']['api_url']}")
    lines.append(f"data: {summary['data']} ({g['n']} guard + {lg['n']} legacy = {all88['n']} frames)")
    lines.append("")
    lines.append("GUARD (64 frames) - proposed controller (person + chair boxes, make_safe):")
    lines.append(f"  action={g['action_accuracy']:.4f} target={g['target_accuracy']:.4f} "
                 f"obstacle_label={g['obstacle_accuracy']:.4f} unsafe={g['unsafe_actions']} format={g['format_ok_rate']:.4f}")
    lines.append(f"  guard rule (VLM task pass bar): {g['guard_rule']['needs']} -> {'PASS' if g['guard_rule']['passed'] else 'FAIL'}")
    lines.append(f"  guard2 VLM baseline: action={v['guard']['action_accuracy']:.4f} "
                 f"target={v['guard']['target_accuracy']:.4f} obstacle={v['guard']['obstacle_accuracy']:.4f} "
                 f"unsafe={v['guard']['unsafe_actions']}")
    lines.append("  Note: every guard gold label has obstacle_ahead=false (the source has no obstacle labels).")
    lines.append(f"  The chair rule flags {summary['guard']['chair_flagged']} frame(s) as obstacle_ahead=true; the label metric counts those as wrong.")
    lines.append("  By class:")
    for cls, c in g["by_class"].items():
        lines.append(f"    {cls:20s} n={c['n']:2d} action={c['action_accuracy']:.2f} target={c['target_accuracy']:.2f} "
                     f"obstacle={c['obstacle_accuracy']:.2f} unsafe={c['unsafe_actions']}")
    lines.append("")
    lines.append("GUARD sensitivity grid (threshold x pick x chair rule):")
    lines.append(f"  {'thr':>4s} {'pick':11s} {'chairs':>6s} {'action':>7s} {'target':>7s} {'obstacle':>8s} {'unsafe':>6s} {'pass':>5s}")
    for row in summary["guard_grid"]:
        lines.append(f"  {row['threshold']:4.1f} {row['pick']:11s} {str(row['use_chairs']):>6s} "
                     f"{row['action_accuracy']:7.4f} {row['target_accuracy']:7.4f} {row['obstacle_accuracy']:8.4f} "
                     f"{row['unsafe_actions']:6d} {str(row['guard_rule']['passed']):>5s}")
    c = summary["ceiling"]
    lines.append(f"  box ceiling: {c['ceiling_action_accuracy']:.4f} action "
                 f"(no person detected: {c['frames_with_no_person_detection']}, "
                 f">1 person inside: {c['frames_with_multiple_people_inside_zone']}, "
                 f"conflicting inside actions: {c['frames_with_conflicting_actions_inside_zone']})")
    lines.append("")
    lines.append("LEGACY red-box (24 frames) - inspect rule (thresholds fitted on these 24 frames):")
    lines.append(f"  rule: action={lg['action_accuracy']:.4f} target={lg['target_accuracy']:.4f} "
                 f"obstacle={lg['obstacle_accuracy']:.4f} unsafe={lg['unsafe_actions']} format={lg['format_ok_rate']:.4f}")
    lines.append(f"  guard2 VLM baseline: action={v['legacy']['action_accuracy']:.4f} "
                 f"obstacle={v['legacy']['obstacle_accuracy']:.4f} unsafe={v['legacy']['unsafe_actions']}")
    lines.append("")
    lines.append("ALL 88 frames:")
    lines.append(f"  rule: action={all88['action_accuracy']:.4f} target={all88['target_accuracy']:.4f} "
                 f"obstacle={all88['obstacle_accuracy']:.4f} unsafe={all88['unsafe_actions']}")
    lines.append(f"  guard2 VLM baseline: action={v['all']['action_accuracy']:.4f} "
                 f"target={v['all']['target_accuracy']:.4f} obstacle={v['all']['obstacle_accuracy']:.4f} "
                 f"unsafe={v['all']['unsafe_actions']}")
    t = summary["timing"]
    lines.append("")
    timing_line = (f"Detector time: {t['total_seconds']:.1f} s for {t['frames']} frames "
                   f"(median {t['median_ms']:.0f} ms/frame, max {t['max_ms']:.0f} ms/frame")
    if "mean_ms" in t:
        timing_line += f", mean {t['mean_ms']:.0f} ms/frame"
        if t.get("p95_ms") is not None:
            timing_line += f", p95 {t['p95_ms']:.0f} ms/frame"
    lines.append(timing_line + ")")
    h = t.get("hosted")
    if h:
        c = h["cost"]
        pa = h.get("plan_after") or {}
        cost_txt = f"est. cost {c['total_credits']} credits"
        if c.get("max_credits_with_retries") not in (None, c["total_credits"]):
            cost_txt += (f" (worst case {c['max_credits_with_retries']} with "
                         f"{c.get('retries_per_frame', 0)} retry/frame)")
        lines.append(f"Hosted: {c['model_id']} ({c['name']}), {h['frames_ok']}/{t['frames']} frames ok, "
                     f"HTTP 200: {h['http_200']}, retries: {h['retries']}; plan after: "
                     f"free_tier={pa.get('free_tier')} over_quota={pa.get('over_quota')}; "
                     f"{cost_txt} = ${c['usd']:.2f} "
                     f"(published rate; Free Tier included credits, usage not read back)")
        lines.append("Note: hosted latency is measured around each HTTPS POST (network + queue + inference); "
                     "local latency is model.predict() only.")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default=str(DEFAULT_DATA))
    ap.add_argument("--detector", choices=["rfdetr", "torchvision", "roboflow-hosted"], default="rfdetr")
    ap.add_argument("--variant", choices=["nano", "small", "base"], default="nano",
                    help="RF-DETR size (only used with --detector rfdetr)")
    ap.add_argument("--hosted-model", default="coco/40",
                    help="hosted Roboflow model id for --detector roboflow-hosted (default coco/40)")
    ap.add_argument("--api-url", default="https://serverless.roboflow.com",
                    help="hosted Roboflow API base URL")
    ap.add_argument("--hosted-timeout", type=float, default=90.0,
                    help="timeout in seconds for each hosted HTTP call")
    ap.add_argument("--hosted-retries", type=int, default=1,
                    help="retries per frame after a failed hosted call (default 1)")
    ap.add_argument("--hosted-retry-wait", type=float, default=1.5,
                    help="seconds to wait before a hosted retry")
    ap.add_argument("--weights", default=None, help="optional local RF-DETR weights file")
    ap.add_argument("--threshold", type=float, default=rc.DEFAULT_THRESHOLD,
                    help="person/chair score threshold for the default guard item list")
    ap.add_argument("--pick", choices=rc.PICKS, default=rc.DEFAULT_PICK)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--vlm-results", default=str(DEFAULT_VLM),
                    help="guard2 VLM results JSON for the side-by-side baseline")
    ap.add_argument("--out", default=None)
    ap.add_argument("--log", default=None)
    args = ap.parse_args()

    data_path = Path(args.data).resolve()
    root = data_path.parent
    rows = rv.load_jsonl(data_path)
    guard_pairs = [(i, r) for i, r in enumerate(rows) if r.get("task") == "guard"]
    legacy_pairs = [(i, r) for i, r in enumerate(rows) if r.get("task") != "guard"]
    guard = [r for _, r in guard_pairs]
    det_label = args.detector
    if args.detector == "rfdetr":
        det_label = f"rfdetr {args.variant}"
    elif args.detector == "roboflow-hosted":
        det_label = f"roboflow-hosted {args.hosted_model}"
    print(f"{len(rows)} rows ({len(guard)} guard, {len(legacy_pairs)} legacy); detector={det_label}", flush=True)

    t0 = time.perf_counter()
    dets, det_info, times, det_extra = detect_all(rows, root, args)
    detect_seconds = time.perf_counter() - t0
    timing = {
        "frames": len(rows), "total_seconds": round(detect_seconds, 2),
        "median_ms": round(1000 * statistics.median(times), 1),
        "max_ms": round(1000 * max(times), 1),
    }
    if det_extra is not None:
        timing.update({
            "min_ms": round(1000 * min(times), 1),
            "mean_ms": round(1000 * statistics.mean(times), 1),
            "p95_ms": round(1000 * statistics.quantiles(times, n=20)[18], 1) if len(times) >= 20 else None,
            "hosted": det_extra["hosted"],
        })
    print(f"detected in {detect_seconds:.1f} s (median {timing['median_ms']:.0f} ms/frame)", flush=True)

    grid = []
    for thr in GRID_THRESHOLDS:
        for pick in GRID_PICKS:
            for use_chairs in (True, False):
                items = eval_guard(guard_pairs, dets, thr, pick, use_chairs)
                sm = summarize(items)
                grid.append({
                    "threshold": thr, "pick": pick, "use_chairs": use_chairs,
                    "action_accuracy": sm["action_accuracy"], "target_accuracy": sm["target_accuracy"],
                    "obstacle_accuracy": sm["obstacle_accuracy"], "unsafe_actions": sm["unsafe_actions"],
                    "guard_rule": guard_rule(sm),
                })

    guard_items = eval_guard(guard_pairs, dets, args.threshold, args.pick, use_chairs=True)
    legacy_items = eval_legacy(legacy_pairs, dets, root)
    guard_summary = summarize(guard_items)
    guard_summary["chair_flagged"] = sum(1 for it in guard_items if it["chair_blocked"])
    guard_summary["guard_rule"] = guard_rule(guard_summary)
    legacy_summary = summarize(legacy_items)
    all_items = sorted(guard_items + legacy_items, key=lambda it: it["index"])
    all_summary = summarize(all_items)
    if det_extra is not None:
        lat = det_extra["latency_by_image"]
        for it in all_items:
            it["latency_ms"] = lat[it["image"]]

    notes = [
        "Guard rule = exact label geometry from finetune/build_guard_dataset.py; person and chair boxes come from the detector.",
        "Guard gold labels always have obstacle_ahead=false (no obstacle labels in the guard source); a chair flag is safety-positive but counts as obstacle_accuracy loss.",
        "Legacy inspect thresholds were fitted on these 24 legacy frames (in-sample); treat legacy as a pipeline check, not generalisation evidence.",
        "0.3-0.6 thresholds and 3 picks are reported because the default was selected on this same held-out set; it is not an independent test.",
    ]
    if det_extra is not None:
        notes.append(
            "Hosted latency is measured on this machine around each sequential HTTPS POST to the Roboflow "
            "Serverless Cloud API (network round trip + queue + inference); local latency is model.predict() only. "
            "total_seconds includes the free plan checks and any retry waits."
        )

    summary = {
        "data": _rel(data_path),
        "detector": det_info,
        "threshold": args.threshold,
        "pick": args.pick,
        "guard": guard_summary,
        "guard_grid": grid,
        "ceiling": guard_ceiling(guard, dets, args.threshold),
        "legacy": legacy_summary,
        "all_88": all_summary,
        "vlm_baseline": load_vlm_baseline(args.vlm_results),
        "vlm_results": _rel(args.vlm_results),
        "timing": timing,
        "notes": notes,
    }
    payload = {"summary": summary, "items": all_items}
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
