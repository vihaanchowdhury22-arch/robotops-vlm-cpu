#!/usr/bin/env python3
"""Check whether Roboflow works for the RobotOps box-to-rule controller.

Two different things are called "Roboflow":

1. Roboflow cloud (Serverless Cloud API, https://serverless.roboflow.com).
   It needs a free Roboflow account and an API key. This script probes the
   public endpoints without a key, reports whether ROBOFLOW_API_KEY is set
   (it never prints the key), and with --hosted and a key sends ONE image to
   one hosted COCO model over plain HTTPS (no extra package).

   Cost guard: --hosted runs only when GET https://api.roboflow.com/usage/plan
   returns a JSON object with explicit boolean flags is_enterprise, is_pro,
   is_trial and over_quota, all false (Free Tier, under quota). Any missing
   flag, non-bool flag, non-object JSON or request error is refused (fail
   closed). The Free Tier costs $0, needs no credit card, has no flex
   (on-demand) credits and includes 10 credits a month (roboflow.com/pricing
   and docs.roboflow.com/platform/billing-and-plans, read 30 Dec 2026). One
   RF-DETR image is listed at about 0.000188 credits (about 53,000 images per
   10 credits), and included credits are used first. A paid or over-quota
   workspace is refused, so this script cannot charge money. For a batch
   (sim/eval_heldout.py --detector roboflow-hosted) the script also checks
   that the estimated credits for all frames, including the allowed retries,
   stay inside the 10 free monthly credits, and that the model has a
   published rate in its table (fail closed). The key goes only in the
   Authorization header and is never written to output files.
2. Roboflow RF-DETR, their open-source COCO detector. With --local it runs
   RF-DETR-Nano on CPU with the public weights from repo.roboflow.com (no
   account or key) and prints the boxes plus the guard rule decision.

Examples:
  python deploy/roboflow_check.py
  python deploy/roboflow_check.py --local --probe-out results/roboflow_check.json --log logs/roboflow_check.txt
  python deploy/roboflow_check.py --local --frame dataset_guard_eval/images/guard_heldout_051.jpg
  python deploy/roboflow_check.py --hosted --hosted-model coco/40 \
      --probe-out results/roboflow_check_hosted.json --log logs/roboflow_check_hosted.txt

Exit code: 0 = all requested checks ran; 2 = a requested check could not run
(no ROBOFLOW_API_KEY, cost guard refused, bad key, hosted error, rfdetr
missing for --local, bad frame).
"""
from __future__ import annotations

import argparse
import base64
import datetime as _dt
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "sim"))
import robotops_vlm as rv  # noqa: E402
import rule_controller as rc  # noqa: E402

DEFAULT_DATA = ROOT / "dataset_guard_eval" / "dataset_heldout.jsonl"
API_PROBES = {
    "api_root": "https://api.roboflow.com/",
    "detect_no_key": "https://detect.roboflow.com/coco/3",
    "serverless_no_key": "https://serverless.roboflow.com/coco/40",
    "universe": "https://universe.roboflow.com/",
}
API_USAGE_PLAN = "https://api.roboflow.com/usage/plan"
WEIGHTS_URL = "https://repo.roboflow.com/rfdetr/nano_coco/checkpoint_best_regular.pth"
# Flags that GET /usage/plan must return as real booleans before --hosted runs.
PLAN_FLAGS = ("is_enterprise", "is_pro", "is_trial", "over_quota")
COST_GUARD_HINT = ("This check runs only on the Roboflow Free Tier ($0, no card, no flex credits) and under "
                   "quota, so it cannot cost money. Use --local for the free local RF-DETR path.")
# Hosted model id -> (name, credits per image). Rate sources:
# roboflow.com/pricing ("RF-DETR Medium ~ 0.000188 credits / ~5,330 images
# per credit") and docs.roboflow.com/deployment/roboflow-cloud/serverless-api/model-pricing,
# read 30 Dec 2026. Free Tier = $0, 10 included credits a month, no card, no
# flex credits; included credits are used first.
HOSTED_MODELS = {
    "coco/40": ("RF-DETR Medium (COCO)", 0.000188),
}
FREE_TIER_CREDITS_PER_MONTH = 10.0


def _rel(path):
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def http_probe(url, timeout=20):
    req = urllib.request.Request(url, headers={"User-Agent": "RobotOps-roboflow-check/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read(400).decode("utf-8", "replace")
            return {"http": resp.status, "body_head": body}
    except urllib.error.HTTPError as exc:
        body = exc.read(400).decode("utf-8", "replace")
        return {"http": exc.code, "body_head": body}
    except Exception as exc:  # network down, DNS, TLS...
        return {"http": None, "error": f"{type(exc).__name__}: {exc}"}


def head_status(url, timeout=20):
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "RobotOps-roboflow-check/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return {"http": resp.status, "content_length": resp.headers.get("Content-Length")}
    except urllib.error.HTTPError as exc:
        return {"http": exc.code}
    except Exception as exc:
        return {"http": None, "error": f"{type(exc).__name__}: {exc}"}


def cloud_probe():
    out = {"key_present": bool(os.environ.get("ROBOFLOW_API_KEY"))}
    for name, url in API_PROBES.items():
        out[name] = http_probe(url)
    # A 401 on the model endpoints without a key shows that hosted inference
    # is key-gated (the request never carries a key).
    out["hosted_needs_api_key"] = (
        out["detect_no_key"].get("http") == 401 and out["serverless_no_key"].get("http") == 401
    )
    return out


def parse_plan(http_status, data):
    """Turn a GET /usage/plan response into the plan dict. Fail closed.

    Every flag must be present and a real bool. Anything else (missing flag,
    non-bool, non-object JSON) is marked not allowed, so the cost guard cannot
    open by accident if the API response changes."""
    if not isinstance(data, dict) or not all(isinstance(data.get(k), bool) for k in PLAN_FLAGS):
        return {"http": http_status, "error": "unexpected plan response (flags missing or not booleans)",
                "free_tier": False}
    flags = {k: data[k] for k in PLAN_FLAGS}
    return {
        "http": http_status,
        **flags,
        "free_tier": not (flags["is_enterprise"] or flags["is_pro"] or flags["is_trial"]),
    }


def hosted_plan(key, timeout=20):
    """Read the workspace plan flags. Read-only and free."""
    req = urllib.request.Request(
        API_USAGE_PLAN,
        headers={
            "Authorization": f"Bearer {key}",
            "Accept": "application/json",
            "User-Agent": "RobotOps-roboflow-check/1.0",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = resp.status
            body = resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        return {"http": exc.code, "error": f"HTTP {exc.code}", "free_tier": False}
    except Exception as exc:
        return {"http": None, "error": f"{type(exc).__name__}: {exc}", "free_tier": False}
    try:
        data = json.loads(body)
    except Exception as exc:
        return {"http": status, "error": f"bad plan JSON: {type(exc).__name__}", "free_tier": False}
    return parse_plan(status, data)


def plan_decision(plan):
    """Return (allowed, status, reason) for a plan dict. Fail closed."""
    if not isinstance(plan, dict):
        return False, "cost_guard_refused", "no plan data"
    if plan.get("http") == 401:
        return False, "bad_api_key", "Roboflow rejected ROBOFLOW_API_KEY on the plan check (HTTP 401)."
    if plan.get("error") or not all(isinstance(plan.get(k), bool) for k in PLAN_FLAGS):
        return False, "cost_guard_refused", str(plan.get("error") or "plan check gave no flags")
    if plan["is_enterprise"] or plan["is_pro"] or plan["is_trial"]:
        return False, "cost_guard_refused", "workspace is not on the Free Tier"
    if plan["over_quota"]:
        return False, "cost_guard_refused", "workspace is over quota"
    return True, "ok", ""


def hosted_cost(model_id):
    info = HOSTED_MODELS.get(model_id)
    if not info:
        return {
            "model_id": model_id,
            "name": None,
            "credits_per_image": None,
            "credits": None,
            "free_tier_credits_per_month": FREE_TIER_CREDITS_PER_MONTH,
            "images_per_month_at_free_tier": None,
            "usd": 0.0,
            "note": "rate not in this script's table; the call uses Free Tier included credits, $0",
        }
    name, rate = info
    return {
        "model_id": model_id,
        "name": name,
        "credits_per_image": rate,
        "credits": rate,
        "free_tier_credits_per_month": FREE_TIER_CREDITS_PER_MONTH,
        "images_per_month_at_free_tier": int(FREE_TIER_CREDITS_PER_MONTH / rate),
        "usd": 0.0,
        "note": "Free Tier included credits ($0, no card, no flex credits)",
    }


def default_frame():
    rows = rv.load_jsonl(DEFAULT_DATA)
    row = next(r for r in rows if r.get("task") == "guard")
    return DEFAULT_DATA.parent / row["image"], tuple(row["zone"]), row["class"]


def zone_for_frame(frame_path, zone_arg):
    if zone_arg:
        return rv.parse_zone(zone_arg), "cli"
    try:
        rows = rv.load_jsonl(DEFAULT_DATA)
        name = Path(frame_path).name
        for row in rows:
            if row.get("task") == "guard" and Path(row["image"]).name == name:
                return tuple(row["zone"]), "dataset row"
    except Exception:
        pass
    return rv.DEFAULT_ZONE, "default zone"


def load_local_rfdetr(variant="nano", weights=None, threads=0):
    """Load a local RF-DETR model (needs torch + rfdetr). Returns the model."""
    import torch
    from rfdetr import RFDETRBase, RFDETRNano, RFDETRSmall

    if threads:
        torch.set_num_threads(int(threads))
    cls = {"nano": RFDETRNano, "small": RFDETRSmall, "base": RFDETRBase}[variant]
    kwargs = {"pretrain_weights": weights} if weights else {}
    return cls(**kwargs)


def local_rfdetr_boxes(model, frame_path, threshold):
    """Loaded local RF-DETR model + one frame -> person/chair boxes."""
    from PIL import Image

    im = Image.open(frame_path).convert("RGB")
    det = model.predict(im, threshold=threshold)
    names = det.data.get("class_name")
    names = names.tolist() if names is not None else [""] * len(det)
    boxes = []
    for box, name, score in zip(det.xyxy.tolist(), names, det.confidence.tolist()):
        if name in ("person", "chair") and score >= threshold:
            boxes.append({"label": name, "score": round(float(score), 3),
                          "box": [round(float(v), 1) for v in box]})
    return boxes


def local_rfdetr(frame_path, zone, args):
    try:
        model = load_local_rfdetr(args.variant, args.weights, args.threads)
    except Exception as exc:
        return {"ran": False, "error": f"{type(exc).__name__}: {exc}",
                "hint": "pip install rfdetr  (public weights, no Roboflow account)"}
    try:
        boxes = local_rfdetr_boxes(model, frame_path, args.threshold)
        persons = [b for b in boxes if b["label"] == "person"]
        chairs = [b for b in boxes if b["label"] == "chair"]
        dec = rc.guard_decision(persons, zone, chairs, min_score=0.0, use_chairs=True)
        return {
            "ran": True,
            "detector": f"rfdetr-{args.variant}",
            "weights": Path(args.weights).name if args.weights else "default rfdetr weights (repo.roboflow.com)",
            "frame": _rel(frame_path),
            "threshold": args.threshold,
            "boxes": boxes,
            "decision": dec,
        }
    except Exception as exc:
        return {"ran": False, "error": f"{type(exc).__name__}: {exc}"}


def boxes_from_predictions(preds, threshold):
    """Hosted predictions -> person/chair boxes (same shape as local_rfdetr)."""
    boxes = []
    for p in preds:
        name = str(p.get("class", p.get("class_name", ""))).lower()
        if name not in ("person", "chair"):
            continue
        score = float(p.get("confidence", 0.0))
        if score < threshold:
            continue
        x, y, w, h = float(p["x"]), float(p["y"]), float(p["width"]), float(p["height"])
        boxes.append({"label": name, "score": round(score, 3),
                      "box": [round(x - w / 2, 1), round(y - h / 2, 1), round(x + w / 2, 1), round(y + h / 2, 1)]})
    return boxes


def _fail(status, plan, cost=None, error=None, **extra):
    out = {"ran": False, "status": status, "plan": plan}
    if cost is not None:
        out["cost"] = cost
    if error:
        out["error"] = error
    out.update(extra)
    return out


def batch_cost(plan, n_frames, model_id, retries=0):
    """Cost guard for a batch of n_frames hosted calls. Fail closed.

    Returns (allowed, status, reason, cost). A batch runs only when the plan
    guard allows it, the model has a published rate in HOSTED_MODELS, and the
    worst case with retries (n_frames * (1 + retries) calls) stays inside the
    10 free monthly credits.
    """
    allowed, status, reason = plan_decision(plan)
    info = hosted_cost(model_id)
    retries = max(0, int(retries))
    attempts = n_frames * (1 + retries)
    cost = {
        "model_id": model_id,
        "name": info["name"],
        "frames": n_frames,
        "credits_per_image": info["credits_per_image"],
        "total_credits": None,
        "retries_per_frame": retries,
        "max_calls": attempts,
        "max_credits_with_retries": None,
        "free_tier_credits_per_month": FREE_TIER_CREDITS_PER_MONTH,
        "usd": 0.0,
        "note": "Free Tier included credits ($0, no card, no flex credits); estimate from the published rate",
    }
    if not allowed:
        return False, status, reason, cost
    rate = info["credits_per_image"]
    if rate is None:
        return False, "cost_guard_refused", f"no published rate for {model_id} in this script's table", cost
    cost["total_credits"] = round(n_frames * rate, 6)
    cost["max_credits_with_retries"] = round(attempts * rate, 6)
    if cost["max_credits_with_retries"] > FREE_TIER_CREDITS_PER_MONTH:
        return False, "cost_guard_refused", (
            f"worst case with retries is {cost['max_credits_with_retries']} credits, more than the "
            f"{FREE_TIER_CREDITS_PER_MONTH:g} free monthly credits"
        ), cost
    cost["note"] += f" for {n_frames} frames (up to {attempts} calls with {retries} retry per frame)"
    return True, "ok", "", cost


def hosted_request(frame_path, key, model_id, api_url, timeout, plan):
    """Send one frame to a hosted Roboflow model after the plan guard.

    The plan check runs again here, so a paid, over-quota or unclear plan can
    never reach the network even if a caller forgets to check it first (fail
    closed; batch_cost() adds the credit allowance check for batches).
    Returns ran/status/http/latency_ms/preds; the key goes only in the header
    and is never put in the returned dict.
    """
    allowed, status, reason = plan_decision(plan)
    if not allowed:
        return {"ran": False, "status": status, "error": reason}
    try:
        raw = Path(frame_path).read_bytes()
    except Exception as exc:
        return {"ran": False, "status": "bad_frame", "error": f"{type(exc).__name__}: {exc}"}
    url = api_url.rstrip("/") + "/" + model_id.strip("/")
    req = urllib.request.Request(
        url,
        data=base64.b64encode(raw),
        method="POST",
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/x-www-form-urlencoded",
            "Accept": "application/json",
            "User-Agent": "RobotOps-roboflow-check/1.0",
        },
    )
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            http_status = resp.status
            body = resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        detail = exc.read(500).decode("utf-8", "replace")
        return {"ran": False, "status": "http_error", "http": exc.code, "model_id": model_id, "api_url": url,
                "error": detail[:400].strip() or f"HTTP {exc.code}"}
    except Exception as exc:
        return {"ran": False, "status": "error", "model_id": model_id, "api_url": url,
                "error": f"{type(exc).__name__}: {exc}"}
    latency_ms = round((time.monotonic() - t0) * 1000.0, 1)
    try:
        payload = json.loads(body)
    except Exception as exc:
        return {"ran": False, "status": "bad_response", "http": http_status, "model_id": model_id,
                "api_url": url, "error": f"{type(exc).__name__}: {exc}", "body_head": body[:200]}
    preds = payload.get("predictions") if isinstance(payload, dict) else None
    if not isinstance(preds, list):
        return {"ran": False, "status": "bad_response", "http": http_status, "model_id": model_id,
                "api_url": url, "error": "no predictions list in the response",
                "keys": sorted(payload)[:20] if isinstance(payload, dict) else None}
    return {
        "ran": True,
        "status": "ok",
        "http": http_status,
        "model_id": model_id,
        "api_url": url,
        "latency_ms": latency_ms,
        "n_predictions": len(preds),
        "preds": preds,
    }


def hosted_infer(frame_path, zone, args, plan):
    key = os.environ.get("ROBOFLOW_API_KEY")
    if not key:
        return {"ran": False, "status": "needs_api_key",
                "hint": "Make a free Roboflow account, copy the API key, save it as project secret "
                        "ROBOFLOW_API_KEY, then run this again."}
    cost = hosted_cost(args.hosted_model)
    allowed, status, reason = plan_decision(plan)
    if not allowed:
        out = _fail(status, plan, cost=cost, error=reason)
        if status == "bad_api_key":
            out["http"] = 401
        else:
            out["hint"] = COST_GUARD_HINT
        return out
    res = hosted_request(frame_path, key, args.hosted_model, args.api_url, args.hosted_timeout, plan)
    if not res["ran"]:
        extra = {k: res[k] for k in ("http", "model_id", "api_url", "body_head", "keys") if k in res}
        return _fail(res["status"], plan, cost=cost, error=res.get("error"), **extra)
    boxes = boxes_from_predictions(res["preds"], args.threshold)
    persons = [b for b in boxes if b["label"] == "person"]
    chairs = [b for b in boxes if b["label"] == "chair"]
    dec = rc.guard_decision(persons, zone, chairs, min_score=0.0, use_chairs=True)
    return {
        "ran": True,
        "status": "ok",
        "http": res["http"],
        "model_id": res["model_id"],
        "api_url": res["api_url"],
        "frame": _rel(frame_path),
        "threshold": args.threshold,
        "latency_ms": res["latency_ms"],
        "n_predictions": res["n_predictions"],
        "boxes": boxes,
        "decision": dec,
        "plan": plan,
        "cost": cost,
    }


def say_detection(say, boxes, dec, box_indent="    ", rule_indent="  "):
    for b in boxes:
        say(f"{box_indent}{b['label']:6s} {b['score']:.3f} box={b['box']}")
    if not boxes:
        say(f"{box_indent}(no person/chair box above the threshold)")
    say(f"{rule_indent}rule class: {dec['rule_class']} | chair_blocked: {dec['chair_blocked']}")
    say(f"{rule_indent}rule decision: {dec['pred']}")
    say(f"{rule_indent}safety overrides: {dec['overridden']}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--local", action="store_true", help="run Roboflow RF-DETR locally on the frame")
    ap.add_argument("--hosted", action="store_true",
                    help="try Roboflow Serverless Cloud API (needs ROBOFLOW_API_KEY; Free Tier only)")
    ap.add_argument("--frame", default=None, help="image for --local/--hosted (default: first guard held-out frame)")
    ap.add_argument("--zone", default=None, help="guard zone x1,y1,x2,y2 (default: row zone or 0.30,0.22,0.70,0.78)")
    ap.add_argument("--variant", choices=["nano", "small", "base"], default="nano")
    ap.add_argument("--weights", default=None, help="local RF-DETR weights file")
    ap.add_argument("--threshold", type=float, default=rc.DEFAULT_THRESHOLD)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--hosted-model", default="coco/40",
                    help="hosted Roboflow model id (default coco/40 = RF-DETR Medium on COCO)")
    ap.add_argument("--api-url", default="https://serverless.roboflow.com")
    ap.add_argument("--hosted-timeout", type=float, default=90.0, help="timeout in seconds for the hosted HTTP call")
    ap.add_argument("--probe-out", default=None, help="write the probe/summary JSON here")
    ap.add_argument("--log", default=None, help="write the text output here")
    args = ap.parse_args()

    lines = []

    def say(msg=""):
        print(msg, flush=True)
        lines.append(msg)

    frame_path = Path(args.frame) if args.frame else default_frame()[0]
    zone, zone_src = zone_for_frame(frame_path, args.zone)

    say("Roboflow check for RobotOps")
    say(f"date: {_dt.date.today().isoformat()}")
    say("")
    say("1) Roboflow cloud (Serverless Cloud API)")
    cloud = cloud_probe()
    for name in API_PROBES:
        p = cloud[name]
        say(f"  {name:16s} {API_PROBES[name]} -> HTTP {p.get('http')}" + (f" ({p['error']})" if p.get("error") else ""))
    say(f"  ROBOFLOW_API_KEY set: {cloud['key_present']}")
    say(f"  hosted inference without a key is refused (HTTP 401): {cloud['hosted_needs_api_key']}")
    say(f"  weights host probe: {WEIGHTS_URL} -> HTTP {head_status(WEIGHTS_URL).get('http')}")
    plan = {"status": "not_requested"}
    if cloud["key_present"]:
        plan = hosted_plan(os.environ["ROBOFLOW_API_KEY"])
        if plan.get("error"):
            say(f"  plan check {API_USAGE_PLAN} -> HTTP {plan.get('http')} ({plan['error']})")
        else:
            say(f"  plan check {API_USAGE_PLAN} -> HTTP {plan.get('http')} | free_tier={plan.get('free_tier')} "
                f"is_pro={plan.get('is_pro')} is_enterprise={plan.get('is_enterprise')} "
                f"is_trial={plan.get('is_trial')} over_quota={plan.get('over_quota')}")
        say("  verdict: ROBOFLOW_API_KEY is set; --hosted runs only on the Free Tier ($0, no card, no flex credits).")
    else:
        say("  verdict: no ROBOFLOW_API_KEY in this environment; set it to allow --hosted.")
    hosted = {"ran": False, "status": "not_requested"}
    if args.hosted:
        hosted = hosted_infer(frame_path, zone, args, plan)
        say(f"  hosted inference: {hosted.get('status')}" + (f" ({hosted.get('error')})" if hosted.get("error") else ""))
        if hosted.get("ran"):
            c = hosted["cost"]
            say(f"    frame: {_rel(frame_path)} | model: {hosted['model_id']} ({c.get('name')}) | "
                f"HTTP {hosted['http']} | {hosted['latency_ms']} ms")
            say_detection(say, hosted["boxes"], hosted["decision"], box_indent="    ", rule_indent="    ")
            if c.get("credits_per_image") is not None:
                say(f"    cost: {c['credits_per_image']} credits for this image ({c['note']}; "
                    f"10 credits/month ~ {c['images_per_month_at_free_tier']:,} images)")
            else:
                say(f"    cost: {c['note']}")
        elif hosted.get("hint"):
            say(f"    hint: {hosted['hint']}")
    say("")
    say("2) Roboflow RF-DETR (open source, local CPU, public weights, no account)")
    local = {"ran": False, "status": "not_requested"}
    if args.local:
        say(f"  frame: {_rel(frame_path)}")
        say(f"  zone: {zone} ({zone_src})")
        local = local_rfdetr(frame_path, zone, args)
        if local.get("ran"):
            say(f"  detector: {local['detector']} | weights: {local['weights']} | threshold: {local['threshold']}")
            say_detection(say, local["boxes"], local["decision"], box_indent="    ", rule_indent="  ")
        else:
            say(f"  local RF-DETR did not run: {local.get('error')}")
            if local.get("hint"):
                say(f"  hint: {local['hint']}")
    else:
        say("  (use --local to run it on one frame)")
    say("")
    if not args.hosted:
        hosted_txt = "not requested"
    elif hosted.get("ran"):
        hosted_txt = f"works ({hosted['model_id']} on the Free Tier, {hosted['decision']['pred']['action']})"
    else:
        hosted_txt = f"not run ({hosted.get('status')})"
    say(f"Summary: Roboflow cloud API = {hosted_txt}; Roboflow RF-DETR local = "
        + ("works" if local.get("ran") else ("not run" if args.local is False else "FAILED")) + ".")

    if args.log:
        p = Path(args.log)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if args.probe_out:
        payload = {
            "date": _dt.date.today().isoformat(),
            "cloud": cloud,
            "plan": plan,
            "weights_probe": {"url": WEIGHTS_URL, **head_status(WEIGHTS_URL)},
            "hosted": hosted,
            "local_rfdetr": local,
            "frame": _rel(frame_path),
            "zone": list(zone),
            "zone_source": zone_src,
        }
        p = Path(args.probe_out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")

    rc_code = 0
    if args.local and not local.get("ran"):
        rc_code = 2
    if args.hosted and not hosted.get("ran"):
        rc_code = 2
    sys.exit(rc_code)


if __name__ == "__main__":
    main()
