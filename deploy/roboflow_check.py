#!/usr/bin/env python3
"""Check whether Roboflow works for the RobotOps box-to-rule controller.

Two different things are called "Roboflow":

1. Roboflow cloud (Serverless Cloud API, https://serverless.roboflow.com).
   It needs a free Roboflow account and an API key. This script probes the
   public endpoints without a key, reports whether ROBOFLOW_API_KEY is set
   (it never prints the key), and with --hosted and a key sends ONE image to
   one hosted COCO model over plain HTTPS (no extra package).

   Cost guard: --hosted runs only when GET https://api.roboflow.com/usage/plan
   says the workspace is on the Free Tier (not pro, not enterprise, not
   trial) and is not over quota. The Free Tier costs $0, needs no credit
   card, has no flex (on-demand) credits and includes 10 credits a month
   (roboflow.com/pricing and docs.roboflow.com/platform/billing-and-plans,
   read 30 Dec 2026). One RF-DETR image costs about 0.000188 credits (about
   53,000 images per 10 credits), and included credits are used first. A
   paid or over-quota workspace is refused, so this script cannot charge
   money.
2. Roboflow RF-DETR, their open-source COCO detector. With --local it runs
   RF-DETR-Nano on CPU with the public weights from repo.roboflow.com (no
   account or key) and prints the boxes plus the guard rule decision.

Examples:
  python deploy/roboflow_check.py
  python deploy/roboflow_check.py --probe-out results/roboflow_check.json --log logs/roboflow_check.txt
  python deploy/roboflow_check.py --local --frame dataset_guard_eval/images/guard_heldout_051.jpg
  python deploy/roboflow_check.py --hosted --hosted-model coco/40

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
            data = json.loads(resp.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as exc:
        return {"http": exc.code, "error": f"HTTP {exc.code}", "free_tier": False}
    except Exception as exc:
        return {"http": None, "error": f"{type(exc).__name__}: {exc}", "free_tier": False}
    flags = {k: bool(data.get(k)) for k in ("is_enterprise", "is_pro", "is_trial", "over_quota")}
    return {
        "http": status,
        **flags,
        "free_tier": not (flags["is_enterprise"] or flags["is_pro"] or flags["is_trial"]),
    }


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


def local_rfdetr(frame_path, zone, args):
    try:
        import torch
        from rfdetr import RFDETRBase, RFDETRNano, RFDETRSmall
    except Exception as exc:
        return {"ran": False, "error": f"{type(exc).__name__}: {exc}",
                "hint": "pip install rfdetr  (public weights, no Roboflow account)"}
    from PIL import Image

    if args.threads:
        torch.set_num_threads(args.threads)
    cls = {"nano": RFDETRNano, "small": RFDETRSmall, "base": RFDETRBase}[args.variant]
    kwargs = {"pretrain_weights": args.weights} if args.weights else {}
    try:
        model = cls(**kwargs)
        im = Image.open(frame_path).convert("RGB")
        det = model.predict(im, threshold=args.threshold)
        names = det.data.get("class_name")
        names = names.tolist() if names is not None else [""] * len(det)
        boxes = []
        for box, name, score in zip(det.xyxy.tolist(), names, det.confidence.tolist()):
            if name in ("person", "chair") and score >= args.threshold:
                boxes.append({"label": name, "score": round(float(score), 3),
                              "box": [round(float(v), 1) for v in box]})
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


def hosted_infer(frame_path, zone, args, plan):
    key = os.environ.get("ROBOFLOW_API_KEY")
    if not key:
        return {"ran": False, "status": "needs_api_key",
                "hint": "Make a free Roboflow account, copy the API key, save it as project secret "
                        "ROBOFLOW_API_KEY, then run this again."}
    cost = hosted_cost(args.hosted_model)
    if plan.get("http") == 401:
        return {"ran": False, "status": "bad_api_key", "http": 401, "plan": plan, "cost": cost,
                "error": "Roboflow rejected ROBOFLOW_API_KEY on the plan check (HTTP 401)."}
    if not plan.get("free_tier") or plan.get("over_quota"):
        return {
            "ran": False,
            "status": "cost_guard_refused",
            "plan": plan,
            "cost": cost,
            "error": plan.get("error") or ("workspace is over quota" if plan.get("over_quota")
                                           else "workspace is not on the Free Tier"),
            "hint": "This check runs only on the Roboflow Free Tier ($0, no card, no flex credits) and under "
                    "quota, so it cannot cost money. Use --local for the free local RF-DETR path.",
        }
    try:
        raw = Path(frame_path).read_bytes()
    except Exception as exc:
        return {"ran": False, "status": "bad_frame", "error": f"{type(exc).__name__}: {exc}",
                "plan": plan, "cost": cost}
    url = args.api_url.rstrip("/") + "/" + args.hosted_model.strip("/")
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
        with urllib.request.urlopen(req, timeout=args.hosted_timeout) as resp:
            http_status = resp.status
            body = resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        detail = exc.read(500).decode("utf-8", "replace")
        return {"ran": False, "status": "http_error", "http": exc.code, "model_id": args.hosted_model,
                "api_url": url, "error": detail[:400].strip() or f"HTTP {exc.code}", "plan": plan, "cost": cost}
    except Exception as exc:
        return {"ran": False, "status": "error", "error": f"{type(exc).__name__}: {exc}",
                "model_id": args.hosted_model, "api_url": url, "plan": plan, "cost": cost}
    latency_ms = round((time.monotonic() - t0) * 1000.0, 1)
    try:
        payload = json.loads(body)
    except Exception as exc:
        return {"ran": False, "status": "bad_response", "http": http_status, "model_id": args.hosted_model,
                "api_url": url, "error": f"{type(exc).__name__}: {exc}", "body_head": body[:200],
                "plan": plan, "cost": cost}
    preds = payload.get("predictions") if isinstance(payload, dict) else None
    if not isinstance(preds, list):
        return {"ran": False, "status": "bad_response", "http": http_status, "model_id": args.hosted_model,
                "api_url": url, "error": "no predictions list in the response",
                "keys": sorted(payload)[:20] if isinstance(payload, dict) else None, "plan": plan, "cost": cost}
    boxes = []
    for p in preds:
        name = str(p.get("class", p.get("class_name", ""))).lower()
        if name not in ("person", "chair"):
            continue
        score = float(p.get("confidence", 0.0))
        if score < args.threshold:
            continue
        x, y, w, h = float(p["x"]), float(p["y"]), float(p["width"]), float(p["height"])
        boxes.append({"label": name, "score": round(score, 3),
                      "box": [round(x - w / 2, 1), round(y - h / 2, 1), round(x + w / 2, 1), round(y + h / 2, 1)]})
    persons = [b for b in boxes if b["label"] == "person"]
    chairs = [b for b in boxes if b["label"] == "chair"]
    dec = rc.guard_decision(persons, zone, chairs, min_score=0.0, use_chairs=True)
    return {
        "ran": True,
        "status": "ok",
        "http": http_status,
        "model_id": args.hosted_model,
        "api_url": url,
        "frame": _rel(frame_path),
        "threshold": args.threshold,
        "latency_ms": latency_ms,
        "n_predictions": len(preds),
        "boxes": boxes,
        "decision": dec,
        "plan": plan,
        "cost": cost,
    }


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
            for b in hosted["boxes"]:
                say(f"    {b['label']:6s} {b['score']:.3f} box={b['box']}")
            if not hosted["boxes"]:
                say("    (no person/chair box above the threshold)")
            say(f"    rule class: {hosted['decision']['rule_class']} | chair_blocked: {hosted['decision']['chair_blocked']}")
            say(f"    rule decision: {hosted['decision']['pred']}")
            say(f"    safety overrides: {hosted['decision']['overridden']}")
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
            for b in local["boxes"]:
                say(f"    {b['label']:6s} {b['score']:.3f} box={b['box']}")
            if not local["boxes"]:
                say("    (no person/chair box above the threshold)")
            say(f"  rule class: {local['decision']['rule_class']} | chair_blocked: {local['decision']['chair_blocked']}")
            say(f"  rule decision: {local['decision']['pred']}")
            say(f"  safety overrides: {local['decision']['overridden']}")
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
