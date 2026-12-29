#!/usr/bin/env python3
"""Check whether Roboflow works for the RobotOps box-to-rule controller.

Two different things are called "Roboflow":

1. Roboflow cloud (hosted inference API: detect.roboflow.com / serverless).
   It needs a free Roboflow account and an API key. This script probes the
   public endpoints without a key, reports whether ROBOFLOW_API_KEY is set
   (it never prints the key), and with --hosted and a key tries one image with
   the official inference-sdk client (pip install inference-sdk).
2. Roboflow RF-DETR, their open-source COCO detector. With --local it runs
   RF-DETR-Nano on CPU with the public weights from repo.roboflow.com (no
   account or key) and prints the boxes plus the guard rule decision.

Examples:
  python deploy/roboflow_check.py
  python deploy/roboflow_check.py --probe-out results/roboflow_check.json --log logs/roboflow_check.txt
  python deploy/roboflow_check.py --local --frame dataset_guard_eval/images/guard_heldout_051.jpg
  python deploy/roboflow_check.py --hosted --hosted-model coco/3

Exit code: 0 = all requested checks ran; 2 = a requested check could not run
(no ROBOFLOW_API_KEY for --hosted, rfdetr missing for --local, bad frame).
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import sys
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
    "universe": "https://universe.roboflow.com/",
}
WEIGHTS_URL = "https://repo.roboflow.com/rfdetr/nano_coco/checkpoint_best_regular.pth"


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
    # A 401 on the model endpoint without a key shows that hosted inference is
    # key-gated (the request never carries a key).
    out["hosted_needs_api_key"] = out["detect_no_key"].get("http") == 401
    return out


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


def hosted_infer(frame_path, zone, args):
    key = os.environ.get("ROBOFLOW_API_KEY")
    if not key:
        return {"ran": False, "status": "needs_api_key",
                "hint": "Make a free Roboflow account, copy the API key, save it as project secret "
                        "ROBOFLOW_API_KEY, then run this again."}
    try:
        from inference_sdk import InferenceHTTPClient
    except Exception as exc:
        return {"ran": False, "status": "missing_package",
                "error": f"{type(exc).__name__}: {exc}", "hint": "pip install inference-sdk"}
    try:
        client = InferenceHTTPClient(api_url=args.api_url, api_key=key)
        result = client.infer(str(frame_path), model_id=args.hosted_model)
        preds = result.get("predictions", []) if isinstance(result, dict) else []
        boxes = []
        for p in preds:
            name = str(p.get("class", "")).lower()
            if name not in ("person", "chair"):
                continue
            x, y, w, h = float(p["x"]), float(p["y"]), float(p["width"]), float(p["height"])
            boxes.append({"label": name, "score": round(float(p.get("confidence", 0.0)), 3),
                          "box": [round(x - w / 2, 1), round(y - h / 2, 1), round(x + w / 2, 1), round(y + h / 2, 1)]})
        persons = [b for b in boxes if b["label"] == "person"]
        chairs = [b for b in boxes if b["label"] == "chair"]
        dec = rc.guard_decision(persons, zone, chairs, min_score=0.0, use_chairs=True)
        return {"ran": True, "status": "ok", "model_id": args.hosted_model, "api_url": args.api_url,
                "boxes": boxes, "decision": dec}
    except Exception as exc:
        return {"ran": False, "status": "error", "error": f"{type(exc).__name__}: {exc}"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--local", action="store_true", help="run Roboflow RF-DETR locally on the frame")
    ap.add_argument("--hosted", action="store_true", help="try Roboflow hosted inference (needs ROBOFLOW_API_KEY)")
    ap.add_argument("--frame", default=None, help="image for --local/--hosted (default: first guard held-out frame)")
    ap.add_argument("--zone", default=None, help="guard zone x1,y1,x2,y2 (default: row zone or 0.30,0.22,0.70,0.78)")
    ap.add_argument("--variant", choices=["nano", "small", "base"], default="nano")
    ap.add_argument("--weights", default=None, help="local RF-DETR weights file")
    ap.add_argument("--threshold", type=float, default=rc.DEFAULT_THRESHOLD)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--hosted-model", default="coco/3", help="hosted Roboflow model id (workspace/project/version or alias)")
    ap.add_argument("--api-url", default="https://serverless.roboflow.com")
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
    say("1) Roboflow cloud (hosted inference API)")
    cloud = cloud_probe()
    for name in API_PROBES:
        p = cloud[name]
        say(f"  {name:14s} {API_PROBES[name]} -> HTTP {p.get('http')}" + (f" ({p['error']})" if p.get("error") else ""))
    say(f"  ROBOFLOW_API_KEY set: {cloud['key_present']}")
    say(f"  hosted inference without a key is refused (HTTP 401): {cloud['hosted_needs_api_key']}")
    say(f"  weights host probe: {WEIGHTS_URL} -> HTTP {head_status(WEIGHTS_URL).get('http')}")
    say("  verdict: the Roboflow cloud API works only with a free account API key; none is stored in this workspace."
        if not cloud["key_present"] else
        "  verdict: ROBOFLOW_API_KEY is set; --hosted can call the hosted API.")
    hosted = {"ran": False, "status": "not_requested"}
    if args.hosted:
        hosted = hosted_infer(frame_path, zone, args)
        say(f"  hosted inference: {hosted.get('status')}" + (f" ({hosted.get('error')})" if hosted.get("error") else ""))
        if hosted.get("ran"):
            say(f"    boxes: {hosted['boxes']}")
            say(f"    rule decision: {hosted['decision']['pred']}")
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
    say("Summary: Roboflow cloud API = needs API key; Roboflow RF-DETR local = "
        + ("works" if local.get("ran") else ("not run" if args.local is False else "FAILED")) + ".")

    if args.log:
        p = Path(args.log)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if args.probe_out:
        payload = {
            "date": _dt.date.today().isoformat(),
            "cloud": cloud,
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
