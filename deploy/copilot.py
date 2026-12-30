#!/usr/bin/env python3
"""Live ground-copilot window for the RobotOps VLM.

This is a GROUND OBSERVER. It reads frames from a webcam, a video file or a
folder of images, draws the cyan guard zone, asks the model for one decision
and shows the suggestion in a window. The Holy Stone HS110D has no computer
link: the human pilot keeps full control of the drone at all times.

Examples:
  python deploy/copilot.py --camera 0 --mode guard
  python deploy/copilot.py --video test.mp4 --mode guard --every 2
  python deploy/copilot.py --dir some_frames --no-window --log deploy_out/copilot_log.jsonl
  python deploy/copilot.py --dir dataset_guard_eval/images --limit 2 --tiny --no-window
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import robotops_vlm as rv  # noqa: E402

WINDOW = "RobotOps ground copilot (suggestion only)"
IMAGE_EXT = (".jpg", ".jpeg", ".png", ".bmp")
BANNER_BGR = {
    "HOVER": (70, 150, 70),
    "FORWARD": (0, 170, 230),
    "BACKWARD": (0, 110, 230),
    "LEFT": (190, 130, 30),
    "RIGHT": (190, 130, 30),
    "LAND": (40, 40, 200),
}


def iter_frames(args):
    """Yield (frame_id, PIL RGB image) for the chosen source."""
    from PIL import Image

    if args.dir:
        d = Path(args.dir)
        files = sorted(p for p in d.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXT)
        if not files:
            raise SystemExit(f"no images found in {d}")
        for p in files:
            yield p.name, Image.open(p).convert("RGB")
        return

    import cv2

    is_camera = args.video is None
    cap = cv2.VideoCapture(args.camera if is_camera else args.video)
    if not cap.isOpened():
        raise SystemExit(f"could not open video source: {'camera ' + str(args.camera) if is_camera else args.video}")
    if is_camera:
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
    idx = 0
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            idx += 1
            yield str(idx), Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()


def build_ui(prep, dec, mode: str, secs: float):
    import cv2
    import numpy as np

    top, foot = 84, 56
    canvas = np.full((top + 480 + foot, 640, 3), 24, dtype=np.uint8)
    canvas[:top] = BANNER_BGR.get(dec["action"], (70, 70, 70))
    img = cv2.cvtColor(np.array(prep), cv2.COLOR_RGB2BGR)
    canvas[top:top + 480] = cv2.resize(img, (640, 480), interpolation=cv2.INTER_NEAREST)
    cv2.putText(canvas, f"SUGGESTION: {dec['action']}", (14, 56), cv2.FONT_HERSHEY_SIMPLEX,
                1.3, (255, 255, 255), 3, cv2.LINE_AA)
    reason = dec["reason"][:64]
    cv2.putText(canvas, reason, (10, top + 468), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(canvas, reason, (10, top + 468), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    state = "valid" if dec["valid"] else "INVALID -> HOVER fallback"
    line = (f"{mode.upper()} | target_visible={dec['target_visible']} | "
            f"obstacle_ahead={dec['obstacle_ahead']} | {secs:.2f} s/frame | {state}")
    cv2.putText(canvas, line, (10, top + 480 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (230, 230, 230), 1, cv2.LINE_AA)
    cv2.putText(canvas, "Human pilot keeps full control (HS110D has no computer link). q = quit",
                (10, top + 480 + 44), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 200, 255), 1, cv2.LINE_AA)
    return canvas


def main() -> None:
    ap = argparse.ArgumentParser(description="Live ground-copilot suggestion window.")
    ap.add_argument("--camera", type=int, default=None, help="webcam index, usually 0 (default source)")
    ap.add_argument("--video", default=None, help="video file")
    ap.add_argument("--dir", default=None, help="folder of images")
    ap.add_argument("--mode", choices=["guard", "inspect"], default="guard")
    ap.add_argument("--controller", choices=["vlm", "rule"], default="vlm",
                    help="decision source: vlm (Qwen2.5-VL, default) or rule (RF-DETR boxes + geometry rule)")
    ap.add_argument("--detector-variant", choices=["nano", "small", "base"], default="nano",
                    help="RF-DETR size when --controller rule")
    ap.add_argument("--det-threshold", type=float, default=0.25,
                    help="detector score floor when --controller rule")
    ap.add_argument("--zone", default=",".join(str(v) for v in rv.DEFAULT_ZONE),
                    help="guard zone x1,y1,x2,y2 in 0..1 (default 0.30,0.22,0.70,0.78)")
    ap.add_argument("--every", type=float, default=0.0,
                    help="seconds between decisions (0 = as fast as the model allows)")
    ap.add_argument("--limit", type=int, default=0, help="stop after N frames (0 = no limit)")
    ap.add_argument("--no-window", action="store_true", help="print decisions only (no GUI)")
    ap.add_argument("--log", default=None, help="append decisions as JSON lines to this file")
    ap.add_argument("--model", default=rv.BASE_MODEL)
    ap.add_argument("--adapter", default=str(rv.ADAPTER_DIR))
    ap.add_argument("--no-adapter", action="store_true")
    ap.add_argument("--tiny", action="store_true", help="tiny random model smoke test")
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--dtype", choices=["auto", "bfloat16", "float32"], default="auto")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=96)
    args = ap.parse_args()

    try:
        zone = rv.parse_zone(args.zone)
    except ValueError as exc:
        ap.error(str(exc))

    print("GROUND COPILOT: suggestions only. The HS110D is flown by its own remote; "
          "this tool cannot command it.", flush=True)

    model = processor = info = None
    detector = None
    if args.controller == "vlm":
        model_id = rv.TINY_MODEL if args.tiny else args.model
        adapter = None if (args.tiny or args.no_adapter) else args.adapter
        print(f"Loading {model_id}{' + adapter ' + str(adapter) if adapter else ''} ...", flush=True)
        t0 = time.time()
        model, processor, info = rv.load_model(model_id, adapter, device=args.device, dtype=args.dtype,
                                               threads=args.threads)
        print(f"Loaded in {time.time() - t0:.1f} s | device={info['device']} dtype={info['dtype']} "
              f"quant={info['quantization']} | mode={args.mode} | zone={zone}", flush=True)
    else:
        sys.path.insert(0, str(rv.REPO_ROOT / "sim"))
        try:
            import rule_controller as rc
        except Exception as exc:
            raise SystemExit(f"could not import sim/rule_controller.py: {exc}")
        try:
            import torch
            from rfdetr import RFDETRBase, RFDETRNano, RFDETRSmall
        except Exception as exc:
            raise SystemExit(f"--controller rule needs rfdetr + torch: {exc}")
        if args.threads:
            torch.set_num_threads(int(args.threads))
        cls = {"nano": RFDETRNano, "small": RFDETRSmall, "base": RFDETRBase}[args.detector_variant]
        t0 = time.time()
        detector = cls()
        print(f"Loaded RF-DETR-{args.detector_variant} in {time.time() - t0:.1f} s | "
              f"mode={args.mode} | zone={zone} | det_threshold={args.det_threshold}", flush=True)

    if args.video is None and args.dir is None and args.camera is None:
        args.camera = 0

    log_fh = None
    if args.log:
        lp = Path(args.log)
        lp.parent.mkdir(parents=True, exist_ok=True)
        log_fh = open(lp, "a", encoding="utf-8")

    cv2 = None
    if not args.no_window:
        import cv2  # noqa: F401

    times, count = [], 0
    try:
        for frame_id, img in iter_frames(args):
            if args.limit and count >= args.limit:
                break
            t0 = time.time()
            prep = rv.prepare_frame(img, args.mode, zone)
            if args.controller == "vlm":
                raw = rv.generate_raw(model, processor, prep, mode=args.mode, max_new_tokens=args.max_new_tokens)
                secs = time.time() - t0
                obj, err, dec = rv.decide_from_raw(raw, args.mode)
            else:
                import torch
                d = detector.predict(prep, threshold=args.det_threshold)
                names = d.data.get("class_name")
                names = names.tolist() if names is not None else [""] * len(d)
                persons = []
                chairs = []
                for box, name, score in zip(d.xyxy.tolist(), names, d.confidence.tolist()):
                    entry = {"label": name, "score": float(score), "box": [float(v) for v in box]}
                    if name == "person":
                        persons.append(entry)
                    elif name == "chair":
                        chairs.append(entry)
                if args.mode == "guard":
                    res = rc.guard_decision(persons, zone, chairs, pick="zone_center",
                                            min_score=0.4, use_chairs=True)
                else:
                    res = rc.inspect_decision(prep, chairs, use_chairs=True)
                secs = time.time() - t0
                raw = json.dumps(res["pred"])
                obj = res["pred"]
                err = None
                dec = {**res["pred"], "valid": True, "overridden": res["overridden"]}
            times.append(secs)
            count += 1
            print(f"[{count}] {frame_id} | {dec['action']} | target_visible={dec['target_visible']} "
                  f"obstacle_ahead={dec['obstacle_ahead']} | {secs:.2f}s | {dec['reason']}", flush=True)
            if dec["overridden"]:
                print("    safety override: " + "; ".join(dec["overridden"]), flush=True)
            if log_fh:
                log_fh.write(json.dumps({
                    "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "frame": frame_id,
                    "seconds": round(secs, 3), "raw": raw, "decision": dec, "mode": args.mode,
                }) + "\n")
                log_fh.flush()
            if not args.no_window:
                cv2.imshow(WINDOW, build_ui(prep, dec, args.mode, secs))
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                try:
                    if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                        break
                except Exception:
                    pass
            if args.every and secs < args.every:
                time.sleep(args.every - secs)
    except KeyboardInterrupt:
        print("\nStopped by user.", flush=True)
    finally:
        if log_fh:
            log_fh.close()
        if not args.no_window:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass

    if times:
        print(f"Done: {count} frame(s) | median {statistics.median(times):.2f} s/frame | "
              f"mean {statistics.fmean(times):.2f} s/frame", flush=True)
    else:
        print("No frames were processed.", flush=True)


if __name__ == "__main__":
    main()
