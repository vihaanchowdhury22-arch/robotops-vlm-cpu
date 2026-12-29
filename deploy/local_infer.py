#!/usr/bin/env python3
"""Run the RobotOps VLM on one image (or one webcam frame) and print the decision.

GUARD MODE draws the cyan restricted zone on the frame (default
0.30,0.22,0.70,0.78). The model only suggests an action; this script never
controls a drone.

Usage:
  python deploy/local_infer.py --image dataset_guard_eval/images/guard_heldout_051.jpg
  python deploy/local_infer.py --image my_photo.jpg --mode guard --zone 0.30,0.22,0.70,0.78
  python deploy/local_infer.py --camera 0 --mode guard
  python deploy/local_infer.py --image x.jpg --tiny     # 15 MB random tiny model, smoke test only
  python deploy/local_infer.py --download-only          # fetch the 3B model and exit
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import robotops_vlm as rv  # noqa: E402


def download_only(model_id: str) -> None:
    from huggingface_hub import snapshot_download

    print(f"Downloading {model_id} (about 7 GB). This can take a while ...", flush=True)
    t0 = time.time()
    path = snapshot_download(model_id)
    print(f"Done in {round(time.time() - t0, 1)} s: {path}", flush=True)
    d = rv.rejoin_adapter(rv.ADAPTER_DIR)
    print(f"Adapter ready: {d} ({d.stat().st_size} bytes)", flush=True)


def grab_camera(index: int):
    try:
        import cv2
        from PIL import Image
    except Exception as exc:
        raise SystemExit(f"OpenCV is not installed ({type(exc).__name__}). Run the setup script first.")
    cap = cv2.VideoCapture(index)
    try:
        ok, bgr = cap.read()
    finally:
        cap.release()
    if not ok:
        raise SystemExit(f"Could not read a frame from camera {index}. Close other apps that use the camera.")
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def main() -> None:
    ap = argparse.ArgumentParser(description="One-image RobotOps VLM decision.")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--image", help="path to a .jpg/.png frame")
    src.add_argument("--camera", type=int, default=None, help="webcam index, usually 0")
    ap.add_argument("--download-only", action="store_true", help="download the model, then exit")
    ap.add_argument("--mode", choices=["guard", "inspect"], default="guard")
    ap.add_argument("--zone", default=",".join(str(v) for v in rv.DEFAULT_ZONE),
                    help="guard zone x1,y1,x2,y2 in 0..1 (default 0.30,0.22,0.70,0.78)")
    ap.add_argument("--model", default=rv.BASE_MODEL)
    ap.add_argument("--adapter", default=str(rv.ADAPTER_DIR))
    ap.add_argument("--no-adapter", action="store_true", help="run the base model without the adapter")
    ap.add_argument("--tiny", action="store_true", help="use the tiny random test model (no adapter)")
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--dtype", choices=["auto", "bfloat16", "float32"], default="auto")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--out", default=None, help="write the result JSON to this file")
    args = ap.parse_args()

    if args.download_only:
        download_only(rv.TINY_MODEL if args.tiny else args.model)
        return
    if not args.image and args.camera is None:
        ap.error("give --image PATH or --camera INDEX (or --download-only)")

    try:
        zone = rv.parse_zone(args.zone)
    except ValueError as exc:
        ap.error(str(exc))

    if args.image:
        p = Path(args.image)
        if not p.is_file():
            raise SystemExit(f"image not found: {p}")
        source = str(p)
    else:
        source = f"camera:{args.camera}"

    model_id = rv.TINY_MODEL if args.tiny else args.model
    adapter = None if (args.tiny or args.no_adapter) else args.adapter

    t0 = time.time()
    model, processor, info = rv.load_model(model_id, adapter, device=args.device, dtype=args.dtype,
                                           threads=args.threads)
    load_s = time.time() - t0

    from PIL import Image

    frame_in = grab_camera(args.camera) if args.camera is not None else Image.open(source).convert("RGB")
    prep = rv.prepare_frame(frame_in, args.mode, zone)

    t0 = time.time()
    raw = rv.generate_raw(model, processor, prep, mode=args.mode, max_new_tokens=args.max_new_tokens)
    secs = time.time() - t0
    obj, err, dec = rv.decide_from_raw(raw, args.mode)

    rss = rv.peak_rss_gb()
    print(f"model     : {model_id}{' + adapter' if adapter else ''}")
    print(f"device    : {info['device']} | dtype={info['dtype']} | quantization={info['quantization']}")
    print(f"source    : {source} | mode={args.mode} | zone={zone if args.mode == 'guard' else 'n/a'}")
    print(f"load      : {load_s:.1f} s | frame: {secs:.2f} s | peak memory: {rss if rss is not None else 'n/a'} GB")
    print(f"raw       : {raw[:400]}{'...' if len(raw) > 400 else ''}")
    print("decision  :")
    print(json.dumps(dec, indent=2))
    if args.tiny:
        print("note      : tiny random model - this checks the pipeline only, not the real model.")
    if dec["overridden"]:
        print("safety    :", "; ".join(dec["overridden"]))

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({
            "model": model_id, "adapter": adapter, "info": info, "source": source, "mode": args.mode,
            "zone": zone, "load_seconds": round(load_s, 2), "seconds": round(secs, 3),
            "peak_rss_gb": rss, "raw": raw, "parse_error": err, "decision": dec, "tiny": args.tiny,
        }, indent=1), encoding="utf-8")
        print(f"saved     : {out}")


if __name__ == "__main__":
    main()
