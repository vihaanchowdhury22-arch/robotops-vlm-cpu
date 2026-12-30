#!/usr/bin/env python3
"""Export local RF-DETR person/chair boxes for sim/eval_external.py --detector boxes.

Runs the local RF-DETR path (same as deploy/roboflow_check.py --local:
RF-DETR-Nano by default, public weights from repo.roboflow.com, CPU) on every
frame of a rows.jsonl dataset and writes one JSON object:

  {"meta": {tool, detector, weights, score_floor, threads, frames, person_boxes,
            chair_boxes, total_ms, median_ms, max_ms, rfdetr_version, torch_version},
   "by_id": {row_id: [{"label": "person"|"chair", "score": s, "box": [x1, y1, x2, y2]}]}}

sim/eval_external.py --detector boxes accepts this wrapper (it records meta in
the result) or a bare {row_id: [...]} map.

Boxes are in 320x240 pixels. Scores are kept down to --score-floor (default
0.25, the same floor as the hosted eval), and sim/eval_external.py then
applies its own --threshold (default 0.4). Other classes and boxes below the
floor are dropped.

Needs the same packages as deploy/roboflow_check.py --local:
  pip install rfdetr  (plus CPU torch from the deploy setup script)

Usage:
  python sim/export_local_boxes.py --data dataset_hs110d/rows.jsonl \\
      --out dataset_hs110d/boxes_nano.json --variant nano --score-floor 0.25
"""
from __future__ import annotations

import argparse
import json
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
DEFAULT_SCORE_FLOOR = 0.25
KEEP_LABELS = ("person", "chair")
DEFAULT_DATA = ROOT / "dataset_external_eval" / "rows.jsonl"


def _rel(path) -> str:
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def _pkg_version(name: str) -> str:
    try:
        from importlib.metadata import version
        return version(name)
    except Exception:
        return "unknown"


def load_rows(data_path: Path) -> list[dict]:
    rows = rv.load_jsonl(data_path)
    if not rows:
        raise SystemExit(f"no rows in {data_path}")
    ids = [r["id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise SystemExit(f"duplicate row ids in {data_path}")
    for r in rows:
        if not isinstance(r, dict) or "id" not in r or "image" not in r:
            raise SystemExit(f"row without id/image in {data_path}: {r}")
    return rows


def clean_boxes(boxes, score_floor: float) -> list[dict]:
    """Keep person/chair boxes at or above score_floor; round like the local path."""
    out = []
    for b in boxes or []:
        label = b.get("label")
        if label not in KEEP_LABELS:
            continue
        score = float(b.get("score", 0.0))
        if score < score_floor:
            continue
        box = [round(float(v), 1) for v in b["box"]]
        if len(box) != 4:
            raise ValueError(f"box needs four numbers: {b}")
        out.append({"label": label, "score": round(score, 3), "box": box})
    return out


def export_boxes(rows, frames_dir, predict, score_floor=DEFAULT_SCORE_FLOOR, limit=0):
    """Run predict(frame_path) on each row -> (boxes_by_id, stats).

    predict returns a list of {"label", "score", "box"} dicts (detector output
    at the score floor). Only person/chair boxes at or above score_floor are
    kept, so the JSON works with sim/eval_external.py --detector boxes.
    """
    frames_dir = Path(frames_dir)
    if limit and limit > 0:
        rows = rows[:limit]
    by_id, times = {}, []
    n_person = n_chair = 0
    for r in rows:
        frame = frames_dir / r["image"]
        if not frame.exists():
            raise SystemExit(f"missing frame for {r['id']}: {frame}")
        t0 = time.monotonic()
        boxes = clean_boxes(predict(frame), score_floor)
        times.append((time.monotonic() - t0) * 1000.0)
        by_id[r["id"]] = boxes
        n_person += sum(1 for b in boxes if b["label"] == "person")
        n_chair += sum(1 for b in boxes if b["label"] == "chair")
    stats = {
        "frames": len(rows),
        "boxes": n_person + n_chair,
        "person_boxes": n_person,
        "chair_boxes": n_chair,
        "total_ms": round(sum(times), 1),
        "median_ms": round(statistics.median(times), 1) if times else None,
        "max_ms": round(max(times), 1) if times else None,
    }
    return by_id, stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default=str(DEFAULT_DATA), help="rows.jsonl for the frames to score")
    ap.add_argument("--out", required=True, help="boxes JSON for sim/eval_external.py --detector boxes")
    ap.add_argument("--variant", choices=["nano", "small", "base"], default="nano")
    ap.add_argument("--weights", default=None, help="local RF-DETR weights file (default: public weights)")
    ap.add_argument("--score-floor", type=float, default=DEFAULT_SCORE_FLOOR,
                    help="drop boxes below this score (default 0.25; eval filters at 0.4)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0,
                    help="only the first N rows (smoke test only; eval needs every row id; 0 = all)")
    ap.add_argument("--log", default=None, help="also write the summary text here")
    args = ap.parse_args()
    if not (0.0 <= args.score_floor <= 1.0):
        ap.error("--score-floor must be in 0..1")
    data_path = Path(args.data).resolve()
    try:
        rows = load_rows(data_path)
    except SystemExit:
        raise
    except Exception as exc:
        raise SystemExit(f"could not read --data {data_path}: {type(exc).__name__}: {exc}")
    frames_dir = data_path.parent

    sys.path.insert(0, str(ROOT / "deploy"))
    try:
        import roboflow_check as rf
        model = rf.load_local_rfdetr(args.variant, args.weights, args.threads)
    except Exception as exc:
        print(f"local RF-DETR did not run: {type(exc).__name__}: {exc}\n"
              "hint: pip install rfdetr  (public weights, no Roboflow account)", file=sys.stderr)
        sys.exit(2)

    lines = []

    def say(msg=""):
        print(msg, flush=True)
        lines.append(msg)

    say(f"Local RF-DETR boxes for {_rel(data_path)}")
    say(f"detector: rfdetr-{args.variant} | weights: "
        f"{Path(args.weights).name if args.weights else 'default rfdetr weights (repo.roboflow.com)'} | "
        f"score floor: {args.score_floor} | threads: {args.threads}")

    def predict(frame):
        return rf.local_rfdetr_boxes(model, frame, args.score_floor)

    try:
        by_id, stats = export_boxes(rows, frames_dir, predict, args.score_floor, args.limit)
    except SystemExit as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(2)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "tool": "sim/export_local_boxes.py",
        "detector": f"rfdetr-{args.variant}",
        "weights": Path(args.weights).name if args.weights else "default rfdetr weights (repo.roboflow.com)",
        "score_floor": args.score_floor,
        "threads": args.threads,
        "frames": stats["frames"],
        "person_boxes": stats["person_boxes"],
        "chair_boxes": stats["chair_boxes"],
        "total_ms": stats["total_ms"],
        "median_ms": stats["median_ms"],
        "max_ms": stats["max_ms"],
        "rfdetr_version": _pkg_version("rfdetr"),
        "torch_version": _pkg_version("torch"),
    }
    out.write_text(json.dumps({"meta": meta, "by_id": by_id}, indent=1) + "\n", encoding="utf-8")
    say(f"frames: {stats['frames']} | person boxes: {stats['person_boxes']} | chair boxes: {stats['chair_boxes']} | "
        f"total boxes: {stats['boxes']}")
    say(f"packages: rfdetr {meta['rfdetr_version']} | torch {meta['torch_version']}")
    say(f"time: {stats['total_ms'] / 1000.0:.1f} s total, median {stats['median_ms']} ms/frame, "
        f"max {stats['max_ms']} ms/frame (per-frame predict time incl. image load and preprocess, not model load)")
    say(f"wrote {_rel(out)} ({out.stat().st_size} bytes; meta + by_id)")
    if stats["frames"] < len(rows):
        say(f"NOTE: --limit kept {stats['frames']} of {len(rows)} rows; eval_external refuses a boxes file "
            f"that is missing row ids")
    say("next: python sim/eval_external.py --data <rows.jsonl> --labels <hand_labels.json> "
        "--detector boxes --boxes <boxes.json>")
    if args.log:
        p = Path(args.log)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
