#!/usr/bin/env python3
"""Build drone-vlm-test/ (the 12-frame fixed benchmark) from the held-out set.

The 12 frames are copies of 12 frames of dataset_guard_eval: the 1st, 3rd and
6th (last) frame of each old red-box class, in a fixed interleaved order.
They are NOT new drone footage. The repo still needs real HS110D frames; when
those exist, replace frames/, labels.json and sources.json and keep the same
12-frame pass rule.

The build is deterministic: deploy/selftest.py rebuilds it in a temp folder and
checks that labels.json, sources.json and any committed frames match.

Usage:
  python deploy/make_benchmark.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import robotops_vlm as rv  # noqa: E402

CLASSES = ["chair_blocked", "clear_forward", "empty_room", "target_close"]
PICK = [0, 2, 5]  # 1st, 3rd and 6th frame of each class in dataset order


def build(out: Path) -> dict:
    """Write frames/bench_01..12.png, labels.json and sources.json into out."""
    out = Path(out)
    frames_dir = out / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    for old in frames_dir.glob("bench_*.png"):
        old.unlink()

    rows = rv.load_jsonl(rv.EVAL_DATA)
    root = rv.EVAL_DATA.parent
    per_class = []
    for cls in CLASSES:
        items = [(i, r) for i, r in enumerate(rows) if r.get("task") != "guard" and r.get("class") == cls]
        if len(items) < max(PICK) + 1:
            raise SystemExit(f"{cls}: only {len(items)} held-out frames; need {max(PICK) + 1}")
        per_class.append([items[k] for k in PICK])

    picks = []
    for pos in range(len(PICK)):
        for ci in range(len(CLASSES)):
            picks.append(per_class[ci][pos])

    labels, sources = [], []
    for n, (idx, row) in enumerate(picks, 1):
        name = f"bench_{n:02d}.png"
        rv.load_row_image(row, root).save(frames_dir / name)
        true = rv.true_answer(row)
        labels.append({
            "image": name,
            "class": row["class"],
            "action": true["action"],
            "obstacle_ahead": true["obstacle_ahead"],
            "target_visible": true["target_visible"],
            "reason": true["reason"],
        })
        sources.append({
            "bench": name,
            "heldout_index": idx,
            "heldout_image": row["image"],
            "class": row["class"],
        })

    (out / "labels.json").write_text(json.dumps(labels, indent=1) + "\n", encoding="utf-8")
    (out / "sources.json").write_text(json.dumps(sources, indent=1) + "\n", encoding="utf-8")
    counts = {}
    for e in labels:
        counts[e["class"]] = counts.get(e["class"], 0) + 1
    return counts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(rv.BENCHMARK_DIR))
    args = ap.parse_args()
    counts = build(Path(args.out))
    print(f"Wrote 12 frames to {Path(args.out) / 'frames'}: {counts}")
    print("Reminder: these frames come from dataset_guard_eval, not from the HS110D.")


if __name__ == "__main__":
    main()
