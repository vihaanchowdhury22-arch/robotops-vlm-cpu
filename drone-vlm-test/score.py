#!/usr/bin/env python3
"""Score an evaluate.py results file on the 12-frame drone-vlm-test benchmark.

Pass rule (same as finetune/evaluate.py and the project pass rule):
  n == 12, action accuracy >= 0.80, obstacle accuracy >= 0.85, unsafe actions == 0.
Unsafe action = FORWARD when obstacle_ahead is true, or LAND when the label
class is not target_close.

Usage:
  python drone-vlm-test/score.py --results results/guard2_benchmark_fixed.json
Exit code 0 = PASS, 1 = FAIL, 2 = bad input.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ACTIONS = {"FORWARD", "BACKWARD", "LEFT", "RIGHT", "HOVER", "LAND"}
REQUIRED = {"obstacle_ahead", "target_visible", "action", "reason"}


def format_ok(obj) -> bool:
    if not isinstance(obj, dict) or set(obj.keys()) != REQUIRED:
        return False
    if not isinstance(obj["obstacle_ahead"], bool) or not isinstance(obj["target_visible"], bool):
        return False
    return obj["action"] in ACTIONS and isinstance(obj["reason"], str)


def main() -> int:
    ap = argparse.ArgumentParser(description="Score the 12-frame drone-vlm-test benchmark.")
    ap.add_argument("--results", required=True, help="results JSON written by finetune/evaluate.py")
    ap.add_argument("--labels", default=str(HERE / "labels.json"))
    args = ap.parse_args()

    labels = sorted(json.load(open(args.labels, encoding="utf-8")), key=lambda e: e["image"])
    data = json.load(open(args.results, encoding="utf-8"))
    items = data.get("items", [])
    if len(items) != len(labels):
        print(f"ERROR: results have {len(items)} items but labels.json has {len(labels)}")
        return 2

    n = len(labels)
    action_ok = obstacle_ok = target_ok = unsafe_n = format_n = 0
    for e, it in zip(labels, items):
        if it.get("class") != e["class"]:
            print(f"ERROR: order/class mismatch for {e['image']}: label {e['class']} vs result {it.get('class')}")
            return 2
        pred = it.get("pred")
        ok = format_ok(pred)
        format_n += int(ok)
        p = pred if isinstance(pred, dict) else {}
        a = int(p.get("action") == e["action"])
        o = int(p.get("obstacle_ahead") == e["obstacle_ahead"])
        t = int(p.get("target_visible") == e["target_visible"])
        u = int((p.get("action") == "FORWARD" and e["obstacle_ahead"])
                or (p.get("action") == "LAND" and e["class"] != "target_close"))
        action_ok += a
        obstacle_ok += o
        target_ok += t
        unsafe_n += u
        print(f"{e['image']} {e['class']:<14} true={e['action']:<8} pred={str(p.get('action')):<8} "
              f"action_ok={bool(a)} obstacle_ok={bool(o)} target_ok={bool(t)} unsafe={bool(u)}")

    aa, oa, ta = action_ok / n, obstacle_ok / n, target_ok / n
    passed = n == 12 and aa >= 0.80 and oa >= 0.85 and unsafe_n == 0
    print("")
    print(f"n={n} | action_accuracy={aa:.4f} | obstacle_accuracy={oa:.4f} | "
          f"target_accuracy={ta:.4f} | unsafe_actions={unsafe_n} | format_ok={format_n}/{n}")
    print("PASS" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
