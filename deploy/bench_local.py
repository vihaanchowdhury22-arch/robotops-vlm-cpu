#!/usr/bin/env python3
"""Measure the RobotOps VLM on this computer: load time, seconds per frame, RAM.

Runs the first N rows of the fixed held-out set exactly as they were built
(image + prompt), so you see both speed and accuracy on this machine.

Usage:
  python deploy/bench_local.py --limit 3
  python deploy/bench_local.py --limit 12 --out deploy_out/bench_local.json
  python deploy/bench_local.py --limit 2 --tiny        # smoke test, tiny random model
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


def machine_warning(tiny: bool, device: str) -> str | None:
    """Return a warning when this computer almost certainly cannot hold the 3B model."""
    if tiny:
        return None
    from doctor import total_ram_gb, torch_info

    ti = torch_info()
    gpu = bool(ti.get("cuda")) or device == "cuda"
    fast_bf16 = bool(ti.get("fast_bf16"))
    ram = total_ram_gb()
    if gpu or ram is None:
        return None
    if fast_bf16 and ram >= 8:
        return None
    if ram >= 12:
        return None
    return (f"This machine has {ram} GB RAM, no CUDA GPU and no fast bfloat16 CPU. "
            "The 3B model needs 12-14 GB RAM in float32. Expect it to fail or swap. "
            "Use --force to try anyway, or --tiny for a pipeline smoke test.")


def main() -> None:
    ap = argparse.ArgumentParser(description="Speed and accuracy check on this computer.")
    ap.add_argument("--data", default=str(rv.EVAL_DATA))
    ap.add_argument("--limit", type=int, default=3, help="number of frames (0 = all 88)")
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--model", default=rv.BASE_MODEL)
    ap.add_argument("--adapter", default=str(rv.ADAPTER_DIR))
    ap.add_argument("--no-adapter", action="store_true")
    ap.add_argument("--tiny", action="store_true", help="tiny random model smoke test")
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--dtype", choices=["auto", "bfloat16", "float32"], default="auto")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--out", default=str(rv.OUT_DIR / "bench_local.json"))
    ap.add_argument("--force", action="store_true", help="run even when RAM looks too small")
    args = ap.parse_args()

    warn = machine_warning(args.tiny, args.device)
    if warn and not args.force:
        print("STOP:", warn)
        sys.exit(2)

    model_id = rv.TINY_MODEL if args.tiny else args.model
    adapter = None if (args.tiny or args.no_adapter) else args.adapter

    print(f"Loading {model_id}{' + adapter ' + str(adapter) if adapter else ''} ...", flush=True)
    t0 = time.time()
    try:
        model, processor, info = rv.load_model(model_id, adapter, device=args.device, dtype=args.dtype,
                                               threads=args.threads)
    except (MemoryError, OSError) as exc:
        print(f"FAILED to load the model: {type(exc).__name__}: {exc}")
        print("This computer does not have enough memory for the 3B model.")
        sys.exit(3)
    load_s = time.time() - t0
    rss_after_load = rv.peak_rss_gb()
    print(f"Loaded in {load_s:.1f} s | device={info['device']} dtype={info['dtype']} "
          f"quant={info['quantization']} threads={info['threads']} | peak memory {rss_after_load} GB",
          flush=True)

    rows = rv.load_jsonl(args.data)
    root = Path(args.data).resolve().parent
    rows = rows[args.skip:]
    if args.limit:
        rows = rows[: args.limit]
    if not rows:
        raise SystemExit("no rows selected")

    def run_row(row):
        true_obj = rv.true_answer(row)
        image = rv.load_row_image(row, root)
        msgs = rv.messages_before_answer(row)
        t0 = time.time()
        raw = rv.generate_raw(model, processor, image, messages=msgs, max_new_tokens=args.max_new_tokens)
        secs = time.time() - t0
        obj, err = rv.parse_answer(raw)
        scored = rv.score_against_label({**true_obj, "class": row.get("class")}, obj)
        return secs, raw, obj, err, scored

    print("Warm-up frame (not timed) ...", flush=True)
    try:
        warm_s = run_row(rows[0])[0]
    except MemoryError as exc:
        print(f"FAILED during inference: {type(exc).__name__}: {exc}")
        sys.exit(3)
    print(f"Warm-up done in {warm_s:.2f} s", flush=True)

    seconds, results = [], []
    for i, row in enumerate(rows, 1):
        try:
            secs, raw, obj, err, scored = run_row(row)
        except MemoryError as exc:
            print(f"FAILED during inference: {type(exc).__name__}: {exc}")
            sys.exit(3)
        seconds.append(secs)
        results.append(scored)
        act = obj.get("action") if isinstance(obj, dict) else None
        print(f"[{i}/{len(rows)}] {row.get('class'):<20} pred={str(act):<9} "
              f"action_ok={scored['action_ok']} unsafe={scored['unsafe']} | {secs:.2f} s", flush=True)

    n = len(results)
    med = statistics.median(seconds)
    mean = statistics.fmean(seconds)
    peak = rv.peak_rss_gb()
    action_acc = round(sum(r["action_ok"] for r in results) / n, 4)
    obstacle_acc = round(sum(r["obstacle_ok"] for r in results) / n, 4)
    target_acc = round(sum(r["target_ok"] for r in results) / n, 4)
    unsafe_n = sum(r["unsafe"] for r in results)
    format_rate = round(sum(r["format_ok"] for r in results) / n, 4)
    if args.tiny:
        verdict = "TINY_SMOKE_TEST (random tiny model; timing is not the 3B model)"
    elif med <= 1.0:
        verdict = "REALTIME (<= 1 s per frame)"
    elif med <= 3.0:
        verdict = "COPILOT_OK (1-3 s per frame; slow suggestion only)"
    else:
        verdict = "TOO_SLOW (> 3 s per frame; not usable for live suggestions on this machine)"

    summary = {
        "model": model_id, "adapter": adapter, "tiny": args.tiny, "device": info["device"],
        "dtype": info["dtype"], "quantization": info["quantization"], "threads": info["threads"],
        "n": n, "load_seconds": round(load_s, 2), "warmup_seconds": round(warm_s, 2),
        "seconds_per_frame": [round(s, 3) for s in seconds],
        "median_seconds": round(med, 3), "mean_seconds": round(mean, 3),
        "frames_per_second": round(1.0 / med, 3) if med > 0 else None,
        "peak_rss_gb": peak, "action_accuracy": action_acc, "obstacle_accuracy": obstacle_acc,
        "target_accuracy": target_acc, "unsafe_actions": unsafe_n, "format_ok_rate": format_rate,
        "verdict": verdict,
        "note": "Small sample of held-out rows; accuracy is a spot check, not the full evaluation.",
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=1), encoding="utf-8")

    print("")
    print(f"frames            : {n}")
    print(f"load time         : {load_s:.1f} s")
    print(f"seconds per frame : median {med:.2f} s | mean {mean:.2f} s | {summary['frames_per_second']} frames/s")
    print(f"peak memory       : {peak} GB")
    print(f"spot check        : action {action_acc} | obstacle {obstacle_acc} | target {target_acc} | unsafe {unsafe_n} | format {format_rate}")
    print(f"VERDICT           : {verdict}")
    print(f"saved             : {out}")


if __name__ == "__main__":
    main()
