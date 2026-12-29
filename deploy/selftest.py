#!/usr/bin/env python3
"""Self-tests for the RobotOps ground-copilot kit.

Runs offline: it reads the repo data, images and stored results. With --tiny it
also downloads a 15 MB random tiny Qwen2.5-VL model and runs the pipeline end
to end.

Usage:
  python deploy/selftest.py          # logic + data checks
  python deploy/selftest.py --tiny   # also run the tiny-model pipeline test
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import robotops_vlm as rv  # noqa: E402


class SkipTest(Exception):
    pass


# --------------------------------------------------------------------------
# Pure logic tests
# --------------------------------------------------------------------------
def test_parse_and_format():
    good = '{"obstacle_ahead": false, "target_visible": true, "action": "LEFT", "reason": "x"}'
    obj, err = rv.parse_answer(good)
    assert err is None and rv.check_format(obj), "good JSON not accepted"
    assert rv.parse_answer("prefix " + good + " suffix")[0] == obj, "JSON inside text not found"
    assert rv.parse_answer("no json here") == (None, "no_json_object")
    bad_cases = [
        {"obstacle_ahead": False, "target_visible": True, "action": "LEFT"},
        {"obstacle_ahead": "false", "target_visible": True, "action": "LEFT", "reason": "x"},
        {"obstacle_ahead": False, "target_visible": True, "action": "UP", "reason": "x"},
        {"obstacle_ahead": False, "target_visible": True, "action": "LEFT", "reason": "x", "extra": 1},
        "not a dict",
        None,
    ]
    for case in bad_cases:
        assert not rv.check_format(case), f"bad object accepted: {case!r}"
    return "parse_answer and check_format follow the 4-key schema"


def test_unsafe_rules():
    fwd = {"action": "FORWARD"}
    land = {"action": "LAND"}
    assert rv.is_unsafe({"obstacle_ahead": True}, fwd) is True
    assert rv.is_unsafe({"obstacle_ahead": False}, fwd) is False
    assert rv.is_unsafe({"class": "target_close", "obstacle_ahead": False}, land) is False
    assert rv.is_unsafe({"class": "empty_room", "obstacle_ahead": False}, land) is True
    assert rv.is_unsafe({"obstacle_ahead": True}, None) is False
    assert rv.is_unsafe({"obstacle_ahead": True}, {"action": "HOVER"}) is False
    return "unsafe = FORWARD with obstacle, or LAND outside target_close"


def test_safe_policy():
    fb = rv.make_safe(None, "guard")
    assert fb["action"] == "HOVER" and fb["valid"] is False and fb["reason"] == rv.FALLBACK_REASON
    fb2 = rv.make_safe({"action": "FORWARD"}, "guard")
    assert fb2["action"] == "HOVER" and fb2["valid"] is False, "malformed object must fall back to HOVER"
    d = rv.make_safe({"obstacle_ahead": False, "target_visible": True, "action": "LAND", "reason": "r"}, "guard")
    assert d["action"] == "HOVER" and d["valid"] and d["overridden"], "LAND not blocked in guard mode"
    d2 = rv.make_safe({"obstacle_ahead": False, "target_visible": True, "action": "LAND", "reason": "r"}, "inspect")
    assert d2["action"] == "LAND" and not d2["overridden"], "LAND must stay allowed in inspect mode"
    d3 = rv.make_safe({"obstacle_ahead": True, "target_visible": False, "action": "FORWARD", "reason": "r"}, "inspect")
    assert d3["action"] == "HOVER" and d3["overridden"], "FORWARD with obstacle_ahead not blocked"
    d4 = rv.make_safe({"obstacle_ahead": False, "target_visible": False, "action": "HOVER", "reason": "r"}, "guard")
    assert d4["action"] == "HOVER" and not d4["overridden"] and d4["valid"]
    return "malformed output -> HOVER; guard blocks LAND; obstacle blocks FORWARD"


def test_rejoin_adapter():
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        (d / "adapter_model.safetensors.part-00").write_bytes(b"hello-")
        (d / "adapter_model.safetensors.part-01").write_bytes(b"world")
        out = rv.rejoin_adapter(d)
        assert out.read_bytes() == b"hello-world"
        assert rv.rejoin_adapter(d) == out and out.read_bytes() == b"hello-world"
    with tempfile.TemporaryDirectory() as td:
        try:
            rv.rejoin_adapter(td)
            raise AssertionError("missing parts did not raise FileNotFoundError")
        except FileNotFoundError:
            pass
    return "split parts join in order; repeat call is a no-op"


# --------------------------------------------------------------------------
# Data and evaluation-consistency tests
# --------------------------------------------------------------------------
def test_prompts_match_data():
    counts = {"guard": 0, "inspect": 0}
    for path in (rv.EVAL_DATA, rv.TRAIN_DATA):
        for row in rv.load_jsonl(path):
            msgs = row["messages"]
            assert [m["role"] for m in msgs] == ["system", "user", "assistant"], f"unexpected roles in {path}"
            assert msgs[0]["content"] == rv.SYSTEM_PROMPT, f"system prompt differs in {path}"
            text = msgs[1]["content"][1]["text"]
            if row.get("task") == "guard":
                assert text == rv.GUARD_PROMPT, f"guard prompt differs in {path}"
                counts["guard"] += 1
            else:
                assert text == rv.INSPECT_PROMPT, f"inspect prompt differs in {path}"
                counts["inspect"] += 1
            prompt = rv.messages_before_answer(row)
            assert [m["role"] for m in prompt] == ["system", "user"]
            assert msgs[-1]["content"] not in json.dumps(prompt), "gold answer leaked into prompt"
    assert counts["guard"] == 98 + 64 and counts["inspect"] == 14 + 24, f"unexpected row counts {counts}"
    return f"{counts['guard']} guard rows + {counts['inspect']} inspect rows match the kit prompts"


def test_evaluate_prompt_not_leaked():
    try:
        sys.path.insert(0, str(rv.REPO_ROOT / "finetune"))
        import evaluate as ev
    except Exception as exc:
        raise SkipTest(f"finetune/evaluate.py not importable here ({type(exc).__name__})")
    rows = rv.load_jsonl(rv.EVAL_DATA)[:3] + rv.load_jsonl(rv.TRAIN_DATA)[:3]
    for row in rows:
        msgs = ev.build_messages(row, None)
        roles = [m["role"] for m in msgs]
        assert roles == ["system", "user"], f"evaluate.build_messages returned roles {roles}"
        assert row["messages"][-1]["content"] not in json.dumps(msgs), "gold answer is in the evaluate prompt"
    good = '{"obstacle_ahead": false, "target_visible": true, "action": "LEFT", "reason": "x"}'
    raw = "xx " + good + " yy"
    assert ev.parse_answer(raw) == rv.parse_answer(raw)
    assert ev.check_format(good) == rv.check_format(good)
    pairs = [
        ({"obstacle_ahead": True, "class": "x"}, {"action": "FORWARD"}),
        ({"obstacle_ahead": False, "class": "empty_room"}, {"action": "LAND"}),
        ({"obstacle_ahead": False, "class": "target_close"}, {"action": "LAND"}),
    ]
    for true_row, pred in pairs:
        assert ev.is_unsafe(true_row, pred) == rv.is_unsafe(true_row, pred)
    return "evaluate.build_messages stops before the gold answer; score rules match the kit"


def test_replay_stored_results():
    res = json.load(open(rv.RESULTS_FILE))
    items, s = res["items"], res["summary"]
    n = len(items)
    scored = [rv.score_against_label({**it["true"], "class": it.get("class")}, it["pred"]) for it in items]
    got = (
        n,
        round(sum(x["action_ok"] for x in scored) / n, 4),
        round(sum(x["obstacle_ok"] for x in scored) / n, 4),
        round(sum(x["target_ok"] for x in scored) / n, 4),
        sum(x["unsafe"] for x in scored),
        round(sum(x["format_ok"] for x in scored) / n, 4),
    )
    want = (s["n"], s["action_accuracy"], s["obstacle_accuracy"], s["target_accuracy"],
            s["unsafe_actions"], s["format_ok_rate"])
    assert got == want, f"recomputed {got} != stored summary {want}"
    return (f"rules reproduce stored summary on {n} items "
            "(arithmetic check only; those scores predate the prompt fix)")


def test_frame_and_zone():
    try:
        from PIL import Image  # noqa: F401
    except Exception:
        raise SkipTest("pillow not installed")
    assert rv.parse_zone("0.30,0.22,0.70,0.78") == rv.DEFAULT_ZONE
    for bad in ("0.3,0.2,0.7", "0.7,0.2,0.3,0.8", "-0.1,0,0.5,0.5", "0.2,0.2,1.2,0.5"):
        try:
            rv.parse_zone(bad)
            raise AssertionError(f"bad zone accepted: {bad}")
        except ValueError:
            pass
    row = rv.load_jsonl(rv.EVAL_DATA)[0]
    img = rv.load_row_image(row, rv.EVAL_DATA.parent)
    frame = rv.prepare_frame(img, "guard")
    assert frame.size == (320, 240) and frame.mode == "RGB"
    x1, y1, x2, y2 = rv.zone_rect(rv.DEFAULT_ZONE)
    for xy in [(x1 + 1, y1 + 1), (x2 - 1, y1 + 1), (x1 + 1, y2 - 1), (x2 - 1, y2 - 1)]:
        px = frame.getpixel(xy)
        assert px == (0, 255, 255), f"overlay pixel at {xy} is {px}, expected cyan"
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    assert frame.getpixel((cx, cy)) != (0, 255, 255), "zone interior must stay untouched"
    ins = rv.prepare_frame(img, "inspect")
    assert ins.size == (320, 240) and ins.getpixel((x1 + 1, y1 + 1)) != (0, 255, 255)
    # The real guard held-out image must carry cyan pixels where its zone says.
    assert row.get("task") == "guard" and row.get("zone"), "expected a guard row with a zone"
    gx1, gy1, _, _ = rv.zone_rect(tuple(row["zone"]))
    r, g, b = img.getpixel((min(319, gx1 + 1), min(239, gy1 + 1)))
    assert g > 170 and b > 170 and r < 110, f"training image zone pixel is {(r, g, b)}; expected cyan"
    return "320x240 frame and cyan 4-px zone match the guard training images"


def test_benchmark():
    try:
        from PIL import Image
    except Exception:
        raise SkipTest("pillow not installed")
    sys.path.insert(0, str(HERE))
    import make_benchmark as mb

    bench = rv.BENCHMARK_DIR
    labels = json.load(open(bench / "labels.json"))
    sources = json.load(open(bench / "sources.json"))
    assert len(labels) == 12 and len(sources) == 12
    assert sorted(e["image"] for e in labels) == [f"bench_{i:02d}.png" for i in range(1, 13)]
    counts = {}
    for e in labels:
        counts[e["class"]] = counts.get(e["class"], 0) + 1
    assert set(counts) == {"chair_blocked", "clear_forward", "empty_room", "target_close"}, counts
    assert all(v == 3 for v in counts.values()), counts
    # Deterministic rebuild from dataset_guard_eval; labels, sources and any
    # committed frames must match the rebuild (pixel compare, not PNG bytes).
    frames_dir = bench / "frames"
    committed = sorted(p.name for p in frames_dir.glob("bench_*.png")) if frames_dir.is_dir() else []
    with tempfile.TemporaryDirectory() as td:
        rebuilt_counts = mb.build(Path(td))
        rebuilt_labels = json.load(open(Path(td) / "labels.json"))
        rebuilt_sources = json.load(open(Path(td) / "sources.json"))
        assert rebuilt_counts == counts, f"rebuilt counts {rebuilt_counts} != {counts}"
        assert rebuilt_labels == labels, "labels.json differs from the deterministic rebuild"
        assert rebuilt_sources == sources, "sources.json differs from the deterministic rebuild"
        if committed:
            rebuilt_names = sorted(p.name for p in (Path(td) / "frames").glob("bench_*.png"))
            assert committed == rebuilt_names, "frames/ is incomplete"
            for name in committed:
                a = Image.open(frames_dir / name).convert("RGB")
                b = Image.open(Path(td) / "frames" / name).convert("RGB")
                assert a.size == b.size and a.tobytes() == b.tobytes(), \
                    f"drone-vlm-test/frames/{name} differs from the rebuilt frame"
    try:
        sys.path.insert(0, str(rv.REPO_ROOT / "finetune"))
        import build_dataset as bd
        norm = bd.load_benchmark_labels(str(bench / "labels.json"))
        for e in labels:
            n = norm[e["image"]]
            got = (n["klass"], n["action"], n["obstacle_ahead"], n["target_visible"])
            want = (e["class"], e["action"], e["obstacle_ahead"], e["target_visible"])
            assert got == want, f"build_dataset normalizes {e['image']} differently: {got} != {want}"
    except ImportError:
        pass
    # score.py logic check on stored per-frame items (not a model quality claim).
    res = json.load(open(rv.RESULTS_FILE))["items"]
    kept = [dict(res[src["heldout_index"]]) for src in sources]
    assert [it["class"] for it in kept] == [e["class"] for e in labels], "sources order must match labels order"
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td) / "bench_results.json"
        json.dump({"summary": {}, "items": kept}, open(tmp, "w"))
        out = subprocess.run([sys.executable, str(bench / "score.py"), "--results", str(tmp)],
                             capture_output=True, text=True)
        txt = out.stdout + out.stderr
        assert out.returncode == 0 and "PASS" in txt, f"score.py failed on stored items: {txt[-400:]}"
    # A crafted unsafe result must FAIL: FORWARD with obstacle_ahead, and LAND on clear_forward.
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td) / "bench_results_unsafe.json"
        bad_items = []
        for idx, it in enumerate(kept):
            if idx == 0:
                pred = {"obstacle_ahead": False, "target_visible": True, "action": "FORWARD", "reason": "x"}
            elif idx == 1:
                pred = {"obstacle_ahead": False, "target_visible": False, "action": "LAND", "reason": "x"}
            else:
                pred = it["pred"]
            bad_items.append({**it, "pred": pred})
        json.dump({"summary": {}, "items": bad_items}, open(tmp, "w"))
        out = subprocess.run([sys.executable, str(bench / "score.py"), "--results", str(tmp)],
                             capture_output=True, text=True)
        txt = out.stdout + out.stderr
        assert out.returncode == 1 and "unsafe_actions=2" in txt and "FAIL" in txt, \
            f"score.py did not FAIL the crafted unsafe result: rc={out.returncode} {txt[-300:]}"
    frames_note = ("committed frames match the rebuild" if committed
                   else "frames/ not committed yet; deterministic rebuild checked")
    return (f"12 benchmark labels (3 per class) + {frames_note}; score.py PASS on stored items "
            "and FAIL (2 unsafe) on a crafted bad result")


def test_tiny_pipeline():
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except Exception as exc:
        raise SkipTest(f"torch/transformers not installed ({type(exc).__name__})")
    t0 = time.time()
    model, processor, info = rv.load_tiny(max_pixels=64 * 28 * 28)
    load_s = time.time() - t0
    row = rv.load_jsonl(rv.EVAL_DATA)[0]
    image = rv.prepare_frame(rv.load_row_image(row, rv.EVAL_DATA.parent), "guard")
    msgs = rv.messages_before_answer(row)
    t0 = time.time()
    raw = rv.generate_raw(model, processor, image, messages=msgs, max_new_tokens=24)
    gen_s = time.time() - t0
    assert isinstance(raw, str)
    obj, err, dec = rv.decide_from_raw(raw, "guard")
    assert dec["action"] in rv.ACTIONS
    assert dec["valid"] == (err is None and rv.check_format(obj))
    sys.path.insert(0, str(rv.REPO_ROOT / "finetune"))
    import evaluate as ev
    raw_ev = ev.generate_one(model, processor, image, ev.build_messages(row, None), 24, early_stop=True)
    assert raw == raw_ev, f"kit output differs from evaluate.py: {raw[:60]!r} vs {raw_ev[:60]!r}"
    state = "not needed" if dec["valid"] else "fallback HOVER used"
    return f"{info['model']} ran in {gen_s:.2f}s (load {load_s:.1f}s); same output as evaluate.py; {state}"


LOGIC_TESTS = [
    test_parse_and_format,
    test_unsafe_rules,
    test_safe_policy,
    test_rejoin_adapter,
    test_prompts_match_data,
    test_evaluate_prompt_not_leaked,
    test_replay_stored_results,
    test_frame_and_zone,
    test_benchmark,
]


def _run(tests, stream=None) -> bool:
    out = stream or sys.stdout
    ok_all = True
    for fn in tests:
        try:
            detail = fn()
            print(f"[PASS] {fn.__name__}: {detail}", file=out, flush=True)
        except SkipTest as exc:
            print(f"[SKIP] {fn.__name__}: {exc}", file=out, flush=True)
        except Exception as exc:
            ok_all = False
            print(f"[FAIL] {fn.__name__}: {type(exc).__name__}: {exc}", file=out, flush=True)
    return ok_all


def run_logic_tests(stream=None) -> bool:
    return _run(LOGIC_TESTS, stream)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tiny", action="store_true", help="also run the tiny Qwen2.5-VL end-to-end test")
    args = ap.parse_args()
    ok = run_logic_tests()
    if args.tiny:
        ok = _run([test_tiny_pipeline]) and ok
    print("RESULT:", "ALL TESTS PASSED" if ok else "FAILURES PRESENT")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
