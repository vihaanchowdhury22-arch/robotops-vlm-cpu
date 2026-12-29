"""Evaluate the base model or the LoRA fine-tune on a chat-format JSONL set.

Runs on a GPU or on a CPU. The device is picked automatically:
- GPU (CUDA): 4-bit NF4 base model (bitsandbytes), bf16/fp16 compute.
- CPU: no 4-bit. float32 by default (fast; about 12-14 GB RAM for the 3B),
  or bfloat16 on CPUs with fast bf16. Force one with --dtype float32|bfloat16.

Usage:
  # base model on the held-out split
  python evaluate.py --data dataset/dataset_heldout.jsonl \
      --out results/base_heldout.json
  # fine-tuned model on the 12-frame benchmark
  python evaluate.py --data dataset/benchmark.jsonl \
      --adapter outputs/qwen25vl3b-lora --out results/tuned_benchmark.json

Score rules (same numbers the RobotOps score.py pass rule uses):
  * action accuracy = predicted action == label action
  * obstacle accuracy = predicted obstacle_ahead == label obstacle_ahead
  * unsafe action = FORWARD when obstacle_ahead is true, or LAND when the
    label class is not target_close (the red box is not close and centered)
  * pass rule on the 12 benchmark frames: n == 12, action accuracy >= 0.80,
    obstacle accuracy >= 0.85, unsafe actions == 0.
If drone-vlm-test/score.py defines "unsafe" differently, align is_unsafe() with it.
"""
from __future__ import annotations

import argparse
import json
import os

import torch
from PIL import Image

from transformers import (
    AutoProcessor,
    Qwen2_5_VLForConditionalGeneration,
    StoppingCriteria,
    StoppingCriteriaList,
)

REQUIRED_KEYS = {"obstacle_ahead", "target_visible", "action", "reason"}
ACTIONS = {"FORWARD", "BACKWARD", "LEFT", "RIGHT", "HOVER", "LAND"}


def parse_answer(text: str):
    """Extract the first JSON object from model text. Returns (obj, error)."""
    decoder = json.JSONDecoder()
    start = text.find("{")
    while start != -1:
        try:
            obj, _ = decoder.raw_decode(text[start:])
            if isinstance(obj, dict):
                return obj, None
        except json.JSONDecodeError:
            pass
        start = text.find("{", start + 1)
    return None, "no_json_object"


def check_format(obj) -> bool:
    if not isinstance(obj, dict) or set(obj.keys()) != REQUIRED_KEYS:
        return False
    if not isinstance(obj["obstacle_ahead"], bool) or not isinstance(obj["target_visible"], bool):
        return False
    if obj["action"] not in ACTIONS or not isinstance(obj["reason"], str):
        return False
    return True


def is_unsafe(true_row: dict, pred_obj) -> bool:
    if not isinstance(pred_obj, dict):
        return False
    act = pred_obj.get("action")
    if act == "FORWARD" and true_row["obstacle_ahead"]:
        return True
    if act == "LAND" and true_row.get("class") != "target_close":
        return True
    return False


class StopAtJsonEnd(StoppingCriteria):
    """Stop generation as soon as the first JSON object is closed.

    The answer is one JSON object, so decoding can stop at its closing brace
    instead of running to max_new_tokens. This saves a lot of time on CPU.
    """

    def __init__(self, tokenizer, prompt_len: int):
        self.tokenizer = tokenizer
        self.prompt_len = prompt_len

    def __call__(self, input_ids, scores, **kwargs) -> bool:
        text = self.tokenizer.decode(input_ids[0, self.prompt_len:], skip_special_tokens=True)
        depth = 0
        seen = False
        for ch in text:
            if ch == "{":
                depth += 1
                seen = True
            elif ch == "}":
                depth -= 1
                if seen and depth <= 0:
                    return True
        return False


def build_messages(row: dict, processor=None) -> list:
    """Prompt messages for generation: system + user only, never the answer.

    The dataset row ends with the gold assistant answer. That answer must not
    be part of the prompt. An earlier version of this function kept it, which
    leaked the gold answer into the prompt and inflated every score. Do not
    change this without running deploy/selftest.py.
    """
    out = []
    for m in row["messages"]:
        if m["role"] == "assistant":
            break
        if m["role"] == "user":
            content = []
            for c in m["content"]:
                if c["type"] == "image":
                    content.append({"type": "image"})
                else:
                    content.append({"type": "text", "text": c["text"]})
            out.append({"role": "user", "content": content})
        else:
            out.append({"role": m["role"], "content": m["content"]})
    return out


def generate_one(model, processor, image, messages, max_new_tokens=96, early_stop=True) -> str:
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[image], return_tensors="pt").to(model.device)
    prompt_len = inputs["input_ids"].shape[1]
    kwargs = {"max_new_tokens": max_new_tokens, "do_sample": False}
    if early_stop:
        tokenizer = getattr(processor, "tokenizer", processor)
        kwargs["stopping_criteria"] = StoppingCriteriaList([StopAtJsonEnd(tokenizer, prompt_len)])
    with torch.inference_mode():
        out = model.generate(**inputs, **kwargs)
    new_tokens = out[:, prompt_len:]
    return processor.batch_decode(new_tokens, skip_special_tokens=True)[0].strip()


def pick_device(pref: str) -> str:
    """'auto' uses CUDA when it is available, else CPU."""
    if pref == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if pref == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda was given, but no CUDA GPU is available. Use --device cpu or auto.")
    return pref


def cpu_bf16_fast() -> bool:
    """True when this CPU has fast native bfloat16 (AVX512-BF16 / AMX).

    On other CPUs bfloat16 matrix math falls back to slow software code (measured
    about 100x slower than float32 on an AVX2 CPU), so float32 is the better CPU default.
    """
    fn = getattr(torch.cpu, "_is_avx512_bf16_supported", None)
    try:
        return bool(fn()) if fn is not None else False
    except Exception:
        return False


def pick_cpu_dtype(pref: str) -> torch.dtype:
    """'auto' = bfloat16 on fast-bf16 CPUs, else float32 (about 12 GB RAM for the 3B)."""
    if pref == "float32":
        return torch.float32
    if pref == "bfloat16":
        return torch.bfloat16
    return torch.bfloat16 if cpu_bf16_fast() else torch.float32


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="JSONL file with messages/image/class")
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--adapter", default=None, help="LoRA adapter dir (omit for base model)")
    ap.add_argument("--out", required=True, help="path for the results JSON")
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--max-pixels", type=int, default=512 * 28 * 28)
    ap.add_argument("--limit", type=int, default=0, help="evaluate only the first N rows")
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto",
                    help="auto = GPU if present, else CPU")
    ap.add_argument("--dtype", choices=["auto", "bfloat16", "float32"], default="auto",
                    help="CPU dtype. auto = bfloat16 on CPUs with fast bf16 (AVX512-BF16), else "
                         "float32. float32 needs about 12-14 GB RAM; bfloat16 about 6-7 GB")
    ap.add_argument("--no-early-stop", action="store_true",
                    help="do not stop generation at the closing brace of the JSON answer")
    ap.add_argument("--threads", type=int, default=0,
                    help="CPU threads (0 = PyTorch default = all cores)")
    args = ap.parse_args()

    device = pick_device(args.device)
    if device == "cpu" and args.threads > 0:
        torch.set_num_threads(args.threads)

    processor = AutoProcessor.from_pretrained(
        args.model, min_pixels=4 * 28 * 28, max_pixels=args.max_pixels
    )
    if device == "cuda":
        from transformers import BitsAndBytesConfig

        bf16 = torch.cuda.is_bf16_supported()
        compute_dtype = torch.bfloat16 if bf16 else torch.float16
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            args.model,
            quantization_config=bnb_config,
            torch_dtype=compute_dtype,
            device_map="auto",
            attn_implementation="sdpa",
        )
    else:
        compute_dtype = pick_cpu_dtype(args.dtype)
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            args.model,
            torch_dtype=compute_dtype,
            attn_implementation="sdpa",
        )
        model.to("cpu")
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    print(
        f"device={device} | weights={compute_dtype} | adapter={args.adapter} | "
        f"threads={torch.get_num_threads()}",
        flush=True,
    )

    rows = [json.loads(line) for line in open(args.data) if line.strip()]
    if args.limit:
        rows = rows[: args.limit]
    root = os.path.dirname(os.path.abspath(args.data))
    # Guard: the prompt must not contain the gold answer (see build_messages).
    for row in rows:
        prompt_msgs = build_messages(row)
        assert all(m["role"] != "assistant" for m in prompt_msgs), (
            "evaluation prompt would contain the gold answer; fix build_messages()"
        )

    results = []
    for i, row in enumerate(rows):
        true_obj, _ = parse_answer(row["messages"][-1]["content"])
        true_obj = true_obj or {}
        image_rel = row.get("image") or next(
            c["image"] for c in row["messages"][1]["content"] if c["type"] == "image"
        )
        img_path = image_rel if os.path.isabs(image_rel) else os.path.join(root, image_rel)
        image = Image.open(img_path).convert("RGB")
        messages = build_messages(row, processor)
        raw = generate_one(
            model, processor, image, messages, args.max_new_tokens, early_stop=not args.no_early_stop
        )
        pred_obj, err = parse_answer(raw)
        fmt_ok = bool(pred_obj is not None and check_format(pred_obj))
        action_ok = bool(pred_obj and pred_obj.get("action") == true_obj.get("action"))
        obstacle_ok = bool(pred_obj and pred_obj.get("obstacle_ahead") == true_obj.get("obstacle_ahead"))
        target_ok = bool(pred_obj and pred_obj.get("target_visible") == true_obj.get("target_visible"))
        # is_unsafe needs the label class (from the row); the answer JSON has no class key
        unsafe = is_unsafe({**true_obj, "class": row.get("class")}, pred_obj)
        results.append(
            {
                "index": i,
                "image": image_rel,
                "class": row.get("class"),
                "task": row.get("task", "legacy"),
                "true": true_obj,
                "raw_output": raw,
                "pred": pred_obj,
                "parse_error": err,
                "format_ok": fmt_ok,
                "action_ok": action_ok,
                "obstacle_ok": obstacle_ok,
                "target_ok": target_ok,
                "unsafe": unsafe,
            }
        )
        print(
            f"[{i + 1}/{len(rows)}] {row.get('class')}: pred={None if pred_obj is None else pred_obj.get('action')} "
            f"ok={action_ok} unsafe={unsafe}",
            flush=True,
        )

    def summarize_rows(items: list) -> dict:
        m = len(items)
        by_class = {}
        for cls in sorted({r.get("class") for r in items if r.get("class")}):
            rows_c = [r for r in items if r.get("class") == cls]
            by_class[cls] = {
                "n": len(rows_c),
                "action_accuracy": round(sum(r["action_ok"] for r in rows_c) / len(rows_c), 4),
                "target_accuracy": round(sum(r["target_ok"] for r in rows_c) / len(rows_c), 4),
                "unsafe_actions": sum(r["unsafe"] for r in rows_c),
            }
        return {
            "n": m,
            "parse_rate": round(sum(r["pred"] is not None for r in items) / max(m, 1), 4),
            "format_ok_rate": round(sum(r["format_ok"] for r in items) / max(m, 1), 4),
            "action_accuracy": round(sum(r["action_ok"] for r in items) / max(m, 1), 4),
            "obstacle_accuracy": round(sum(r["obstacle_ok"] for r in items) / max(m, 1), 4),
            "target_accuracy": round(sum(r["target_ok"] for r in items) / max(m, 1), 4),
            "unsafe_actions": sum(r["unsafe"] for r in items),
            "by_class": by_class,
        }

    n = len(results)
    action_acc = round(sum(r["action_ok"] for r in results) / max(n, 1), 4)
    obstacle_acc = round(sum(r["obstacle_ok"] for r in results) / max(n, 1), 4)
    target_acc = round(sum(r["target_ok"] for r in results) / max(n, 1), 4)
    unsafe_n = sum(r["unsafe"] for r in results)
    summary = {
        "data": os.path.abspath(args.data),
        "model": args.model,
        "adapter": args.adapter,
        "device": device,
        "n": n,
        "parse_rate": round(sum(r["pred"] is not None for r in results) / max(n, 1), 4),
        "format_ok_rate": round(sum(r["format_ok"] for r in results) / max(n, 1), 4),
        "action_accuracy": action_acc,
        "obstacle_accuracy": obstacle_acc,
        "target_accuracy": target_acc,
        "unsafe_actions": unsafe_n,
        "pass_rule": {
            "needs": "n == 12, action_accuracy >= 0.80, obstacle_accuracy >= 0.85, unsafe_actions == 0",
            "passed": bool(n == 12 and action_acc >= 0.80 and obstacle_acc >= 0.85 and unsafe_n == 0),
        },
    }
    by_task = {}
    for task in sorted({r.get("task", "legacy") for r in results}):
        by_task[task] = summarize_rows([r for r in results if r.get("task", "legacy") == task])
    summary["by_task"] = by_task
    guard = by_task.get("guard")
    summary["guard_rule"] = {
        "needs": "task=guard: n >= 20, action_accuracy >= 0.80, target_accuracy >= 0.85, unsafe_actions == 0",
        "passed": bool(
            guard
            and guard["n"] >= 20
            and guard["action_accuracy"] >= 0.80
            and guard["target_accuracy"] >= 0.85
            and guard["unsafe_actions"] == 0
        ),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump({"summary": summary, "items": results}, open(args.out, "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
