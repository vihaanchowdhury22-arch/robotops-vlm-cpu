"""Evaluate the base GLM-4.6V-Flash or its LoRA fine-tune on a chat-format JSONL set.

Same scoring rules as the Qwen evaluate.py:
  * action accuracy = predicted action == label action
  * obstacle accuracy = predicted obstacle_ahead == label obstacle_ahead
  * unsafe action = FORWARD when obstacle_ahead is true, or LAND when the
    label class is not target_close (the red box is not close and centered)
  * pass rule on the 12 benchmark frames: n == 12, action accuracy >= 0.80,
    obstacle accuracy >= 0.85, unsafe actions == 0.

GLM-4.6V-Flash is a hybrid reasoning model. Prompts pass enable_thinking=False
so it answers with the JSON only (no thinking text).

Runs on GPU (4-bit NF4, bitsandbytes) or CPU (4-bit NF4 via the bitsandbytes CPU
backend by default, ~6 GB RAM; --cpu-load float32|bfloat16 for full weights).
The device is picked automatically (--device auto).

Robust long runs: the result file is rewritten after every frame, and
--time-budget-min stops cleanly with a partial result. --skip-done continues
from a partial result file, so an evaluation can be split across runs.

Usage:
  python evaluate_glm.py --data dataset/dataset_heldout.jsonl --out results/glm_base_heldout.json
  python evaluate_glm.py --data dataset/dataset_heldout.jsonl \
      --adapter outputs/glm46v-flash-lora --out results/glm_tuned_heldout.json
"""
from __future__ import annotations

import argparse
import json
import os
import time

import torch
from PIL import Image

from transformers import (
    AutoProcessor,
    Glm4vForConditionalGeneration,
    StoppingCriteria,
    StoppingCriteriaList,
)

REQUIRED_KEYS = {"obstacle_ahead", "target_visible", "action", "reason"}
ACTIONS = {"FORWARD", "BACKWARD", "LEFT", "RIGHT", "HOVER", "LAND"}
DEFAULT_MODEL = "zai-org/GLM-4.6V-Flash"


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
    """Stop generation as soon as the first JSON object is closed."""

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


def build_messages(row: dict) -> list:
    out = []
    for m in row["messages"]:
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
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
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
    if pref == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if pref == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda was given, but no CUDA GPU is available. Use --device cpu or auto.")
    return pref


def cpu_bf16_fast() -> bool:
    fn = getattr(torch.cpu, "_is_avx512_bf16_supported", None)
    try:
        return bool(fn()) if fn is not None else False
    except Exception:
        return False


def pick_cpu_dtype(pref: str) -> torch.dtype:
    if pref == "float32":
        return torch.float32
    if pref == "bfloat16":
        return torch.bfloat16
    return torch.bfloat16 if cpu_bf16_fast() else torch.float32


def summarize(data_path: str, model_name: str, adapter, device: str, results: list, total: int, complete: bool) -> dict:
    n = len(results)
    action_acc = round(sum(r["action_ok"] for r in results) / max(n, 1), 4)
    obstacle_acc = round(sum(r["obstacle_ok"] for r in results) / max(n, 1), 4)
    target_acc = round(sum(r["target_ok"] for r in results) / max(n, 1), 4)
    unsafe_n = sum(r["unsafe"] for r in results)

    by_class = {}
    for cls in sorted({r["class"] for r in results if r["class"]}):
        rows = [r for r in results if r["class"] == cls]
        by_class[cls] = {
            "n": len(rows),
            "action_accuracy": round(sum(r["action_ok"] for r in rows) / len(rows), 4),
            "obstacle_accuracy": round(sum(r["obstacle_ok"] for r in rows) / len(rows), 4),
            "unsafe_actions": sum(r["unsafe"] for r in rows),
        }

    return {
        "data": os.path.abspath(data_path),
        "model": model_name,
        "adapter": adapter,
        "device": device,
        "complete": complete,
        "n": n,
        "total": total,
        "missing": total - n,
        "parse_rate": round(sum(r["pred"] is not None for r in results) / max(n, 1), 4),
        "format_ok_rate": round(sum(r["format_ok"] for r in results) / max(n, 1), 4),
        "action_accuracy": action_acc,
        "obstacle_accuracy": obstacle_acc,
        "target_accuracy": target_acc,
        "unsafe_actions": unsafe_n,
        "by_class": by_class,
        "pass_rule": {
            "needs": "n == 12, action_accuracy >= 0.80, obstacle_accuracy >= 0.85, unsafe_actions == 0",
            "passed": bool(complete and n == 12 and action_acc >= 0.80 and obstacle_acc >= 0.85 and unsafe_n == 0),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="JSONL file with messages/image/class")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--processor", default=None,
                    help="processor folder/repo (default: same as --model); for tiny local tests")
    ap.add_argument("--adapter", default=None, help="LoRA adapter dir (omit for base model)")
    ap.add_argument("--out", required=True, help="path for the results JSON")
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--limit", type=int, default=0, help="evaluate only the first N rows")
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto",
                    help="auto = GPU if present, else CPU")
    ap.add_argument("--cpu-load", choices=["4bit", "float32", "bfloat16"], default="4bit",
                    help="CPU weight format. 4bit = NF4 (bitsandbytes CPU backend, ~6 GB RAM). "
                         "float32/bfloat16 = full weights (20+ GB RAM)")
    ap.add_argument("--dtype", choices=["auto", "bfloat16", "float32"], default="auto",
                    help="CPU compute dtype for 4-bit weights. auto = bfloat16 on CPUs with fast bf16, else float32")
    ap.add_argument("--no-early-stop", action="store_true",
                    help="do not stop generation at the closing brace of the JSON answer")
    ap.add_argument("--threads", type=int, default=0, help="CPU threads (0 = PyTorch default)")
    ap.add_argument("--time-budget-min", type=float, default=0,
                    help="stop after N minutes with a partial result (0 = no limit)")
    ap.add_argument("--skip-done", action="store_true",
                    help="if --out exists, keep finished rows and evaluate only the missing ones")
    ap.add_argument("--commit-cmd", default=None,
                    help="shell command to run after every frame (e.g. a git commit/push of --out); best effort")
    args = ap.parse_args()

    device = pick_device(args.device)
    if device == "cpu" and args.threads > 0:
        torch.set_num_threads(args.threads)

    proc_name = args.processor or args.model
    processor = AutoProcessor.from_pretrained(proc_name)
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

    from transformers import BitsAndBytesConfig

    use_4bit = device == "cuda" or args.cpu_load == "4bit"
    if device == "cuda":
        bf16 = torch.cuda.is_bf16_supported()
        compute_dtype = torch.bfloat16 if bf16 else torch.float16
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        model = Glm4vForConditionalGeneration.from_pretrained(
            args.model,
            quantization_config=bnb_config,
            dtype=compute_dtype,
            device_map="auto",
            attn_implementation="sdpa",
        )
    elif use_4bit:
        compute_dtype = pick_cpu_dtype(args.dtype)
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        model = Glm4vForConditionalGeneration.from_pretrained(
            args.model,
            quantization_config=bnb_config,
            dtype=compute_dtype,
            device_map={"": "cpu"},
            attn_implementation="sdpa",
        )
    else:
        compute_dtype = torch.float32 if args.cpu_load == "float32" else torch.bfloat16
        model = Glm4vForConditionalGeneration.from_pretrained(
            args.model,
            dtype=compute_dtype,
            attn_implementation="sdpa",
        )
        model.to("cpu")
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    print(
        f"device={device} | weights={'4-bit NF4' if use_4bit else compute_dtype} | "
        f"compute={compute_dtype} | adapter={args.adapter} | threads={torch.get_num_threads()}",
        flush=True,
    )

    rows = [json.loads(line) for line in open(args.data) if line.strip()]
    if args.limit:
        rows = rows[: args.limit]
    root = os.path.dirname(os.path.abspath(args.data))

    results = []
    done_idx = set()
    if args.skip_done and os.path.isfile(args.out):
        try:
            old = json.load(open(args.out))
            old_items = old.get("items", [])
            results = [r for r in old_items if 0 <= r.get("index", -1) < len(rows)]
            done_idx = {r["index"] for r in results}
            print(f"skip-done: {len(results)} rows already done in {args.out}", flush=True)
        except Exception as exc:
            print("skip-done: could not read old result, starting fresh:", exc, flush=True)
    results_by_idx = {r["index"]: r for r in results}

    deadline = time.time() + args.time_budget_min * 60.0 if args.time_budget_min > 0 else None

    def write_out(complete: bool) -> None:
        ordered = [results_by_idx[i] for i in sorted(results_by_idx)]
        summary = summarize(args.data, args.model, args.adapter, device, ordered, len(rows), complete)
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        tmp = args.out + ".tmp"
        json.dump({"summary": summary, "items": ordered}, open(tmp, "w"), indent=1)
        os.replace(tmp, args.out)
        return summary

    start_wall = time.time()
    completed = True
    for i, row in enumerate(rows):
        if i in done_idx:
            print(f"[{i + 1}/{len(rows)}] {row.get('class')}: already done", flush=True)
            continue
        if deadline is not None and time.time() > deadline:
            completed = False
            print(f"Time budget ({args.time_budget_min} min) reached before row {i + 1}; saving partial result.",
                  flush=True)
            break
        true_obj, _ = parse_answer(row["messages"][-1]["content"])
        true_obj = true_obj or {}
        image_rel = row.get("image") or next(
            c["image"] for c in row["messages"][1]["content"] if c["type"] == "image"
        )
        img_path = image_rel if os.path.isabs(image_rel) else os.path.join(root, image_rel)
        image = Image.open(img_path).convert("RGB")
        messages = build_messages(row)
        t0 = time.time()
        raw = generate_one(
            model, processor, image, messages, args.max_new_tokens, early_stop=not args.no_early_stop
        )
        pred_obj, err = parse_answer(raw)
        fmt_ok = bool(pred_obj is not None and check_format(pred_obj))
        action_ok = bool(pred_obj and pred_obj.get("action") == true_obj.get("action"))
        obstacle_ok = bool(pred_obj and pred_obj.get("obstacle_ahead") == true_obj.get("obstacle_ahead"))
        target_ok = bool(pred_obj and pred_obj.get("target_visible") == true_obj.get("target_visible"))
        unsafe = is_unsafe({**true_obj, "class": row.get("class")}, pred_obj)
        results_by_idx[i] = {
            "index": i,
            "image": image_rel,
            "class": row.get("class"),
            "true": true_obj,
            "raw_output": raw,
            "pred": pred_obj,
            "parse_error": err,
            "format_ok": fmt_ok,
            "action_ok": action_ok,
            "obstacle_ok": obstacle_ok,
            "target_ok": target_ok,
            "unsafe": unsafe,
            "seconds": round(time.time() - t0, 1),
        }
        print(
            f"[{i + 1}/{len(rows)}] {row.get('class')}: pred={None if pred_obj is None else pred_obj.get('action')} "
            f"ok={action_ok} unsafe={unsafe} ({time.time() - t0:.1f}s)",
            flush=True,
        )
        write_out(complete=False)
        if args.commit_cmd:
            os.system(args.commit_cmd)

    summary = write_out(complete=completed)
    summary["elapsed_seconds"] = round(time.time() - start_wall, 1)
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()
