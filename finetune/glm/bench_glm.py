"""Quick, real CPU benchmark of GLM-4.6V-Flash 4-bit QLoRA on the RobotOps data.

Measures on the current machine (a free GitHub Actions CPU runner):
  * 4-bit NF4 model load time and peak RAM
  * one training sample: token count, forward + backward time, loss, peak RAM
  * one held-out frame: generation time and raw model text

Prints one JSON summary block at the end; exits non-zero on failure.
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time

import torch
from PIL import Image

from transformers import (
    AutoProcessor,
    BitsAndBytesConfig,
    Glm4vForConditionalGeneration,
)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_glm import LORA_TARGET_REGEX, VLCollator, VLJsonlDataset, pick_cpu_dtype  # noqa: E402
from evaluate_glm import build_messages, generate_one, parse_answer, check_format  # noqa: E402

DEFAULT_MODEL = "zai-org/GLM-4.6V-Flash"


def peak_ram_gb() -> float:
    # ru_maxrss is KB on Linux
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 / 1024, 2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="dataset_train.jsonl")
    ap.add_argument("--eval-data", required=True, help="dataset_heldout.jsonl")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--processor", default=None, help="processor folder/repo (default: same as --model)")
    ap.add_argument("--cpu-dtype", choices=["auto", "bfloat16", "float32"], default="auto")
    ap.add_argument("--max-new-tokens", type=int, default=48)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    t_all = time.time()
    processor = AutoProcessor.from_pretrained(args.processor or args.model)
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
    compute_dtype = pick_cpu_dtype(args.cpu_dtype)
    print(f"device=cpu | weights=4-bit NF4 | compute={compute_dtype} | threads={torch.get_num_threads()}", flush=True)

    t0 = time.time()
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
    load_s = round(time.time() - t0, 1)
    print(f"load: {load_s} s | peak RAM {peak_ram_gb()} GB", flush=True)

    for name, param in model.named_parameters():
        if "visual" in name:
            param.requires_grad_(False)

    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    model = get_peft_model(
        model,
        LoraConfig(
            r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
            target_modules=LORA_TARGET_REGEX,
        ),
    )
    model.config.use_cache = False
    model.print_trainable_parameters()

    out = {"load_seconds": load_s, "load_peak_ram_gb": peak_ram_gb(), "compute_dtype": str(compute_dtype)}

    # --- one real training sample ------------------------------------------------
    root = os.path.dirname(os.path.abspath(args.data))
    ds = VLJsonlDataset(args.data, processor, root)
    t0 = time.time()
    sample = ds[0]
    prep_s = round(time.time() - t0, 1)
    n_label = int((sample["labels"] != -100).sum())
    print(f"sample: seq={sample['input_ids'].shape[0]} tokens | labelled={n_label} | prep={prep_s} s", flush=True)
    collator = VLCollator(processor.tokenizer.pad_token_id, compute_dtype)
    batch = collator([sample])
    t0 = time.time()
    loss = model(**batch).loss
    loss.backward()
    step_s = round(time.time() - t0, 1)
    loss_value = float(loss.detach())
    n_trainable_grads = sum(1 for p in model.parameters() if p.grad is not None)
    print(f"train step (forward+backward): {step_s} s | loss {loss_value:.4f} | "
          f"tensors with grad {n_trainable_grads} | peak RAM {peak_ram_gb()} GB", flush=True)
    out.update(
        sample_tokens=int(sample["input_ids"].shape[0]), labelled_tokens=n_label, prep_seconds=prep_s,
        train_step_seconds=step_s, loss=loss_value, train_peak_ram_gb=peak_ram_gb(),
        tensors_with_grad=n_trainable_grads,
    )
    model.zero_grad(set_to_none=True)

    # --- one real generated answer ------------------------------------------------
    rows = [json.loads(line) for line in open(args.eval_data) if line.strip()]
    row = rows[0]
    image_rel = row.get("image") or next(
        c["image"] for c in row["messages"][1]["content"] if c["type"] == "image"
    )
    image_path = image_rel if os.path.isabs(image_rel) else os.path.join(os.path.dirname(os.path.abspath(args.eval_data)), image_rel)
    image = Image.open(image_path).convert("RGB")
    messages = build_messages(row)
    model.eval()
    t0 = time.time()
    raw = generate_one(model, processor, image, messages, args.max_new_tokens, early_stop=True)
    gen_s = round(time.time() - t0, 1)
    pred, err = parse_answer(raw)
    print(f"generate: {gen_s} s | parse_error={err} | format_ok={bool(pred and check_format(pred))}", flush=True)
    print("RAW_OUTPUT:", raw[:400], flush=True)
    out.update(
        generate_seconds=gen_s, raw_output=raw[:800], parse_error=err,
        format_ok=bool(pred is not None and check_format(pred)), generate_peak_ram_gb=peak_ram_gb(),
        total_seconds=round(time.time() - t_all, 1),
    )
    print("GLM_BENCH_JSON " + json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
