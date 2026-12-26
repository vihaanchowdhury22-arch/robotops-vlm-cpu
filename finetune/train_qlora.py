"""LoRA fine-tune of Qwen2.5-VL-3B-Instruct for the RobotOps drone task.

Runs on a GPU or on a CPU. The device is picked automatically:
- GPU (CUDA): 4-bit NF4 QLoRA (bitsandbytes), LoRA r=16 / alpha=32 on the
  language model only, vision tower frozen. Fits a free Colab T4 (16 GB VRAM)
  with batch size 1 and grad accumulation.
- CPU: no 4-bit (bitsandbytes 4-bit is CUDA only); plain LoRA on the language
  model only, vision tower frozen, no gradient checkpointing, AdamW. float32
  by default (about 12-14 GB RAM; fast), or bfloat16 on CPUs with fast bf16
  (AVX512-BF16). Use --cpu-dtype bfloat16 if you have less than 16 GB RAM and
  accept slower compute (about 6-7 GB RAM).

Only the LoRA adapter is saved (small), checkpoints every --save-steps.

Usage:
  python train_qlora.py --data dataset/dataset_train.jsonl \
      --output outputs/qwen25vl3b-lora --epochs 3
Quick CPU run (less time, less quality):
  python train_qlora.py --data dataset/dataset_train.jsonl \
      --output outputs/qwen25vl3b-lora --epochs 1 --grad-accum 4
Resume after a disconnect:
  python train_qlora.py --data dataset/dataset_train.jsonl \
      --output outputs/qwen25vl3b-lora --epochs 3 \
      --resume outputs/qwen25vl3b-lora/checkpoint-25
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time

import torch
from PIL import Image
from torch.utils.data import Dataset

from transformers import (
    AutoProcessor,
    Qwen2_5_VLForConditionalGeneration,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)


class TimeBudgetCallback(TrainerCallback):
    """Stop training cleanly after --time-budget-min minutes so the adapter is saved."""

    def __init__(self, minutes: float):
        self.minutes = minutes
        self.deadline = time.time() + minutes * 60.0
        self.stopped = False

    def on_step_end(self, args, state, control, **kwargs):
        if not self.stopped and time.time() > self.deadline and state.global_step > 0:
            self.stopped = True
            print(
                f"Time budget ({self.minutes} min) reached at step {state.global_step}; "
                "stopping training and saving the adapter.",
                flush=True,
            )
            control.should_training_stop = True
        return control


def build_messages(row: dict) -> list:
    """Chat messages: user message with an image placeholder (no file path)."""
    out = []
    for m in row["messages"]:
        if m["role"] == "system":
            out.append({"role": "system", "content": m["content"]})
        elif m["role"] == "user":
            content = []
            for c in m["content"]:
                if c["type"] == "image":
                    content.append({"type": "image"})
                else:
                    content.append({"type": "text", "text": c["text"]})
            out.append({"role": "user", "content": content})
        else:
            out.append({"role": "assistant", "content": m["content"]})
    return out


class VLJsonlDataset(Dataset):
    def __init__(self, path: str, processor, root: str):
        self.rows = [json.loads(line) for line in open(path) if line.strip()]
        self.processor = processor
        self.root = root

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict:
        row = self.rows[idx]
        img_rel = row.get("image")
        if not img_rel:
            for c in row["messages"][1]["content"]:
                if c["type"] == "image":
                    img_rel = c["image"]
                    break
        img_path = img_rel if os.path.isabs(img_rel) else os.path.join(self.root, img_rel)
        image = Image.open(img_path).convert("RGB")
        msgs = build_messages(row)
        prompt_text = self.processor.apply_chat_template(
            msgs[:-1], tokenize=False, add_generation_prompt=True
        )
        full_text = self.processor.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=False
        )
        if not full_text.startswith(prompt_text):
            full_text = prompt_text + msgs[-1]["content"] + "<|im_end|>\n"
        full = self.processor(text=[full_text], images=[image], return_tensors="pt")
        prompt = self.processor(text=[prompt_text], images=[image], return_tensors="pt")
        n_prompt = prompt["input_ids"].shape[1]
        labels = full["input_ids"].clone()
        labels[:, :n_prompt] = -100
        return {
            "input_ids": full["input_ids"][0],
            "attention_mask": full["attention_mask"][0],
            "labels": labels[0],
            # keep 2D (num_patches, dim) and (num_images, 3); batching concatenates on dim 0
            "pixel_values": full["pixel_values"],
            "image_grid_thw": full["image_grid_thw"].reshape(-1, 3),
        }


class VLCollator:
    def __init__(self, pad_token_id: int, pixel_dtype: torch.dtype):
        self.pad_token_id = pad_token_id
        self.pixel_dtype = pixel_dtype

    def __call__(self, batch: list) -> dict:
        max_len = max(b["input_ids"].shape[0] for b in batch)
        input_ids, attention_mask, labels = [], [], []
        for b in batch:
            pad = max_len - b["input_ids"].shape[0]
            input_ids.append(torch.cat([b["input_ids"], torch.full((pad,), self.pad_token_id, dtype=torch.long)]))
            attention_mask.append(torch.cat([b["attention_mask"], torch.zeros(pad, dtype=torch.long)]))
            labels.append(torch.cat([b["labels"], torch.full((pad,), -100, dtype=torch.long)]))
        return {
            "input_ids": torch.stack(input_ids),
            "attention_mask": torch.stack(attention_mask),
            "labels": torch.stack(labels),
            "pixel_values": torch.cat([b["pixel_values"] for b in batch], dim=0).to(self.pixel_dtype),
            "image_grid_thw": torch.cat([b["image_grid_thw"] for b in batch], dim=0),
        }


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
    ap.add_argument("--data", required=True, help="dataset_train.jsonl")
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--output", default="outputs/qwen25vl3b-lora")
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--max-pixels", type=int, default=512 * 28 * 28)
    ap.add_argument("--min-pixels", type=int, default=4 * 28 * 28)
    ap.add_argument("--save-steps", type=int, default=25)
    ap.add_argument("--logging-steps", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", default=None, help="checkpoint dir to resume from")
    ap.add_argument("--init-adapter", default=None,
                    help="start from an existing LoRA adapter folder (warm start, keep training). "
                         "Rejoin split weights first: cat adapter_model.safetensors.part-* > adapter_model.safetensors")
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto",
                    help="auto = GPU if present, else CPU")
    ap.add_argument("--cpu-dtype", choices=["auto", "bfloat16", "float32"], default="auto",
                    help="CPU weight dtype. auto = bfloat16 on CPUs with fast bf16 (AVX512-BF16), "
                         "else float32. float32 needs about 12-14 GB RAM; bfloat16 about 6-7 GB")
    ap.add_argument("--grad-checkpoint", choices=["auto", "on", "off"], default="auto",
                    help="gradient checkpointing (auto = on for GPU, off for CPU; CPU is faster without)")
    ap.add_argument("--max-samples", type=int, default=0,
                    help="train on a random subset of N samples (0 = all); for quick CPU runs")
    ap.add_argument("--threads", type=int, default=0,
                    help="CPU threads (0 = PyTorch default = all cores)")
    ap.add_argument("--time-budget-min", type=float, default=0,
                    help="stop training after N minutes and save the adapter (0 = no limit)")
    args = ap.parse_args()

    device = pick_device(args.device)
    if device == "cpu" and args.threads > 0:
        torch.set_num_threads(args.threads)

    processor = AutoProcessor.from_pretrained(
        args.model, min_pixels=args.min_pixels, max_pixels=args.max_pixels
    )
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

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
        # No 4-bit on CPU.
        bf16 = False  # no autocast; the model weights are already in compute_dtype
        compute_dtype = pick_cpu_dtype(args.cpu_dtype)
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            args.model,
            torch_dtype=compute_dtype,
            attn_implementation="sdpa",
        )
        model.to("cpu")

    print(
        f"device={device} | weights={compute_dtype} | "
        f"{'4-bit QLoRA' if device == 'cuda' else 'LoRA'} | threads={torch.get_num_threads()}",
        flush=True,
    )

    # Freeze the vision tower.
    for name, param in model.named_parameters():
        if "visual" in name:
            param.requires_grad_(False)

    from peft import LoraConfig, PeftModel, get_peft_model

    if args.init_adapter:
        # Warm start: load an existing adapter and keep training its weights.
        model = PeftModel.from_pretrained(model, args.init_adapter, is_trainable=True)
        print("Loaded adapter for warm start:", args.init_adapter, flush=True)
    else:
        lora_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            # language model only; the vision tower stays frozen
            target_modules=r".*language_model\..*(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$",
        )
        model = get_peft_model(model, lora_config)
    model.config.use_cache = False
    model.enable_input_require_grads()
    model.print_trainable_parameters()

    data_root = os.path.dirname(os.path.abspath(args.data))
    train_ds = VLJsonlDataset(args.data, processor, data_root)
    if args.max_samples and 0 < args.max_samples < len(train_ds):
        keep = sorted(random.Random(args.seed).sample(range(len(train_ds)), args.max_samples))
        train_ds.rows = [train_ds.rows[i] for i in keep]
    collator = VLCollator(processor.tokenizer.pad_token_id, compute_dtype)
    steps_per_epoch = max(1, len(train_ds) // (args.batch * args.grad_accum))
    total_steps = max(1, int(steps_per_epoch * args.epochs))
    warmup_steps = max(1, int(0.03 * total_steps))

    if args.grad_checkpoint == "auto":
        grad_checkpointing = device == "cuda"
    else:
        grad_checkpointing = args.grad_checkpoint == "on"

    print(
        f"train samples={len(train_ds)} | optimizer steps/epoch={steps_per_epoch} | "
        f"total steps={total_steps} | epochs={args.epochs} | "
        f"grad_accum={args.grad_accum} | grad_checkpointing={grad_checkpointing}",
        flush=True,
    )
    if device == "cpu":
        print(
            "CPU run: each sample needs a full forward + backward pass. "
            "Use --epochs 1 or --max-samples N for a faster run.",
            flush=True,
        )

    training_args = TrainingArguments(
        output_dir=args.output,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=warmup_steps,
        weight_decay=0.0,
        max_grad_norm=1.0,
        logging_steps=args.logging_steps,
        logging_first_step=True,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=3,
        bf16=bf16,
        fp16=device == "cuda" and not bf16,
        use_cpu=device == "cpu",
        optim="paged_adamw_8bit" if device == "cuda" else "adamw_torch",
        gradient_checkpointing=grad_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False} if grad_checkpointing else None,
        report_to="none",
        seed=args.seed,
        data_seed=args.seed,
        remove_unused_columns=False,
        dataloader_num_workers=2 if device == "cuda" else 0,
        dataloader_pin_memory=device == "cuda",
    )

    callbacks = [TimeBudgetCallback(args.time_budget_min)] if args.time_budget_min > 0 else []
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        data_collator=collator,
        callbacks=callbacks,
    )
    trainer.train(resume_from_checkpoint=args.resume)

    os.makedirs(args.output, exist_ok=True)
    model.save_pretrained(args.output)
    processor.save_pretrained(args.output)
    print("Saved LoRA adapter to", args.output)


if __name__ == "__main__":
    main()
