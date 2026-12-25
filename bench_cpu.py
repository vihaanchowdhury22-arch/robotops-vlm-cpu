"""CPU speed check for Qwen2.5-VL-3B LoRA on a GitHub Actions runner."""
import gc, json, os, resource, sys, time
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from peft import LoraConfig, get_peft_model

sys.path.insert(0, "finetune")
from train_qlora import VLJsonlDataset, VLCollator
from evaluate import build_messages, generate_one

MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"
if os.environ.get("TORCH_THREADS"):
    torch.set_num_threads(int(os.environ["TORCH_THREADS"]))
DTYPE = torch.bfloat16 if os.environ.get("DTYPE", "bf16") == "bf16" else torch.float32

def rss_gb():
    for l in open("/proc/self/status"):
        if l.startswith("VmRSS:"):
            return round(int(l.split()[1]) / 1e6, 2)
    return -1

print("torch", torch.__version__, "| threads", torch.get_num_threads(),
      "| cap", torch.backends.cpu.get_cpu_capability(),
      "| avx512_bf16", bool(getattr(torch.cpu, "_is_avx512_bf16_supported", lambda: False)()),
      "| dtype", DTYPE, flush=True)
t = time.time()
proc = AutoProcessor.from_pretrained(MODEL, min_pixels=4 * 28 * 28, max_pixels=512 * 28 * 28)
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    MODEL, torch_dtype=DTYPE, attn_implementation="sdpa")
gc.collect()
print("load sec", round(time.time() - t, 1), "| rss GB", rss_gb(),
      "| maxrss GB", round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2), flush=True)
for n, p in model.named_parameters():
    if "visual" in n:
        p.requires_grad_(False)
lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                  target_modules=r".*language_model\..*(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$")
model = get_peft_model(model, lora)
model.config.use_cache = False
model.enable_input_require_grads()
if os.environ.get("GRAD_CKPT"):
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
print("after lora | rss GB", rss_gb(), "| maxrss GB",
      round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2),
      "| grad_ckpt", bool(os.environ.get("GRAD_CKPT")), flush=True)

ds = VLJsonlDataset("bench_sample.jsonl", proc, ".")
col = VLCollator(proc.tokenizer.pad_token_id, DTYPE)
b = col([ds[0]])
print("input_ids", tuple(b["input_ids"].shape), "| pixel_values", tuple(b["pixel_values"].shape), flush=True)

def step():
    model.zero_grad(set_to_none=True)
    out = model(**b)
    out.loss.backward()
    return float(out.loss)

t = time.time(); l0 = step(); print("warmup step sec", round(time.time() - t, 2), "loss", round(l0, 3),
                                  "| rss GB", rss_gb(), flush=True)
ts = []
for i in range(2):
    t = time.time(); l = step(); dt = time.time() - t; ts.append(dt)
    print("train step sec", round(dt, 2), "loss", round(l, 3), "| rss GB", rss_gb(),
          "| maxrss GB", round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2), flush=True)
print("MEAN_TRAIN_STEP_SEC", round(sum(ts) / len(ts), 2), flush=True)

model.eval()
row = json.loads(open("bench_sample.jsonl").readline())
image = Image.open(row["image"]).convert("RGB")
msgs = build_messages(row, proc)
t = time.time()
raw = generate_one(model, proc, image, msgs, 16, early_stop=True)
print("GEN_SEC", round(time.time() - t, 1), "| raw", repr(raw[:120]),
      "| rss GB", rss_gb(), flush=True)
print("DONE", flush=True)
