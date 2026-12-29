"""Shared code for the RobotOps ground-copilot kit (laptop deployment).

The model was trained and evaluated with finetune/evaluate.py. This module
keeps the same prompt strings, frame preprocessing, JSON parsing and score
rules in one place, so the laptop tools use exactly what the model saw in
training. deploy/selftest.py checks this file against the real dataset, the
real training images and the fix in finetune/evaluate.py.

Heavy packages (torch, transformers, peft, PIL) are imported lazily so
deploy/doctor.py can report on a machine before anything is installed.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
BASE_MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"
TINY_MODEL = "trl-internal-testing/tiny-Qwen2_5_VLForConditionalGeneration"
ADAPTER_DIR = REPO_ROOT / "outputs" / "qwen25vl3b-guard2-lora"
EVAL_DATA = REPO_ROOT / "dataset_guard_eval" / "dataset_heldout.jsonl"
TRAIN_DATA = REPO_ROOT / "dataset_guard2" / "dataset_train.jsonl"
RESULTS_FILE = REPO_ROOT / "results" / "guard2_tuned_heldout.json"
BENCHMARK_DIR = REPO_ROOT / "drone-vlm-test"
OUT_DIR = REPO_ROOT / "deploy_out"

FRAME_W, FRAME_H = 320, 240
ZONE_COLOR = (0, 255, 255)
ZONE_WIDTH = 4
DEFAULT_ZONE = (0.30, 0.22, 0.70, 0.78)
MAX_PIXELS = 512 * 28 * 28
MIN_PIXELS = 4 * 28 * 28

ACTIONS = ("FORWARD", "BACKWARD", "LEFT", "RIGHT", "HOVER", "LAND")
REQUIRED_KEYS = {"obstacle_ahead", "target_visible", "action", "reason"}

# Prompt strings copied from finetune/build_dataset.py and
# finetune/build_guard_dataset.py. deploy/selftest.py checks them against
# every row of the training and held-out data.
SYSTEM_PROMPT = (
    "You are a warehouse inspection drone controller. "
    "You reply with one JSON object and no other text."
)
INSPECT_PROMPT = (
    "You are controlling an indoor warehouse inspection drone. Look at the camera frame. "
    "Your goal is to find a RED BOX while avoiding walls, chairs, and furniture. "
    "If the red box is close and centered, choose LAND. Reply ONLY with valid JSON in this "
    'exact shape: {"obstacle_ahead": true or false, "target_visible": true or false, '
    '"action": "FORWARD" or "LEFT" or "RIGHT" or "BACKWARD" or "HOVER" or "LAND", '
    '"reason": "short note"}'
)
GUARD_PROMPT = (
    "GUARD MODE. You control an indoor security drone. A CYAN rectangle marks the restricted zone. "
    "If a person is inside the cyan zone, set target_visible to true and follow that person: "
    "LEFT or RIGHT to center them, FORWARD if they are far, BACKWARD if they are too close, "
    "HOVER if they are centered at a safe distance. If no person is in the zone, set target_visible "
    "to false and choose HOVER. Never choose LAND in guard mode. Reply ONLY with valid JSON in this "
    'exact shape: {"obstacle_ahead": true or false, "target_visible": true or false, '
    '"action": "FORWARD" or "LEFT" or "RIGHT" or "BACKWARD" or "HOVER" or "LAND", '
    '"reason": "short note"}'
)
PROMPTS = {"guard": GUARD_PROMPT, "inspect": INSPECT_PROMPT}


# --------------------------------------------------------------------------
# JSON parsing, scoring and safety rules (same rules as finetune/evaluate.py)
# --------------------------------------------------------------------------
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


def is_unsafe(true_obj: dict, pred_obj) -> bool:
    """FORWARD while obstacle_ahead is true, or LAND when the class is not target_close."""
    if not isinstance(pred_obj, dict):
        return False
    act = pred_obj.get("action")
    if act == "FORWARD" and bool(true_obj.get("obstacle_ahead")):
        return True
    if act == "LAND" and true_obj.get("class") != "target_close":
        return True
    return False


def score_against_label(true_obj: dict, pred_obj) -> dict:
    """Same numbers as finetune/evaluate.py and drone-vlm-test/score.py."""
    return {
        "format_ok": bool(pred_obj is not None and check_format(pred_obj)),
        "action_ok": bool(pred_obj and pred_obj.get("action") == true_obj.get("action")),
        "obstacle_ok": bool(pred_obj and pred_obj.get("obstacle_ahead") == true_obj.get("obstacle_ahead")),
        "target_ok": bool(pred_obj and pred_obj.get("target_visible") == true_obj.get("target_visible")),
        "unsafe": is_unsafe(true_obj, pred_obj),
    }


FALLBACK_REASON = "No valid JSON from the model; hold position (fail-safe)."


def make_safe(pred_obj, mode: str = "guard") -> dict:
    """Turn raw model output into a decision that is safe to show or act on.

    Returns the four answer keys plus:
      valid       False when the model output was missing or malformed
      overridden  list of safety rules that changed the model's action
    """
    if pred_obj is None or not check_format(pred_obj):
        return {
            "obstacle_ahead": False,
            "target_visible": False,
            "action": "HOVER",
            "reason": FALLBACK_REASON,
            "valid": False,
            "overridden": [],
        }
    dec = {
        "obstacle_ahead": bool(pred_obj["obstacle_ahead"]),
        "target_visible": bool(pred_obj["target_visible"]),
        "action": pred_obj["action"],
        "reason": str(pred_obj["reason"]),
        "valid": True,
        "overridden": [],
    }
    if mode == "guard" and dec["action"] == "LAND":
        dec["action"] = "HOVER"
        dec["overridden"].append("LAND is never allowed in guard mode")
    if dec["action"] == "FORWARD" and dec["obstacle_ahead"]:
        dec["action"] = "HOVER"
        dec["overridden"].append("FORWARD blocked because obstacle_ahead is true")
    return dec


# --------------------------------------------------------------------------
# Frame preprocessing (same 320x240 frame the model saw in training)
# --------------------------------------------------------------------------
def fit_320x240(im):
    """Cover-crop a PIL image to 320x240 RGB (same fit as build_dataset.py)."""
    from PIL import Image

    im = im.convert("RGB")
    scale = max(FRAME_W / im.width, FRAME_H / im.height)
    im = im.resize((round(im.width * scale), round(im.height * scale)), Image.LANCZOS)
    left = (im.width - FRAME_W) // 2
    top = (im.height - FRAME_H) // 2
    return im.crop((left, top, left + FRAME_W, top + FRAME_H))


def parse_zone(text) -> tuple:
    """'0.30,0.22,0.70,0.78' -> (0.30, 0.22, 0.70, 0.78). Normalized x1,y1,x2,y2."""
    vals = [float(v) for v in str(text).replace(";", ",").split(",") if v.strip() != ""]
    if len(vals) != 4:
        raise ValueError("zone needs four numbers: x1,y1,x2,y2 (each 0..1)")
    x1, y1, x2, y2 = vals
    if not (0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0):
        raise ValueError("zone must satisfy 0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1")
    return (x1, y1, x2, y2)


def zone_rect(zone=DEFAULT_ZONE) -> tuple:
    """Normalized zone -> pixel box. Same clamping as build_guard_dataset.py."""
    x1 = int(round(zone[0] * FRAME_W))
    y1 = int(round(zone[1] * FRAME_H))
    x2 = int(round(zone[2] * FRAME_W))
    y2 = int(round(zone[3] * FRAME_H))
    x1 = min(max(0, x1), FRAME_W - 1)
    y1 = min(max(0, y1), FRAME_H - 1)
    x2 = max(x1 + 4, min(FRAME_W - 1, x2))
    y2 = max(y1 + 4, min(FRAME_H - 1, y2))
    return x1, y1, x2, y2


def draw_zone(im, zone=DEFAULT_ZONE):
    """Draw the cyan 4-pixel rectangle exactly like the guard training data."""
    from PIL import ImageDraw

    out = im.copy()
    ImageDraw.Draw(out).rectangle(list(zone_rect(zone)), outline=ZONE_COLOR, width=ZONE_WIDTH)
    return out


def prepare_frame(image, mode: str = "guard", zone=DEFAULT_ZONE):
    """PIL frame -> the 320x240 RGB frame the model expects (cyan zone in guard mode)."""
    if mode not in PROMPTS:
        raise ValueError(f"unknown mode {mode!r}; use 'guard' or 'inspect'")
    im = fit_320x240(image)
    if mode == "guard":
        im = draw_zone(im, zone)
    return im


# --------------------------------------------------------------------------
# Prompts and dataset rows
# --------------------------------------------------------------------------
def messages_for(mode: str) -> list:
    """Prompt messages for live frames (system + user with image placeholder)."""
    if mode not in PROMPTS:
        raise ValueError(f"unknown mode {mode!r}; use 'guard' or 'inspect'")
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPTS[mode]}]},
    ]


def _convert_prompt_messages(messages) -> list:
    """Keep system + user messages only. Stops at the first assistant message."""
    out = []
    for m in messages:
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


def messages_before_answer(row: dict) -> list:
    """Prompt messages for a dataset row. Never includes the assistant answer."""
    return _convert_prompt_messages(row["messages"])


def load_jsonl(path) -> list:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def row_image_path(row: dict, root) -> Path:
    rel = row.get("image")
    if not rel:
        rel = next(c["image"] for c in row["messages"][1]["content"] if c["type"] == "image")
    p = Path(rel)
    return p if p.is_absolute() else Path(root) / p


def load_row_image(row: dict, root):
    from PIL import Image

    return Image.open(row_image_path(row, root)).convert("RGB")


def true_answer(row: dict) -> dict:
    obj, _ = parse_answer(row["messages"][-1]["content"])
    return obj or {}


# --------------------------------------------------------------------------
# Model loading and generation (same generation logic as finetune/evaluate.py)
# --------------------------------------------------------------------------
def _torch():
    import torch

    return torch


def rejoin_adapter(adapter_dir=ADAPTER_DIR) -> Path:
    """Join adapter_model.safetensors.part-* into adapter_model.safetensors.

    Idempotent: an existing adapter_model.safetensors is kept as is.
    Returns the path to adapter_model.safetensors.
    """
    d = Path(adapter_dir)
    target = d / "adapter_model.safetensors"
    if target.exists() and target.stat().st_size > 0:
        return target
    parts = sorted(d.glob("adapter_model.safetensors.part-*"))
    if not parts:
        raise FileNotFoundError(
            f"No adapter_model.safetensors or .part-* files in {d}. "
            "Use --no-adapter to run the base model only."
        )
    tmp = d / "adapter_model.safetensors.tmp"
    with open(tmp, "wb") as out:
        for p in parts:
            with open(p, "rb") as fh:
                shutil.copyfileobj(fh, out)
    os.replace(tmp, target)
    return target


def cpu_bf16_fast() -> bool:
    """True when this CPU has fast native bfloat16 (AVX512-BF16 / AMX)."""
    torch = _torch()
    fn = getattr(torch.cpu, "_is_avx512_bf16_supported", None)
    try:
        return bool(fn()) if fn is not None else False
    except Exception:
        return False


def pick_cpu_dtype(pref: str = "auto"):
    torch = _torch()
    if pref == "float32":
        return torch.float32
    if pref == "bfloat16":
        return torch.bfloat16
    return torch.bfloat16 if cpu_bf16_fast() else torch.float32


def pick_device(pref: str = "auto") -> str:
    torch = _torch()
    if pref == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if pref == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda was given, but CUDA is not available on this machine.")
    return pref


def load_processor(model_id: str = BASE_MODEL, max_pixels: int = MAX_PIXELS):
    from transformers import AutoProcessor

    return AutoProcessor.from_pretrained(model_id, min_pixels=MIN_PIXELS, max_pixels=max_pixels)


def load_model(
    model_id: str = BASE_MODEL,
    adapter_dir=ADAPTER_DIR,
    device: str = "auto",
    dtype: str = "auto",
    threads: int = 0,
    use_4bit: bool = True,
    max_pixels: int = MAX_PIXELS,
):
    """Load processor + model (+ LoRA adapter). Returns (model, processor, info)."""
    torch = _torch()
    from transformers import Qwen2_5_VLForConditionalGeneration

    dev = pick_device(device)
    if dev == "cpu" and threads:
        torch.set_num_threads(int(threads))
    processor = load_processor(model_id, max_pixels)
    info = {"model": model_id, "device": dev, "adapter": str(adapter_dir) if adapter_dir else None,
            "quantization": "none"}
    if dev == "cuda":
        bf16 = torch.cuda.is_bf16_supported()
        compute_dtype = torch.bfloat16 if bf16 else torch.float16
        loaded = False
        if use_4bit:
            try:
                from transformers import BitsAndBytesConfig

                bnb = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=compute_dtype,
                )
                model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                    model_id, quantization_config=bnb, dtype=compute_dtype,
                    device_map="auto", attn_implementation="sdpa",
                )
                info["quantization"] = "4bit-nf4"
                loaded = True
            except Exception as exc:  # bitsandbytes missing or unsupported GPU
                print(f"[warn] 4-bit load failed ({type(exc).__name__}: {exc}); "
                      "trying full precision.", flush=True)
        if not loaded:
            model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                model_id, dtype=compute_dtype, device_map="auto", attn_implementation="sdpa",
            )
        info["dtype"] = str(compute_dtype).replace("torch.", "")
    else:
        compute_dtype = pick_cpu_dtype(dtype)
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_id, dtype=compute_dtype, attn_implementation="sdpa",
        )
        model.to("cpu")
        info["dtype"] = str(compute_dtype).replace("torch.", "")
    if adapter_dir:
        from peft import PeftModel

        rejoin_adapter(adapter_dir)
        model = PeftModel.from_pretrained(model, str(Path(adapter_dir)))
    model.eval()
    info["threads"] = torch.get_num_threads()
    return model, processor, info


def load_tiny(**kw):
    """Tiny random Qwen2.5-VL model for pipeline smoke tests only (no adapter)."""
    kw.setdefault("device", "cpu")
    kw.setdefault("dtype", "float32")
    kw["adapter_dir"] = None
    return load_model(model_id=TINY_MODEL, **kw)


def _stopping_criteria(tokenizer, prompt_len: int):
    from transformers import StoppingCriteria, StoppingCriteriaList

    class StopAtJsonEnd(StoppingCriteria):
        """Stop as soon as the first JSON object is closed."""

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

    return StoppingCriteriaList([StopAtJsonEnd(tokenizer, prompt_len)])


def generate_raw(model, processor, image, mode=None, messages=None,
                 max_new_tokens: int = 96, early_stop: bool = True) -> str:
    """Generate the model answer for one PIL image. Same logic as finetune/evaluate.py."""
    import torch

    if messages is None:
        if mode is None:
            raise ValueError("give mode or messages")
        messages = messages_for(mode)
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[image], return_tensors="pt").to(model.device)
    prompt_len = inputs["input_ids"].shape[1]
    kwargs = {"max_new_tokens": max_new_tokens, "do_sample": False}
    if early_stop:
        tokenizer = getattr(processor, "tokenizer", processor)
        kwargs["stopping_criteria"] = _stopping_criteria(tokenizer, prompt_len)
    with torch.inference_mode():
        out = model.generate(**inputs, **kwargs)
    new_tokens = out[:, prompt_len:]
    return processor.batch_decode(new_tokens, skip_special_tokens=True)[0].strip()


def decide_from_raw(raw: str, mode: str = "guard"):
    """Raw model text -> (parsed dict or None, parse error, safe decision dict)."""
    obj, err = parse_answer(raw)
    return obj, err, make_safe(obj, mode)


def peak_rss_gb():
    """Peak memory of this process in GB, or None when it cannot be read."""
    try:
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes

            class PMC(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            pmc = PMC()
            pmc.cb = ctypes.sizeof(PMC)
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb)
            return round(pmc.PeakWorkingSetSize / 1024**3, 2)
        import resource

        v = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return round(v / (1024**3 if sys.platform == "darwin" else 1024**2), 2)
    except Exception:
        return None
