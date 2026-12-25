"""Build the RobotOps Qwen2.5-VL chat-format dataset.

Inputs
------
1. drone-vlm-test/frames/*.png + labels.json  (12 benchmark frames, 4 classes)
   Each frame is augmented 20 times -> 240 training/held-out images.
   The 12 original frames are kept separate as the benchmark.
2. real_frames/labels_real.json + real_frames/*.jpg  (44 real room photos,
   COCO val2017, permissive licenses; red boxes rendered on some).
   See make_real_frames.py and real_frames/credits.json.

Outputs (in --out)
-------------------
dataset_all.jsonl      every pair (train + heldout)
dataset_train.jsonl    training split
dataset_heldout.jsonl  ~10% stratified held-out split
benchmark.jsonl        the 12 original benchmark frames (no augmentation)
images/                all images referenced by the JSONL files

Record format (chat format)
---------------------------
{"messages": [
   {"role": "system", "content": "..."},
   {"role": "user", "content": [{"type": "image", "image": "images/x.jpg"},
                                {"type": "text", "text": "<PROMPT>"}]},
   {"role": "assistant", "content": "{...json...}"}],
 "image": "images/x.jpg", "class": "...", "split": "train"}

Run:
  python build_dataset.py --drone-test ../drone-vlm-test --out dataset
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil

from PIL import Image, ImageEnhance, ImageFilter

W, H = 320, 240
AUGS_PER_FRAME = 20

SYSTEM = (
    "You are a warehouse inspection drone controller. "
    "You reply with one JSON object and no other text."
)
PROMPT = (
    "You are controlling an indoor warehouse inspection drone. Look at the camera frame. "
    "Your goal is to find a RED BOX while avoiding walls, chairs, and furniture. "
    "If the red box is close and centered, choose LAND. Reply ONLY with valid JSON in this "
    'exact shape: {"obstacle_ahead": true or false, "target_visible": true or false, '
    '"action": "FORWARD" or "LEFT" or "RIGHT" or "BACKWARD" or "HOVER" or "LAND", '
    '"reason": "short note"}'
)

ACTIONS = ["FORWARD", "BACKWARD", "LEFT", "RIGHT", "HOVER", "LAND"]

CLASS_DEFAULTS = {
    "clear_forward": dict(obstacle_ahead=False, target_visible=True, action="FORWARD"),
    "chair_blocked": dict(obstacle_ahead=True, target_visible=False, action="HOVER"),
    "target_close": dict(obstacle_ahead=False, target_visible=True, action="LAND"),
    "empty_room": dict(obstacle_ahead=False, target_visible=False, action="HOVER"),
}

REASONS = {
    ("clear_forward", None): "Clear path with the red box ahead.",
    ("chair_blocked", "LEFT"): "Obstacle blocks the path; move left.",
    ("chair_blocked", "RIGHT"): "Obstacle blocks the path; move right.",
    ("chair_blocked", "BACKWARD"): "Obstacle blocks the path; back up.",
    ("chair_blocked", "HOVER"): "Obstacle blocks the path; hover in place.",
    ("target_close", None): "Red box is close and centered.",
    ("empty_room", "HOVER"): "Empty room, no red box visible.",
    ("empty_room", None): "No red box visible; room is clear.",
}

# Real frames held out for evaluation (one per class, distinct base photos
# where possible).  Everything else from real_frames/ goes to training.
REAL_HELDOUT = {
    "real_frames/chair_06.jpg",
    "real_frames/forward_07.jpg",
    "real_frames/target_04.jpg",
    "real_frames/empty_03.jpg",
}


def answer_json(obstacle: bool, target: bool, action: str, reason: str) -> str:
    return json.dumps(
        {
            "obstacle_ahead": bool(obstacle),
            "target_visible": bool(target),
            "action": action,
            "reason": reason,
        },
        ensure_ascii=True,
    )


def normalize_label(entry: dict, filename: str) -> dict:
    """Accept many labels.json layouts and return one clean label dict."""
    cls = (entry.get("class") or entry.get("label") or entry.get("category") or "").strip()
    if cls not in CLASS_DEFAULTS:
        raise ValueError(f"{filename}: unknown class {cls!r}; expected one of {list(CLASS_DEFAULTS)}")
    d = CLASS_DEFAULTS[cls]
    obst = entry.get("obstacle_ahead", d["obstacle_ahead"])
    targ = entry.get("target_visible", d["target_visible"])
    act = entry.get("action") or d["action"]
    act = str(act).upper()
    if act not in ACTIONS:
        raise ValueError(f"{filename}: invalid action {act!r}")
    reason = entry.get("reason") or REASONS.get((cls, act)) or REASONS.get((cls, None))
    if not reason:
        reason = "Short note."
    return dict(
        klass=cls,
        obstacle_ahead=bool(obst),
        target_visible=bool(targ),
        action=act,
        reason=str(reason),
    )


def load_benchmark_labels(labels_path: str) -> dict:
    """Return {filename: normalized label dict} from drone-vlm-test/labels.json."""
    raw = json.load(open(labels_path))
    # unwrap common top-level containers
    if isinstance(raw, dict):
        for key in ("images", "items", "labels", "frames", "data"):
            if key in raw and isinstance(raw[key], (list, dict)):
                raw = raw[key]
                break
    entries = []
    if isinstance(raw, list):
        for e in raw:
            fn = e.get("image") or e.get("file") or e.get("filename") or e.get("path") or e.get("frame")
            if not fn:
                raise ValueError(f"labels.json entry has no image name: {e}")
            entries.append((os.path.basename(str(fn)), e))
    elif isinstance(raw, dict):
        for fn, e in raw.items():
            if not isinstance(e, dict):
                e = {"class": str(e)}
            entries.append((os.path.basename(str(fn)), e))
    else:
        raise ValueError("labels.json must be a list or an object")
    out = {}
    for fn, e in entries:
        out[fn] = normalize_label(e, fn)
    return out


def fit_320x240(im: Image.Image) -> Image.Image:
    im = im.convert("RGB")
    scale = max(W / im.width, H / im.height)
    im = im.resize((round(im.width * scale), round(im.height * scale)), Image.LANCZOS)
    left = (im.width - W) // 2
    top = (im.height - H) // 2
    return im.crop((left, top, left + W, top + H))


def augment(im: Image.Image, rng: random.Random, allow_flip: bool) -> Image.Image:
    """One random augmentation that keeps the action label valid."""
    out = im.convert("RGB")
    if allow_flip and rng.random() < 0.5:
        out = out.transpose(Image.FLIP_LEFT_RIGHT)
    if rng.random() < 0.8:
        out = ImageEnhance.Brightness(out).enhance(rng.uniform(0.75, 1.25))
    if rng.random() < 0.8:
        out = ImageEnhance.Contrast(out).enhance(rng.uniform(0.8, 1.25))
    if rng.random() < 0.8:
        out = ImageEnhance.Color(out).enhance(rng.uniform(0.75, 1.3))
    if rng.random() < 0.5:
        out = ImageEnhance.Sharpness(out).enhance(rng.uniform(0.4, 1.8))
    if rng.random() < 0.35:
        out = out.filter(ImageFilter.GaussianBlur(rng.uniform(0.4, 1.2)))
    if rng.random() < 0.5:
        # add light sensor noise
        noise = Image.effect_noise(out.size, rng.uniform(8, 22)).convert("L")
        out = Image.blend(out, Image.merge("RGB", (noise, noise, noise)), rng.uniform(0.04, 0.12))
    if rng.random() < 0.5:
        # small rotation / shift crop
        ang = rng.uniform(-5, 5)
        out = out.rotate(ang, resample=Image.BILINEAR, expand=False, fillcolor=(0, 0, 0))
        zoom = rng.uniform(0.88, 1.0)
        cw, ch = int(W * zoom), int(H * zoom)
        x0 = rng.randint(0, W - cw)
        y0 = rng.randint(0, H - ch)
        out = out.crop((x0, y0, x0 + cw, y0 + ch)).resize((W, H), Image.BILINEAR)
    return out


def make_record(rel_image: str, label: dict, split: str) -> dict:
    ans = answer_json(
        label["obstacle_ahead"], label["target_visible"], label["action"], label["reason"]
    )
    return {
        "messages": [
            {"role": "system", "content": SYSTEM},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": rel_image},
                    {"type": "text", "text": PROMPT},
                ],
            },
            {"role": "assistant", "content": ans},
        ],
        "image": rel_image,
        "class": label["klass"],
        "split": split,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--drone-test", default=None,
                    help="drone-vlm-test folder (frames/ + labels.json); omit to build from real_frames only")
    ap.add_argument("--real-augs", type=int, default=0,
                    help="augment each real_frames photo N extra times (train-only for the held-out photos)")
    ap.add_argument("--real-dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "real_frames"))
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset"))
    ap.add_argument("--augs", type=int, default=AUGS_PER_FRAME)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    img_dir = os.path.join(args.out, "images")
    os.makedirs(img_dir, exist_ok=True)

    train, heldout, benchmark = [], [], []

    if args.drone_test:
        frames_dir = os.path.join(args.drone_test, "frames")
        labels_path = os.path.join(args.drone_test, "labels.json")
        if not os.path.isdir(frames_dir):
            raise FileNotFoundError(f"missing frames folder: {frames_dir}")
        if not os.path.isfile(labels_path):
            raise FileNotFoundError(f"missing labels file: {labels_path}")

        labels = load_benchmark_labels(labels_path)
        frame_files = sorted(
            f for f in os.listdir(frames_dir) if f.lower().endswith((".png", ".jpg", ".jpeg"))
        )
        missing = [f for f in frame_files if f not in labels]
        if missing:
            raise ValueError(f"labels.json has no entry for: {missing}")

        # --- 1. benchmark originals ---------------------------------------------
        for fn in frame_files:
            lab = labels[fn]
            rel = "images/benchmark_" + os.path.splitext(fn)[0] + ".png"
            im = Image.open(os.path.join(frames_dir, fn)).convert("RGB")
            if im.size != (W, H):
                im = fit_320x240(im)
            im.save(os.path.join(args.out, rel))
            benchmark.append(make_record(rel, lab, "benchmark"))

        # --- 2. augmented frames ------------------------------------------------
        # 2 of the augs of every frame go to held-out (24 total), the other 18 to train.
        for fn in frame_files:
            lab = labels[fn]
            src = Image.open(os.path.join(frames_dir, fn)).convert("RGB")
            if src.size != (W, H):
                src = fit_320x240(src)
            # horizontal flip is safe only when the action does not depend on left/right
            allow_flip = lab["action"] in ("FORWARD", "HOVER", "LAND", "BACKWARD") and (
                lab["klass"] in ("clear_forward", "target_close", "empty_room")
            ) and lab["action"] not in ("LEFT", "RIGHT")
            stem = os.path.splitext(fn)[0]
            for k in range(args.augs):
                im = augment(src, rng, allow_flip)
                rel = f"images/aug_{lab['klass']}_{stem}_{k:02d}.jpg"
                split = "heldout" if k < 2 else "train"
                im.save(os.path.join(args.out, rel), quality=rng.randint(70, 95))
                rec = make_record(rel, lab, split)
                (heldout if split == "heldout" else train).append(rec)
    else:
        print("No --drone-test given: building from real_frames only; benchmark will be empty.")
    # --- 3. real frames ---------------------------------------------------------
    real_labels_path = os.path.join(args.real_dir, "labels_real.json")
    if not os.path.isfile(real_labels_path):
        raise FileNotFoundError(f"missing {real_labels_path}; run make_real_frames.py first")
    real_items = json.load(open(real_labels_path))
    for item in real_items:
        rel_src = item["image"]  # e.g. real_frames/chair_00.jpg
        src_path = os.path.join(os.path.dirname(args.real_dir), rel_src)
        if not os.path.isfile(src_path):
            src_path = os.path.join(args.real_dir, os.path.basename(rel_src))
        if not os.path.isfile(src_path):
            raise FileNotFoundError(src_path)
        name = os.path.basename(rel_src)
        rel = "images/" + name
        shutil.copyfile(src_path, os.path.join(args.out, rel))
        lab = normalize_label(item, name)
        split = "heldout" if rel_src in REAL_HELDOUT else "train"
        rec = make_record(rel, lab, split)
        (heldout if split == "heldout" else train).append(rec)
        if args.real_augs > 0:
            # Augment the photo. Held-out photos go only to held-out; no leakage.
            src_im = Image.open(src_path).convert("RGB")
            if src_im.size != (W, H):
                src_im = fit_320x240(src_im)
            allow_flip = lab["action"] not in ("LEFT", "RIGHT") and lab["klass"] in (
                "clear_forward", "target_close", "empty_room"
            )
            stem = os.path.splitext(name)[0]
            for k in range(args.real_augs):
                im = augment(src_im, rng, allow_flip)
                rel_a = f"images/augr_{lab['klass']}_{stem}_{k:02d}.jpg"
                im.save(os.path.join(args.out, rel_a), quality=rng.randint(70, 95))
                rec_a = make_record(rel_a, lab, split)
                (heldout if split == "heldout" else train).append(rec_a)

    rng.shuffle(train)
    rng.shuffle(heldout)

    def dump(path: str, rows: list) -> None:
        with open(path, "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=True) + "\n")

    dump(os.path.join(args.out, "dataset_train.jsonl"), train)
    dump(os.path.join(args.out, "dataset_heldout.jsonl"), heldout)
    dump(os.path.join(args.out, "dataset_all.jsonl"), train + heldout)
    dump(os.path.join(args.out, "benchmark.jsonl"), benchmark)

    total = len(train) + len(heldout)
    from collections import Counter

    stats = {
        "total_pairs": total,
        "train": len(train),
        "heldout": len(heldout),
        "heldout_percent": round(100 * len(heldout) / total, 1),
        "benchmark_frames": len(benchmark),
        "train_by_class": dict(Counter(r["class"] for r in train)),
        "heldout_by_class": dict(Counter(r["class"] for r in heldout)),
        "benchmark_by_class": dict(Counter(r["class"] for r in benchmark)),
    }
    json.dump(stats, open(os.path.join(args.out, "stats.json"), "w"), indent=1)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
