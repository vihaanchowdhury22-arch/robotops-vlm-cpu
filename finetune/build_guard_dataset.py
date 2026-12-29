"""Add a GUARD MODE person-tracking task to the RobotOps Qwen dataset.

Source data: abhinand4as/people-luggage-detection on Hugging Face (CC BY 4.0).
It has 1,993 CCTV-style images with person bounding boxes (2 classes: luggage=0,
person=1).  We read the small HF parquet files for metadata and download only the
selected images from the Hub.

Guard task
----------
A cyan rectangle is drawn on the 320x240 frame.  It marks the restricted space.
The model must answer with the same 4-key JSON as the inspection task:
  * target_visible = true only when a person is inside the cyan zone.
  * action = LEFT / RIGHT to center that person, FORWARD when the person is far,
    BACKWARD when the person is too close, HOVER when centered at a safe distance.
  * if the zone is empty, or a person is outside the zone: target_visible=false,
    action=HOVER.
  * obstacle_ahead is false for the guard examples (no obstacle labels exist in
    this source); the old inspection data still teaches obstacle avoidance.

The script runs after the normal build_dataset.py.  It rewrites dataset_train and
dataset_heldout as mixed (legacy + guard) files and also keeps the separate
old/guard held-out files.  Every row gets "task": "legacy" or "guard".

Usage:
  python build_guard_dataset.py --out dataset_guard --hf-dir hf_guard \
      --old-train 140 --guard-train 300 --guard-heldout 64
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO

from PIL import Image, ImageDraw, ImageEnhance

W, H = 320, 240
HF_DATASET = "abhinand4as/people-luggage-detection"
HF_RESOLVE = f"https://huggingface.co/datasets/{HF_DATASET}/resolve/main/"
SYSTEM = (
    "You are a warehouse inspection drone controller. "
    "You reply with one JSON object and no other text."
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

CLASS_ACTION = {
    "intruder_left": "LEFT",
    "intruder_right": "RIGHT",
    "intruder_far": "FORWARD",
    "intruder_close": "BACKWARD",
    "intruder_centered": "HOVER",
    "person_outside_zone": "HOVER",
    "zone_empty": "HOVER",
}
REASONS = {
    "intruder_left": "Person in the cyan zone is left of center; turn LEFT to track.",
    "intruder_right": "Person in the cyan zone is right of center; turn RIGHT to track.",
    "intruder_far": "Person in the cyan zone is far; move FORWARD to track.",
    "intruder_close": "Person in the cyan zone is too close; move BACKWARD.",
    "intruder_centered": "Person in the cyan zone is centered; HOVER and track.",
    "person_outside_zone": "Person is outside the cyan zone; HOVER and watch.",
    "zone_empty": "Cyan zone is empty; HOVER and watch.",
}
# Targets per official split.  The "close" class is rare in this source, so it
# gets a smaller share.  Totals: train 300, held-out 64.
TRAIN_TARGETS = {
    "intruder_left": 48,
    "intruder_right": 48,
    "intruder_centered": 48,
    "intruder_far": 42,
    "intruder_close": 20,
    "person_outside_zone": 52,
    "zone_empty": 42,
}
HELDOUT_TARGETS = {
    "intruder_left": 9,
    "intruder_right": 9,
    "intruder_centered": 9,
    "intruder_far": 8,
    "intruder_close": 8,
    "person_outside_zone": 13,
    "zone_empty": 8,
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


def make_record(rel_image: str, label: dict, split: str, task: str, extra: dict | None = None) -> dict:
    ans = answer_json(label["obstacle_ahead"], label["target_visible"], label["action"], label["reason"])
    rec = {
        "messages": [
            {"role": "system", "content": SYSTEM},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": rel_image},
                    {"type": "text", "text": GUARD_PROMPT},
                ],
            },
            {"role": "assistant", "content": ans},
        ],
        "image": rel_image,
        "class": label["klass"],
        "split": split,
        "task": task,
    }
    if extra:
        rec.update(extra)
    return rec


def read_parquet_rows(path: str) -> list:
    import pyarrow.parquet as pq

    return pq.read_table(path).to_pylist()


def rel_path(raw: str) -> str:
    """HF parquet path is hf://datasets/<name>@<sha>/<split>/<file>; return split/file."""
    if "people-luggage-detection@" in raw:
        return raw.split("people-luggage-detection@", 1)[1].split("/", 1)[1]
    if raw.startswith("hf://datasets/"):
        return raw.split("/", 4)[-1]
    return raw.lstrip("/")


def person_boxes(row: dict) -> list:
    """Person boxes (category 1) in resized 320x240 pixel coordinates."""
    out = []
    iw = float(row.get("width") or 1)
    ih = float(row.get("height") or 1)
    obj = row.get("objects") or {}
    for box, cat in zip(obj.get("bbox") or [], obj.get("category") or []):
        if int(cat) != 1:
            continue
        x, y, w, h = [float(v) for v in box]
        x1, x2 = x * W / iw, (x + w) * W / iw
        y1, y2 = y * H / ih, (y + h) * H / ih
        x1, x2 = max(0.0, x1), min(float(W), x2)
        y1, y2 = max(0.0, y1), min(float(H), y2)
        if x2 - x1 >= 8 and y2 - y1 >= 8:
            out.append((x1, y1, x2, y2))
    return out


def classify_person(person: tuple) -> str:
    x1, y1, x2, y2 = person
    cx = (x1 + x2) / 2.0
    hf = (y2 - y1) / H
    if cx < 0.38 * W:
        return "intruder_left"
    if cx > 0.62 * W:
        return "intruder_right"
    if hf < 0.22:
        return "intruder_far"
    if hf > 0.62:
        return "intruder_close"
    return "intruder_centered"


def zone_around(person: tuple, rng: random.Random) -> tuple:
    x1, y1, x2, y2 = person
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    zw = rng.uniform(0.30, 0.42) * W
    zh = rng.uniform(0.36, 0.56) * H
    jx = rng.uniform(-0.04, 0.04) * W
    jy = rng.uniform(-0.03, 0.03) * H
    zx = min(max(0.0, cx - zw / 2.0 + jx), W - zw)
    zy = min(max(0.0, cy - zh / 2.0 + jy), H - zh)
    return (zx, zy, zx + zw, zy + zh)


def inside(px: float, py: float, zone: tuple) -> bool:
    zx1, zy1, zx2, zy2 = zone
    return zx1 <= px <= zx2 and zy1 <= py <= zy2


def zone_away(persons: list, rng: random.Random) -> tuple | None:
    """Random zone that contains no person center. Returns None if none found."""
    zw = rng.uniform(0.28, 0.38) * W
    zh = rng.uniform(0.34, 0.52) * H
    for _ in range(50):
        zx = rng.uniform(0.0, W - zw)
        zy = rng.uniform(0.0, H - zh)
        zone = (zx, zy, zx + zw, zy + zh)
        ok = True
        for p in persons:
            cx, cy = (p[0] + p[2]) / 2.0, (p[1] + p[3]) / 2.0
            if inside(cx, cy, zone):
                ok = False
                break
        if ok:
            return zone
    return None


def covered(person: tuple, zone: tuple) -> float:
    """Fraction of the person box that lies inside the zone."""
    x1, y1, x2, y2 = person
    ow = max(0.0, min(x2, zone[2]) - max(x1, zone[0]))
    oh = max(0.0, min(y2, zone[3]) - max(y1, zone[1]))
    return ow * oh / ((x2 - x1) * (y2 - y1))


def clip_id(path: str) -> str:
    """Video clip a frame came from (name_mp4-0004...), else the file name."""
    name = path.split("/")[-1]
    m = re.match(r"(.*?_mp4)-\d+", name)
    return m.group(1) if m else name


def label_dict(klass: str) -> dict:
    return {
        "klass": klass,
        "obstacle_ahead": False,
        "target_visible": klass.startswith("intruder_"),
        "action": CLASS_ACTION[klass],
        "reason": REASONS[klass],
    }


def candidates_for_row(row: dict, rng: random.Random) -> list:
    """Possible (class, zone) labels for this row. At most 2 tries: inside, outside."""
    persons = person_boxes(row)
    if not persons:
        zw, zh = rng.uniform(0.30, 0.42) * W, rng.uniform(0.36, 0.56) * H
        zx = rng.uniform(0.0, W - zw)
        zy = rng.uniform(0.0, H - zh)
        return [("zone_empty", (zx, zy, zx + zw, zy + zh))]
    out = []
    # Inside attempt: pick a random person and put the zone around them.
    p = rng.choice(persons)
    z_in = zone_around(p, rng)
    # Skip if a second person is also in the zone: the correct action would be ambiguous.
    if sum(inside((q[0] + q[2]) / 2.0, (q[1] + q[3]) / 2.0, z_in) for q in persons) == 1:
        out.append((classify_person(p), z_in))
    # Outside attempt: person visible, zone away from every person.
    z = zone_away(persons, rng)
    # A person mostly drawn inside the zone must not be labelled "outside".
    if z is not None and all(covered(q, z) <= 0.25 for q in persons):
        out.append(("person_outside_zone", z))
    return out


def collect_rows(rows: list, targets: dict, split: str, rng: random.Random) -> list:
    """Pick rows for each target class from the official split (disjoint pools)."""
    remaining = Counter(targets)
    order = list(range(len(rows)))
    rng.shuffle(order)
    chosen = []
    for idx in order:
        if not remaining:
            break
        cands = candidates_for_row(rows[idx], rng)
        picked = None
        for klass, zone in cands:
            if remaining.get(klass, 0) > 0:
                picked = (klass, zone)
                break
        if picked is None:
            continue
        klass, zone = picked
        remaining[klass] -= 1
        chosen.append({"row": rows[idx], "class": klass, "zone": zone, "split": split})
    if any(remaining.values()):
        print(f"[warn] {split}: could not fill targets {dict(remaining)}", flush=True)
    print(f"[{split}] picked {len(chosen)} guard images: {dict(Counter(c['class'] for c in chosen))}", flush=True)
    return chosen


def download_one(rel: str) -> bytes:
    url = HF_RESOLVE + urllib.parse.quote(rel)
    req = urllib.request.Request(url, headers={"User-Agent": "RobotOps-data-builder/1.0"})
    with urllib.request.urlopen(req, timeout=90) as fh:
        return fh.read()


def render_one(item: dict, out_dir: str, prefix: str, idx: int, rng: random.Random) -> dict | None:
    rel = rel_path(item["row"]["image"]["path"])
    try:
        data = download_one(rel)
    except Exception as exc:
        print(f"[warn] download failed {rel}: {type(exc).__name__}: {exc}", flush=True)
        return None
    try:
        im = Image.open(BytesIO(data)).convert("RGB").resize((W, H), Image.LANCZOS)
    except Exception as exc:
        print(f"[warn] decode failed {rel}: {type(exc).__name__}: {exc}", flush=True)
        return None
    # Small photometric augmentation only; geometry stays valid for the zone/person labels.
    if rng.random() < 0.6:
        im = ImageEnhance.Brightness(im).enhance(rng.uniform(0.85, 1.15))
    if rng.random() < 0.6:
        im = ImageEnhance.Contrast(im).enhance(rng.uniform(0.85, 1.15))
    draw = ImageDraw.Draw(im)
    zx1, zy1, zx2, zy2 = [int(round(v)) for v in item["zone"]]
    zx2 = max(zx1 + 4, min(W - 1, zx2))
    zy2 = max(zy1 + 4, min(H - 1, zy2))
    draw.rectangle([zx1, zy1, zx2, zy2], outline=(0, 255, 255), width=4)
    name = f"{prefix}_{idx:03d}.jpg"
    out_path = os.path.join(out_dir, "images", name)
    im.save(out_path, quality=88)
    label = label_dict(item["class"])
    rec = make_record(
        "images/" + name,
        label,
        item["split"],
        "guard",
        extra={
            "source": f"hf:{HF_DATASET}:{rel}",
            "zone": [round(zx1 / W, 4), round(zy1 / H, 4), round(zx2 / W, 4), round(zy2 / H, 4)],
        },
    )
    rec["_download_rel"] = rel
    return rec


def build_guard(parquet_dir: str, train_n: int, heldout_n: int, out_dir: str, rng: random.Random,
                train_targets_override: dict | None = None,
                exclude_clips: set | None = None) -> tuple:
    train_path = os.path.join(parquet_dir, "train.parquet")
    val_path = os.path.join(parquet_dir, "validation.parquet")
    test_path = os.path.join(parquet_dir, "test.parquet")
    for p in (train_path, val_path, test_path):
        if not os.path.isfile(p):
            raise FileNotFoundError(f"missing {p}")
    rows_train = read_parquet_rows(train_path)
    rows_held = read_parquet_rows(val_path) + read_parquet_rows(test_path)
    if exclude_clips:
        # The official splits share video clips; keep evaluation clips out of training.
        before = len(rows_train)
        rows_train = [r for r in rows_train if clip_id(r["image"]["path"]) not in exclude_clips]
        print(f"excluded {before - len(rows_train)} train frames from evaluation clips", flush=True)
    print(
        f"HF rows: train={len(rows_train)} validation+test={len(rows_held)} | "
        f"targets train={sum(TRAIN_TARGETS.values())} heldout={sum(HELDOUT_TARGETS.values())}",
        flush=True,
    )

    def scale_targets(base: dict, n: int) -> dict:
        total = sum(base.values())
        if n <= 0:
            return {}
        if n == total:
            return dict(base)
        scaled = {k: max(1, int(round(v * n / total))) for k, v in base.items()}
        # fix rounding so the sum is exactly n
        while sum(scaled.values()) > n:
            k = max(scaled, key=lambda x: scaled[x])
            scaled[k] -= 1
        while sum(scaled.values()) < n:
            k = max(base, key=lambda x: base[x] * n / total - scaled[x])
            scaled[k] += 1
        return scaled

    if train_targets_override is not None:
        targets_train = dict(train_targets_override)
    else:
        targets_train = scale_targets(TRAIN_TARGETS, train_n) if train_n else {}
    targets_held = scale_targets(HELDOUT_TARGETS, heldout_n) if heldout_n else {}
    picked_train = collect_rows(rows_train, targets_train, "train", rng) if targets_train else []
    picked_held = collect_rows(rows_held, targets_held, "heldout", rng) if targets_held else []

    def fetch_render(items: list, prefix: str) -> list:
        if not items:
            return []
        # Download in parallel, then render sequentially (PIL only, fast) with per-item rng.
        rels = [rel_path(it["row"]["image"]["path"]) for it in items]
        cache = {}
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=8) as pool:
            futs = {pool.submit(download_one, rel): rel for rel in rels}
            for fut, rel in futs.items():
                try:
                    cache[rel] = fut.result()
                except Exception as exc:
                    print(f"[warn] download failed {rel}: {type(exc).__name__}: {exc}", flush=True)
        print(f"[{prefix}] downloaded {len(cache)}/{len(rels)} images in {time.time() - t0:.1f}s", flush=True)
        recs = []
        for i, it in enumerate(items):
            rel = rel_path(it["row"]["image"]["path"])
            data = cache.get(rel)
            if not data:
                continue
            try:
                im = Image.open(BytesIO(data)).convert("RGB").resize((W, H), Image.LANCZOS)
            except Exception as exc:
                print(f"[warn] decode failed {rel}: {type(exc).__name__}: {exc}", flush=True)
                continue
            if rng.random() < 0.6:
                im = ImageEnhance.Brightness(im).enhance(rng.uniform(0.85, 1.15))
            if rng.random() < 0.6:
                im = ImageEnhance.Contrast(im).enhance(rng.uniform(0.85, 1.15))
            draw = ImageDraw.Draw(im)
            zx1, zy1, zx2, zy2 = [int(round(v)) for v in it["zone"]]
            zx2 = max(zx1 + 4, min(W - 1, zx2))
            zy2 = max(zy1 + 4, min(H - 1, zy2))
            draw.rectangle([zx1, zy1, zx2, zy2], outline=(0, 255, 255), width=4)
            name = f"{prefix}_{len(recs):03d}.jpg"
            im.save(os.path.join(out_dir, "images", name), quality=88)
            label = label_dict(it["class"])
            rec = make_record(
                "images/" + name,
                label,
                it["split"],
                "guard",
                extra={
                    "source": f"hf:{HF_DATASET}:{rel}",
                    "zone": [round(zx1 / W, 4), round(zy1 / H, 4), round(zx2 / W, 4), round(zy2 / H, 4)],
                },
            )
            recs.append(rec)
        print(f"[{prefix}] rendered {len(recs)} guard records", flush=True)
        return recs

    guard_train = fetch_render(picked_train, "guard_train")
    guard_heldout = fetch_render(picked_held, "guard_heldout")
    return guard_train, guard_heldout


def subsample_balanced(rows: list, n: int, rng: random.Random) -> list:
    if n <= 0 or n >= len(rows):
        return list(rows)
    groups = defaultdict(list)
    for r in rows:
        groups[r.get("class", "unknown")].append(r)
    for g in groups.values():
        rng.shuffle(g)
    out = []
    keys = sorted(groups)
    while len(out) < n:
        added = False
        for k in keys:
            if groups[k] and len(out) < n:
                out.append(groups[k].pop())
                added = True
        if not added:
            break
    return out


def dump(path: str, rows: list) -> None:
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=True) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="dataset folder already built by build_dataset.py")
    ap.add_argument("--hf-dir", required=True, help="folder with train/validation/test .parquet from HF")
    ap.add_argument("--old-train", type=int, default=140, help="old inspection train rows to keep (0=all)")
    ap.add_argument("--guard-train", type=int, default=300)
    ap.add_argument("--guard-heldout", type=int, default=64)
    ap.add_argument("--train-targets", default=None,
                    help="Optional class counts for guard train, e.g. intruder_left=28,intruder_close=20,...")
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--exclude-eval", default=None,
                    help="fixed eval JSONL; its video clips are removed from guard training")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    out_dir = args.out
    os.makedirs(os.path.join(out_dir, "images"), exist_ok=True)

    old_train_path = os.path.join(out_dir, "dataset_train.jsonl")
    old_held_path = os.path.join(out_dir, "dataset_heldout.jsonl")
    old_bench_path = os.path.join(out_dir, "benchmark.jsonl")
    old_train = [json.loads(line) for line in open(old_train_path) if line.strip()]
    old_held = [json.loads(line) for line in open(old_held_path) if line.strip()]
    old_bench = [json.loads(line) for line in open(old_bench_path) if line.strip()] if os.path.isfile(old_bench_path) else []
    for r in old_train + old_held + old_bench:
        r["task"] = "legacy"

    old_train_keep = subsample_balanced(old_train, args.old_train, rng) if args.old_train else old_train
    override = None
    if args.train_targets:
        override = {}
        for part in args.train_targets.split(","):
            k, v = part.split("=", 1)
            override[k.strip()] = int(v)
    exclude = set()
    if args.exclude_eval:
        with open(args.exclude_eval) as f:
            for line in f:
                source = json.loads(line).get("source") if line.strip() else None
                if source:
                    exclude.add(clip_id(source))
    guard_train, guard_held = build_guard(
        args.hf_dir, args.guard_train, args.guard_heldout, out_dir, rng, override, exclude
    )

    train = old_train_keep + guard_train
    heldout = old_held + guard_held
    rng.shuffle(train)
    rng.shuffle(heldout)

    dump(os.path.join(out_dir, "dataset_train.jsonl"), train)
    dump(os.path.join(out_dir, "dataset_heldout.jsonl"), heldout)
    dump(os.path.join(out_dir, "dataset_all.jsonl"), train + heldout)
    dump(os.path.join(out_dir, "dataset_old_heldout.jsonl"), old_held)
    dump(os.path.join(out_dir, "dataset_guard_train.jsonl"), guard_train)
    dump(os.path.join(out_dir, "dataset_guard_heldout.jsonl"), guard_held)

    stats = {
        "total_pairs": len(train) + len(heldout),
        "train": len(train),
        "heldout": len(heldout),
        "benchmark_frames": len(old_bench),
        "train_by_task": dict(Counter(r["task"] for r in train)),
        "heldout_by_task": dict(Counter(r["task"] for r in heldout)),
        "train_by_task_class": {
            task: dict(Counter(r["class"] for r in train if r["task"] == task))
            for task in sorted({r["task"] for r in train})
        },
        "heldout_by_task_class": {
            task: dict(Counter(r["class"] for r in heldout if r["task"] == task))
            for task in sorted({r["task"] for r in heldout})
        },
        "guard_source": HF_DATASET,
        "guard_license": "CC BY 4.0",
        "guard_note": "official train split for guard train; official validation+test for guard held-out",
    }
    json.dump(stats, open(os.path.join(out_dir, "stats.json"), "w"), indent=1)
    print(json.dumps(stats, indent=1), flush=True)


if __name__ == "__main__":
    main()
