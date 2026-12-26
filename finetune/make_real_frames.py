"""Build the "real photo" part of the RobotOps VLM dataset.

Source: COCO val2017 (http://images.cocodataset.org/zips/val2017.zip and
annotations_trainval2017.zip).  Only images with permissive licenses are used:
CC BY 2.0/4.0, CC BY-SA, or "No known copyright restrictions".

What it does
------------
1. Takes real indoor photos that contain a chair in the path      -> chair_blocked
   (14 photos).
2. Takes real indoor photos with open floor and no blocking chair
   (16 photos).
   For each base photo it writes three 320x240 frames:
     - forward : a small red box rendered ahead on the floor  -> clear_forward
     - target  : a large, centered red box rendered close     -> target_close
     - empty   : the photo as-is (no red box)                 -> empty_room
3. Writes every frame as 320x240 JPEG into real_frames/ and a credits.json
   with source URL and license for each base photo.

Run:  python make_real_frames.py --coco-val DIR --ann JSON --out real_frames
"""
from __future__ import annotations

import argparse
import json
import os
import random

from PIL import Image, ImageDraw, ImageFilter

W, H = 320, 240

# (COCO file_name, class, action, target_visible, reason)
# Chosen by visual inspection of the frames; only permissive licenses.
CHAIR_PHOTOS = [
    ("000000029596.jpg", "LEFT",  False, "Armchair blocks the path; move left."),
    ("000000513688.jpg", "RIGHT", False, "Chair blocks the path; go right."),
    ("000000125778.jpg", "LEFT",  False, "Armchair blocks the path; turn left."),
    ("000000027620.jpg", "LEFT",  False, "Office chair blocks the path; go left."),
    ("000000039956.jpg", "LEFT",  False, "Chair blocks the path; move left."),
    ("000000319935.jpg", "RIGHT", False, "Armchair blocks the path; go right."),
    ("000000277197.jpg", "HOVER", False, "Chairs block the room; hover and re-plan."),
    ("000000458410.jpg", "LEFT",  False, "Chair blocks the path; move left."),
    # Added in round 2 (more rooms so an unseen chair photo generalizes better).
    ("000000228144.jpg", "HOVER", False, "Chairs block the room; hover and re-plan."),
    ("000000446522.jpg", "LEFT",  False, "Armchair blocks the path; move left."),
    ("000000189820.jpg", "RIGHT", False, "Office chair blocks the path; go right."),
    ("000000546964.jpg", "HOVER", False, "Chairs block the room; hover and re-plan."),
    ("000000293804.jpg", "LEFT",  False, "Chairs block the room; move left."),
    ("000000030213.jpg", "LEFT",  False, "Chair blocks the path; move left."),
]

# (COCO file_name) - open indoor floor, no blocking chair.
BASE_PHOTOS = [
    "000000366141.jpg",
    "000000001993.jpg",
    "000000313130.jpg",
    "000000156278.jpg",
    "000000218091.jpg",
    "000000010092.jpg",
    "000000560312.jpg",
    "000000565776.jpg",
    "000000365766.jpg",
    "000000007574.jpg",
    "000000445846.jpg",
    "000000031735.jpg",
    # Added in round 2 (more room types for forward / target / empty).
    "000000233825.jpg",
    "000000435880.jpg",
    "000000175364.jpg",
    "000000429598.jpg",
]


def fit_320x240(im: Image.Image) -> Image.Image:
    im = im.convert("RGB")
    scale = max(W / im.width, H / im.height)
    im = im.resize((round(im.width * scale), round(im.height * scale)), Image.LANCZOS)
    left = (im.width - W) // 2
    top = (im.height - H) // 2
    return im.crop((left, top, left + W, top + H))


def draw_red_box(im: Image.Image, cx: int, base_y: int, w: int, rng: random.Random) -> Image.Image:
    """Draw a shaded red cuboid standing on (cx, base_y), then soften it slightly."""
    h = int(w * rng.uniform(0.72, 0.95))
    dx = int(w * 0.20)
    dy = int(w * 0.16)
    overlay = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    left, right = cx - w // 2, cx + w // 2
    top = base_y - h
    # shadow on the floor
    d.ellipse([left - dx, base_y - h * 0.12, right + dx + 8, base_y + h * 0.16], fill=(0, 0, 0, 90))
    # top face
    d.polygon([(left, top), (left + dx, top - dy), (right + dx, top - dy), (right, top)], fill=(244, 72, 58, 255))
    # right face
    d.polygon([(right, top), (right + dx, top - dy), (right + dx, base_y - dy), (right, base_y)], fill=(138, 16, 14, 255))
    # front face
    d.polygon([(left, top), (right, top), (right, base_y), (left, base_y)], fill=(204, 28, 22, 255))
    # thin edge highlight
    d.line([(left, top), (right, top), (right, base_y)], fill=(255, 160, 150, 255), width=1)
    out = Image.alpha_composite(im.convert("RGBA"), overlay).convert("RGB")
    # blur just the box region a touch so it sits better in the photo
    box = out.crop((max(0, left - dx - 4), max(0, top - dy - 4), min(W, right + dx + 10), min(H, base_y + 12)))
    blurred = box.filter(ImageFilter.GaussianBlur(0.6))
    out.paste(blurred, (max(0, left - dx - 4), max(0, top - dy - 4)))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco-val", required=True, help="folder with val2017 images")
    ap.add_argument("--ann", required=True, help="instances_val2017.json")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "real_frames"))
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    ann = json.load(open(args.ann))
    by_file = {im["file_name"]: im for im in ann["images"]}
    lic_name = {l["id"]: l["name"] for l in ann["licenses"]}
    rng = random.Random(0)
    items = []
    credits = []

    def src_path(fn: str) -> str:
        return os.path.join(args.coco_val, fn)

    def add_credit(fn: str) -> None:
        im = by_file[fn]
        credits.append({
            "file": fn,
            "coco_id": im["id"],
            "flickr_url": im.get("flickr_url", ""),
            "license": lic_name.get(im["license"], str(im["license"])),
            "note": "Cropped/resized to 320x240; red box may be rendered synthetically.",
        })

    # 1) chair photos
    for i, (fn, action, target_visible, reason) in enumerate(CHAIR_PHOTOS):
        base = fit_320x240(Image.open(src_path(fn)))
        out = os.path.join(args.out, "chair_%02d.jpg" % i)
        base.save(out, quality=92)
        items.append({
            "image": "real_frames/chair_%02d.jpg" % i,
            "source": "coco_val2017:" + fn,
            "class": "chair_blocked",
            "obstacle_ahead": True,
            "target_visible": target_visible,
            "action": action,
            "reason": reason,
        })
        add_credit(fn)

    # 2) open-floor bases -> forward / target / empty
    for i, fn in enumerate(BASE_PHOTOS):
        base = fit_320x240(Image.open(src_path(fn)))
        add_credit(fn)
        # forward: small red box ahead, slightly off-centre
        fwd = draw_red_box(base.copy(), rng.randint(115, 205), rng.randint(168, 190), rng.randint(36, 56), rng)
        fwd.save(os.path.join(args.out, "forward_%02d.jpg" % i), quality=92)
        items.append({
            "image": "real_frames/forward_%02d.jpg" % i,
            "source": "coco_val2017:" + fn,
            "class": "clear_forward",
            "obstacle_ahead": False,
            "target_visible": True,
            "action": "FORWARD",
            "reason": "Clear path with the red box ahead.",
        })
        # target: large red box close and centred
        cx = 160 + rng.randint(-14, 14)
        tar = draw_red_box(base.copy(), cx, rng.randint(214, 232), rng.randint(112, 148), rng)
        tar.save(os.path.join(args.out, "target_%02d.jpg" % i), quality=92)
        items.append({
            "image": "real_frames/target_%02d.jpg" % i,
            "source": "coco_val2017:" + fn,
            "class": "target_close",
            "obstacle_ahead": False,
            "target_visible": True,
            "action": "LAND",
            "reason": "Red box is close and centered.",
        })
        # empty: no red box
        base.save(os.path.join(args.out, "empty_%02d.jpg" % i), quality=92)
        items.append({
            "image": "real_frames/empty_%02d.jpg" % i,
            "source": "coco_val2017:" + fn,
            "class": "empty_room",
            "obstacle_ahead": False,
            "target_visible": False,
            "action": "HOVER",
            "reason": "No red box visible; room is clear.",
        })

    json.dump(items, open(os.path.join(args.out, "labels_real.json"), "w"), indent=1)
    json.dump(credits, open(os.path.join(args.out, "credits.json"), "w"), indent=1)
    print("wrote", len(items), "real frames to", args.out)


if __name__ == "__main__":
    main()
