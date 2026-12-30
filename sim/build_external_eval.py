#!/usr/bin/env python3
"""Build the external guard-eval set from a Hugging Face dataset.

Source: LibreYOLO/coco-val2017-mini500 on Hugging Face (CC BY 4.0 annotations).
It holds 500 official COCO val2017 images (the 500 lowest image ids) plus the
official COCO box annotations. COCO is not the guard source
(abhinand4as/people-luggage-detection), so these frames are new to the rule.

What it does
  1. Downloads the mini-500 annotation JSON (about 2 MB) into --cache.
  2. Maps COCO person (id 1) and chair (id 62) boxes into the 320x240 guard
     frame: same cover-crop as deploy/robotops_vlm.fit_320x240.
  3. Picks 40 main frames with a fixed seed and fixed per-group quotas:
       inside  (24): cyan zone drawn around the largest person (focus person),
                     spread over left/centre/right x far/mid/close bins;
       12 of the 24 have COCO chair boxes, 12 have no chair box;
       outside  (8): person visible, zone placed away from every person (4
                     with chair boxes, 4 without);
       empty    (8): no COCO person box, zone = DEFAULT_ZONE (4 chair-only
                     frames, 4 frames with neither person nor chair).
     Among the 20 main frames with chair boxes, 13 come from the pool whose
     COCO chair box already meets the default chair rule and 7 from the rest.
     Then 16 add-on frames (group chair_miss_pool, ext_041..ext_056) are drawn
     from the remaining chair-box frames whose COCO chair box does NOT meet the
     default chair rule (10 person+chair, 6 chair-only; zone around the largest
     person, or DEFAULT_ZONE for chair-only). Without this add-on every
     hand-labelled blocking chair would come from the rule-hit pool and gold
     recall would be 1.0 by construction.
     This oversamples blocking chairs on purpose; report sensitivity and
     specificity by pool, not raw accuracy alone.
  4. Downloads the selected images, builds the 320x240 cyan-zone frame
     (PIL, cover-crop, 4 px cyan rectangle like the guard data builder), and
     writes --out/rows.jsonl with the mapped COCO boxes and the zone.
  5. Optionally writes 2x2 contact sheets (--sheets) for hand labelling. The
     sheets show only the frame and its id, never the boxes or rule output.

The hand labels live in dataset_external_eval/hand_labels.json (see the
'how' and rubric fields there and docs/EXTERNAL_TEST.md).

Usage:
  python sim/build_external_eval.py --cache hf_work/coco_mini500 \\
      --out dataset_external_eval --sheets hf_work/sheets
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import sys
import urllib.request
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import rule_controller as rc  # noqa: E402

ROOT = HERE.parent
rv = rc.rv
W, H = rv.FRAME_W, rv.FRAME_H

DATASET = "LibreYOLO/coco-val2017-mini500"
REV = "main"
ANNOT_URL = f"https://huggingface.co/datasets/{DATASET}/resolve/{REV}/annotations/instances_val2017_mini500.json"
IMAGE_URL = f"https://huggingface.co/datasets/{DATASET}/resolve/{REV}/images/val2017/{{file_name}}"
SEED = 20261230
UA = {"User-Agent": "RobotOps-external-eval-builder/1.0"}

# Group A (inside) quotas per (focus cx side, focus height band) and chair picks.
# Bands use the guard rule values only to spread the sample; hand labels are
# visual (see hand_labels.json rubric).
INSIDE_QUOTA = {
    ("C", "close"): 3, ("C", "mid"): 3, ("C", "far"): 2,
    ("L", "close"): 3, ("L", "far"): 3, ("L", "mid"): 2,
    ("R", "close"): 3, ("R", "far"): 3, ("R", "mid"): 2,
}
INSIDE_HIT_PLAN = {("C", "mid"): 2, ("R", "mid"): 2, ("C", "close"): 1, ("L", "close"): 1,
                   ("L", "far"): 1, ("R", "close"): 1, ("R", "far"): 1}   # 9
INSIDE_NOHIT_PLAN = {("L", "close"): 1, ("R", "close"): 1, ("L", "mid"): 1}  # 3
OUTSIDE_QUOTA = {"chair_hit": 2, "chair_nohit": 2, "no_chair": 4}
EMPTY_QUOTA = {"chair_hit": 2, "chair_nohit": 2, "no_chair": 4}
# Add-on frames from the rule-miss chair pool (remaining after the 40 main frames).
MISS_POOL_QUOTA = {"pc": 10, "chair_only": 6}


def fetch(url: str, dest: Path, timeout: int = 90) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as fh:
        dest.write_bytes(fh.read())


def fit_320x240(im: Image.Image) -> Image.Image:
    """Same cover-crop as deploy/robotops_vlm.fit_320x240."""
    im = im.convert("RGB")
    scale = max(W / im.width, H / im.height)
    im = im.resize((round(im.width * scale), round(im.height * scale)), Image.LANCZOS)
    left = (im.width - W) // 2
    top = (im.height - H) // 2
    return im.crop((left, top, left + W, top + H))


def map_box(bbox, iw: float, ih: float) -> tuple | None:
    """COCO [x, y, w, h] -> 320x240 cover-crop box, or None when too small."""
    x, y, w, h = [float(v) for v in bbox]
    scale = max(W / iw, H / ih)
    rw, rh = round(iw * scale), round(ih * scale)
    left, top = (rw - W) // 2, (rh - H) // 2
    x1 = max(0.0, x * scale - left)
    y1 = max(0.0, y * scale - top)
    x2 = min(float(W), (x + w) * scale - left)
    y2 = min(float(H), (y + h) * scale - top)
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    return (round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1))


def box_area(b):
    return (b[2] - b[0]) * (b[3] - b[1])


def person_bin(box) -> tuple:
    cx = (box[0] + box[2]) / 2.0 / W
    hf = (box[3] - box[1]) / float(H)
    xb = "L" if cx < 0.38 else ("R" if cx > 0.62 else "C")
    hb = "far" if hf < 0.22 else ("close" if hf > 0.62 else "mid")
    return (xb, hb)


def chair_hit_coco(chairs) -> bool:
    """Does any COCO chair box meet the default chair rule (selection strata only)?"""
    for x1, y1, x2, y2 in chairs:
        cx = (x1 + x2) / 2.0
        hf = (y2 - y1) / float(H)
        if (rc.CHAIR_BLOCK["cx_min"] * W <= cx <= rc.CHAIR_BLOCK["cx_max"] * W
                and hf >= rc.CHAIR_BLOCK["min_h_frac"]
                and y2 >= rc.CHAIR_BLOCK["min_bottom_frac"] * H):
            return True
    return False


def zone_around(person) -> tuple:
    """Pixel zone around the focus person centre, same size family as guard data."""
    zw, zh = 115, 110
    cx, cy = (person[0] + person[2]) / 2.0, (person[1] + person[3]) / 2.0
    zx1 = int(round(min(max(0.0, cx - zw / 2.0), W - zw)))
    zy1 = int(round(min(max(0.0, cy - zh / 2.0), H - zh)))
    return (zx1, zy1, zx1 + zw, zy1 + zh)


def _inter_area(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def zone_away(persons) -> tuple:
    """Pixel zone with no person centre inside; prefer no box overlap, far from people."""
    zw, zh = 96, 96
    best = None
    for y in range(0, H - zh + 1, 8):
        for x in range(0, W - zw + 1, 8):
            zone = (x, y, x + zw, y + zh)
            ok = True
            for p in persons:
                cx, cy = (p[0] + p[2]) / 2.0, (p[1] + p[3]) / 2.0
                if x < cx < x + zw and y < cy < y + zh:
                    ok = False
                    break
            if not ok:
                continue
            overlap = sum(_inter_area(zone, p) for p in persons)
            min_dist = min(max(abs((p[0] + p[2]) / 2.0 - (x + zw / 2.0)),
                               abs((p[1] + p[3]) / 2.0 - (y + zh / 2.0))) for p in persons)
            key = (round(overlap, 1), -round(min_dist, 1), y, x)
            if best is None or key < best[0]:
                best = (key, zone)
    assert best is not None, "no zone placement without a person centre"
    return best[1]


def default_zone_px() -> tuple:
    zx1, zy1, zx2, zy2 = rv.zone_rect(rv.DEFAULT_ZONE)
    return (zx1, zy1, zx2, zy2)


def draw_zone_frame(im: Image.Image, zone_px) -> Image.Image:
    """320x240 frame with the 4 px cyan zone, like finetune/build_guard_dataset.py."""
    frame = fit_320x240(im)
    zx1, zy1, zx2, zy2 = zone_px
    zx1 = min(max(0, zx1), W - 1)
    zy1 = min(max(0, zy1), H - 1)
    zx2 = max(zx1 + 4, min(W - 1, zx2))
    zy2 = max(zy1 + 4, min(H - 1, zy2))
    ImageDraw.Draw(frame).rectangle([zx1, zy1, zx2, zy2], outline=(0, 255, 255), width=4)
    return frame


def norm_zone(zone_px) -> list:
    zx1, zy1, zx2, zy2 = zone_px
    zx1 = min(max(0, zx1), W - 1)
    zy1 = min(max(0, zy1), H - 1)
    zx2 = max(zx1 + 4, min(W - 1, zx2))
    zy2 = max(zy1 + 4, min(H - 1, zy2))
    return [round(zx1 / W, 4), round(zy1 / H, 4), round(zx2 / W, 4), round(zy2 / H, 4)]


def make_sheets(rows, frames_dir: Path, out_dir: Path) -> list:
    """2x2 contact sheets (frame 2x upscaled + id bar). No boxes, no rule output."""
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 24)
    except Exception:
        font = ImageFont.load_default()
    tile_w, tile_h, bar = W * 2, H * 2, 34
    per_sheet = 4
    files = []
    for si in range(0, len(rows), per_sheet):
        chunk = rows[si:si + per_sheet]
        sheet = Image.new("RGB", (tile_w * 2, (tile_h + bar) * 2), (24, 24, 24))
        dr = ImageDraw.Draw(sheet)
        for j, row in enumerate(chunk):
            cx, cy = (j % 2) * tile_w, (j // 2) * (tile_h + bar)
            dr.text((cx + 10, cy + 4), row["id"], fill=(255, 255, 255), font=font)
            im = Image.open(frames_dir / row["image"]).convert("RGB").resize((tile_w, tile_h), Image.LANCZOS)
            sheet.paste(im, (cx, cy + bar))
        p = out_dir / f"sheet_{si // per_sheet + 1:02d}.jpg"
        sheet.save(p, quality=90)
        files.append(p)
    return files


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cache", default=str(ROOT.parent / "hf_work" / "coco_mini500"))
    ap.add_argument("--out", default=str(ROOT / "dataset_external_eval"))
    ap.add_argument("--sheets", default=None, help="directory for 2x2 contact sheets")
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    cache = Path(args.cache)
    out = Path(args.out)
    ann_path = cache / "instances_val2017_mini500.json"
    fetch(ANNOT_URL, ann_path)
    data = json.loads(ann_path.read_text(encoding="utf-8"))
    cats = {c["id"]: c["name"] for c in data["categories"]}
    licenses = {l["id"]: l["name"] for l in data.get("licenses", [])}
    pid = next(k for k, v in cats.items() if v == "person")
    cid = next(k for k, v in cats.items() if v == "chair")
    by_img = collections.defaultdict(lambda: {"person": [], "chair": []})
    for a in data["annotations"]:
        if a.get("iscrowd", 0):
            continue
        if a["category_id"] == pid:
            by_img[a["image_id"]]["person"].append(a["bbox"])
        elif a["category_id"] == cid:
            by_img[a["image_id"]]["chair"].append(a["bbox"])

    items = []
    for im in data["images"]:
        W0, H0 = float(im["width"]), float(im["height"])
        persons = [b for b in (map_box(b, W0, H0) for b in by_img[im["id"]]["person"]) if b]
        chairs = [b for b in (map_box(b, W0, H0) for b in by_img[im["id"]]["chair"]) if b]
        focus = max(persons, key=box_area) if persons else None
        items.append({
            "id": im["id"], "file_name": im["file_name"], "license": licenses.get(im.get("license"), str(im.get("license"))),
            "flickr_url": im.get("flickr_url"), "persons": persons, "chairs": chairs, "focus": focus,
            "bin": person_bin(focus) if focus else None,
            "chair_hit": chair_hit_coco(chairs) if chairs else False,
        })
    person_items = [it for it in items if it["persons"]]
    pc = [it for it in person_items if it["chairs"]]
    po = [it for it in person_items if not it["chairs"]]
    c_only = [it for it in items if not it["persons"] and it["chairs"]]
    neither = [it for it in items if not it["persons"] and not it["chairs"]]
    used = set()

    def take(pool, n):
        pool = [it for it in pool if it["id"] not in used]
        rng.shuffle(pool)
        chosen = pool[:n]
        used.update(it["id"] for it in chosen)
        return chosen

    selected = []
    # Group A: inside zone, per-bin quotas.
    for b in sorted(INSIDE_QUOTA):
        q = INSIDE_QUOTA[b]
        hits = [it for it in pc if it["bin"] == b and it["chair_hit"]]
        nohits = [it for it in pc if it["bin"] == b and not it["chair_hit"]]
        pool_nc = [it for it in po if it["bin"] == b]
        hh = take(hits, INSIDE_HIT_PLAN.get(b, 0))
        nh = take(nohits, INSIDE_NOHIT_PLAN.get(b, 0))
        fill = take(pool_nc, q - len(hh) - len(nh))
        assert len(hh) + len(nh) + len(fill) == q, f"bin {b}: short of images"
        for it, has_chair in [(x, True) for x in hh + nh] + [(x, False) for x in fill]:
            selected.append({"item": it, "group": "inside", "zone_px": zone_around(it["focus"]),
                             "has_chair_box": has_chair})
    # Group B: outside zone (person visible, zone away from every person).
    out_pools = {
        "chair_hit": [it for it in pc if it["chair_hit"]],
        "chair_nohit": [it for it in pc if not it["chair_hit"]],
        "no_chair": po,
    }
    for key, q in OUTSIDE_QUOTA.items():
        for it in take(out_pools[key], q):
            selected.append({"item": it, "group": "outside", "zone_px": zone_away(it["persons"]),
                             "has_chair_box": key != "no_chair"})
    # Group C: empty zone (no COCO person box), default zone.
    empty_pools = {
        "chair_hit": [it for it in c_only if it["chair_hit"]],
        "chair_nohit": [it for it in c_only if not it["chair_hit"]],
        "no_chair": neither,
    }
    for key, q in EMPTY_QUOTA.items():
        for it in take(empty_pools[key], q):
            selected.append({"item": it, "group": "empty", "zone_px": default_zone_px(),
                             "has_chair_box": key != "no_chair"})

    assert len(selected) == 40, len(selected)
    rng.shuffle(selected)
    # Add-on chair frames from the rule-miss pool (no COCO chair box meets the
    # default chair rule), so blocking chairs that the geometry could miss are
    # sampled too. Appended after the 40 main frames; the first 40 stay fixed.
    extra = []
    pc_nohit_left = [it for it in pc if not it["chair_hit"] and it["id"] not in used]
    c_nohit_left = [it for it in c_only if not it["chair_hit"] and it["id"] not in used]
    extra += [{"item": it, "group": "chair_miss_pool", "zone_px": zone_around(it["focus"]),
               "has_chair_box": True} for it in take(pc_nohit_left, MISS_POOL_QUOTA["pc"])]
    extra += [{"item": it, "group": "chair_miss_pool", "zone_px": default_zone_px(),
               "has_chair_box": True} for it in take(c_nohit_left, MISS_POOL_QUOTA["chair_only"])]
    assert len(extra) == sum(MISS_POOL_QUOTA.values()), len(extra)
    random.Random(args.seed + 7).shuffle(extra)
    selected += extra
    assert len(selected) == 40 + sum(MISS_POOL_QUOTA.values()), len(selected)
    img_dir = out / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for n, sel in enumerate(selected, 1):
        it = sel["item"]
        src_cache = cache / "images" / it["file_name"]
        fetch(IMAGE_URL.format(file_name=it["file_name"]), src_cache)
        frame = draw_zone_frame(Image.open(src_cache), sel["zone_px"])
        rel = f"images/ext_{n:03d}.jpg"
        frame.save(out / rel, quality=88)
        zone = norm_zone(sel["zone_px"])
        # Sanity: inside zones contain the focus person centre; outside/empty do not.
        if sel["group"] in ("inside", "chair_miss_pool") and it["persons"]:
            assert rc.center_in_zone(it["focus"], zone), it["id"]
        else:
            assert not any(rc.center_in_zone(p, zone) for p in it["persons"]), (sel["group"], it["id"])
        rows.append({
            "id": f"ext_{n:03d}",
            "image": rel,
            "task": "guard_external",
            "group": sel["group"],
            "chair_pool": (("rule_hit" if chair_hit_coco(it["chairs"]) else "rule_miss")
                           if it["chairs"] else "no_chair"),
            "zone": zone,
            "persons": [list(p) for p in it["persons"]],
            "chairs": [list(c) for c in it["chairs"]],
            "has_chair_box": sel["has_chair_box"],
            "source": f"hf:{DATASET}@main:images/val2017/{it['file_name']}",
            "coco_image_id": it["id"],
            "coco_license": it["license"],
            "coco_flickr_url": it["flickr_url"],
            "note": "boxes are COCO gold annotations mapped to the 320x240 cover-crop frame",
        })
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "rows.jsonl", "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    groups = collections.Counter(r["group"] for r in rows)
    pools = collections.Counter(r["chair_pool"] for r in rows)
    chairs = sum(1 for r in rows if r["chairs"])
    print(f"wrote {len(rows)} rows to {out / 'rows.jsonl'} | groups={dict(groups)} | "
          f"frames with chair boxes={chairs} | frames with person boxes={sum(1 for r in rows if r['persons'])}")
    print(f"chair pools: {dict(pools)} (rule_hit = COCO chair box meets the default chair rule)")
    if args.sheets:
        files = make_sheets(rows, out, Path(args.sheets))
        print(f"contact sheets: {len(files)} in {args.sheets}")


if __name__ == "__main__":
    main()
