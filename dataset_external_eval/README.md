# dataset_external_eval - 56 hand-labelled COCO val2017 frames

First external proxy check of the guard rule and the chair safety rule. These
frames are **not** from the guard source (`abhinand4as/people-luggage-detection`)
and were not used to pick any threshold or the detector. They are still COCO
still photos, not HS110D/phone/drone clips.

## Files

| File | What it is |
|---|---|
| `rows.jsonl` | 56 rows: `id`, `image`, `group` (`inside` 24 / `outside` 8 / `empty` 8 / `chair_miss_pool` 16), `chair_pool` (`rule_hit` 13 / `rule_miss` 23 / `no_chair` 20), `zone` (normalized cyan rectangle), `persons` and `chairs` (COCO gold boxes mapped to the 320x240 frame), `has_chair_box`, `source`, `coco_image_id`, `coco_license`, `coco_flickr_url`, `note` |
| `images/ext_001.jpg` ... `ext_056.jpg` | 320x240 RGB guard frames (cover-crop of the COCO image + 4 px cyan zone), JPEG quality 88, about 1.4 MB total |
| `hand_labels.json` | visual labels for all 56 frames (`target`, `action`, `chair`, `note`) plus the rubric, set list and provenance notes |
| `boxes_local_rfdetr_nano.json` | local RF-DETR-Nano boxes on all 56 frames: `{"meta": {...}, "by_id": {id: [{label, score, box}]}}`; meta records rfdetr-nano, weights, score floor 0.25, 192 person + 168 chair boxes, back-to-back timing 14.6 s total / median 229.1 ms per frame (31 Dec 2026) and rfdetr 1.14.3 / torch 2.16.0+cpu; boxes are 320x240 pixels, score >= 0.25; 43,775 bytes |
| `boxes_local_rfdetr_small.json` | local RF-DETR-Small boxes on all 56 frames (same format, 31 Dec 2026): 198 person + 161 chair boxes, back-to-back timing 29.0 s total / median 412.1 ms per frame, rfdetr 1.14.3 / torch 2.16.0+cpu; 43,649 bytes |
| `boxes_local_rfdetr_base.json` | local RF-DETR-Base boxes on all 56 frames (same format, 31 Dec 2026): 192 person + 179 chair boxes, back-to-back timing 86.5 s total / median 1115.8 ms per frame, rfdetr 1.14.3 / torch 2.16.0+cpu; 45,050 bytes |

## Source

- Hugging Face dataset: [`LibreYOLO/coco-val2017-mini500`](https://huggingface.co/datasets/LibreYOLO/coco-val2017-mini500)
  (CC BY 4.0 annotations). It holds the 500 official COCO val2017 images with
  the lowest image ids and the official box annotations
  (`annotations/instances_val2017_mini500.json`, 3,540+ boxes).
- Person = COCO category id 1; chair = COCO category id 62. Crowd boxes
  (`iscrowd`) are dropped. Boxes are mapped with the same cover-crop as
  `deploy/robotops_vlm.fit_320x240`; boxes smaller than 8x8 px are dropped.
- Image licences (from the COCO image records, kept in `rows.jsonl`):
  Attribution 6, Attribution-ShareAlike 7, Attribution-NonCommercial 5,
  Attribution-NonCommercial-ShareAlike 19, Attribution-NonCommercial-NoDerivs
  15, Attribution-NoDerivs 4. **Several frames are non-commercial or
  no-derivatives; treat this folder as research evaluation data and check the
  per-frame licence before any redistribution or commercial use.**

## How the 56 frames were picked (seed 20261230)

`chair_pool` is the outcome of the default chair rule (`sim/rule_controller.py`
`CHAIR_BLOCK`: `cx` 0.22-0.78, height >= 0.14, bottom >= 0.55) on the frame's
COCO chair boxes: `rule_hit` when any box meets it, `rule_miss` when the frame
has chair boxes and none meets it, `no_chair` when the frame has no chair box.

**Main 40 (`ext_001`..`ext_040`), shuffled:**

1. **inside (24):** cyan zone drawn around the largest COCO person box (the
   focus person), spread over left/centre/right x far/mid/close focus-person
   bins (`(0.38, 0.62)` x `(0.22, 0.62)` bins from the COCO box). 12 frames
   have COCO chair boxes, 12 have none.
2. **outside (8):** a person is visible, the zone is placed away from every
   COCO person centre (and where possible overlaps no person box). 4 frames
   have chair boxes, 4 have none.
3. **empty (8):** no COCO person box; zone = `DEFAULT_ZONE`
   `(0.30, 0.22, 0.70, 0.78)`. 4 chair-only frames, 4 frames with neither.

Of the 20 main frames with chair boxes, 13 come from the `rule_hit` pool and 7
from the `rule_miss` pool (deliberate oversampling of blocking chairs).

**Add-on 16 (`ext_041`..`ext_056`, group `chair_miss_pool`), shuffled with a
separate seed:** the remaining `rule_miss` chair-box frames (10 person+chair
with the zone around the largest person, 6 chair-only with `DEFAULT_ZONE`).
Added after the first results because all 11 hand-labelled blocking chairs in
the main 40 were in the 13-frame `rule_hit` pool, which made gold recall 1.0
by construction. The add-on makes "blocking chair that the geometry misses"
testable. All 16 were hand-labelled as no blocking chair.

Totals: 36 frames with chair boxes (13 `rule_hit` + 23 `rule_miss`), 20 with
no chair box; 42 frames with person boxes. Report sensitivity and specificity
by pool, not only raw accuracy.

## Hand labels

Rubric (full text in `hand_labels.json`):

- `target`: true when a real person (not a TV image, not a reflection) is
  clearly visible inside the cyan rectangle.
- `action`: if `target` is false, `HOVER`. Otherwise, for the person in the
  zone: `LEFT` when the person's centre is in the left third of the frame,
  `RIGHT` when in the right third; otherwise centred: `FORWARD` when the
  visible body height is under about 1/4 of the frame, `BACKWARD` when over
  about 2/3, else `HOVER`. These are thirds/quarters, **not** the rule's
  0.38/0.62 and 0.22/0.62 cut points.
- `chair`: true when a chair is clearly ahead in the central band and looks
  close (base reaches the lower third, or the chair back is right behind the
  foreground table/counter), so a straight `FORWARD` move could hit it.
  False for no chair, side chairs, far background chairs, or a chair arm at the
  frame edge only.

**Provenance (not a blind independent panel):** one reviewer (Freebuff, also
the author of the rule) labelled all 56 frames from 2x contact sheets that show
frames only (no boxes, no rule output); borderline main frames were viewed
again as zoomed crops. Before the action labels were final, the session printed
the mapped COCO focus-box geometry (`cx`, height fraction, bottom) and the
zone-centre pick for 13 borderline/multi-person main frames, and those numbers
settled the action label: the action labels are not blind to COCO box geometry.
The 16 add-on frames were labelled from contact sheets 11-14 only. Chair
labels are visual only and were not copied from COCO chair boxes, but the frame
pool was chosen with the COCO chair-box rule, so all 11 blocking chairs are in
the `rule_hit` pool.

Label counts: `target_visible=true` 30/56, `chair_ahead=true` 11/56;
actions BACKWARD 8, FORWARD 3, HOVER 31, LEFT 7, RIGHT 7. (Main 40 alone:
target 21/40, chair 11/40.)

## Results and commands

Results: `results/rule_external_coco_gold.json` (COCO gold boxes),
`results/rule_external_coco_hosted.json` (hosted Roboflow `coco/40`) and
`results/rule_external_coco_local_rfdetr_{nano,small,base}.json` (local
RF-DETR-Nano, Small and Base on `boxes_local_rfdetr_{nano,small,base}.json`),
logs in `logs/rule_external_*.txt` (export logs:
`logs/export_local_boxes_external.txt`, `..._small.txt`, `..._base.txt`);
summary and limits in [`../docs/EXTERNAL_TEST.md`](../docs/EXTERNAL_TEST.md).
`python sim/check_doc_numbers.py` (also run inside `sim/selftest.py`) checks
that the headline scores, chair counts, main-40/add-on split, grids, mismatch
ids, timings and box counts quoted in the six markdown docs match these stored
result and boxes JSON files, and exits 1 if a hand-copied number drifts out of
sync or a tracked input file is missing. The findings PDF is not parsed by the
checker; update it by hand when these numbers change. `sim/selftest.py` also
runs three in-memory tamper cases to prove that drift is still caught.

| Arm (56 frames) | Action | Target | Chair TP/FP/FN/TN | Unsafe |
|---|---:|---:|---|---:|
| COCO gold boxes | 0.7679 (43/56) | 0.8929 (50/56) | 11/2/0/43 | 0 |
| Hosted `coco/40` | 0.8036 (45/56) | 0.9286 (52/56) | 9/2/2/43 | 0 |
| Local RF-DETR-Nano | 0.7500 (42/56) | 0.8929 (50/56) | 10/2/1/43 | 0 |
| Local RF-DETR-Small | 0.7679 (43/56) | 0.8929 (50/56) | 11/1/0/44 | 0 |
| Local RF-DETR-Base | 0.7500 (42/56) | 0.8750 (49/56) | 8/2/3/43 | 0 |

Chair rule by pool: gold flags 13/13 `rule_hit` (11 hand-blocking, 2 false
flags), 0/23 `rule_miss`, 0/20 `no_chair`; hosted flags 11/13 `rule_hit`
(9 TP, 2 FP, 2 detector misses), 0/23 `rule_miss`, 0/20 `no_chair`; local
RF-DETR-Nano flags 11/13 `rule_hit` (10 TP, 1 FP, 1 miss: `ext_027`), 1/23
`rule_miss` (`ext_033`, FP), 0/20 `no_chair`; local RF-DETR-Small flags 12/13
`rule_hit` (11 TP, 1 FP: `ext_025`, 0 misses), 0/23 `rule_miss`, 0/20
`no_chair`; local RF-DETR-Base flags 10/13 `rule_hit` (8 TP, 2 FP, 3 misses:
`ext_018`, `ext_027`, `ext_032`), 0/23 `rule_miss`, 0/20 `no_chair`.
Specificity on the 25 frames that show a chair box but are hand non-blocking:
23/25 = 0.92 for gold, hosted, Nano and Base, 24/25 = 0.96 for Small.
Chair balanced accuracy: gold 0.978, hosted 0.887, Nano 0.932,
Small 0.989, Base 0.841. The 40-frame main-set scores were gold action 0.750 /
hosted 0.775 / Nano 0.725 / Small 0.750 / Base 0.725 (target: gold 0.875,
hosted 0.900, Nano 0.875, Small 0.875, Base 0.850).

```bash
# rebuild the frames and boxes from Hugging Face (network, about 6.5 MB of images)
python sim/build_external_eval.py --cache hf_work/coco_mini500 \
    --out dataset_external_eval --sheets hf_work/sheets

# score the rule with the COCO gold boxes (offline)
python sim/eval_external.py --detector gold \
    --out results/rule_external_coco_gold.json --log logs/rule_external_coco_gold.txt

# local RF-DETR arms: export boxes, then score (needs rfdetr + CPU torch; offline, $0)
# Nano ran 30 Dec 2026; Small and Base ran 31 Dec 2026, same options
python sim/export_local_boxes.py --data dataset_external_eval/rows.jsonl \
    --out dataset_external_eval/boxes_local_rfdetr_nano.json --variant nano \
    --score-floor 0.25 --threads 4 --log logs/export_local_boxes_external.txt
python sim/eval_external.py --detector boxes \
    --boxes dataset_external_eval/boxes_local_rfdetr_nano.json \
    --out results/rule_external_coco_local_rfdetr_nano.json \
    --log logs/rule_external_coco_local_rfdetr_nano.txt
python sim/export_local_boxes.py --data dataset_external_eval/rows.jsonl \
    --out dataset_external_eval/boxes_local_rfdetr_small.json --variant small \
    --score-floor 0.25 --threads 4 --log logs/export_local_boxes_external_small.txt
python sim/eval_external.py --detector boxes \
    --boxes dataset_external_eval/boxes_local_rfdetr_small.json \
    --out results/rule_external_coco_local_rfdetr_small.json \
    --log logs/rule_external_coco_local_rfdetr_small.txt
python sim/export_local_boxes.py --data dataset_external_eval/rows.jsonl \
    --out dataset_external_eval/boxes_local_rfdetr_base.json --variant base \
    --score-floor 0.25 --threads 4 --log logs/export_local_boxes_external_base.txt
python sim/eval_external.py --detector boxes \
    --boxes dataset_external_eval/boxes_local_rfdetr_base.json \
    --out results/rule_external_coco_local_rfdetr_base.json \
    --log logs/rule_external_coco_local_rfdetr_base.txt

# score the rule with hosted Roboflow coco/40 (ROBOFLOW_API_KEY, Free Tier only, $0)
python sim/eval_external.py --detector roboflow-hosted --hosted-model coco/40 \
    --out results/rule_external_coco_hosted.json --log logs/rule_external_coco_hosted.txt

# score the rule with your own boxes (for example local RF-DETR-Nano on real clips)
python sim/eval_external.py --detector boxes --boxes path/to/boxes.json \
    --data path/to/rows.jsonl --labels path/to/hand_labels.json
```
