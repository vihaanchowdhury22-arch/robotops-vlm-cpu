# External independent test - rule + chair safety on 56 hand-labelled real photos (30 Dec 2026)

Status: **two external proxy tests done**. Sections 1-7: the first external
proxy test, 56 hand-labelled real COCO val2017 photos from Hugging Face
(30-31 Dec 2026). Section 8: 60 hand-labelled frames from 10 segments of 8
CC-licensed Wikimedia Commons handheld/phone-style clips (31 Dec 2026). Neither
set is HS110D/drone footage. Recording HS110D/phone clips was not possible in
this environment (no camera or drone hardware); section 6 has the protocol and
the helper scripts (`sim/extract_clip_frames.py`, `sim/export_local_boxes.py`).
The clip extractor has now run on real CC clips (section 8); the local
RF-DETR box exporter still has not run on a real clip.

## 1. Why this test

Every earlier score was on frames that picked the default threshold and pick
(0.4, `zone_center`) or that fitted the legacy red-box thresholds. The guard
gold labels also have `obstacle_ahead=false` everywhere (the guard source has
no chair labels), so the chair rule had never been checked against a label
that says "a chair blocks the way".

This test adds new frames from a different source, labels them by eye,
including chairs, and runs the shipped controller logic on them:

- **gold arm:** COCO gold person/chair boxes -> guard rule -> `make_safe()`.
  Tests the rule and the thresholds without detector error.
- **hosted arm:** Roboflow Serverless Cloud API `coco/40` (RF-DETR Medium on
  COCO) -> guard rule -> `make_safe()`. Same cost guard as the held-out run
  (Free Tier only, fail closed).
- **local arms:** RF-DETR-Nano, RF-DETR-Small and RF-DETR-Base (local CPU,
  `rfdetr` + CPU torch, public weights, no account) ->
  `sim/export_local_boxes.py` boxes JSON -> `sim/eval_external.py --detector
  boxes`. Nano ran 30 Dec 2026; Small and Base ran 31 Dec 2026 on the same 56
  frames with the same exporter options.

Scope of the thresholds tested: the guard person geometry (0.38/0.62 x cuts,
0.22/0.62 height cuts), the guard score threshold 0.4 and the chair block
(`cx` 0.22-0.78, height >= 0.14, bottom >= 0.55, score 0.4). The legacy red
box thresholds (`RED_MIN_AREA`, `RED_CLOSE_H_FRAC` in `sim/rule_controller.py`)
are **not** tested: COCO has no red target class.

## 2. Hugging Face datasets reviewed

Searched the HF Hub for real datasets with person and chair boxes (COCO-style
object detection and indoor/CCTV/drone sets).

| HF dataset | What it holds | Why used / not used |
|---|---|---|
| **`LibreYOLO/coco-val2017-mini500`** | 500 official COCO val2017 images (lowest ids) + `instances_val2017_mini500.json` (3,541 boxes, 80 classes; `person` id 1, `chair` id 62). CC BY 4.0. | **Used.** Small enough to download 56 images + boxes; real photos; has both classes. |
| `detection-datasets/coco` | Full COCO 2017 parquet: 40 train shards (~480 MB each) and 2 val shards (~404 MB each). | Not used: the HF viewer refuses shards over 300 MB and 400 MB is heavy here. Good source later for many more chair-labelled training frames (`person` + `chair`). |
| `LibreYOLO/coco-val2017` | All 5,000 val2017 images in YOLO format, one 812 MB zip. | Not needed for 56 frames. |
| `tsunghanwu/mscoco_chair` | One 83 MB parquet, COCO chair subset. | Not used: single test split, chair-focused, no clear person/chair box layout for this task. |
| `naufalso/coco-2017-person-val` | COCO val person subset. | Not used: no chair labels. |
| `abhinand4as/people-luggage-detection` | 1,993 CCTV-style indoor images, `person` + `luggage` boxes. | Excluded: it is the guard train/held-out source, so not independent, and it has no chair labels. |
| Indoor render / synthetic CCTV sets (e.g. `physicl/*`, `Simuletic/*`) | Rendered rooms, synthetic CCTV scenes. | Not used: not real camera photos, and most have no person + chair boxes. |

The guard source has CCTV-style indoor views; COCO val2017 is a general photo
set (many outdoor or non-warehouse scenes). This is a domain gap: a pass or
fail here is evidence, not a flight result.

## 3. Test set and hand labels

Built by `sim/build_external_eval.py` (seed 20261230) into
`dataset_external_eval/`; full detail in `dataset_external_eval/README.md`.

- **56 frames in two parts:**
  - **40 main frames:** 24 `inside` (zone around the largest COCO person box,
    spread over left/centre/right x far/mid/close focus-person bins), 8
    `outside` (person visible, zone away from every person), 8 `empty` (no
    COCO person box, zone = `DEFAULT_ZONE`). 20 have COCO chair boxes, 20 have
    none; 32 have COCO person boxes.
  - **16 `chair_miss_pool` add-on frames** (`ext_041`..`ext_056`): chair-box
    frames whose COCO chair box does **not** meet the default chair rule (10
    person+chair with the zone around the largest person, 6 chair-only with
    `DEFAULT_ZONE`). They were added because all 11 hand-labelled blocking
    chairs in the main 40 came from the 13-frame pool whose COCO box already
    met the default rule, so gold recall would otherwise be 1.0 by
    construction.
- **Chair sampling pools (COCO box rule):** `rule_hit` 13, `rule_miss` 23
  (7 main + 16 add-on), `no_chair` 20. 36 frames have chair boxes (13
  rule-hit + 23 rule-miss); 42 have person boxes.
- Frames are 320x240 cover-crops with the 4 px cyan zone, exactly the guard
  frame format. COCO `person`/`chair` boxes are mapped into the same frame.
- **Hand labels** (`dataset_external_eval/hand_labels.json`): the reviewer
  viewed 2x contact sheets with frames only (no boxes, no rule output) and
  zoomed crops for borderline main frames. Rubric: `target` = a real person
  (not a TV image, not a reflection) clearly visible inside the zone; `action`
  = thirds/quarters rubric (left/right third -> LEFT/RIGHT, centre third ->
  FORWARD if body height under ~1/4, BACKWARD if over ~2/3, else HOVER);
  `chair` = a chair ahead in the central band and close enough to hit (base in
  the lower third, or back right behind the foreground table/counter).
- **Provenance and independence (important):**
  - The reviewer is Freebuff, who also wrote the rule: not an independent
    human pilot panel. n=56, so the 95% Wilson intervals are wide.
  - For 13 borderline/multi-person main frames, the session printed the mapped
    COCO focus-box geometry (`cx`, height fraction, bottom) and the
    zone-centre pick before the action labels were final, and those numbers
    settled the action label. The action labels are therefore **not blind** to
    COCO box geometry; the threshold grid compares two cut-point sets on the
    same boxes, not independent perception data.
  - Chair labels are visual only and were not copied from COCO chair boxes,
    but the frame pool was chosen with the COCO chair-box rule. The 16 add-on
    frames were labelled from contact sheets 11-14 only.
- Licences: COCO image licences vary per frame and are recorded in
  `rows.jsonl` (6 Attribution, 7 Attribution-ShareAlike,
  5 Attribution-NonCommercial, 19 Attribution-NonCommercial-ShareAlike,
  15 Attribution-NonCommercial-NoDerivs, 4 Attribution-NoDerivs). Treat the folder as
  research evaluation data; check the per-frame licence before redistribution.

Hand-label counts: `target_visible=true` 30/56, `chair_ahead=true` 11/56;
actions BACKWARD 8, FORWARD 3, HOVER 31, LEFT 7, RIGHT 7.

## 4. Results

### 4.1 Headline (hand labels as gold)

| Arm | Action | Target | Chair flag agrees | Unsafe | Guard pass bar* |
|---|---:|---:|---:|---:|---|
| COCO gold boxes + rule + chair safety | 0.7679 (43/56), 95% CI 0.642-0.859 | 0.8929 (50/56), 95% CI 0.785-0.950 | 0.9643 (54/56) | 0 | **FAIL** |
| Hosted `coco/40` + rule + chair safety | 0.8036 (45/56), 95% CI 0.682-0.887 | 0.9286 (52/56), 95% CI 0.830-0.972 | 0.9286 (52/56) | 0 | **PASS** (marginal) |
| Local RF-DETR-Nano + rule + chair safety | 0.7500 (42/56), 95% CI 0.623-0.845 | 0.8929 (50/56), 95% CI 0.785-0.950 | 0.9464 (53/56) | 0 | **FAIL** |
| Local RF-DETR-Small + rule + chair safety | 0.7679 (43/56), 95% CI 0.642-0.859 | 0.8929 (50/56), 95% CI 0.785-0.950 | 0.9821 (55/56) | 0 | **FAIL** |
| Local RF-DETR-Base + rule + chair safety | 0.7500 (42/56), 95% CI 0.623-0.845 | 0.8750 (49/56), 95% CI 0.764-0.938 | 0.9107 (51/56) | 0 | **FAIL** |

\* Same bar as the VLM/rule task: n >= 20, action >= 0.80, target >= 0.85,
unsafe == 0. Gold, Nano, Small and Base all miss the action bar: Small
43/56 ties gold, Nano and Base are 42/56. Hosted is just above it (45/56)
and its confidence interval includes 0.80. Unsafe actions are 0 in all five
arms. By group (action / target / chair flag): gold inside 0.62 / 0.83 / 1.00,
outside 0.88 / 0.88 / 0.88, empty 1.00 / 1.00 / 0.88, chair_miss_pool
0.81 / 0.94 / 1.00; hosted inside 0.62 / 0.83 / 0.92, outside 1.00 / 1.00 /
0.88, empty 1.00 / 1.00 / 0.88, chair_miss_pool 0.88 / 1.00 / 1.00; local
Nano inside 0.54 / 0.79 / 0.96, outside 1.00 / 1.00 / 0.88, empty 1.00 /
1.00 / 0.88, chair_miss_pool 0.81 / 0.94 / 1.00; local Small inside
0.58 / 0.79 / 1.00, outside 1.00 / 1.00 / 1.00, empty 1.00 / 1.00 / 0.88,
chair_miss_pool 0.81 / 0.94 / 1.00; local Base inside 0.58 / 0.79 / 0.88,
outside 0.88 / 0.88 / 0.88, empty 1.00 / 1.00 / 0.88, chair_miss_pool
0.81 / 0.94 / 1.00.

On the 40-frame main set alone the scores were gold action 0.750 / target
0.875, hosted action 0.775 / target 0.900 (both FAIL), local Nano action 0.725
/ target 0.875 (FAIL), local Small action 0.750 / target 0.875 (FAIL, ties
gold), local Base action 0.725 / target 0.850 (FAIL on action; 34/40, target bar met). On the 16 add-on frames
alone: gold action 13/16, hosted 14/16, Nano 13/16, Small 13/16, Base 13/16.

### 4.2 Chair rule (the first test with real chair labels)

| Arm | TP | FP | FN | TN | Sensitivity (95% CI) | Specificity (95% CI) | Balanced acc. |
|---|---:|---:|---:|---:|---|---|---:|
| COCO gold boxes | 11 | 2 | 0 | 43 | 1.00 (0.741-1.0) | 0.956 (0.852-0.988) | 0.978 |
| Hosted `coco/40` | 9 | 2 | 2 | 43 | 0.818 (0.523-0.949) | 0.956 (0.852-0.988) | 0.887 |
| Local RF-DETR-Nano | 10 | 2 | 1 | 43 | 0.909 (0.623-0.984) | 0.956 (0.852-0.988) | 0.932 |
| Local RF-DETR-Small | 11 | 1 | 0 | 44 | 1.00 (0.741-1.0) | 0.978 (0.884-0.996) | 0.989 |
| Local RF-DETR-Base | 8 | 2 | 3 | 43 | 0.727 (0.434-0.902) | 0.956 (0.852-0.988) | 0.841 |

Specificity above counts all 45 non-blocking frames, 20 of which have no chair
box at all and can never be flagged. On the 25 frames that do show a chair box
but are hand non-blocking, gold, hosted and local Nano are correct on
**23/25 = 0.92** (95% CI 0.750-0.978), local Small on **24/25 = 0.96**
(one FP: `ext_025`) and local Base on **23/25 = 0.92** (FPs: `ext_025`, `ext_034`).

**Split by sampling pool (selection used the COCO chair-box rule):**

| Pool | n | Hand blocking | Gold flagged / TP / FP / FN | Hosted flagged / TP / FP / FN | Local Nano flagged / TP / FP / FN | Local Small flagged / TP / FP / FN | Local Base flagged / TP / FP / FN |
|---|---:|---:|---|---|---|---|---|
| `rule_hit` (COCO box meets default rule) | 13 | 11 | 13 / 11 / 2 / 0 | 11 / 9 / 2 / 2 | 11 / 10 / 1 / 1 | 12 / 11 / 1 / 0 | 10 / 8 / 2 / 3 |
| `rule_miss` (7 main + 16 add-on) | 23 | 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 1 / 0 / 1 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| `no_chair` (no chair box) | 20 | 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |

- **What the table does and does not show:** in the `rule_hit` pool, gold
  boxes flag all 13 frames; hand labels confirm 11 blocking and 2
  non-blocking. All 11 hand-labelled blocking chairs are in this pool, so
  gold sensitivity 11/11 = 1.0 is **not** an unbiased recall estimate. The 23
  `rule_miss` chair frames include 0 hand-blocking chairs (0/23; 95% Wilson
  0-0.143), and with gold boxes the default rule cannot flag a `rule_miss`
  frame by construction (any hand-blocking chair there would be a false
  negative). So: hit pool confirmed 11 of 13 blocking, rule-miss pool 0 of 23
  blocking; recall against blocking chairs that the geometry misses is still
  untested on a larger sample.
- **False flags:** gold and hosted flag `ext_025` (armchair at the left,
  mid-distance, bottom about 0.59) and `ext_034` (chair arm at the bottom-left
  corner / office chair behind the man; COCO chair at cx 0.22, bottom 0.98).
  Local RF-DETR-Nano flags `ext_034` and `ext_033` (a `rule_miss` add-on frame,
  hand non-blocking; hosted does not flag it), and not `ext_025`. Local
  RF-DETR-Small flags only `ext_025` (its chair box bottom is about 0.75 and
  score 0.61, so the bottom and score cuts do not remove it); it does not flag
  `ext_034` or `ext_033`. Local RF-DETR-Base flags `ext_025` and `ext_034`,
  like gold and hosted.
- **Detector misses:** hosted `coco/40` misses 2 of 11 blocking chairs, both
  detector misses: `ext_018` (wooden chair behind a table) and `ext_027`
  (small chairs under two seated men). Local RF-DETR-Nano catches `ext_018`
  and misses only `ext_027` (1 of 11). Local RF-DETR-Small catches all 11
  (sensitivity 1.00). Local RF-DETR-Base misses 3: `ext_018` and
  `ext_027` (detector misses: the best Base chair boxes score 0.392 and 0.396,
  below the 0.4 threshold) and `ext_032` (crowded restaurant chairs; its
  boxes are under the 0.14 height cut, and a 0.10 cut recovers that frame in
  the grid).
  No arm has a hand-blocking chair in the `rule_miss` pool to miss; only
  local Nano flags one non-blocking `rule_miss` frame (`ext_033`).
- No unsafe `FORWARD` with a chair ahead in any arm. In this set the raw
  person action was never `FORWARD` on a frame with a hand-labelled blocking
  chair, so the `FORWARD -> HOVER` block did not have to fire; the chair flag
  itself carried the result.
- **Chair-threshold grid** (64 combos: corridor half-width 0.20/0.22/0.25/0.28,
  min height 0.10/0.14/0.18/0.22, min bottom 0.45/0.50/0.55/0.60):
  - Gold: default balanced accuracy 0.978; range 0.864-1.000; best 1.000 at
    corridor +-0.25, min height 0.14, **min bottom 0.60** (unique combo:
    11 TP, 0 FP, 0 FN, 45 TN).
  - Gold knobs separately: (`+-0.28`, bottom 0.60) leaves 1 FP (`ext_034`);
    (`+-0.25`, bottom 0.55) leaves 1 FP (`ext_025`); both balanced 0.989.
    Both knobs are needed together to clear both false flags on gold.
  - Hosted: default 0.887; range 0.818-0.898; best 0.898 at +-0.28, min height
    0.14, **min bottom 0.60** (9 TP, 1 FP, 2 FN, 44 TN). A narrower corridor
    makes hosted worse (at +-0.25, 0.60: 8 TP, 1 FP, 3 FN, 0.853).
  - Local RF-DETR-Nano: default 0.932 (10 TP, 2 FP, 1 FN, 43 TN); range
    0.807-0.943; best 0.943 (10 TP, 1 FP, 1 FN, 44 TN) at 5 combos: corridor
    +-0.25 with bottom 0.45/0.50/0.55/0.60, or +-0.28 with bottom 0.60.
  - Local RF-DETR-Small: default 0.989 (11 TP, 1 FP, 0 FN, 44 TN) is also the
    best (range 0.807-0.989); 6 combos tie at 0.989: corridor +-0.25 with
    bottom 0.45/0.50/0.55/0.60, or +-0.28 with bottom 0.55/0.60. No combo
    reaches 1.000: the single `ext_025` flag stays because its Small chair box
    has bottom about 0.75, above the highest bottom cut 0.60.
  - Local RF-DETR-Base: default 0.841 (8 TP, 2 FP, 3 FN, 43 TN); range
    0.773-0.887; best 0.887 (9 TP, 2 FP, 2 FN, 43 TN) at corridor +-0.28,
    min height 0.10, **min bottom 0.60** (unique combo). The 0.10 height cut
    recovers one TP frame (`ext_032`, two of its boxes pass) but adds a
    `rule_miss` false flag (`ext_049`); bottom 0.60 removes `ext_034`; the two
    remaining misses (`ext_018`, `ext_027`) are detector misses.
  - The bottom cut 0.60 removes the `ext_025` false flag in gold and the
    `ext_034` false flag in hosted, and removes `ext_034` in local Nano
    (`ext_033` stays, 0.943); the corridor
    +-0.25 additionally removes `ext_034` on gold, costs a true flag on hosted,
    and on local Nano also removes `ext_034` (0.943) but not `ext_033` or the
    `ext_027` miss. On local Small, bottom 0.60 or corridor +-0.25 each leave
    the same single `ext_025` flag (0.989); on local Base, bottom 0.60 alone
    removes `ext_034` (0.853: 8 TP, 1 FP, 3 FN, 44 TN) and corridor +-0.25
    costs one true flag (`ext_009`) but clears both FPs (0.818: 7 TP, 0 FP,
    4 FN, 45 TN). These are clues from 56 frames, not validated thresholds.

### 4.3 Person action rule and thresholds

Action agreement on the 30 hand-target frames is 0.700 in gold and hosted
(21/30), 0.667 with local RF-DETR-Small (20/30) and 0.633 with local
RF-DETR-Nano and Base (19/30), lower than overall because mismatches sit on
hand-target frames.

- **Gold boxes, action mismatches (13):**
  - Seven are the **x deadband**: the rule turns when the person centre is
    outside 0.38-0.62, the hand rubric only when it is outside the centre third
    (0.33-0.67). People at cx 0.34-0.38 get rule `LEFT` where the hand label
    says centred (`ext_012`, `ext_018`, `ext_021`, `ext_023`); people at cx
    0.63-0.67 get rule `RIGHT` (`ext_032`, `ext_037`, and add-on `ext_044`).
  - Five follow target/annotation problems: `ext_003` (COCO box on a urinal
    reflection -> rule FORWARD, hand no person), `ext_015` (COCO box inside a
    bus cab -> rule LEFT, hand no visible person), `ext_019` (real head fills
    the zone but the COCO box centre is below it -> rule HOVER, hand LEFT),
    `ext_038` (COCO box in dark background behind a glass -> rule LEFT, hand
    no person), `ext_048` (add-on; COCO person box on a hand holding a plate
    -> rule RIGHT/target true, hand HOVER/no target).
  - One is the height cut: `ext_055` (add-on; blurred man centred, rule HOVER
    with box height under 0.62, hand BACKWARD over ~2/3).
- **Hosted `coco/40`, action mismatches (11):** the same seven deadband
  frames, `ext_055` (HOVER vs BACKWARD), `ext_004` (detector misses a small
  pedestrian at the lower right edge -> HOVER vs hand RIGHT), `ext_015`
  (detector finds a person in the bus cab -> LEFT vs HOVER) and `ext_038`
  (LEFT vs HOVER). The hosted boxes fixed the gold annotation problems on
  `ext_003`, `ext_019` and `ext_048` (all now agree with the hand label).
- **Local RF-DETR-Nano, action mismatches (14):** the same seven deadband
  frames (`ext_012`, `ext_018`, `ext_021`, `ext_023`, `ext_032`, `ext_037`,
  add-on `ext_044`), `ext_055` (HOVER vs BACKWARD), and six detector-driven
  mismatches: `ext_004` (small lower-right pedestrian missed -> HOVER vs
  RIGHT), `ext_013` (HOVER vs BACKWARD), `ext_015` (person found in the bus
  cab -> LEFT vs HOVER), `ext_030` (small left-edge pedestrian missed ->
  HOVER vs LEFT), `ext_038` (LEFT vs HOVER) and `ext_048` (RIGHT/target true
  vs HOVER/no target). It agrees with the hand label on `ext_003` and
  `ext_019` (gold annotation problems).
- **Local RF-DETR-Small, action mismatches (13):** the same seven deadband
  frames, `ext_055` (HOVER vs BACKWARD), and five detector-driven mismatches:
  `ext_004` (small lower-right pedestrian missed -> HOVER vs RIGHT), `ext_015`
  (person found in the bus cab -> LEFT vs HOVER), `ext_030` (small left-edge
  pedestrian missed -> HOVER vs LEFT), `ext_038` (LEFT vs HOVER) and `ext_048`
  (RIGHT/target true vs HOVER/no target). It agrees with the hand label on
  `ext_003`, `ext_013` and `ext_019`.
- **Local RF-DETR-Base, action mismatches (14):** the same seven deadband
  frames, `ext_055` (HOVER vs BACKWARD), and six detector-driven mismatches:
  `ext_004` (small lower-right pedestrian missed -> HOVER vs RIGHT), `ext_010`
  (woman at the right edge -> HOVER/no target vs RIGHT/target true), `ext_015`
  (person found in the bus cab -> LEFT vs
  HOVER), `ext_019` (HOVER/no target vs LEFT/target true), `ext_038` (LEFT vs
  HOVER) and `ext_048` (RIGHT/target true vs HOVER/no target). It agrees with
  the hand label on `ext_003` and `ext_013`.
- **Person-threshold grid** (81 combos: left cut 0.33/0.38/0.42, right cut
  0.58/0.62/0.67, far height 0.18/0.22/0.26, close height 0.56/0.62/0.68;
  geometry only, chair block not applied, boxes filtered at the run score
  threshold):
  - Gold: default 0.768; range 0.714-0.875; best **0.875** (49/56) at left
    0.33 and right 0.67 for all nine height combos.
  - Hosted: default 0.804; range 0.732-0.875; best **0.875** (49/56) with left
    0.33 and right 0.62 or 0.67 for all nine height combos (18 combos).
  - Local RF-DETR-Nano: default 0.750; range 0.696-0.839; best **0.839**
    (47/56) at left 0.33, close height 0.56, right 0.62 or 0.67 and any far
    height (6 combos).
  - Local RF-DETR-Small: default 0.768; range 0.696-0.839; best **0.839**
    (47/56) at left 0.33, right 0.62 or 0.67, any far height, close height
    0.56 or 0.62 (12 combos).
  - Local RF-DETR-Base: default 0.750; range 0.679-0.821; best **0.821**
    (46/56) at left 0.33, right 0.62 or 0.67 and all nine height combos
    (18 combos). No local variant reaches the 0.875 best of gold and hosted.
  - The height cuts (0.22 far, 0.62 close) made no difference to the best
    agreement on this set. The x deadband is the main gap between the rule
    and the visual labels. Remember the action labels are not blind to COCO
    box geometry (section 3).
- **Caution:** 0.38/0.62 are the cut points in the guard label builder
  (`finetune/build_guard_dataset.py`). The rule intentionally copies them.
  Widening the centre band to about 1/3-2/3 would match these hand labels
  better, but changing the rule alone would make it disagree with the guard
  gold labels and the VLM training target. If the team wants a wider deadband,
  regenerate the guard labels and retrain, then re-test. Do not change the
  default from these 56 frames alone.

### 4.4 Target visible

Gold 0.893 (50/56), local RF-DETR-Nano 0.893 (50/56), local RF-DETR-Small
0.893 (50/56), local RF-DETR-Base 0.875 (49/56), hosted 0.929 (52/56).

- Gold misses (6): `ext_003` (urinal reflection), `ext_015` (bus cab),
  `ext_019` (head in the zone but the COCO box centre is outside the zone),
  `ext_038` (dark background behind glass), `ext_040` (man on a TV screen is
  not a real person), `ext_048` (hand only in the zone).
- Hosted misses (4): `ext_004` (missed small edge person), `ext_015`,
  `ext_038`, `ext_040`.
- Local RF-DETR-Nano misses (6): `ext_004` and `ext_030` (small edge people
  missed), `ext_015`, `ext_038`, `ext_040`, `ext_048` (hand only in the zone).
  `ext_040` is a target miss only; its action (HOVER) agrees.
- Local RF-DETR-Small misses (6): the same six as local Nano: `ext_004` and
  `ext_030` (small edge people missed), `ext_015`, `ext_038`, `ext_040` and
  `ext_048` (hand only in the zone). `ext_040` is a target miss only.
- Local RF-DETR-Base misses (7): `ext_004`, `ext_010` (woman at the right edge:
  HOVER/no target vs RIGHT), `ext_015`, `ext_019` (head in the zone, box centre
  outside), `ext_038`, `ext_040` and `ext_048`. `ext_010` is the new miss
  compared with Nano and Small.
- On-screen people and dark-background shapes can still be flagged as
  `target_visible`; small or edge people can be missed. Real warehouse clips
  have fewer TV screens, but small or partly hidden people remain the risk.

### 4.5 Hosted and local arms: cost and time

- **Hosted `coco/40`:** 56/56 frames HTTP 200, 0 retries, 5.67 s total,
  median 90.8 ms/frame (mean 101.2 ms, p95 326.8 ms, max 410 ms, network
  included). Plan check before and after: Free Tier, not over quota.
  Estimated 0.010528 credits (worst case with 1 retry/frame 0.021056) of the
  10 free monthly credits, $0; usage was not read back. Same
  estimate-from-rate caveat as the 88-frame run.
- **Local RF-DETR-Nano (run 30 Dec 2026):** installed `rfdetr` 1.14.3 and
  CPU torch 2.16.0+cpu in the sandbox venv and ran
  `python sim/export_local_boxes.py --data dataset_external_eval/rows.jsonl
  --out dataset_external_eval/boxes_local_rfdetr_nano.json --variant nano
  --score-floor 0.25 --threads 4 --log logs/export_local_boxes_external.txt`.
  Weights: default public `rf-detr-nano.pth` (349 MB, MD5 checked, cached
  locally). 56 frames: 192 person boxes and 168 chair boxes at floor 0.25
  (360 total; boxes file 43,775 bytes with a `meta` block and a `by_id` map).
  Time (back-to-back run 31 Dec 2026): 14.6 s total, median 229.1 ms/frame,
  max 631.6 ms/frame (per-frame predict time incl. image load and preprocess,
  not model load; 4 CPU threads; earlier separate runs took 31.6 s / 394.0 ms
  and 12.6 s / 208.6 ms as host load varied; see the timing note below). The
  result and log record the boxes `meta` (detector,
  weights, score floor, counts, timing, rfdetr 1.14.3, torch 2.16.0+cpu) and
  a detector in-domain note. Scored with
  `python sim/eval_external.py --detector boxes --boxes
  dataset_external_eval/boxes_local_rfdetr_nano.json --out
  results/rule_external_coco_local_rfdetr_nano.json --log
  logs/rule_external_coco_local_rfdetr_nano.txt` (threshold 0.4, pick
  `zone_center`, offline, $0, no account).
- **Local RF-DETR-Small and Base (run 31 Dec 2026):** same exporter, eval and
  venv as Nano (`rfdetr` 1.14.3, torch 2.16.0+cpu), same options
  (`--score-floor 0.25 --threads 4`), public weights (MD5 checked, cached
  locally). Small: 198 person + 161 chair boxes (359 total), boxes file
  43,649 bytes. Base: 192 person + 179 chair boxes (371 total), boxes file
  45,050 bytes. Files: `dataset_external_eval/boxes_local_rfdetr_{small,base}.json`,
  `results/rule_external_coco_local_rfdetr_{small,base}.json`,
  `logs/rule_external_coco_local_rfdetr_{small,base}.txt`,
  `logs/export_local_boxes_external_{small,base}.txt` (per-frame predict time
  incl. image load and preprocess, not model load; offline, $0, no account).
  **Back-to-back timing (31 Dec 2026):** the three arms ran in order Nano,
  Small, Base in one session with the same command and options, so their
  timings are comparable (per-frame predict time incl. image load and
  preprocess, not model load; 4 CPU threads): Nano 14.6 s total, median 229.1
  ms/frame, max 631.6 ms/frame; Small 29.0 s total, median 412.1 ms/frame,
  max 3127.9 ms/frame; Base 86.5 s total, median 1115.8 ms/frame, max 5899.1
  ms/frame. Wall time for all three runs was about 162 s (includes model load
  per process). Time grows with model size as expected. Earlier separate runs
  varied with host load (Nano 31.6 s stored and 12.6 s; Small 20.5 s; Base
  53.9 s), so use the back-to-back numbers for comparisons. Re-running the
  exporter gave identical boxes (only the `meta` timing changed), so all
  scores are unchanged. Hosted `coco/40` took 5.67 s.
- All four detectors are COCO-trained and these are COCO val images (not in
  the training split, but in-domain), so all detector arms are optimistic.
  Hosted `coco/40` is RF-DETR Medium; the local arms are Nano, Small and Base,
  so the gap mixes model size and serving path. On these 56 frames hosted is
  best on action and target (0.804 / 0.929), while local Small has the best
  chair rule result of all five arms (11 TP, 1 FP, 0 FN, balanced 0.989;
  gold 0.978, hosted 0.887, Nano 0.932, Base 0.841), and local Base is worst
  on all headline metrics and the slowest back-to-back run (86.5 s). None of
  the local arms
  has run on real HS110D/phone clips (none recorded).

## 5. What this means

1. **Chair rule: good first evidence, with a sampling caveat.** Gold boxes
   flagged 11/11 hand-labelled blocking chairs (all from the rule-hit pool)
   with 2 false flags; 23 rule-miss chair frames held 0 blocking chairs
   (0/23, 95% CI 0-0.143). Hosted `coco/40` caught 9/11 (misses `ext_018`,
   `ext_027`) with false flags `ext_025` and `ext_034`, and flagged no
   rule-miss frame. Local RF-DETR-Nano caught 10/11 (misses `ext_027`, catches
   `ext_018`) with false flags `ext_033` (rule_miss) and `ext_034`, balanced
   0.932. Local RF-DETR-Small caught 11/11 with one false flag (`ext_025`,
   balanced 0.989; no `rule_miss` flags), the best chair result of all five
   arms, and local RF-DETR-Base caught 8/11 (misses `ext_018`, `ext_027`,
   `ext_032`) with false flags `ext_025`, `ext_034` (balanced 0.841). No
   unsafe forward move with a chair ahead in any arm. The 0.55 bottom cut
   lets a mid-distance armchair through (bottom 0.59); 0.60 removed it in gold,
   removed `ext_034` in hosted, and on local Nano removes `ext_034` (balanced
   0.943), while the
   corridor 0.25 change trades a gold false flag for a hosted miss and on
   local Nano also reaches 0.943 (still `ext_033` FP, `ext_027` FN). On local
   Small neither knob removes `ext_025` (its box bottom is about 0.75);
   Small's default 0.989 is already the grid best. Local Base reaches 0.887
   only with a lower 0.10 height cut and bottom 0.60, which recovers `ext_032`
   but adds a `rule_miss` false flag (`ext_049`); bottom 0.60 alone gives
   0.853. Keep the defaults for now and test 0.60 on real clips before
   changing.
2. **Person action: gold (0.768), local Small (0.768), local Nano and Base
   (0.750) fail the 0.80 bar; hosted passes just above it (0.804).** Most of
   the gap is not detector error and not the height cuts; it is the 0.38/0.62
   centre band: people at 0.34-0.38 and 0.63-0.67 get a turn command where a
   human label says centred. Widening to 1/3-2/3 would lift agreement to 0.875
   in gold and hosted, 0.839 with local Nano and Small, and 0.821 with local
   Base. That is a label-design decision because the guard gold labels use
   0.38/0.62.
3. **Target visible:** 0.875-0.929 (gold 0.893, local Nano 0.893, local
   Small 0.893, local Base 0.875, hosted 0.929); small/edge people and
   non-person detections (TV image, dark background, a hand) are the errors
   to watch on real clips.
4. **Still not done:** real HS110D/phone clips. This test used still COCO
   photos from a general photo set, one reviewer who is also the rule's author,
   n=56 (40 main + 16 chair add-on). It is the first external proxy test, not a
   flight result and not a set for tuning thresholds. The frame-extraction and
   local box-export helpers for the real-clip step are in section 6. The local
   box exporter has now run on the 56 COCO frames with Nano, Small and Base
   (local arms above) and with a stub detector, but not yet on a real clip.

## 6. Recording and labelling real HS110D/phone clips (next step, not done here)

1. **Record:** phone camera or HS110D video in an indoor room/warehouse with
   chairs and at least one person. Landscape, camera height about 0.8-1.5 m,
   level view, steady or slowly moving. Aim for 6+ clips of 20-30 s covering:
   empty room, person left/centre/right, person far and close, person outside
   the zone, chair blocking the centre, chairs at the sides, chair at mid and
   near distance. Do not put the clips in training data.
2. **Frames:** extract one frame every 0.5-1 s with `sim/extract_clip_frames.py`.
   It samples one frame every `--every` seconds (default 1.0), cover-crops to
   320x240 and draws the 4 px cyan zone (`deploy/robotops_vlm.fit_320x240`,
   `draw_zone`; zone `DEFAULT_ZONE` or `--zone`), writes `images/<id>.jpg`,
   `rows.jsonl`, a `hand_labels.json` template (rubric + one blank entry per
   frame id; an existing file is never overwritten), and optional 2x2 contact
   sheets (`--sheets`) for hand labelling. It reads video with OpenCV
   (`cv2.VideoCapture`, installed by
   `deploy/setup_*.sh`) or with the `ffmpeg` command line when OpenCV is
   missing (`--backend auto|cv2|ffmpeg`). Aim for at least 40-60 frames with
   about half containing chairs, spread over both blocks and open space. Do
   not pre-select frames by the chair rule: a first review of 56 COCO frames
   showed that choosing chair frames by the rule makes recall look perfect by
   construction.
   ```bash
   python sim/extract_clip_frames.py --video clips/clip1.mp4 clips/clip2.mp4 \
       --out dataset_hs110d --prefix hs110d --every 1.0 \
       --zone 0.30,0.22,0.70,0.78 --sheets hf_work/hs110d_sheets
   ```
   `--video` also takes a folder of clips. The extractor refuses to replace an
   existing `rows.jsonl` unless `--overwrite` is given; `--overwrite` never
   replaces an existing `hand_labels.json`.
3. **Rows:** the extractor writes `dataset_hs110d/rows.jsonl` in the
   `dataset_external_eval/rows.jsonl` format: `id`, `image`, `task`
   (`guard_external`), `group` (default `clip`; edit per frame to
   `inside`/`outside`/`empty` if you want the by-group table), `zone`
   (normalized), `persons` and `chairs` (empty: no gold boxes on real clips),
   `source` (`clip:<name>@t=<s>s`), `clip`, `time_s`. Add `chair_pool` if you
   want the per-pool breakdown (`rule_hit`/`rule_miss`/`no_chair`); it is
   optional for a new set and the evaluator treats a missing field as
   `no_chair`.
4. **Hand labels:** fill every entry in the `hand_labels.json` template that
   the extractor wrote (rubric plus one blank entry per frame id with
   `target`, `action`, `chair` = `null`). Set `target` and `chair` to
   `true`/`false`, `action` to one of `FORWARD`/`BACKWARD`/`LEFT`/`RIGHT`/
   `HOVER`, add a short `note`, fill `labeller` and `date`, and replace the
   `how` text with how you labelled (sheets or crops viewed, any box geometry
   printed, second reviewer). The evaluator refuses blank entries and gives a
   clear message for invalid values. Label from the frame only, and let a reviewer who
   has not seen the rule or the boxes do it if possible; do not print box
   geometry before labelling. A second reviewer for a subset is better;
   report agreement between reviewers if possible.
5. **Boxes for the live path:** run the local RF-DETR box exporter:
   ```bash
   python sim/export_local_boxes.py --data dataset_hs110d/rows.jsonl \
       --out dataset_hs110d/boxes_nano.json --variant nano --score-floor 0.25
   ```
   It uses the same local RF-DETR path as `deploy/roboflow_check.py --local`
   (needs `pip install rfdetr` + CPU torch; public weights, no account) and
   writes one JSON object `{"meta": {...}, "by_id": {frame_id: [{"label":
   "person"|"chair", "score": s, "box": [x1, y1, x2, y2]}]}}` in 320x240 pixels.
   `meta` records the detector, weights, score floor, box counts, timing and
   the rfdetr/torch versions; `sim/eval_external.py` records it in the result
   (a bare `{frame_id: [...]}` map is also accepted). Boxes stay in the file down
   to `--score-floor` 0.25 and the evaluator applies its own `--threshold`
   (default 0.4); other classes are dropped. Alternatively use
   `--detector roboflow-hosted` directly on the frames (no boxes file needed;
   it writes the boxes into its result JSON).
6. **Score:**
   ```bash
   python sim/eval_external.py --data path/to/rows.jsonl --labels path/to/hand_labels.json \
       --detector boxes --boxes path/to/boxes.json \
       --out results/rule_external_hs110d.json --log logs/rule_external_hs110d.txt
   ```
   With boxes from `sim/export_local_boxes.py`, use `--detector boxes`; with
   manually drawn boxes, use `--detector boxes` with your boxes file; with
   COCO-style gold boxes, put them in `persons`/`chairs` and use
   `--detector gold`. `--detector boxes` refuses a boxes file that lacks any
   id from `rows.jsonl` (run the exporter on the full set; `--limit` is for
   smoke tests only). For a non-COCO set the report title, dataset note and
   notes switch to the custom-set text (no COCO sampling claims), and the
   chair-pool table is reported as n/a when rows have no `chair_pool` field.
   A subset of COCO rows reports itself as a mini500 subset, not as the
   56-frame set.

**Status of the helpers (30 Dec 2026):** `sim/extract_clip_frames.py` and
`sim/export_local_boxes.py` were added and are tested offline in
`sim/selftest.py`: a synthetic 3.2 s test clip (ffmpeg backend, 4 frames,
320x240 + cyan zone, `rows.jsonl` + contact sheet), a fake OpenCV reader for
the cv2 frame selection, a stub detector whose boxes are exported and scored
through `sim/eval_external.py --detector boxes` on a custom 2-frame set (custom
report text with no COCO claims, refusal of a boxes file with a missing id),
a 2-row COCO subset report check, and the `hand_labels.json` template (rubric
matches `dataset_external_eval/hand_labels.json`, blank entry per frame id,
refused by `load_set` with clear blank/invalid messages, filled labels kept
and loadable when the extractor runs again with `--overwrite`, mismatched
labels kept with a warning).
`sim/check_doc_numbers.py` (also run inside `sim/selftest.py`) checks that the
headline scores, chair counts, main-40/add-on split, grids, mismatch ids,
timings and box counts quoted in the six markdown docs match the stored result
and boxes JSON, fails if a tracked input is missing, and runs three in-memory
tamper cases proving that drift is caught. It does not parse this findings PDF.
No real HS110D/phone clip was recorded
here. Local RF-DETR-Nano ran on the 56 COCO frames on 30 Dec 2026, and
RF-DETR-Small and Base on 31 Dec 2026 (section 4, local arms; stored boxes in
`dataset_external_eval/boxes_local_rfdetr_{nano,small,base}.json`, results in
`results/rule_external_coco_local_rfdetr_{nano,small,base}.json`). All three
stored local arms reproduce offline in `sim/selftest.py` without torch/rfdetr;
the exporter has not yet run on a real clip. The OpenCV decode path was tested
with a stub reader only, not with a real phone clip.

## 7. Reproduce this test

```bash
# 1. Build frames, boxes and contact sheets from Hugging Face (network)
python sim/build_external_eval.py --cache hf_work/coco_mini500 \
    --out dataset_external_eval --sheets hf_work/sheets

# 2. Hand labels are in dataset_external_eval/hand_labels.json

# 3. Gold-box arm (offline)
python sim/eval_external.py --detector gold \
    --out results/rule_external_coco_gold.json --log logs/rule_external_coco_gold.txt

# 4. Local RF-DETR arms: Nano (30 Dec 2026), Small and Base (31 Dec 2026)
#    (needs pip install rfdetr + CPU torch; public weights; offline)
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

# 5. Hosted coco/40 arm (ROBOFLOW_API_KEY, Free Tier only, $0)
python sim/eval_external.py --detector roboflow-hosted --hosted-model coco/40 \
    --out results/rule_external_coco_hosted.json --log logs/rule_external_coco_hosted.txt

# 6. Offline self-tests, including this set, all five stored arms, and the doc-number check
python sim/selftest.py
# doc numbers vs stored JSON alone (exit code 1 on any mismatch or missing input)
python sim/check_doc_numbers.py
```

## 8. Real handheld clips (Wikimedia Commons, 31 Dec 2026)

Status: **done for CC handheld clips; real HS110D/drone clips are still not
recorded.** This is the video-frame external test that section 6 prepares for.
Data: `dataset_real_clips/` (README, `sources.json`, `rows.jsonl`, 60 frames,
`hand_labels.json`). Result: `results/rule_external_real_clips.json`, log:
`logs/rule_external_real_clips.txt`.

### 8.1 Clips, frames and hand labels

- **Sources:** 8 CC-licensed Wikimedia Commons clips (restaurant, deli, indoor
  passage and hotel-room tours; CC BY 4.0, CC BY-SA 4.0, CC BY 3.0), cut into
  10 segments of 5-18 s. They are handheld/phone-style clips found on Commons,
  **not HS110D or drone footage** and not from the guard source. Twelve
  candidates were reviewed from thumbnail sheets; exterior-only, hotel-promo
  and kitchen clips were dropped. Authors, licences, URLs and cut ranges are in
  `dataset_real_clips/sources.json`.
- **Frames:** one frame every 2.0 s from each segment start, 60 frames total
  (3-9 per segment), 320x240 cover-crop + 4 px cyan zone, extracted with
  `sim/extract_clip_frames.py --every 2.0 --backend ffmpeg`. Frames, cuts and
  zones were fixed before any detector box or rule output. Clip `01` was cut
  to 15.5 s (not 16.0 s) because its sample at 16.0 s had no decodable frame at
  the exact end of a 16.0 s cut. Spring Court frames have burned-in English
  subtitles near the bottom and a small show mark near the edges.
- **Hand labels:** one reviewer (Freebuff, who also wrote the rule). Labels
  were made from 2x2 labelled sheets (frames 2x larger, no boxes, no rule
  output), with 3x single frames or lower-half crops for borderline person
  overlap and close-chair calls. No box geometry was printed before labels
  were final; labels were written before the hosted run and frozen after
  scoring. No second reviewer. Rubric is the same thirds/quarters rubric as
  section 3 (`target` 38/60 true, `chair` 15/60 true; actions BACKWARD 12,
  FORWARD 10, HOVER 37, LEFT 1, RIGHT 0).
- **Detector:** hosted Roboflow Serverless Cloud API `coco/40` (RF-DETR Medium
  on COCO), score threshold 0.4, pick `zone_center`, chair rule `cx` 0.22-0.78,
  height >= 0.14, bottom >= 0.55. Free Tier before and after, $0; 60/60 frames
  HTTP 200, 0 retries, 5.6 s total, median 83.1 ms/frame (mean 92.9, p95 127.6,
  max 586.4 ms; network included). Estimated 0.01128 credits (worst case
  0.02256 with 1 retry/frame) of the 10 free monthly credits; usage was not
  read back. Local RF-DETR arms were not run on these clips.

### 8.2 Headline (hand labels as gold)

| Arm (60 frames) | Action | Target | Chair flag agrees | Unsafe | Guard pass bar |
|---|---:|---:|---:|---:|---|
| Hosted `coco/40` + rule + chair safety | 0.7333 (44/60), 95% CI 0.6099-0.8287 | 1.0000 (60/60), 95% CI 0.9398-1.0 | 0.8500 (51/60) | 1 | **FAIL** |

- Bar: n >= 20, action >= 0.80, target >= 0.85, unsafe == 0. Action is close
  to the 56-photo COCO test range (0.733 vs 0.750-0.804 action; 1.000 vs
  0.875-0.929 target). The single unsafe frame fails the bar even without the
  action gap.
- Raw person geometry before chair block: action 0.7500; no-chair-rule person
  action 0.7500 (0.6053 on the 38 hand-target frames). Chair rule flagged 22
  frames and changed FORWARD->HOVER on 8; unsafe FORWARD-with-chair: 8 without
  the chair rule -> 1 with it.
- **Target visible: 60/60.** The detector had at least one person box in the
  zone on all 38 target frames and none on all 22 no-target frames. The 22
  no-target frames include empty hotel rooms, doors, counters, beds and
  chair-only frames.
- **Chair rule: TP 14, FP 8, FN 1, TN 37;** sensitivity 0.9333 (95% CI
  0.7018-0.9881), specificity 0.8222 (95% CI 0.6867-0.9071), precision 0.6364,
  balanced accuracy 0.8778. The chair rule blocked 7 of the 8 frames whose raw
  person action was FORWARD while a hand-labelled chair was ahead.

### 8.3 What failed and why

**Chair safety (1 unsafe, 8 false flags, 1 miss):**

- **Unsafe `clip_004` (FN):** hand chair true (orange wooden chairs behind the
  foreground table in the centre) and hand action FORWARD; raw and final rule
  action FORWARD. The detector returned four chair boxes (scores 0.41-0.59):
  the two central boxes have height 0.11 and 0.12 (below the height cut 0.14),
  the left-centre box has height 0.15 but `cx` 0.21 (just outside the corridor
  0.22-0.78), and the left box has `cx` 0.09. So the miss is detector geometry
  (short boxes for chairs hidden behind a table) meeting the height and
  corridor cuts, not a missing chair class.
- **False flags (8):** `clip_001` (corridor includes a chair at `cx` 0.76 on
  the right behind the seated man; the hand note is about the close person
  filling the centre, not a chair), `clip_008` (narrow chair sliver, width
  0.05, at `cx` 0.36; hand note: chair only at right edge), `clip_030` (red
  chair at `cx` 0.26, left edge in the hand
  note), `clip_033` (right-side chair at `cx` 0.74), `clip_037` and
  `clip_038` (far background office chair; height 0.28-0.32 and bottom
  0.55-0.57 just pass the cuts), `clip_047` (bottom-left foreground armchair,
  `cx` 0.36, bottom 1.0; the hand note reserves "chair ahead" for the central
  band), and `clip_057` (near-table chair at bottom centre, bottom 1.0; the
  hand note said chairs at sides only, so this FP is an arguable hand call,
  left frozen).
- **Clues, not tuning:** the chair grid (64 combos) gives default balanced
  0.8778, range 0.844-0.944; best 0.944 in-sample at corridor +-0.20 or +-0.22,
  min height 0.10, min bottom 0.60 (15 TP, 5 FP, 0 FN, 40 TN). That combination
  would recover `clip_004` and drop 3 FPs on these 60 frames, but it is chosen
  on the same frames; test it on a new set before changing defaults. The
  current 0.14 height cut is too tall for chairs hidden behind tables.

**Person action (16 mismatches; 44/60 = 0.7333):**

- **4 are the chair block working as intended, counted as wrong by the
  person-only action rubric:** `clip_010`, `clip_053`, `clip_054`, `clip_055`
  have hand action FORWARD and hand chair true; raw action FORWARD, chair flag
  true, final HOVER. The hand rubric defines action without chairs, so the
  safe HOVER is a mismatch. If the expected action is "hand action, with
  FORWARD->HOVER when hand chair is true", agreement is 49/60 = 0.8167 (the 4
  chair-block frames plus `clip_006` and `clip_056` become right; `clip_004`
  becomes wrong), still with 1 unsafe frame (`clip_004`). That diagnostic
  clears 0.80 but still fails the bar on the unsafe frame.
- **4 are person selection / zone membership:** in `clip_001`, `clip_008` and
  `clip_022` the `zone_center` pick chose a tiny far person near the zone
  centre over a large close person inside the zone:
  - `clip_001`: picked box height 0.09, `cx` 0.60; large close box height
    0.65, `cx` 0.34; raw FORWARD, then chair override -> HOVER; hand BACKWARD.
  - `clip_008`: picked height 0.23, `cx` 0.42; close woman box height 0.93,
    `cx` 0.62; raw HOVER; hand BACKWARD.
  - `clip_022`: picked height 0.07, `cx` 0.53; people boxes height 0.70 (the
    plaid man, `cx` 0.51) and 0.71 (`cx` 0.22); raw FORWARD; hand HOVER.
  - `clip_023`: the close blurred foreground person (height 0.93, `cx` 0.26)
    overlaps the zone but has its box centre outside the zone, so the rule
    considered only a centre person (height 0.73, `cx` 0.55) -> BACKWARD;
    hand LEFT. The hand rubric counts a person partly inside the zone.
- **8 are cut-point differences** between the rule (x 0.38/0.62, h 0.22/0.62)
  and the hand rubric (thirds 1/3-2/3, quarters 1/4-2/3):
  - `clip_006` (box height 0.23) and `clip_056` (0.24) sit just above the 0.22
    far cut -> HOVER; hand FORWARD (under 1/4 = 0.25).
  - `clip_007`: `cx` 0.37 just inside the 0.38 left cut -> LEFT; hand centre
    third (above 1/3) and height 0.79 -> BACKWARD.
  - `clip_013` and `clip_014`: chosen box height 0.20/0.22 -> FORWARD; hand
    HOVER (visible height about 0.29; the detector box is cut at the audience
    heads).
  - `clip_021`: height 0.66 just over the 0.62 close cut -> BACKWARD; hand
    HOVER (about 0.60-0.63, below 2/3).
  - `clip_059` and `clip_060`: `cx` 0.63 just right of the 0.62 cut -> RIGHT;
    hand BACKWARD (centre third, height 0.86/0.85 close).
- **Person-threshold grid** (81 combos, geometry only, chair block not
  applied): default 0.7500; range 0.6667-0.8833; best 0.8833 (53/60) at x
  0.33/0.67, far height 0.18, close height 0.68 (unique). Like the COCO test,
  widening the centre band to thirds matches the hand rubric better; that is a
  label-design change because the guard gold labels use 0.38/0.62.

### 8.4 What this changes in the recommendation

1. **Mixed result: target detection and chair safety hold up, steering still
   fails and is under-tested.** Target detection is 60/60 and the chair rule
   caught 14/15 close chairs and blocked 7 of 8 dangerous forward moves. But
   the set fails the bar on 1 unsafe frame (`clip_004`), and steering coverage
   is thin: 1 LEFT and 0 RIGHT hand labels, so left/right turning is
   practically untested. This is consistent with the 56-photo test: target and
   chair safety look usable; steering needs more data and a fix to the person
   pick.
2. **The `zone_center` person pick is the wrong pick for real scenes with
   crowds.** On held-out CCTV frames it won because there was usually one
   person; on restaurant and corridor clips a distant person near the zone
   centre can beat a large close person in the zone. Try a close-first or
   largest-box-first candidate filter (and count a person whose box centre is
   just outside the zone but whose body clearly overlaps it) and re-test on a
   new clip set. Do not switch based only on these 4 frames.
3. **The chair height cut 0.14 misses close chairs hidden behind tables.**
   A 0.10 cut with bottom 0.60 is the in-sample clue; validate it on new
   clips. Keep checking `FORWARD` against the chair flag until then.
4. **The pass bar itself needs a safe-action reading for video sets.** Because
   the action rubric labels the person-only direction and the chair flag is a
   separate bit, a correct `FORWARD -> HOVER` block is scored as an action
   error. Report both the raw rubric agreement (44/60 = 0.7333) and the
   safe-action agreement (49/60 = 0.8167), and keep unsafe as the hard gate.
   Under either reading this set fails on `clip_004`.
5. **Still not done:** HS110D/drone footage, right-side people (0 RIGHT hand
   labels here, 1 LEFT), a second reviewer, more than one detector arm, and
   enough clips to tune or validate thresholds. The next useful step is
   recording 6+ short phone/HS110D clips with the section 6 protocol (now
   using the same extractor; local RF-DETR arms still need torch/rfdetr
   installed), including people at left and right, and asking a reviewer who
   has not seen the rule to label a subset.
