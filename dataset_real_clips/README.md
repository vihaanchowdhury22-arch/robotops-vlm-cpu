# dataset_real_clips - 60 hand-labelled frames from CC handheld clips

Second external check of the guard rule and the chair safety rule: real video
frames from handheld/phone-style clips, not still COCO photos. These are
CC-licensed Wikimedia Commons clips (restaurant, deli, indoor passage and hotel
room tours), **not HS110D or drone footage**, and not from the guard source.
No camera or drone hardware was available here.

## Files

| File | What it is |
|---|---|
| `rows.jsonl` | 60 rows: `id`, `image`, `task` (`guard_external`), `group` (`clip`), `zone` `(0.30, 0.22, 0.70, 0.78)`, empty `persons`/`chairs` (no gold boxes on real clips), `source` (`clip:<file>@t=<s>s`), `clip`, `time_s` (seconds from the start of the trimmed segment) |
| `images/clip_001.jpg` ... `clip_060.jpg` | 320x240 RGB guard frames (cover-crop + 4 px cyan zone), JPEG quality 88, about 1.4 MB total |
| `hand_labels.json` | visual labels for all 60 frames (`target`, `action`, `chair`, `note`), rubric and provenance |
| `sources.json` | 8 source clips / 10 segments: Commons title, page, original file URL, author, licence, original duration and video dimensions, downloaded WebM SHA-256 and byte size, cut range, processing, frame ids and original time of each frame |

The raw clips are not stored in the repo (one is 79 MB); get them from the
`original_url` in `sources.json` and cut with `cut_start_s`/`cut_end_s`.

## Source clips and cuts

Ten segments from eight Commons files (`sources.json` has full URLs):

| Clip file | Frames | n | Source (Commons title) | Author | Licence | Cut in original | Original |
|---|---|---:|---|---|---|---|---|
| `01_dancoj2.mp4` | `clip_001`..`clip_008` | 8 | Dancoj en restoracio en Kusko 2.webm | RG72 | CC BY-SA 4.0 | 0-15.5 s of 19.188 s | 1920x1080 |
| `02_restolimo.webm` | `clip_009`..`clip_012` | 4 | Restoracio en Limo (Peruo).webm | RG72 | CC BY-SA 4.0 | full 6.923 s | 1920x1080 |
| `03_dancoj1.webm` | `clip_013`..`clip_015` | 3 | Dancoj en restoracio en Kusko.webm | RG72 | CC BY-SA 4.0 | full 5.675 s | 1920x1080 |
| `04_loveski.webm` | `clip_016`..`clip_020` | 5 | Loveski Deli - Febraury 2024 - Sarah Stierch 07.webm | Sarah Stierch (User:Missvain) | CC BY 4.0 | full 9.763 s | 1080x1920 |
| `05_enirejo.webm` | `clip_021`..`clip_029` | 9 | Enirejo de pasejo en la Internacia Financa Centro (Honkongo) 01.webm | RG72 | CC BY-SA 4.0 | full 17.42 s | 1920x1080 |
| `06_peking_a.mp4` | `clip_030`..`clip_034` | 5 | Hotela ĉambro en Pekino.webm | RG72 | CC BY-SA 4.0 | 0-10 s of 81.937 s | 640x480 |
| `07_peking_b.mp4` | `clip_035`..`clip_038` | 4 | Hotela ĉambro en Pekino.webm | RG72 | CC BY-SA 4.0 | 30-38 s of 81.937 s | 640x480 |
| `08_porto_living.mp4` | `clip_039`..`clip_047` | 9 | Porto Santo Maria hotel room tour in Funchal, Madeira.webm | Andrew Mason | CC BY 3.0 | 68-86 s of 128.821 s | 640x480 |
| `09_spring_a.mp4` | `clip_048`..`clip_051` | 4 | The Oldest Chinese Restaurant in Singapore- Spring Court - Food Stories.webm | SETHLUI.com | CC BY 3.0 | 0-7 s of 370.981 s | 1920x1080 |
| `10_spring_b.mp4` | `clip_052`..`clip_060` | 9 | The Oldest Chinese Restaurant in Singapore- Spring Court - Food Stories.webm | SETHLUI.com | CC BY 3.0 | 158-176 s of 370.981 s | 1920x1080 |

- `02`, `03`, `04`, `05` are the original files; the others are H.264
  transcodes (CRF 20, audio removed) in `/tmp` while cutting. Frame time in
  `rows.jsonl` is relative to the trimmed segment (`cut_start_s + time_s` =
  original time; the list is in `sources.json`).
- The Spring Court segments have burned-in English subtitles near the bottom
  and a small show mark near the edges; they are outside most zones but are in
  the frame.
- Attribution: credit each author and licence; frames derived from CC BY-SA
  clips (`01`, `02`, `03`, `05`, `06`, `07`) must stay under CC BY-SA 4.0.

## How the clips and frames were picked

Twelve candidate Commons clips were downloaded and reviewed from thumbnail
sheets; eight indoor scenes with people and/or chairs were kept. Rejected
candidates were exterior-only, a hotel promo, or a kitchen with no clear
people/chairs. Ten segments (5.675-18 s) were cut from the eight sources, and
`sim/extract_clip_frames.py --every 2.0 --backend ffmpeg` took one frame every
2.0 s from the start of each segment (60 frames total; 3-9 per segment).
Frames, zones and cuts were fixed without looking at detector boxes or rule
output. Clip `01` was cut to 15.5 s because the first 16.0 s cut had its last
sample at 16.0 s with no decodable frame at that point (extractor error; the
cut was shortened by 0.5 s and extraction rerun).

## Hand labels

Rubric (full text in `hand_labels.json`):

- `target`: true when a real person (not a photo on a screen, not a reflection)
  is clearly visible inside the cyan rectangle, even partly.
- `action`: if `target` is false, `HOVER`. Otherwise, for the person in the
  zone: `LEFT` when the person's centre is in the left third, `RIGHT` when in
  the right third; otherwise centred: `FORWARD` when the visible body height is
  under about 1/4 of the frame, `BACKWARD` when over about 2/3, else `HOVER`.
  These are thirds/quarters, **not** the rule's 0.38/0.62 and 0.22/0.62 cut
  points.
- `chair`: true when a chair is clearly ahead in the central band and looks
  close (base reaches the lower third, or the back is right behind the
  foreground table/counter), so a straight `FORWARD` move could hit it. False
  for no chair, side chairs, far background chairs, or a chair arm at the
  edge only.

**Provenance (not a blind independent panel):** one reviewer (Freebuff, who
also wrote the rule) labelled all 60 frames from 2x2 labelled sheets (frames
2x larger, no boxes, no rule output), then viewed 3x single frames or
lower-half crops for borderline person overlap and close-chair calls. No box
geometry was printed before the labels were final. Labels were written before
the hosted detector ran and left frozen after scoring. No second reviewer.

Label counts: `target_visible=true` 38/60, `chair_ahead=true` 15/60; actions
BACKWARD 12, FORWARD 10, HOVER 37, LEFT 1. There are 22 frames with no person
in the zone (empty rooms/counters, hotel bed/doors, chair-only frames) and 15
with a close chair ahead.

## Results and commands

Run on 31 Dec 2026 with hosted Roboflow `coco/40` (RF-DETR Medium on COCO,
Free Tier, $0):

```bash
python sim/eval_external.py --data dataset_real_clips/rows.jsonl \
    --labels dataset_real_clips/hand_labels.json --detector roboflow-hosted \
    --hosted-model coco/40 --out results/rule_external_real_clips.json \
    --log logs/rule_external_real_clips.txt
```

Result: `results/rule_external_real_clips.json`, log:
`logs/rule_external_real_clips.txt`. Full analysis:
[`../docs/EXTERNAL_TEST.md`](../docs/EXTERNAL_TEST.md) section 8.

| Arm (60 frames) | Action | Target | Chair flag agrees | Unsafe | Guard pass bar |
|---|---:|---:|---:|---:|---|
| Hosted `coco/40` + rule + chair safety | 0.7333 (44/60) | 1.0000 (60/60) | 0.8500 (51/60) | 1 | FAIL |

- Action 95% Wilson CI 0.6099-0.8287; target 95% Wilson CI 0.9398-1.0.
  Bar: n >= 20, action >= 0.80, target >= 0.85, unsafe == 0.
- Raw person geometry before chair block: action 0.7500; no-chair-rule person
  action 0.7500 (0.6053 on the 38 hand-target frames). Chair rule flagged 22
  frames and changed FORWARD->HOVER on 8; unsafe FORWARD-with-chair: 8 without
  the chair rule -> 1 with it.
- Chair rule: TP 14, FP 8, FN 1, TN 37; sensitivity 0.9333 (95% CI
  0.7018-0.9881), specificity 0.8222 (95% CI 0.6867-0.9071), precision 0.6364,
  balanced accuracy 0.8778. FP ids: `clip_001`, `clip_008`, `clip_030`,
  `clip_033`, `clip_037`, `clip_038`, `clip_047`, `clip_057`; FN: `clip_004`.
- Hosted call: 60/60 HTTP 200, 0 retries, 5.6 s total, median 83.1 ms/frame
  (mean 92.9, p95 127.6, max 586.4 ms); Free Tier before and after; estimated
  0.01128 credits (worst case 0.02256 with 1 retry/frame) of 10 free monthly
  credits, $0; usage was not read back.
- Action mismatches (16): `clip_001`, `clip_006`, `clip_007`, `clip_008`,
  `clip_010`, `clip_013`, `clip_014`, `clip_021`, `clip_022`, `clip_023`,
  `clip_053`, `clip_054`, `clip_055`, `clip_056`, `clip_059`, `clip_060`.
  Causes: 4 are the chair block doing its job (`clip_010`, `clip_053`,
  `clip_054`, `clip_055`: hand action FORWARD and hand chair true, raw FORWARD,
  chair flag true -> HOVER; the hand action rubric ignores chairs); 4 are
  person selection (`clip_001`, `clip_008`, `clip_022`: tiny far person near
  the zone centre picked over a large close person; `clip_023`: close person
  at left overlaps the zone but has its box centre outside the zone, so the
  rule picks a centre person instead); 8 are cut-point differences (rule x
  0.38/0.62 and h 0.22/0.62 vs hand thirds/quarters: `clip_006`, `clip_007`,
  `clip_013`, `clip_014`, `clip_021`, `clip_056`, `clip_059`, `clip_060`).
  If the expected action is "hand action, with FORWARD->HOVER when hand chair
  is true", agreement is 49/60 = 0.8167 (the 4 chair-block frames plus
  `clip_006`/`clip_056` become right; `clip_004` becomes wrong), still with
  1 unsafe frame (`clip_004`).
- Person grid (81 combos): default 0.7500; range 0.6667-0.8833; best 0.8833
  (53/60) at x 0.33/0.67, far height 0.18, close height 0.68. Chair grid
  (64 combos): default 0.8778; range 0.844-0.944; best 0.944 (15 TP, 5 FP,
  0 FN, 40 TN) at corridor +-0.20 or +-0.22, min height 0.10, min bottom 0.60.
  These are small-sample clues, not tuned values.

## Limits

- Not HS110D/drone clips: CC handheld/phone-style tourism, restaurant and
  hotel-room footage found on Commons. No flight, altitude change or warehouse.
- One reviewer who knows the rule; no second reviewer; 60 frames from 10
  segments of 8 clips, so frames within a clip are correlated and the sample is
  not representative.
- One detector arm only (hosted `coco/40`, COCO-trained and not trained on
  these frames); local RF-DETR arms were not run on these clips.
- The rubric's action and chair labels are separate: hand action is
  person-only, while the rule's final action also applies the chair block.
  That accounts for 4 of the 16 action mismatches (`clip_010`, `clip_053`,
  `clip_054`, `clip_055`) and makes the headline action score stricter than the
  safe-action score above.
- Coverage: hand actions include only 1 LEFT and 0 RIGHT frames, so the
  left/right steering rule is practically untested on this set.
- Do not tune thresholds on these 60 frames; use them to choose what to test
  next.
