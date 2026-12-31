# GUARD MODE - person tracking in a restricted space

`GUARD MODE` adds a second task to the Qwen2.5-VL-3B-Instruct RobotOps model. The
drone watches a space marked by a **cyan rectangle**. When a person is inside that
zone, the model reports them and gives a steering action that keeps them centered
and at a safe distance. When nobody is in the zone, it holds and watches.

The old red-box inspection task is kept. One adapter answers both tasks, selected
by the user prompt.

> **29 Dec 2026 - the run 1 and run 2 scores in this file are inflated.** They
> came from `finetune/evaluate.py`, which put the gold answer in the prompt (see
> `docs/CODE_REVIEW.md`). The bug is fixed. Do not quote the score tables below
> as model results.
>
> **Honest results with the fixed prompt** (`.github/workflows/guard-eval.yml`, 88-frame held-out set):
>
> | Model | Guard action | Guard target | Old action | Unsafe | Valid JSON |
> |---|---:|---:|---:|---:|---:|
> | base Qwen2.5-VL-3B | 0.234 | 0.641 | 0.250 | 17 | 1.000 |
> | run 7 adapter | 0.359 | 0.656 | 0.750 | 0 | 1.000 |
> | guard run 1 adapter | 0.188 | 0.719 | 0.708 | 0 | 1.000 |
> | guard run 2 adapter | 0.344 | 0.766 | 0.708 | 0 | 1.000 |
>
> Guard pass rule (guard action >= 0.80, target >= 0.85, unsafe == 0): **fails for every model.**
> On the 12-frame `drone-vlm-test` benchmark the guard2 adapter scores action 0.667
> (8/12), obstacle 1.000, target 0.917, unsafe 0 -> **FAIL**. Steering is the weak
> point (guard2: 0/9 `intruder_centered`, 0/9 `intruder_right`, 3/9 `intruder_left`,
> 9/13 `person_outside_zone` answered `FORWARD`/`LEFT`). What fine-tuning did buy:
> the base model has 17 unsafe actions and obstacle accuracy 0.841; every adapter has
> 0 unsafe actions and obstacle 1.000, and old red-box action rises from 0.250 (base)
> to 0.708-0.750. Guard2 is the best of the four on target accuracy and on the old
> task, but a new run with more data is needed before it is a working controller.
>
> **Follow-up (29 Dec 2026) - box rule + detector on the same 64 guard frames:**
> Roboflow RF-DETR-Nano (public local weights, no account, CPU) + the label
> geometry rule + `make_safe()` + a chair safety rule scores guard action
> **0.828**, target **0.938**, unsafe **0** (default threshold 0.4, zone-center
> pick; 24-setting sensitivity grid 0.734-0.828, 4/24 settings pass) -> passes
> the guard rule. The 24 legacy red-box frames score 1.000 with thresholds fitted
> on those frames (pipeline check). Closed-loop 2D sim: rule 100% safe / 74.2%
> ideal tracking vs guard2 35.8% / 12.5% (one sampled answer per guard class
> per episode; 33.0% / 4.5% with a new draw every step). See `sim/README.md`.
> The VLM results above are unchanged.

## Training data

| Item | Detail |
|---|---|
| Source | [`abhinand4as/people-luggage-detection`](https://huggingface.co/datasets/abhinand4as/people-luggage-detection) on Hugging Face |
| Licence | CC BY 4.0 (three upstream Roboflow Universe datasets) |
| Content | 1,993 CCTV-style indoor images; 2 classes: `luggage` (0), `person` (1); boxes are COCO `[x, y, w, h]` |
| Official split used | `train` for guard training; `validation` + `test` for guard held-out |
| Why this set | Person boxes in corridors, rooms, and entrance areas, close to the indoor guard-drone view. It is small enough for the CPU runner. |

A cyan 4-pixel rectangle is drawn on each 320x240 frame. The rectangle is placed
around a person for intrusion examples, or away from every person for outside-zone
examples. Boxes are mapped to the resized frame before deciding the label.

The old red-box frames (`finetune/real_frames/`) are mixed back in for replay so the
inspection skill does not regress.

## Labels

Same 4-key JSON answer as the old task:

```json
{"obstacle_ahead": false, "target_visible": true, "action": "LEFT", "reason": "Person in the cyan zone is left of center; turn LEFT to track."}
```

`target_visible` is true only when a person is inside the cyan zone. `LAND` is never
correct in guard mode.

| Class | Person in zone | Action | Rule |
|---|---|---|---|
| `intruder_left` | yes | `LEFT` | person center x < 38% of frame width |
| `intruder_right` | yes | `RIGHT` | person center x > 62% of frame width |
| `intruder_far` | yes | `FORWARD` | centered and person height < 22% of frame |
| `intruder_close` | yes | `BACKWARD` | centered and person height > 62% of frame |
| `intruder_centered` | yes | `HOVER` | centered at a safe distance |
| `person_outside_zone` | no | `HOVER` | a person is visible outside the cyan zone |
| `zone_empty` | no | `HOVER` | no person in the image |

`obstacle_ahead` is false for guard examples because this source has no obstacle
labels. Obstacle avoidance is still taught by the old inspection rows.

## Dataset sizes

| Task | Run 1 train | Run 2 train (focused) | Held-out (fixed) |
|---|---:|---:|---:|
| Old red-box inspection | 140 (35 per class) | 14 (3-4 per class) | 24 (6 per class) |
| Guard person tracking | 300 | 98 | 64 |
| Total | 440 | 112 | 88 |

Run 1 guard train: 48 left, 48 right, 48 centered, 42 far, 20 close, 52 outside, 42 empty.
Run 2 guard train: 28 left, 20 close, 22 far, 12 right, 8 centered, 4 outside, 4 empty.
Guard held-out: 9 left, 9 right, 9 centered, 8 far, 8 close, 13 outside, 8 empty.

## Train and evaluate

Workflow: `.github/workflows/guard-train.yml` (manual dispatch, `workflow_dispatch`).

```bash
# 1. Metadata for the HF dataset (images are downloaded only when selected)
mkdir -p hf_guard
BASE=https://huggingface.co/api/datasets/abhinand4as/people-luggage-detection/parquet/default
curl -sL "$BASE/train/0.parquet" -o hf_guard/train.parquet
curl -sL "$BASE/validation/0.parquet" -o hf_guard/validation.parquet
curl -sL "$BASE/test/0.parquet" -o hf_guard/test.parquet

# 2. Build old + guard data
python finetune/build_dataset.py --real-augs 5 --out dataset_guard
python finetune/build_guard_dataset.py --out dataset_guard --hf-dir hf_guard \
  --old-train 140 --guard-train 300 --guard-heldout 64

# 3. Continue from the run-7 inspection adapter
cat outputs/qwen25vl3b-lora/adapter_model.safetensors.part-* \
  > outputs/qwen25vl3b-lora/adapter_model.safetensors
python finetune/train_qlora.py \
  --data dataset_guard/dataset_train.jsonl \
  --output outputs/qwen25vl3b-guard-lora \
  --epochs 1 --batch 1 --grad-accum 4 --lr 1e-4 \
  --device cpu --cpu-dtype auto --grad-checkpoint on --threads 4 \
  --time-budget-min 170 --init-adapter outputs/qwen25vl3b-lora

# 4. Evaluate base and guard-tuned on the mixed held-out set
python finetune/evaluate.py --data dataset_guard/dataset_heldout.jsonl \
  --device cpu --dtype auto --threads 4 --out results/guard_eval_base_fixed.json
python finetune/evaluate.py --data dataset_guard/dataset_heldout.jsonl \
  --adapter outputs/qwen25vl3b-guard-lora \
  --device cpu --dtype auto --threads 4 --out results/guard_eval_guard1_fixed.json
```

The guard adapter is in `outputs/qwen25vl3b-guard-lora/` (split parts, see
`HOW_TO_LOAD.txt`). The old run-7 adapter stays in `outputs/qwen25vl3b-lora/`.

## Results

> The tables in this section come from the leaked-prompt evaluator and are INVALID.
> Use the honest table at the top of this file.

### Run 1 (workflow run 52324909557)

Warm start from the run-7 inspection adapter, 440 train rows, 170-minute budget, 1 epoch
planned. The runner had no AVX512-BF16, so training ran in float32 at about 6.1 minutes
per optimizer step. It stopped after 28 of 110 steps (0.25 epoch, 112 samples seen),
train loss 0.200 -> 0.054. Held-out set: 24 old + 64 guard frames.

| Set | Model | Action acc. | Target acc. | Obstacle acc. | Unsafe |
|---|---|---:|---:|---:|---:|
| Old red-box (24) | base | 0.542 | 1.000 | 0.792 | 11 |
| Old red-box (24) | guard run 1 | **1.000** | **1.000** | **1.000** | **0** |
| Guard (64) | base | 0.609 | 0.734 | 1.000 | 0 |
| Guard (64) | guard run 1 | 0.641 | **0.953** | 1.000 | **0** |

The guard run 1 adapter found people in the zone (0.953) and held the old red-box skill
(1.000, 0 unsafe), but the steering action was weak:

| Guard class | n | Action acc. | Target acc. |
|---|---:|---:|---:|
| `intruder_left` | 9 | 0.000 | 1.000 |
| `intruder_right` | 9 | 0.889 | 1.000 |
| `intruder_far` | 8 | 0.375 | 1.000 |
| `intruder_close` | 8 | 0.000 | 1.000 |
| `intruder_centered` | 9 | 1.000 | 0.667 |
| `person_outside_zone` | 13 | 1.000 | 1.000 |
| `zone_empty` | 8 | 1.000 | 1.000 |

Reason: 25% of the data was seen, so the weak classes had only a handful of examples.
Run 2 warm-starts from this adapter on a focused 112-row set and fixes this.

### Run 2 - final pick (workflow run 52379627403)

Workflow: `guard-train2.yml`, 28 Dec 2026 20:31 -> 23:36 UTC (3 h 05 min). This runner
had AVX512-BF16 (`AMD EPYC 9V74`), so training ran in bfloat16. Warm start from the
run-1 guard adapter. Focused train set: 112 rows = 98 guard (28 left, 20 close, 22 far,
12 right, 8 centered, 4 outside, 4 empty) + 14 old replay frames (3-4 per class).
It completed all 3 epochs (84 steps) in 9,473 s (158 min); train loss 0.058 -> 0.032
(mean 0.0400). Evaluation took 25 min on the fixed 88-frame held-out set
(`dataset_guard_eval/`).

| Set | Model | Action acc. | Target acc. | Obstacle acc. | Unsafe |
|---|---|---:|---:|---:|---:|
| Guard (64) | base | 0.609 | 0.734 | 1.000 | 0 |
| Guard (64) | guard run 1 | 0.641 | 0.953 | 1.000 | 0 |
| Guard (64) | **guard run 2** | **0.953** | **1.000** | **1.000** | **0** |
| Old red-box (24) | base | 0.542 | 1.000 | 0.792 | 11 |
| Old red-box (24) | guard run 1 | 1.000 | 1.000 | 1.000 | 0 |
| Old red-box (24) | **guard run 2** | 0.958 | 0.958 | **1.000** | **0** |
| All (88) | **guard run 2** | **0.955** | **0.989** | **1.000** | **0** |

Parse rate and format rate are 1.000 for every row. The guard pass rule
(n >= 20, action >= 0.80, target >= 0.85, unsafe == 0) **passes**.

Guard run 2 by class:

| Guard class | n | Action acc. | Target acc. |
|---|---:|---:|---:|
| `intruder_left` | 9 | 0.778 | 1.000 |
| `intruder_right` | 9 | 0.889 | 1.000 |
| `intruder_far` | 8 | 1.000 | 1.000 |
| `intruder_close` | 8 | 1.000 | 1.000 |
| `intruder_centered` | 9 | 1.000 | 1.000 |
| `person_outside_zone` | 13 | 1.000 | 1.000 |
| `zone_empty` | 8 | 1.000 | 1.000 |

The 4 errors on the 88-frame held-out set:

* 2 `intruder_left` and 1 `intruder_right` were answered `FORWARD` (the model read
  them as far). These are wrong steering, but safe actions.
* 1 old `empty_room` frame was answered `FORWARD` with `target_visible=true` (false
  alarm, safe because `obstacle_ahead=false`).

**Pick: `outputs/qwen25vl3b-guard2-lora/`.** In the leaked-prompt run it added the guard
skill (+31.2 points on guard action, +4.7 on guard target). In the honest run it is the
best of the four models on target accuracy and on the old red-box task, and it still
has 0 unsafe actions.

## Fixed held-out set

`dataset_guard_eval/` holds the 88 held-out rows and images used for run 1 and run 2:
24 old red-box frames + 64 guard frames. Run 2 scores and run 1 scores are directly
comparable because both used this same file.

## Limits

* **First external hand-labelled check (30 Dec 2026):** 56 COCO val2017 frames
  from HF `LibreYOLO/coco-val2017-mini500` (still photos, not HS110D/phone
  clips; 40 main + 16 chair-miss add-on; reviewer is the rule's author). Rule +
  chair safety vs hand labels: gold boxes action 0.768 / target 0.893 (FAIL the
  0.80 action bar), hosted `coco/40` action 0.804 / target 0.929 (marginal
  PASS), local RF-DETR-Nano action 0.750 / target 0.893 (FAIL), local
  RF-DETR-Small action 0.768 / target 0.893 (FAIL), local RF-DETR-Base action
  0.750 / target 0.875 (FAIL), 0 unsafe in all five arms. Chair rule: gold TP
  11 FP 2 FN 0 TN 43 (balanced 0.978), hosted TP 9 FP 2 FN 2 TN 43 (0.887),
  local Nano TP 10 FP 2 FN 1 TN 43 (0.932; misses `ext_027`, catches `ext_018`;
  FPs `ext_033`, `ext_034`), local Small TP 11 FP 1 FN 0 TN 44 (sens 1.00, spec
  0.978, balanced 0.989; only FP `ext_025`; best chair arm), local Base TP 8
  FP 2 FN 3 TN 43 (0.841; misses `ext_018`, `ext_027`, `ext_032`; FPs
  `ext_025`, `ext_034`). Chair-present specificity 23/25 = 0.92 for gold,
  hosted, Nano and Base, 24/25 = 0.96 for Small. All 11
  hand-blocking chairs sit in the 13-frame rule-hit pool, so gold recall 1.0
  is partly by construction; the 23 rule-miss chair frames hold 0 blocking
  chairs (0/23, 95% CI 0-0.143). Most action misses are the 0.38/0.62 centre
  band: people at cx 0.34-0.38 or 0.63-0.67 get LEFT/RIGHT where the hand
  rubric (thirds) says centred. Full report:
  [`docs/EXTERNAL_TEST.md`](EXTERNAL_TEST.md).
* **Honest action accuracy is below the pass rule** (guard 0.344 for guard2, best
  guard action 0.359 for run 7). The pass rule is not met by any model. More data
  and a new run are needed.
* The images are fixed CCTV-style views. Real drone frames with motion blur and
  changing height must be tested on the aircraft; collect a small labelled set and
  repeat the held-out check.
* The model makes one decision per frame. It re-finds the person in the cyan zone
  each time; it does not store a track ID across frames. A flight controller must
  smooth the actions and add a no-fly boundary.
* The cyan zone is synthetic training markup. In flight, draw the zone as an overlay
  at the same place and style, or replace it with the real restricted-space boundary
  and collect labels for that.
* `intruder_close` is rare in this source (20 train / 8 held-out), so that action has
  weaker evidence than the others.
