# robotops-vlm-cpu

> ## IMPORTANT - evaluation prompt bug found and fixed (29 Dec 2026)
>
> `finetune/evaluate.py` used to put the row's gold assistant answer into the prompt before asking the model to answer. The model could read the answer. Every evaluation score in this repo from before this fix (base and tuned, Qwen and GLM, guard and old red-box, including the 28 Dec guard2 results) is therefore inflated and must not be quoted as a model result. Training was not affected: `train_qlora.py` builds the prompt without the answer and masks prompt tokens.
>
> * Fix: `build_messages()` in `finetune/evaluate.py` now stops before the assistant message.
> * Guard: `deploy/selftest.py` fails if the gold answer reappears in the prompt.
> * Honest re-run: `.github/workflows/guard-eval.yml` (manual dispatch, choices `tuned | base | guard1 | run7 | both | all`) evaluates the candidates on the same 88-frame set with the fixed prompt. Results: `results/guard_eval_<name>_fixed.json`, `results/guard2_benchmark_fixed.json`.
>
> ### Honest results with the fixed prompt (29 Dec 2026)
>
> 88-frame held-out set (`dataset_guard_eval/`), fixed prompt. Valid JSON is 1.000 for every row. Obstacle accuracy is 1.000 and unsafe actions are 0 for every adapter; the base model has obstacle 0.841 and 17 unsafe actions.
>
> | Model | Guard action | Guard target | Old red-box action | Old red-box target | All 88 action | All 88 target |
> |---|---:|---:|---:|---:|---:|---:|
> | Qwen2.5-VL-3B base (no adapter) | 0.234 | 0.641 | 0.250 | 0.792 | 0.239 | 0.682 |
> | run 7 adapter (`qwen25vl3b-lora`, old red-box) | 0.359 | 0.656 | 0.750 | 1.000 | 0.466 | 0.750 |
> | guard run 1 adapter (`qwen25vl3b-guard-lora`) | 0.188 | 0.719 | 0.708 | 0.917 | 0.330 | 0.773 |
> | **guard run 2 adapter (`qwen25vl3b-guard2-lora`)** | **0.344** | **0.766** | **0.708** | **0.958** | **0.443** | **0.818** |
>
> **No adapter passes the guard rule** (needs guard action >= 0.80 and target >= 0.85). On the 12-frame `drone-vlm-test` benchmark the guard2 adapter scores action 0.667 (8/12), obstacle 1.000, target 0.917, unsafe 0 -> **FAIL** (needs action >= 0.80; `results/guard2_benchmark_fixed.json`, `logs/guard2_benchmark_score.txt`).
>
> What this means: the fine-tunes learned the answer format and the obstacle flag, and they never pick an unsafe action, but their **suggested direction is not reliable** (guard2: 0/9 `intruder_centered`, 0/9 `intruder_right`, 3/9 `intruder_left`; 9/13 `person_outside_zone` frames answered `FORWARD`/`LEFT`; 6/6 `chair_blocked` frames answered `LEFT`/`RIGHT`). The base model is clearly worse: 17 unsafe actions (mostly `LAND` on `chair_blocked`, `clear_forward` and `empty_room` frames), obstacle accuracy 0.841, all-88 action 0.239. Fine-tuning removed every unsafe action, fixed the obstacle flag and doubled the old red-box action accuracy (0.250 -> 0.708-0.750), but the steering is still below the pass rule. The guard2 adapter is the best of the four on target accuracy and on the old red-box task, and it is the pick for further work. Treat it as experimental and keep the human pilot in control.
>
> ## Start here
>
> * **Laptop / ground copilot kit (ASUS Vivobook):** [`deploy/README.md`](deploy/README.md). The Holy Stone HS110D has no computer link; the laptop shows a suggested action to the human pilot, it does not fly the drone.
> * **12-frame benchmark:** [`drone-vlm-test/README.md`](drone-vlm-test/README.md). 12 fixed frames copied from the held-out set, not new drone footage. `score.py` applies the pass rule. Honest result: FAIL (8/12).
> * **Rule controller + 2D sim bench (no VLM weights needed):** [`sim/README.md`](sim/README.md). RF-DETR-Nano + box rule + safety passes the guard rule (action 0.828, target 0.938 on the 64 guard frames); hosted Roboflow `coco/40` scores 0.859 / 0.938 on the same frames in 9.3 s (median 87 ms/frame, Free Tier $0); closed-loop sim and Roboflow check.
> * **External hand-labelled test (30 Dec 2026):** [`docs/EXTERNAL_TEST.md`](docs/EXTERNAL_TEST.md). 56 hand-labelled COCO val2017 frames from Hugging Face (40 main + 16 chair-miss add-on; real photos, not HS110D/phone clips): rule + chair safety scores action 0.768 (gold boxes, FAIL) / 0.804 (hosted `coco/40`, marginal PASS) / 0.750 (local RF-DETR-Nano, FAIL) / 0.768 (local Small, FAIL) / 0.750 (local Base, FAIL), 0 unsafe; chair rule TP 11 FP 2 FN 0 gold, TP 9 FP 2 FN 2 hosted, TP 10 FP 2 FN 1 Nano, TP 11 FP 1 FN 0 Small (balanced 0.989, best), TP 8 FP 2 FN 3 Base; all 11 blocking chairs sit in the rule-hit pool and 23 rule-miss chair frames hold 0 (recall caveat in the report). Real HS110D/phone clips are still needed.
> * **Real handheld-clip test (31 Dec 2026):** [`docs/EXTERNAL_TEST.md`](docs/EXTERNAL_TEST.md) section 8; `dataset_real_clips/` (10 segments from 8 CC Wikimedia Commons handheld clips, 60 hand-labelled frames, not HS110D/drone). Hosted `coco/40` + rule + chair safety: action **0.7333** (44/60, CI 0.6099-0.8287), target **1.0000** (60/60, CI 0.9398-1.0), chair flag 0.8500 (51/60), unsafe **1** -> **FAIL**; chair TP 14 FP 8 FN 1 TN 37 (sens 0.9333, spec 0.8222). 4 action misses are the chair block vs person-only hand action, 4 person pick/zone misses, 8 cut-point differences; FN/unsafe `clip_004` (chairs behind foreground table, boxes under the 0.14 height cut). Safe-action diagnostic 49/60 = 0.8167, still unsafe 1. Hand labels include 1 LEFT and 0 RIGHT frame, so left/right steering is practically untested. Real HS110D/drone clips are still needed.
> * **Reviewer map:** [`docs/CODE_REVIEW.md`](docs/CODE_REVIEW.md).

## Rule controller + Roboflow RF-DETR (29-30 Dec 2026)

The guard2 VLM fails steering (guard action 0.344). The guard label rule is pure geometry, so this test moves the arithmetic out of the VLM: a detector finds person and chair boxes, a small rule picks the action, and `make_safe()` keeps the safety rules. Full tables and limits: [`sim/README.md`](sim/README.md).

| Controller on the 64 guard held-out frames | Action | Target | Unsafe | Guard rule |
|---|---:|---:|---:|---|
| guard2 VLM + `make_safe()` (honest, measured) | 0.344 | 0.766 | 0 | FAIL |
| **RF-DETR-Nano (Roboflow, local CPU, no account) + rule + chair safety** | **0.828** | **0.938** | **0** | **PASS** |
| **RF-DETR Medium `coco/40` (Roboflow hosted Serverless Cloud API, Free Tier) + rule + chair safety** | **0.859** | **0.938** | **0** | **PASS** |
| RF-DETR-Small (Roboflow, local CPU, no account) + rule + chair safety | 0.859 | 0.938 | 0 | PASS |
| RF-DETR-Base (Roboflow, local CPU, no account) + rule + chair safety | 0.813 | 0.922 | 0 | PASS |
| FasterRCNN MobileNetV3-320 (torchvision) + rule | 0.625 | 0.688 | 0 | FAIL |

* Default setting: person/chair threshold 0.4, zone-center person pick. The guard rule needs n >= 20, action >= 0.80, target >= 0.85, unsafe == 0. Over the 24-setting sensitivity grid (threshold 0.3-0.6 x 3 picks x chair rule on/off) local RF-DETR-Nano action is 0.734-0.828 and 4/24 settings pass; hosted `coco/40` action is 0.797-0.859 and 18/24 settings pass. The same held-out set picked the default, so these scores are not an independent test.
* All guard gold labels have `obstacle_ahead=false` (the source has no obstacle labels). The chair rule flags 3/64 guard frames: safe, but it scores as obstacle 0.953. Legacy 24 red-box frames: the inspect rule scores action/target/obstacle 1.000 with thresholds fitted on those 24 frames (pipeline check only). All 88 frames: rule action 0.875 (hosted 0.898) vs guard2 0.443.
* Closed-loop 2D sim (11 scenarios x 100 seeds x 60 steps, no vision): guard2 VLM + safety 35.8% safe episodes and 12.5% ideal tracking when one sampled answer is reused per class per episode (33.0% / 4.5% if a new answer is drawn every step); rule + chair safety 100% safe and 74.2% ideal tracking. With 15% detector misses + box jitter the rule is 90.9% safe (`results/sim_results*.json`).
* **External hand-labelled test (30 Dec 2026):** 56 hand-labelled COCO val2017 frames from HF `LibreYOLO/coco-val2017-mini500` (real photos, not HS110D/phone clips; reviewer is the rule's author; cyan-zone 320x240 frames in `dataset_external_eval/`): 40 main frames + 16 chair-miss add-on frames (`ext_041`..`ext_056`, COCO chair box does not meet the default chair rule). Rule + chair safety vs hand labels: COCO gold boxes action **0.768**, target 0.893, chair flag 0.964 -> **FAIL** the 0.80 action bar; hosted `coco/40` action **0.804**, target 0.929, chair flag 0.929 -> marginal **PASS** (45/56, CI 0.682-0.887); local RF-DETR-Nano action **0.750** (42/56, CI 0.623-0.845), target 0.893, chair flag 0.946 -> **FAIL**; local RF-DETR-Small action **0.768** (43/56, CI 0.642-0.859), target 0.893, chair flag 0.982 -> **FAIL**; local RF-DETR-Base action **0.750** (42/56), target 0.875, chair flag 0.911 -> **FAIL**; unsafe 0 in all five. Chair rule: gold TP 11 FP 2 FN 0 TN 43, hosted TP 9 FP 2 FN 2 TN 43 (2 detector misses: `ext_018`, `ext_027`), local Nano TP 10 FP 2 FN 1 TN 43 (misses `ext_027`, catches `ext_018`), local Small TP 11 FP 1 FN 0 TN 44 (sens 1.00, spec 0.978, balanced 0.989; only FP `ext_025`; best chair arm), local Base TP 8 FP 2 FN 3 TN 43 (misses `ext_018`, `ext_027`, `ext_032`); false flags are `ext_025` (mid-distance armchair, bottom ~0.59) and `ext_034` (chair arm at the corner, cx 0.22) for gold, hosted and Base, `ext_033` (rule_miss add-on frame) and `ext_034` for local Nano, and only `ext_025` for local Small; specificity on the 25 frames with a chair box that are hand non-blocking is 23/25 = 0.92 for gold, hosted, Nano and Base, 24/25 = 0.96 for Small. **Recall caveat:** all 11 hand-blocking chairs are in the 13-frame rule-hit pool (gold sensitivity 1.0 partly by construction); the 23 rule-miss chair frames (7 main + 16 add-on) hold 0 blocking chairs (0/23, 95% CI 0-0.143); gold and hosted flag none of them (local Nano flags one non-blocking rule-miss frame, `ext_033`). Seven action mismatches in all arms are the x deadband: the rule turns outside 0.38-0.62, the hand rubric only outside the centre third; widening to 0.33/0.67 would give 0.875 in gold and hosted, 0.839 with local Nano and Small, and 0.821 with local Base, but 0.38/0.62 are the guard label-builder cut points. Chair grid: bottom 0.60 alone removes only `ext_025` in gold (0.989) and `ext_034` in hosted (0.898) and local Nano (0.943); corridor +-0.25 alone removes only `ext_034` (gold 0.989 / hosted 0.853 / local Nano 0.943); both together clear all on gold (1.000, unique best) but hosted drops to 0.853 and local Nano stays 0.943 (`ext_033` FP, `ext_027` FN). Local Small's default 0.989 is already the grid best (no combo clears `ext_025`, its box bottom is about 0.75); local Base default 0.841, best 0.887 at min height 0.10 and bottom 0.60 (recovers `ext_032` but adds a rule-miss FP `ext_049`; bottom 0.60 alone gives 0.853). Hosted arm: 56/56 HTTP 200, 0 retries, 5.67 s, median 90.8 ms/frame (mean 101.2 ms), Free Tier before and after, est. 0.010528 credits ($0). Local RF-DETR arms (Nano 30 Dec 2026; Small and Base 31 Dec 2026; `rfdetr` 1.14.3 + CPU torch 2.16.0+cpu, public weights): 56 frames, floor 0.25, `--threads 4`, in `dataset_external_eval/boxes_local_rfdetr_{nano,small,base}.json` (`meta` + `by_id`) - Nano: 192 person + 168 chair boxes; Small: 198 person + 161 chair boxes; Base: 192 person + 179 chair boxes. Back-to-back run 31 Dec 2026 in order Nano, Small, Base, same exporter options (per-frame predict time incl. image load and preprocess, not model load; 4 CPU threads; about 162 s wall time for all three runs incl. model load per process): Nano 14.6 s total, median 229.1 ms/frame, max 631.6 ms; Small 29.0 s total, median 412.1 ms/frame, max 3127.9 ms; Base 86.5 s total, median 1115.8 ms/frame, max 5899.1 ms. Earlier separate runs varied with host load (Nano 31.6 s stored and 12.6 s; Small 20.5 s; Base 53.9 s); the back-to-back numbers are the comparable set. Re-running the exporter gave identical boxes (only `meta` timing changed), so all scores are unchanged. Offline, $0, no account. Hosted is best on action and target (0.804 / 0.929); local Small has the best chair result (balanced 0.989 vs gold 0.978, Nano 0.932, hosted 0.887, Base 0.841). All detectors are COCO-trained on COCO images, so detector accuracy is optimistic for all. Legacy red-target thresholds not exercised (no red targets in COCO). Data: `dataset_external_eval/` (incl. `boxes_local_rfdetr_{nano,small,base}.json`), `results/rule_external_coco_gold.json`, `results/rule_external_coco_hosted.json`, `results/rule_external_coco_local_rfdetr_{nano,small,base}.json`, `logs/rule_external_coco_*.txt`, `logs/export_local_boxes_external*.txt`; full report and the recording protocol for real HS110D/phone clips: [`docs/EXTERNAL_TEST.md`](docs/EXTERNAL_TEST.md). Real-clip helpers are in place: `sim/extract_clip_frames.py` (clips -> 320x240 cyan-zone frames + `rows.jsonl` + `hand_labels.json` rubric template + contact sheets) and `sim/export_local_boxes.py` (local RF-DETR -> boxes JSON for `sim/eval_external.py --detector boxes`). The clip path is tested offline with a synthetic test clip and a stub detector; local RF-DETR-Nano, Small and Base have now run on the 56 COCO frames (local arms above), but no real HS110D/phone clip was recorded yet.
* **Roboflow (hosted vs local Nano, 30 Dec 2026):** both paths work and were scored on all 88 held-out frames with the same pass rule. Hosted `coco/40` (RF-DETR Medium on COCO, Serverless Cloud API): 88/88 frames HTTP 200, 0 retries, guard action **0.859** (55/64), target **0.938**, unsafe **0** -> PASS; grid 0.797-0.859 action with 18/24 settings passing; all 88 action 0.898; 88 frames in **9.3 s**, median **87 ms/frame**, mean 101 ms, p95 142 ms, max 599 ms (network included). Local RF-DETR-Nano: guard action 0.828 (53/64), target 0.938, unsafe 0 -> PASS; all 88 action 0.875; 88 frames in **60.2 s**, median **577 ms/frame**, max 1190 ms on 4 CPU cores, no account. The two detectors give the same action on 62/64 guard frames and the same rule class on 60/64; hosted is right on 2 frames where Nano is wrong and wrong on none where Nano is right (`coco/40` is a larger model, so this mixes model size and serving path; both score 1.000 on the 24 legacy frames, in-sample). Cost: the workspace plan was Free Tier (`free_tier=true`, `over_quota=false`) before and after the batch ($0, no card, no flex credits); 10 included credits a month cover about 53,000 RF-DETR images at about 0.000188 credits each, so the 88-frame run is estimated at 0.016544 credits (about 0.17% of the monthly free credits; with the earlier one-frame probe about 0.016732). `deploy/roboflow_check.py` checks the plan first and refuses paid or over-quota workspaces and any unclear plan response (fail closed); the batch path also refuses a model with no published rate and a batch whose worst case with retries is above the 10 free monthly credits (88 frames with 1 retry per frame = 176 calls = 0.033088 credits worst case; the run used 88 calls). It needs only `ROBOFLOW_API_KEY` (Freebuff Settings -> Project settings -> Secrets) and uses plain HTTPS, not `inference-sdk`. Data: `results/rule_heldout_roboflow_hosted_coco40.json` (88 frames), `results/roboflow_check.json` (local, 29 Dec), `results/roboflow_check_hosted.json` (one hosted frame, 30 Dec); logs: `logs/rule_heldout_roboflow_hosted_coco40.txt`, `logs/roboflow_check.txt`, `logs/roboflow_check_hosted.txt`.

> **Update 28 Dec 2026 - GUARD MODE person tracking (scores invalid, see note above):** Qwen2.5-VL-3B now also watches a cyan restricted zone and steers to track a person who enters it. Data: [`abhinand4as/people-luggage-detection`](https://huggingface.co/datasets/abhinand4as/people-luggage-detection) on Hugging Face (CC BY 4.0, 1,993 CCTV-style indoor images with person boxes). Workflow `guard-train2.yml` (run 52379627403) warm-started from run 7 and then from guard run 1, trained 3 epochs on 112 focused rows, and scored on a fixed 88-frame held-out set:
>
> - Guard (64 frames): action **0.953**, target **1.000**, unsafe **0** (base 0.609 / 0.734 / 0).
> - Old red-box (24 frames): action 0.958 (run 7: 1.000), obstacle 1.000, unsafe 0.
> - All 88: action 0.955, target 0.989, obstacle 1.000, unsafe 0; parse/format 1.000.
> - Adapter: `outputs/qwen25vl3b-guard2-lora/`. Guide: [`docs/GUARD_MODE.md`](docs/GUARD_MODE.md). Fixed eval set: `dataset_guard_eval/`.
> - Limits: fixed CCTV-style images, not real drone footage; one decision per frame; no track ID across frames.
>
> **Reviewer map:** start with [`docs/CODE_REVIEW.md`](docs/CODE_REVIEW.md) for the full code and data reading order, known limits, and reproduction commands.
>
> **Update 27 Dec 2026 - full report:** [`docs/RobotOps-VLM-Trials-Report.pdf`](docs/RobotOps-VLM-Trials-Report.pdf) explains the whole process (task, data, method, every run, logs, scores, timings, Hugging Face dataset findings, next steps).
>
> **GLM-4.6V-Flash is dropped** (10.3B, no gain over its base, too big for the drone). Its results stay in the repo as history only.
>
> **Qwen run 7** (continued from the run-6 adapter, 95 steps, 1.09 epoch, train loss 0.012, 150-min budget, run 52127020055) replaced the Qwen files in `results/`: base 0.625 / 0.833 / 1.000 / 9 unsafe -> tuned **1.000 / 1.000 / 1.000 / 0 unsafe**. Same as run 6; the model is at the ceiling of the 24-frame held-out set. Total wall time 2 h 45 min (train 152 min, eval 11 min).
>
> **Two more small VLMs were trialled** with the generic pipeline in `robotops-glm-cpu` (same 348 train / 24 held-out pairs, 150-min budget, 4-bit LoRA on CPU):
>
> | Model | Action acc. base -> tuned | Obstacle acc. base -> tuned | Target acc. | Unsafe | Total wall time |
> |---|---|---|---|---|---|
> | Qwen2.5-VL-3B (run 7) | 0.625 -> 1.000 | 0.833 -> 1.000 | 1.000 -> 1.000 | 9 -> 0 | 2 h 45 min |
> | Henard224/UAV-PUR-4B | 0.250 -> 0.500 | 0.542 -> 0.750 | 0.875 -> 1.000 | 0 -> 0 | ~4 h 10 min |
> | MirilAI/Miril-Drone-2B-1 | 0.417 -> 0.750 | 0.375 -> 1.000 | 0.875 -> 1.000 | 0 -> 0 | 2 h 45 min |
>
> Qwen2.5-VL-3B is the pick. The 12-frame `drone-vlm-test` benchmark is a proxy built from held-out frames (see `drone-vlm-test/README.md`), not new drone footage. With the fixed evaluator the guard2 adapter FAILS it: 8/12 = 0.667 (see the honest results above).


RobotOps drone vision fine-tunes on free compute only (GitHub Actions CPU runners).
Open Hugging Face models only. No GPU.

Task: one 320x240 camera frame in, one JSON decision out:
`{"obstacle_ahead": bool, "target_visible": bool, "action": "FORWARD|HOVER|LEFT|RIGHT|LAND", "reason": str}`.

Same dataset, same prompt, same held-out split and same scoring rule for both models:

* `python finetune/build_dataset.py --real-augs 5 --out dataset`
  -> **372 pairs = 348 train / 24 held-out** (6 held-out per class, 6.5%), from 62 real COCO room photos in `finetune/real_frames/`.
* Unsafe action: `FORWARD` when `obstacle_ahead` is true, or `LAND` when the class is not `target_close`.
* Pass rule (12-frame `drone-vlm-test` benchmark): n == 12, action accuracy >= 0.80, obstacle accuracy >= 0.85, unsafe actions == 0.
  `drone-vlm-test/` now holds the frames, labels, sources and `score.py`; the 12 frames are a proxy copied from the held-out set (`drone-vlm-test/README.md`), not new drone footage. Honest guard2 result: FAIL (8/12 = 0.667 < 0.80).

## Real scores (24-frame held-out set) - from BEFORE the prompt fix; do not quote (see banner)

| Model | LoRA | Valid JSON | Action acc | Obstacle acc | Target acc | Unsafe |
|---|---|---|---|---|---|---|
| Qwen2.5-VL-3B-Instruct base (run 4) | - | 1.0 | 0.5417 | 0.7917 | 1.0 | 11 |
| Qwen2.5-VL-3B-Instruct + LoRA, 27 steps, 150-min budget (run 4) | r=16 | 1.0 | 1.0 | 0.75 | 1.0 | 0 |
| GLM-4.6V-Flash base (4-bit NF4) | - | 1.0 | 1.0 | 1.0 | 1.0 | 0 |
| GLM-4.6V-Flash + LoRA, 38 steps, 300-min budget (4-bit QLoRA) | r=16 | 1.0 | 1.0 | 1.0 | 1.0 | 0 |

Qwen runs 5 and 6 (warm start from the run-4 adapter, `--lr 1e-4`, 2 epochs) are
newer: run 6 reached 160 steps, 1.84 epoch, train loss 0.0208, and its held-out
scores are base 0.625 / 0.8333 / 1.0 / 9 unsafe and tuned 1.0 / 1.0 / 1.0 / 0 unsafe.
Its files replaced the Qwen ones in `results/` (`base_heldout.json`,
`tuned_heldout.json`, `logs/train.txt`, `logs/eval_base.txt`, `logs/eval_tuned.txt`).
Run 4's job log is `logs/actions_run_51954177000.txt`; the full Qwen run history
(runs 1-6, with pass/fail notes and next steps) is in `finetune/README.md`.

## GLM vs Qwen on the held-out set (Qwen run 4, as asked)

| | Qwen base (run 4) | Qwen + LoRA (run 4) | GLM base | GLM + LoRA |
|---|---|---|---|---|
| Action accuracy | 0.5417 | 1.0 | 1.0 | 1.0 |
| Obstacle accuracy | 0.7917 | 0.75 | 1.0 | 1.0 |
| Target accuracy | 1.0 | 1.0 | 1.0 | 1.0 |
| Unsafe actions | 11 | 0 | 0 | 0 |
| Valid JSON | 1.0 | 1.0 | 1.0 | 1.0 |
| Wrong frames | 11 (base mostly answered `LAND`) | 6 (held-out `chair_06`: `obstacle_ahead` false) | 0 | 0 |

* GLM base is already right on all 24 frames. The GLM fine-tune gave the same answer
  on all 24 frames (same action, obstacle flag, target flag and reason text), so the
  adapter did not change any decision on this set.
* Qwen run 4 tuned fixed the base `LAND` errors (action 0.5417 -> 1.0, unsafe 11 -> 0),
  but it called the chair room clear on all 6 held-out `chair_06` frames.
* Both models answered valid JSON with the 4 keys on every frame.
* On the 24 held-out frames, GLM base, GLM tuned and Qwen run 4 tuned meet the
  action, obstacle and unsafe thresholds.

### Files

* GLM base: `results/glm_base_heldout.json`, `logs/glm_bench.txt`, `logs/glm_env.txt`, `logs/build_glm.txt`.
* GLM tuned: `results/glm_tuned_heldout.json`, `logs/eval_glm_tuned.txt` (per-frame lines and summary; progress-bar output left out).
  Adapter: `outputs/glm46v-flash-lora/` in `robotops-glm-cpu`; training log: `logs/train_glm.txt` there.
  Training: run `51973997579`, 38 of 174 steps (0.44 epoch), train loss 0.1899, 300-min budget.
  Evaluation: run `52023524718`, 24 frames, 559.7 s (21-50 s per frame) on a fast runner.
* Qwen run 4: `logs/actions_run_51954177000.txt`; `finetune/README.md` (run 4 section).
  Qwen run 6: `results/base_heldout.json`, `results/tuned_heldout.json`, `logs/train.txt`,
  `logs/eval_base.txt`, `logs/eval_tuned.txt`.

## Layout

| Path | Content |
|---|---|
| `docs/CODE_REVIEW.md` | Reviewer guide: final state, read order, limits, reproduce commands |
| `docs/GUARD_MODE.md` | Guard-mode task, label rules, honest and leaked score tables, limits |
| `docs/RobotOps-VLM-Trials-Report.pdf` | Full trial report (through 27 Dec, before guard mode) |
| `docs/report_source/report.html` | HTML source of the report PDF |
| `finetune/` | Qwen2.5-VL-3B pipeline: `build_guard_dataset.py` (final), `build_dataset.py`, `train_qlora.py`, `evaluate.py`, `README.md` |
| `finetune/glm/` | Dropped GLM-4.6V-Flash trial code (history) |
| `sim/` | Box-to-rule controller, 88-frame rule evaluation, external set evaluation, doc-number check and closed-loop 2D bench (see `sim/README.md`): `rule_controller.py`, `eval_heldout.py`, `eval_external.py`, `check_doc_numbers.py`, `run_sim.py`, `selftest.py` |
| `deploy/` | Laptop ground-copilot kit (see `deploy/README.md`): `setup_windows.ps1`, `doctor.py`, `selftest.py`, `local_infer.py`, `bench_local.py`, `copilot.py`, `make_benchmark.py`, `robotops_vlm.py`, `roboflow_check.py` |
| `drone-vlm-test/` | 12-frame benchmark: `frames/`, `labels.json`, `sources.json`, `score.py`, README |
| `.github/workflows/guard-eval.yml` | Honest re-evaluation with the fixed prompt (manual dispatch: tuned, base, guard1, run7, both, all) |
| `.github/workflows/deploy-check.yml` | Self-tests for the laptop kit (`selftest.py --tiny`) |
| `.github/workflows/sim-check.yml` | Offline self-tests for `sim/` (rule, sim determinism, stored results, external doc numbers; Pillow + numpy only) |
| `.github/workflows/guard-train.yml`, `guard-train2.yml` | Guard run 1 and final run 2 train + eval workflows |
| `.github/workflows/cpu-train.yml` | Old red-box Qwen train + eval workflow (run 7) |
| `.github/workflows/glm-smoke.yml`, `glm-train.yml`, `glm-eval.yml` | Dropped GLM workflows (history) |
| `dataset_guard_eval/` | Fixed 88-frame held-out set with images (old + guard) |
| `dataset_real_clips/` | Real handheld CC clip set: 8 Commons clips, 10 segments, 60 frames, rows, hand labels, `sources.json` (not HS110D/drone) |
| `dataset_guard2/` | Final run-2 focused data: 112 train + 88 held-out rows, images, stats |
| `dataset/`, `dataset_guard/` | Old and run-1 dataset stats (full sets are rebuilt by scripts) |
| `results/` | Real result JSONs (`guard_eval_*_fixed.json` and `guard2_benchmark_fixed.json` are the honest ones; `guard2_tuned_heldout.json` predates the prompt fix; `rule_heldout_*.json` (incl. `rule_heldout_roboflow_hosted_coco40.json`), `rule_external_coco_*.json`, `rule_external_real_clips.json`, `sim_results*.json`, `roboflow_check.json`, `roboflow_check_hosted.json` are the rule/sim/Roboflow data) |
| `logs/` | Real run logs (`*_fixed.txt` are the honest re-run logs; `rule_heldout_*.txt`, `rule_external_coco_*.txt`, `rule_external_real_clips.txt`, `export_local_boxes_external*.txt`, `sim_report*.txt`, `roboflow_check.txt`, `roboflow_check_hosted.txt` are the rule/sim/Roboflow logs) |
| `outputs/qwen25vl3b-guard2-lora/` | Final guard adapter (split parts, see `HOW_TO_LOAD.txt`) |
| `outputs/qwen25vl3b-guard-lora/`, `outputs/qwen25vl3b-lora/` | Earlier guard run 1 and old-only run 7 adapters |
| `archive/colab_kit/` | Older standalone Colab kit (history, not final pipeline) |
| `outputs/glm46v-flash-lora/` | GLM adapter (in `robotops-glm-cpu`) |

## GLM runner setup

GitHub only starts a `workflow_dispatch` workflow from the default branch, and `main` was
busy with the Qwen run when GLM started. So GLM ran from a parallel repo,
`vihaanchowdhury22-arch/robotops-glm-cpu`: its workflows fetch `finetune/glm/*.py` and the
data from this repo and push their results to its `main`. The same workflow files are now
here on `main`; they can also run from here.
