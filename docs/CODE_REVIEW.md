# Code review guide - RobotOps drone VLM

This page is the starting point for a full review of the drone VLM work.
Last update: 30 Dec 2026.

## Evaluation bug found and fixed (29 Dec 2026)

* **Bug:** `finetune/evaluate.py:build_messages()` appended the row's final assistant message (the gold answer), and `generate_one()` then added another assistant turn. The model read the true answer in its prompt. In `results/guard2_tuned_heldout.json`, 84 of 88 raw outputs equal the gold JSON string; in `results/guard_base_heldout.json`, 44 of 88 do. **Every evaluation score from earlier runs is inflated and kept as history only.**
* **Training was not affected:** `finetune/train_qlora.py` builds the prompt from `msgs[:-1]` and masks the prompt tokens (`labels[:, :n_prompt] = -100`).
* **Fix:** `build_messages()` stops at the first assistant message. `evaluate.py` asserts that no assistant message is in the prompt. `deploy/selftest.py` fails if the gold answer is in the prompt.
* **Honest re-run:** `.github/workflows/guard-eval.yml` (manual dispatch; `which` = `tuned` | `base` | `guard1` | `run7` | `both` | `all`) evaluates the candidates on the same fixed 88-frame set with the fixed prompt. Results: `results/guard_eval_{base,tuned,guard1,run7}_fixed.json`, `results/guard2_benchmark_fixed.json`, logs `logs/guard_eval_*_fixed.txt`, `logs/guard2_benchmark_score.txt`.
* **Honest results (29 Dec 2026, fixed prompt, 88-frame set):**

| Model | Guard action | Guard target | Old action | Old target | All 88 action | All 88 target | Unsafe | Valid JSON |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| base Qwen2.5-VL-3B | 0.234 | 0.641 | 0.250 | 0.792 | 0.239 | 0.682 | 17 | 1.000 |
| run 7 adapter (old red-box) | 0.359 | 0.656 | 0.750 | 1.000 | 0.466 | 0.750 | 0 | 1.000 |
| guard run 1 adapter | 0.188 | 0.719 | 0.708 | 0.917 | 0.330 | 0.773 | 0 | 1.000 |
| guard run 2 adapter (final) | 0.344 | 0.766 | 0.708 | 0.958 | 0.443 | 0.818 | 0 | 1.000 |

  Obstacle accuracy is 1.000 for every adapter; the base model has obstacle 0.841 and 17 unsafe actions (mostly `LAND` on `chair_blocked`, `clear_forward` and `empty_room` frames). **No model passes the guard rule** (guard action >= 0.80, target >= 0.85). **The guard2 adapter FAILS the 12-frame benchmark**: action 0.667 (8/12), obstacle 1.000, target 0.917, unsafe 0 (needs action >= 0.80). Fine-tuning clearly helped (unsafe 17 -> 0, obstacle 0.841 -> 1.000, old red-box action 0.250 -> 0.708-0.750, all-88 action 0.239 -> 0.330-0.466), and guard2 is the best of the four on target accuracy and on the old task. But the steering direction is still unreliable, so none of the adapters is a working controller. The pipeline, data and evaluation are now honest and reproducible; a new training run with more data is the next step.
* **Laptop kit:** `deploy/` runs the VLM as a ground observer on a laptop (see `deploy/README.md`). `deploy-check.yml` runs `deploy/selftest.py --tiny` on every push that touches the kit.
* **Rule controller + closed-loop sim (29-30 Dec 2026):** the guard2 VLM fails steering (guard action 0.344), so the same 64 guard frames were re-tested with detector boxes + the label geometry rule + `make_safe()` (`sim/`). Roboflow RF-DETR-Nano (public local weights, no account, CPU) + rule + chair safety scores **guard action 0.828, target 0.938, unsafe 0 -> PASS** the guard rule at the default setting (threshold 0.4, zone-center pick); the 24-setting sensitivity grid is 0.734-0.828 action with 4/24 settings passing. Hosted Roboflow Serverless Cloud API `coco/40` (RF-DETR Medium on COCO) + the same rule scores **guard action 0.859 (55/64), target 0.938, unsafe 0 -> PASS** on all 64 guard frames (88/88 frames HTTP 200, 0 retries; grid 0.797-0.859 action with 18/24 settings passing; all 88 action 0.898, legacy 24 frames 1.000 in-sample); it took **9.3 s for 88 frames, median 87 ms/frame** (mean 101, p95 142, max 599 ms; network included) against 60.2 s and median 577 ms/frame for local Nano. The two detectors give the same action on 62/64 guard frames and the same rule class on 60/64; hosted is right on 2 frames where Nano is wrong and wrong on none where Nano is right (RF-DETR Medium vs Nano, so model size and serving path are mixed). A weak torchvision FasterRCNN-MobileNet baseline reaches 0.625 / 0.688 (FAIL). The 24 legacy red-box frames score 1.000 action/target/obstacle with thresholds fitted on those 24 frames (pipeline check). Closed-loop 2D sim (11 scenarios, 100 seeds): guard2 VLM + safety 35.8% safe episodes / 12.5% ideal tracking when one sampled answer is reused per guard class per episode (33.0% / 4.5% if a new answer is drawn every step); rule + chair safety 100% safe / 74.2% ideal tracking; with 15% detector misses + 2% box jitter the rule is 90.9% safe. Full tables and limits: `sim/README.md`; results: `results/rule_heldout_rfdetr_nano.json`, `results/rule_heldout_roboflow_hosted_coco40.json`, `results/rule_heldout_torchvision_mobilenet.json`, `results/sim_results.json`, `results/sim_results_detmiss15.json`, `results/sim_results_step.json`, `results/roboflow_check.json`, `results/roboflow_check_hosted.json`; logs: `logs/rule_heldout_*.txt`, `logs/sim_report*.txt`, `logs/roboflow_check.txt`, `logs/roboflow_check_hosted.txt`; workflow: `.github/workflows/sim-check.yml`. **Roboflow:** the hosted Serverless Cloud API works with the free account key. On 30 Dec 2026 `coco/40` (RF-DETR Medium on COCO) ran on all 88 held-out frames (`sim/eval_heldout.py --detector roboflow-hosted`): 88/88 HTTP 200, 0 retries, guard action 0.859 / target 0.938 / unsafe 0 -> PASS, 9.3 s total, median 87 ms/frame, max 599 ms. `deploy/roboflow_check.py` and the batch path read `api.roboflow.com/usage/plan` first (Free Tier before and after: `free_tier=true`, `is_pro=false`, `is_enterprise=false`, `is_trial=false`, `over_quota=false`) and refuse paid or over-quota workspaces or an unclear plan response (fail closed); the batch guard also refuses a model with no published rate and a batch whose worst case with retries is above the 10 free monthly credits (88 frames, 1 retry/frame = 176 calls = 0.033088 credits worst case; the run used 88 calls); every hosted request re-checks the plan itself. The 88-frame run is estimated at 0.016544 credits (88 x 0.000188, about 0.17% of the 10 free monthly credits; with the earlier one-frame probe 0.016732), $0 from the published rate (Roboflow usage was not read back); plain HTTPS, no `inference-sdk`. RF-DETR local weights work without an account (`--local`, `pip install rfdetr`). Limits: the rule default was selected on the same held-out set; guard gold labels always have `obstacle_ahead=false`; the sim is 2D and uses guard2's measured per-class output counts as an error model, not a live VLM; hosted accuracy and latency are from these fixed frames and one sandbox/network run, not an independent test.

## Final state

* Base model: `Qwen/Qwen2.5-VL-3B-Instruct` (Hugging Face).
* Final adapter: `outputs/qwen25vl3b-guard2-lora/` (split into two parts, see `HOW_TO_LOAD.txt`).
* Final task: old red-box inspection **and** GUARD MODE person tracking.
  Both tasks use the same 4-key JSON answer: `obstacle_ahead`, `target_visible`,
  `action`, `reason`.
* Box-to-rule controller (`sim/`): Roboflow RF-DETR-Nano + guard geometry rule +
  chair safety + `make_safe()` passes the guard rule on the 64 guard held-out
  frames (action 0.828, target 0.938, unsafe 0 at the default threshold 0.4 /
  zone-center pick; grid 0.734-0.828). Hosted Roboflow `coco/40` + the same rule
  passes too (action 0.859, target 0.938, unsafe 0; 88 frames in 9.3 s, median
  87 ms/frame, Free Tier $0). Experimental; `--controller rule` runs it in
  `deploy/copilot.py`, but the default copilot window still runs the VLM. VLM
  guard2 remains the shipped copilot model and fails steering on its own.
* **Do not quote these numbers: they come from the leaked-prompt run (see the bug section above).** Scores the leaked-prompt run reported on the fixed 88-frame held-out set (`dataset_guard_eval/`):

| Set | Action acc. | Target acc. | Obstacle acc. | Unsafe |
|---|---:|---:|---:|---:|
| Guard (64 frames) | 0.953 | 1.000 | 1.000 | 0 |
| Old red-box (24 frames) | 0.958 | 0.958 | 1.000 | 0 |
| All (88 frames) | 0.955 | 0.989 | 1.000 | 0 |

Parse rate and format rate are 1.000. The guard pass rule passes
(`n >= 20`, action >= 0.80, target >= 0.85, unsafe == 0).

* Run 2 training: workflow `guard-train2.yml`, run
  https://github.com/vihaanchowdhury22-arch/robotops-vlm-cpu/actions/runs/52379627403
  (28 Dec 2026, 3 h 05 min in total). 112 train rows, 3 epochs, 84 steps,
  train loss 0.058 -> 0.032. CPU bfloat16 on an AVX512-BF16 runner.
* Older old-task-only adapter (run 7): `outputs/qwen25vl3b-lora/`. It has no guard skill (`guard action 0.359`, honest).
* Guard run 1 adapter: `outputs/qwen25vl3b-guard-lora/`. It scored guard action
  0.641 (weak) in the leaked-prompt run because the slow runner saw only 25% of its train data; honest guard action 0.188. Keep as history.

## Read in this order

1. `docs/GUARD_MODE.md` - task definition, cyan zone geometry, label rules,
   data source, run 1 and run 2 tables, limits.
2. `finetune/build_guard_dataset.py` - builds the guard dataset from
   `abhinand4as/people-luggage-detection` on Hugging Face, downloads the
   selected images, draws the cyan zone, mixes old red-box replay rows, and
   supports `--train-targets` for the focused run-2 balance.
3. `finetune/train_qlora.py` - LoRA/QLoRA training loop (CPU or GPU),
   `--init-adapter` warm start, time budget, checkpoint/resume.
4. `finetune/evaluate.py` - scoring, per-task summary, `guard_rule`.
5. `.github/workflows/guard-train2.yml` - exact final pipeline (build focused
   data -> train -> evaluate fixed held-out set -> split adapter parts and commit).
   `.github/workflows/guard-train.yml` is run 1.
   `.github/workflows/cpu-train.yml` is the old red-box run 7 pipeline.
   `.github/workflows/guard-eval.yml` is the honest fixed-prompt evaluation.
   `glm-*.yml` and `finetune/glm/` are the dropped GLM trial.
6. Data:
   * `dataset_guard_eval/` - fixed 88-frame held-out set (24 old + 64 guard)
     with images. Run 1 and run 2 used this same file.
   * `dataset_guard2/` - final run-2 focused data: 112 train rows
     (98 guard + 14 old replay), 88 held-out rows, all images, `stats.json`.
   * `dataset_guard2/dataset_train.jsonl` is the file given to training.
   * `dataset_guard2/dataset_heldout.jsonl` matches `dataset_guard_eval/`.
   * Guard source images are from Hugging Face (CC BY 4.0). The full run-1
     train set and old 372-row set are rebuilt by the scripts; only stats are
     kept in `dataset/` and `dataset_guard/`.
7. Results and logs:
   * `results/guard_eval_{base,tuned,guard1,run7}_fixed.json` - honest per-frame
     `true`, `pred`, `action_ok`, `target_ok`, `unsafe` for all 88 frames.
   * `results/guard2_benchmark_fixed.json` - honest 12-frame benchmark result.
   * `results/guard2_tuned_heldout.json` - the leaked-prompt run (history only).
   * `logs/guard2_train.txt`, `logs/guard2_eval_tuned.txt`,
     `logs/guard2_build.txt`, `logs/guard2_env.txt`.
   * `logs/guard_eval_*_fixed.txt`, `logs/guard2_benchmark_score.txt`.
   * Earlier: `results/guard_base_heldout.json`, `results/guard_tuned_heldout.json`,
     `logs/guard_eval_base.txt`, `logs/guard_eval_tuned.txt`.
8. `outputs/qwen25vl3b-guard2-lora/` - final adapter files. The model weights
   are split into `part-00` and `part-01` because GitHub rejects files over
   100 MB. Rejoin them before loading (see `HOW_TO_LOAD.txt`).
9. `sim/` - box-to-rule controller, held-out rule evaluation and 2D sim
   (`README.md`, `rule_controller.py`, `eval_heldout.py`, `run_sim.py`,
   `selftest.py`). `deploy/roboflow_check.py` checks the Roboflow Serverless
   Cloud API (Free Tier key, cost guard) and local RF-DETR (no account);
   `eval_heldout.py --detector roboflow-hosted` scores hosted `coco/40` on all
   88 held-out frames. `.github/workflows/sim-check.yml` runs the offline `sim/`
   self-tests.
10. `deploy/` - laptop ground-copilot kit (`README.md`, `doctor.py`,
   `selftest.py`, `local_infer.py`, `bench_local.py`, `copilot.py`,
   `make_benchmark.py`, `roboflow_check.py`). `drone-vlm-test/` - 12-frame benchmark (`frames/`,
   `labels.json`, `sources.json`, `score.py`, README). `.github/workflows/guard-eval.yml`
   - honest re-evaluation with the fixed prompt. `.github/workflows/deploy-check.yml`
   - self-tests for the kit.

## Known limits and open review points

* **Not tested on a real drone.** Guard data is fixed CCTV-style indoor views
  with a synthetic cyan zone, not live drone frames. No flight test yet.
* **Action accuracy is below the pass rule.** Honest all-88 action accuracy:
  base 0.239, guard run 1 0.330, guard2 0.443, run 7 0.466; guard action:
  base 0.234, guard run 1 0.188, guard2 0.344, run 7 0.359. The pass rule needs
  guard action >= 0.80 and guard target >= 0.85. The 12-frame benchmark result
  for guard2 is FAIL (8/12 action). More labelled data and a new training run
  are needed before this can drive anything.
* **Rule controller limits.** The default threshold/pick (0.4, `zone_center`)
  was chosen on the same 64 guard held-out frames (24-setting grid 0.734-0.828,
  4/24 settings pass), so 0.828 is not an independent test. RF-DETR-Nano missed
  the person on 8/64 guard frames; 20 frames had more than one person inside
  the zone (9 conflicting actions). Guard gold labels always have
  `obstacle_ahead=false` (chair rule flags 3/64, safe but scored wrong). Legacy
  24 red-box thresholds were fitted on those 24 frames. The 2D sim is not
  camera-realistic and uses guard2's measured per-class output counts as an
  error model (one draw per class per episode by default, a new draw every step
  with `--vlm-persistence step`). Hosted Roboflow `coco/40` was scored on all
  88 held-out frames (guard action 0.859, target 0.938, PASS; median
  87 ms/frame; est. 0.016544 credits, $0 on the Free Tier), but on the same
  fixed frames and with a different model size (RF-DETR Medium vs Nano), so the
  +0.031 gap is not an independent test or a pure hosting effect; latency and
  cost are estimates (network time varies; usage was not read back).
  RF-DETR-Small ties the hosted model (0.859) but is slower (median
  1815 ms/frame); RF-DETR-Base is worse than Nano (0.813) and slower (median
  1477 ms/frame). Nano stays the practical local CPU pick (0.828, median
  577 ms/frame); hosted `coco/40` is faster and slightly better here but needs
  network and a Roboflow account key. A `--controller rule` mode now runs
  RF-DETR + rule in `deploy/copilot.py`. See `sim/README.md`.
* **No identity tracker.** Guard mode is one decision per frame (steer toward a
  person in the zone). It does not keep a track ID across frames.
* **Small held-out set.** 88 frames total: 64 guard and 24 old. Guard `close`
  has only 8 held-out frames (20 train frames).
* **Honest error pattern (guard2):** 0/9 `intruder_centered`, 0/9 `intruder_right`,
  3/9 `intruder_left`, 4/8 `intruder_far`, 9/13 `person_outside_zone` answered
  `FORWARD`/`LEFT`, 5/8 `zone_empty`, 8/8 `intruder_close`; old red-box:
  0/6 `chair_blocked` (answered `LEFT`/`RIGHT`), 5/6 `empty_room`, 6/6
  `clear_forward`, 6/6 `target_close`. No unsafe actions.
* **12-frame benchmark is a proxy.** `drone-vlm-test/` now holds 12 frames
  copied from `dataset_guard_eval/` (the 1st, 3rd and 6th frame of each old
  class). They are not new drone footage and not independent of the held-out
  set. `score.py` applies the `n == 12` pass rule. Replace the frames with real
  HS110D frames when available (see `drone-vlm-test/README.md`).
* **Docs age note.** `finetune/README.md` and the Colab notebook describe the
  earlier red-box workflow. The notebook is kept in `archive/colab_kit/` and is
  not the final guard pipeline.
* **Run 1 vs run 2 hardware.** Run 1 trained in float32 on a slow runner; run 2
  trained in bfloat16 on a fast runner. Scores are comparable because both were
  evaluated on the same fixed 88 frames.
* `finetune/build_guard_dataset.py` contains an unused helper `render_one`.
  It is harmless and not called.

## Reproduce the final run

```bash
# 1. Old red-box replay set (writes dataset_guard2; guard builder then adds guard rows)
python finetune/build_dataset.py --real-augs 5 --out dataset_guard2

# 2. Guard + replay dataset (needs metadata parquet from HF in hf_guard/)
python finetune/build_guard_dataset.py --out dataset_guard2 --hf-dir hf_guard \
  --old-train 14 --guard-train 98 --guard-heldout 64 \
  --train-targets "intruder_left=28,intruder_close=20,intruder_far=22,intruder_right=12,intruder_centered=8,person_outside_zone=4,zone_empty=4"

# 3. Train (run 2 warm-starts from the run-1 adapter after rejoining its parts)
cat outputs/qwen25vl3b-guard-lora/adapter_model.safetensors.part-* > outputs/qwen25vl3b-guard-lora/adapter_model.safetensors
python finetune/train_qlora.py --data dataset_guard2/dataset_train.jsonl \
  --output outputs/qwen25vl3b-guard2-lora --epochs 3 --batch 1 --grad-accum 4 --lr 8e-5 \
  --lora-r 16 --lora-alpha 32 --save-steps 28 --logging-steps 1 \
  --device cpu --cpu-dtype auto --grad-checkpoint on --threads 4 --time-budget-min 170 \
  --init-adapter outputs/qwen25vl3b-guard-lora

# 4. Evaluate with the FIXED evaluator (rejoin guard2 parts first)
#    or dispatch .github/workflows/guard-eval.yml (which = tuned | base | guard1 | run7 | both | all)
cat outputs/qwen25vl3b-guard2-lora/adapter_model.safetensors.part-* > outputs/qwen25vl3b-guard2-lora/adapter_model.safetensors
python finetune/evaluate.py --data dataset_guard_eval/dataset_heldout.jsonl \
  --adapter outputs/qwen25vl3b-guard2-lora --device cpu --dtype auto --threads 4 \
  --out results/guard_eval_tuned_fixed.json
```

## Other material in this repo

* `docs/RobotOps-VLM-Trials-Report.pdf` and its HTML source
  `docs/report_source/report.html` - full trial report (through 27 Dec,
  before guard mode).
* `archive/colab_kit/` - older self-contained Colab kit (notebook + scripts +
  real frames). Kept for history; not the final pipeline.
* `finetune/README.md` - old red-box Qwen run history (runs 1-6).
* `finetune/glm/` - GLM-4.6V-Flash trial code (model dropped).
* `robotops-glm-cpu` repo - holds the GLM and UAV-PUR-4B/Miril adapter files
  and logs; this repo holds the final Qwen guard model.
