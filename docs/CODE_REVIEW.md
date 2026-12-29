# Code review guide - RobotOps drone VLM

This page is the starting point for a full review of the drone VLM work.
Last update: 29 Dec 2026.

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

## Final state

* Base model: `Qwen/Qwen2.5-VL-3B-Instruct` (Hugging Face).
* Final adapter: `outputs/qwen25vl3b-guard2-lora/` (split into two parts, see `HOW_TO_LOAD.txt`).
* Final task: old red-box inspection **and** GUARD MODE person tracking.
  Both tasks use the same 4-key JSON answer: `obstacle_ahead`, `target_visible`,
  `action`, `reason`.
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
9. `deploy/` - laptop ground-copilot kit (`README.md`, `doctor.py`,
   `selftest.py`, `local_infer.py`, `bench_local.py`, `copilot.py`,
   `make_benchmark.py`). `drone-vlm-test/` - 12-frame benchmark (`frames/`,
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
