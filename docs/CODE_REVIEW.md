# Code review guide - RobotOps drone VLM

This page is the starting point for a full review of the drone VLM work.
Last update: 29 Dec 2026.

## Final state

* Base model: `Qwen/Qwen2.5-VL-3B-Instruct` (Hugging Face).
* Final adapter: `outputs/qwen25vl3b-guard2-lora/` (split into two parts, see `HOW_TO_LOAD.txt`).
* Final task: old red-box inspection **and** GUARD MODE person tracking.
  Both tasks use the same 4-key JSON answer: `obstacle_ahead`, `target_visible`,
  `action`, `reason`.
* Final scores on the fixed 88-frame held-out set (`dataset_guard_eval/`):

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
* Older old-task-only adapter (run 7): `outputs/qwen25vl3b-lora/` scored 1.000
  on the 24 old frames. It has no guard skill. `guard2` is the pick.
* Guard run 1 adapter: `outputs/qwen25vl3b-guard-lora/`. It scored guard action
  0.641 (weak) because the slow runner saw only 25% of its train data. Keep as history.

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
   * `results/guard2_tuned_heldout.json` - per-frame `true`, `pred`, `action_ok`,
     `target_ok`, `unsafe` for all 88 frames.
   * `logs/guard2_train.txt`, `logs/guard2_eval_tuned.txt`,
     `logs/guard2_build.txt`, `logs/guard2_env.txt`.
   * Earlier: `results/guard_base_heldout.json`, `results/guard_tuned_heldout.json`,
     `logs/guard_eval_base.txt`, `logs/guard_eval_tuned.txt`.
8. `outputs/qwen25vl3b-guard2-lora/` - final adapter files. The model weights
   are split into `part-00` and `part-01` because GitHub rejects files over
   100 MB. Rejoin them before loading (see `HOW_TO_LOAD.txt`).

## Known limits and open review points

* **Not tested on a real drone.** Guard data is fixed CCTV-style indoor views
  with a synthetic cyan zone, not live drone frames. No flight test yet.
* **No identity tracker.** Guard mode is one decision per frame (steer toward a
  person in the zone). It does not keep a track ID across frames.
* **Small held-out set.** 88 frames total: 64 guard and 24 old. Guard `close`
  has only 8 held-out frames (20 train frames).
* **Remaining errors (4 of 88):** 2 `intruder_left` and 1 `intruder_right`
  frames were answered `FORWARD`; 1 old `empty_room` frame was answered
  `FORWARD` with `target_visible=true`. All are safe actions (no unsafe count).
* **Old task cost.** Run 7 scored 1.000 on old frames; guard2 scored 0.958
  because of the one empty-room false alarm. Run 7 has no guard skill.
* **12-frame benchmark is still missing.** `drone-vlm-test/` has not been
  added, so the old `pass_rule` (`n == 12`) is still unchecked.
* **Docs age note.** `finetune/README.md` and the Colab notebook describe the
  earlier red-box workflow. The notebook is kept in `archive/colab_kit/` and is
  not the final guard pipeline.
* **Run 1 vs run 2 hardware.** Run 1 trained in float32 on a slow runner; run 2
  trained in bfloat16 on a fast runner. Scores are comparable because both were
  evaluated on the same fixed 88 frames.
* `finetune/build_guard_dataset.py` contains an unused helper `render_one`.
  It is harmless and not called.

## Review of 29 Dec 2026

* Fixed: `FORWARD` on a too-close person now counts as unsafe. Before, guard rows could not fail this way.
* Fixed (future builds): skip frames with two people in the zone, or an "outside" person mostly inside it.
* Fixed (future builds): `--exclude-eval` keeps evaluation video clips out of guard training.
  Existing run-2 scores: 17/18 on clips also in run-2 training, 44/46 on other clips
  (run-1 training clips were not recorded).
* Open: guard mode never learns or tests obstacles (`obstacle_ahead` is always false).
  Do not fly it without a separate obstacle sensor.
* Open: the 24 old held-out frames come from only 4 photos.
* The models were not retrained; scores above are unchanged.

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

# 4. Evaluate on the fixed held-out set (rejoin guard2 parts first)
cat outputs/qwen25vl3b-guard2-lora/adapter_model.safetensors.part-* > outputs/qwen25vl3b-guard2-lora/adapter_model.safetensors
python finetune/evaluate.py --data dataset_guard_eval/dataset_heldout.jsonl \
  --adapter outputs/qwen25vl3b-guard2-lora --device cpu --dtype auto --threads 4 \
  --out results/guard2_tuned_heldout.json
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
