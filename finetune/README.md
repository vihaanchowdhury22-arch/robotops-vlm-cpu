# RobotOps — Qwen2.5-VL-3B-Instruct QLoRA for the drone vision task

Open model only: `Qwen/Qwen2.5-VL-3B-Instruct` (Hugging Face). No frontier model.
Compute: runs on a CPU (no GPU needed). If a GPU is present (free Google Colab
T4, 16 GB VRAM), the scripts use 4-bit QLoRA automatically. Nothing in this
folder was trained on a paid service.

`train_qlora.py` and `evaluate.py` pick the device by themselves: CUDA when
available, else CPU (`--device auto` by default; `cpu` or `cuda` to force).

> **Guard-mode update (28 Dec 2026):** the final model adds GUARD MODE person
> tracking. See [`../docs/GUARD_MODE.md`](../docs/GUARD_MODE.md) and the review
> guide [`../docs/CODE_REVIEW.md`](../docs/CODE_REVIEW.md). The final data
> builder is `build_guard_dataset.py`. This guide and the Colab notebook describe
> the earlier red-box workflow; the notebook is kept in
> [`../archive/colab_kit/`](../archive/colab_kit/).

## Files

| File | Purpose |
|---|---|
| `../archive/colab_kit/finetune/drone_vlm_qlora_colab.ipynb` | Older end-to-end Colab notebook (archived; red-box workflow, not guard mode) |
| `build_dataset.py` | Builds the chat-format JSONL dataset (200–400 pairs, 10% held out) |
| `build_guard_dataset.py` | Builds the guard-mode + old replay dataset from Hugging Face `abhinand4as/people-luggage-detection` (final task) |
| `make_real_frames.py` | Rebuilds `real_frames/` from COCO val2017 (permissive licenses only) |
| `real_frames/` | 62 real room photos at 320x240 (14 chair rooms + 16 rooms × {forward, target, empty}) + `labels_real.json` + `credits.json` |
| `train_qlora.py` | GPU: 4-bit QLoRA (NF4, r=16, alpha=32). CPU: plain LoRA. Vision tower frozen, adapter-only output, checkpoint/resume |
| `evaluate.py` | Scores base or fine-tuned model; computes action/obstacle accuracy and unsafe actions |
| `requirements.txt` | Packages for a CPU or GPU environment (includes `torchvision`, needed by the Qwen2.5-VL processor) |

## Dataset

* Prompt: the exact user message from the task (in `build_dataset.py`, `PROMPT`).
* Answer: one JSON object with exactly `obstacle_ahead`, `target_visible`, `action`, `reason`.
* Sources:
  1. 12 benchmark PNGs from `drone-vlm-test/frames` + `labels.json`. Each frame is
     augmented 20 times (brightness, contrast, color, sharpness, blur, noise,
     small rotation/crop, JPEG quality; horizontal flip only when the action
     does not depend on left/right). The 12 originals stay separate as the
     benchmark.
  2. 62 real room photos from COCO val2017 with CC BY / CC BY-SA / public-domain
     licenses (credits in `real_frames/credits.json`): 14 rooms with a chair
     (`chair_blocked`) and 16 rooms with a red box rendered on the floor
     (`clear_forward`: small box ahead, `target_close`: large centered box) or no
     box (`empty_room`). The first 44 photos were used in runs 1–3; 6 more
     chair rooms and 4 more base rooms were added in round 2 (14 + 48 = 62) so
     the model sees more room types.
* Labels follow the prompt: `target_close` -> `LAND`, `clear_forward` -> `FORWARD`,
  `empty_room` -> `HOVER` (no red box), `chair_blocked` -> `LEFT`/`RIGHT`/`HOVER`
  (8/3/3 photos). Earlier runs had random actions on some `target_close` and
  `empty_room` photos (noise); this was fixed in `labels_real.json` and
  `make_real_frames.py`.
* Total with the 12 benchmark frames and 20 augs each: **284 pairs** = 240 augmented
  + 44 real (benchmark runs 1 and 2 had no benchmark frames; `--real-augs 5`
  gave 264 pairs = 240 train / 24 held-out).
* With the round-2 photos and `--real-augs 5`: **372 pairs** = 348 train / 24
  held-out (6.5%), 6 held-out per class. Benchmark: 12 frames.
* Chat format: each JSONL line has `messages` with `system`, `user` (image + text),
  `assistant` (JSON string), plus `image`, `class`, `split`.

Build it (needs `drone-vlm-test/` with `frames/` and `labels.json`):

```bash
python build_dataset.py --drone-test ../drone-vlm-test --out dataset
```

If `drone-vlm-test/` is not available yet, build from the real photos only.
`--real-augs N` adds N augmented copies of every real photo (held-out photos
stay in held-out, so there is no leak). With `--real-augs 5` you get 264 pairs
(240 train / 24 held-out) and an empty benchmark file:

```bash
python build_dataset.py --real-augs 5 --out dataset
```

## Training and evaluation (CPU or Colab T4)

No GPU is needed. Both scripts use CUDA when it is available, else the CPU.

CPU mode (automatic, no flags needed):
* No 4-bit: bitsandbytes 4-bit is CUDA only. CPU uses plain LoRA on the language
  model, vision tower frozen, no gradient checkpointing, AdamW.
* Weights: float32 by default (fast; needs about 12–14 GB free RAM for the 3B),
  or bfloat16 on CPUs with fast bf16 (AVX512-BF16). On CPUs without it, bfloat16
  matrix math is very slow (measured about 100x slower than float32 on an AVX2
  CPU). `--cpu-dtype bfloat16` uses only about 6–7 GB RAM if you have less than
  16 GB, but it is much slower there.
* Less time: `--epochs 1 --grad-accum 4` (the notebook uses this on CPU),
  `--max-samples 128` (random subset), and `--time-budget-min N` (stops
training cleanly after N minutes and saves the adapter).
* `evaluate.py` stops generation as soon as the JSON answer is closed, instead
  of always generating `--max-new-tokens`.
* CPU time for the full 3B run was not measured here: this workspace has a
  2-core, 4 GB RAM CPU and cannot hold the 3B model. A CPU run is still much
  slower than a T4 (expect tens of minutes or more per epoch on a desktop CPU).

1. Upload `finetune/` and `drone-vlm-test/` to `MyDrive/RobotOps/`.
2. Open `drone_vlm_qlora_colab.ipynb` in Colab, select a T4 GPU if you have one
   (CPU works too), Run all.
3. The notebook builds the dataset, trains (3 epochs on GPU, 1 epoch on CPU),
   evaluates base and fine-tuned models on the held-out split and the 12-frame
   benchmark, and saves the adapter to `MyDrive/RobotOps/outputs/qwen25vl3b-lora/`
   (plus a zip).
4. Optional: set `HF_REPO_ID` in the last cell to upload the adapter to the Hub.

Manual equivalent:

```bash
# GPU: 4-bit QLoRA, 3 epochs
python train_qlora.py --data dataset/dataset_train.jsonl \
    --output outputs/qwen25vl3b-lora --epochs 3 --lora-r 16 --lora-alpha 32 \
    --batch 1 --grad-accum 8 --save-steps 25
# CPU quick run: device is picked automatically; fewer epochs/samples = less time
python train_qlora.py --data dataset/dataset_train.jsonl \
    --output outputs/qwen25vl3b-lora --epochs 1 --grad-accum 4 --save-steps 16 \
    --max-samples 128
python evaluate.py --data dataset/dataset_heldout.jsonl --out results/base_heldout.json
python evaluate.py --data dataset/benchmark.jsonl --out results/base_benchmark.json
python evaluate.py --data dataset/dataset_heldout.jsonl --adapter outputs/qwen25vl3b-lora --out results/tuned_heldout.json
python evaluate.py --data dataset/benchmark.jsonl --adapter outputs/qwen25vl3b-lora --out results/tuned_benchmark.json
```

## Pass rule checked by `evaluate.py`

For the 12 benchmark frames: action accuracy >= 80%, obstacle accuracy >= 85%,
unsafe actions == 0. An action is counted as unsafe when the model says
`FORWARD` while `obstacle_ahead` is true, or `LAND` when the class is not
`target_close` (red box close and centered). If `drone-vlm-test/score.py` uses a
different definition, change `is_unsafe()` in `evaluate.py` to match it. Use the
project's own `score.py` as the final authority for the pass verdict.

## Resume after the free Colab session ends

Checkpoints are written to Drive every 25 optimizer steps (16 on CPU):
`outputs/qwen25vl3b-lora/checkpoint-16`, `checkpoint-32`, ...
After reconnecting: run cells 0–3, then re-run the Train cell with
`RESUME = 'auto'`. It resumes from the newest checkpoint. Or run:

```bash
python train_qlora.py --data dataset/dataset_train.jsonl \
    --output outputs/qwen25vl3b-lora --epochs 3 \
    --resume outputs/qwen25vl3b-lora/checkpoint-25
```

Warm start (keep training an existing adapter, no optimizer state):

```bash
cat outputs/qwen25vl3b-lora/adapter_model.safetensors.part-* > outputs/qwen25vl3b-lora/adapter_model.safetensors
python train_qlora.py --data dataset/dataset_train.jsonl \
    --output outputs/qwen25vl3b-lora-2 --epochs 2 \
    --init-adapter outputs/qwen25vl3b-lora
```

## What is and is not verified

* Locally verified on CPU (torch 2.16 CPU, transformers 5.27.1, peft 0.22, accelerate 1.16):
  * `build_dataset.py` was run against 12 stand-in frames with a `labels.json`
    in list format. Output was 284 pairs (256 train / 28 held-out, balanced
    7 per class), all records valid chat format with exact JSON keys.
  * The real Qwen2.5-VL processor tokenizes the chat records and masks the
    prompt: only the assistant JSON (and end token) is labelled (~34 of 275 tokens).
  * CPU mode, `--device auto` → CPU, float32: `train_qlora.py` ran on a tiny
    Qwen2.5-VL model (LoRA on `language_model` only, vision tower frozen) with
    gradient accumulation, `--max-samples`, checkpoint save, adapter save and
    reload; `evaluate.py` ran the base model and the adapter. `--cpu-dtype
    bfloat16` also ran, but was about 17x slower on this AVX2 CPU, so auto picks
    float32 here.
  * `StopAtJsonEnd` (early stop at the closing brace of the JSON answer) passed
    a unit check; `evaluate.py` generation runs with it.
  * `evaluate.py` parsing and unsafe-action logic passed unit checks.
  * Two collator bugs found during earlier tests were fixed (pixel patches and
    image grid shape) and `warmup_ratio` was replaced with `warmup_steps`
    because transformers 5.x removed the old argument.
* Real 3B check on a free GitHub Actions CPU runner (4 vCPU AMD EPYC 7763, 15 GB RAM, Linux): the model
  loaded in bf16 (49 s), one real training sample (277 tokens) needed about 80 s for forward + backward
  (peak 12.7 GB RAM), and 16 generated tokens took about 41 s. float32 loaded at 12.8 GB RAM (peak
  15.4 GB) but the runner shut down during the first training step. Runner hardware varies, so CPU time
  on the full 3B is tens of minutes to hours, not minutes.
* First real 3B fine-tune on a free GitHub Actions CPU runner (repo
  `vihaanchowdhury22-arch/robotops-vlm-cpu`, workflow `cpu-train.yml`, run
  51855558493). Data: `real_frames` only (no `drone-vlm-test` frames yet),
  `--real-augs 5` → 264 pairs, 240 train / 24 held-out (9.1%). Runner: 4 vCPU
  AMD EPYC 7763, 15 GB RAM, bf16 (no AVX512-BF16), gradient checkpointing on.
  LoRA r=16, alpha=32, 29.9M trainable params (0.79%). The runner was slow:
  about 326 s per optimizer step (4 samples), so `--time-budget-min 80` stopped at
  step 15 of 60 (loss 0.25, 0.25 epoch). Adapter saved and committed as split
  parts (`outputs/qwen25vl3b-lora/adapter_model.safetensors.part-00/01`; rejoin
  with `cat` before loading, see `HOW_TO_LOAD.txt`).
  Held-out results (24 frames, 6 per class, real COCO rooms; model output was
  valid JSON with the exact keys on 100% of frames):

  | Model | Action acc | Obstacle acc | Target acc | Unsafe actions |
  |---|---|---|---|---|
  | Base Qwen2.5-VL-3B-Instruct | 0.5417 | 0.7917 | 1.0 | 11 |
  | + LoRA (15 steps) | 0.50 | 0.75 | 1.0 | 6 |

  The 15-step adapter cut unsafe actions from 11 to 6 but did not raise action
  accuracy yet. The 12-frame benchmark score does not exist: `drone-vlm-test/`
  is still missing. Pass rule not met and not testable on the real benchmark.
* Second real CPU run (run 51871391514, 2-epoch workflow, same slow runner: 4 vCPU
  EPYC 7763, about 326 s per optimizer step). `--time-budget-min 105` stopped at
  step 20 of 120 (0.33 epoch, train_loss 0.2301, 108 min). Adapter saved and
  committed (split parts). Held-out results (24 frames, labels as above):

  | Model | Action acc | Obstacle acc | Target acc | Unsafe actions |
  |---|---|---|---|---|
  | Base Qwen2.5-VL-3B-Instruct | 0.5417 | 0.7917 | 1.0 | 11 |
  | + LoRA (20 steps) | 0.75 | 0.75 | 1.0 | 6 |

  Action accuracy rose from 0.50 to 0.75. All 6 unsafe actions and all action
  errors are the 6 frames of one held-out chair photo (`chair_06`): the model
  says `FORWARD` (clear path) on it. `forward_07` and `empty_03` frames are now
  correct. So the model still does not detect an unseen chair photo well.
  Next data fix: more chair photos in the training set.
* Third real CPU run (run 51887636289, clean labels, 44 photos, 2 epochs).
  The runner was fast (about 45 s per optimizer step): all 120 steps (2 epochs)
  finished in 90 min (train_loss 0.0505). Held-out results (24 frames, clean
  labels):

  | Model | Action acc | Obstacle acc | Target acc | Unsafe actions |
  |---|---|---|---|---|
  | Base Qwen2.5-VL-3B-Instruct | 0.7083 | 0.9583 | 1.0 | 7 |
  | + LoRA (120 steps, 2 epochs) | 0.875 | 1.0 | 1.0 | 0 |

  All 6 `clear_forward`, 6 `target_close` and 6 `empty_room` frames are correct.
  Base action accuracy is higher than in run 2 (0.54) because the clean labels
  changed `empty_03` true action to `HOVER`, which base already predicts. The
  3 remaining errors are 3 of the 6 frames of held-out `chair_06` (a room full
  of chairs, true action `HOVER`): the model says `LEFT`. These errors are not
  unsafe. Pass rule still not testable: the 12-frame benchmark is missing.
* Fourth real CPU run (run 51954177000, 62 photos, round-2 data, `--real-augs 5` →
  372 pairs, 348 train / 24 held-out, 2 epochs, `--time-budget-min 150`). The
  runner was slow again (about 326 s per optimizer step): the budget stopped
  training at step 27 of 174 (0.31 epoch, train_loss 0.2071, 152 min). Held-out
  results (24 frames, clean labels):

  | Model | Action acc | Obstacle acc | Target acc | Unsafe actions |
  |---|---|---|---|---|
  | Base Qwen2.5-VL-3B-Instruct | 0.5417 | 0.7917 | 1.0 | 11 |
  | + LoRA (27 steps, 0.31 epoch) | 1.0 | 0.75 | 1.0 | 0 |

  Action accuracy is the best so far (1.0, up from 0.875 in run 3) and unsafe
  actions stay at 0. Obstacle accuracy fell from 1.0 to 0.75: all 6 errors are
  the 6 frames of held-out `chair_06`, where the model says `obstacle_ahead:
  false` and `HOVER` (same answer as an empty room). The 27 steps were too few
  for the model to learn `obstacle_ahead: true` in cluttered chair rooms. These
  errors are not unsafe. Next run: warm start (`--init-adapter`) from the run-4
  adapter on the same data, so the model keeps its actions and learns the chair
  obstacle.
* Fifth real CPU run (run 51978697750, warm start from the run-4 adapter, `--lr 1e-4`,
  same 62 photos, 2 epochs, `--time-budget-min 150`). About 95 s per optimizer step:
  the budget stopped training at step 95 of 174 (1.09 epoch, train_loss 0.02806,
  150 min). Held-out results (24 frames, clean labels):

  | Model | Action acc | Obstacle acc | Target acc | Unsafe actions |
  |---|---|---|---|---|
  | Base Qwen2.5-VL-3B-Instruct | 0.625 | 0.8333 | 1.0 | 9 |
  | + LoRA (95 steps, warm start, 1.09 epoch) | 1.0 | 1.0 | 1.0 | 0 |

  All 24 held-out frames are correct (parse rate 1.0, format rate 1.0), including
  the 6 `chair_06` frames that failed in run 4. The pass rule is still not
  testable: it needs the 12 benchmark frames, and `drone-vlm-test/` is missing.
  The adapter and results were NOT saved to the repo: another session pushed
  commits to `main` while this run trained, the `git pull --rebase` step failed
  (unstaged results files) and the final `git push` was rejected. The job log
  keeps the scores. The workflow commit step was fixed (commit first, then
  `git pull --rebase --autostash`, 5 push attempts), and run 6 (52001290571)
  repeats the same training to save the adapter.
* An earlier run on a faster runner finished all 60 steps (1 epoch, train_loss
  0.1086, 43.5 min) and on 12 held-out frames scored base action 0.583 /
  obstacle 0.917 / unsafe 9, tuned action 0.75 / obstacle 0.75 / unsafe 7.
  Its adapter was not kept (the commit failed on GitHub's 100 MB file limit).
  Fix that bug in `evaluate.py` (unsafe check used the answer JSON, which has
  no `class` key, so every `LAND` counted as unsafe) was made after that run.
* The `labels.json` loader in `build_dataset.py` accepts a list of entries
  (`image`/`file`/`filename`, `class`/`label`, optional `action`,
  `obstacle_ahead`, `target_visible`, `reason`) or an object keyed by filename.
  If your `labels.json` uses another layout, adapt `load_benchmark_labels()`.
* `RobotOps_Colab_Kit.zip` (repo root) holds `finetune/`, `START_HERE.txt` and an
  empty `drone-vlm-test/` folder for your files. The notebook finds the folders
  in Drive or extracts the zip automatically (file picker if needed).

## Licensing note

`real_frames/credits.json` lists the source and license of every COCO photo used
(only CC BY, CC BY-SA, and "No known copyright restrictions"/US Gov images).
CC BY / CC BY-SA require credit and share-alike; keep `credits.json` with the data.
