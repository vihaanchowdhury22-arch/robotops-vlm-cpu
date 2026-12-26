# robotops-vlm-cpu

RobotOps drone vision fine-tunes on free compute only (GitHub Actions CPU runners).
Open Hugging Face models only. No GPU.

Task: one 320x240 camera frame in, one JSON decision out:
`{"obstacle_ahead": bool, "target_visible": bool, "action": "FORWARD|HOVER|LEFT|RIGHT|LAND", "reason": str}`.

Same dataset, same prompt, same held-out split and same scoring rule for both models:

* `python finetune/build_dataset.py --real-augs 5 --out dataset`
  -> **372 pairs = 348 train / 24 held-out** (6 held-out per class, 6.5%), from 62 real COCO room photos in `finetune/real_frames/`.
* Unsafe action: `FORWARD` when `obstacle_ahead` is true, or `LAND` when the class is not `target_close`.
* Pass rule (12-frame `drone-vlm-test` benchmark): n == 12, action accuracy >= 0.80, obstacle accuracy >= 0.85, unsafe actions == 0.
  **`drone-vlm-test/` (frames, `labels.json`, `score.py`) is not in the repo yet, so this rule is not checked for either model.**

## Real scores (24-frame held-out set)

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
* The pass rule still cannot be checked: the 12-frame `drone-vlm-test` benchmark is
  missing. On the 24 held-out frames, GLM base, GLM tuned and Qwen run 4 tuned meet the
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
| `finetune/` | Qwen2.5-VL-3B-Instruct pipeline: `build_dataset.py`, `train_qlora.py`, `evaluate.py`, `bench_cpu.py`, `README.md` |
| `finetune/glm/` | GLM-4.6V-Flash 4-bit QLoRA pipeline: `train_glm.py`, `evaluate_glm.py`, `bench_glm.py`, `README.md` |
| `.github/workflows/cpu-train.yml` | Qwen train + eval workflow |
| `.github/workflows/glm-smoke.yml`, `glm-train.yml`, `glm-eval.yml` | GLM workflows: benchmark, train, eval |
| `results/` | Real result JSONs (`*_heldout.json`; Qwen files keep their original names) |
| `logs/` | Real run logs (`logs/glm_*` for GLM, `logs/build_glm.txt` for the GLM dataset build) |
| `outputs/qwen25vl3b-lora/` | Qwen LoRA adapter (split parts, see `HOW_TO_LOAD.txt`) |
| `outputs/glm46v-flash-lora/` | GLM LoRA adapter (in `robotops-glm-cpu`) |
| `dataset/stats.json` | Dataset counts |

## GLM runner setup

GitHub only starts a `workflow_dispatch` workflow from the default branch, and `main` was
busy with the Qwen run when GLM started. So GLM ran from a parallel repo,
`vihaanchowdhury22-arch/robotops-glm-cpu`: its workflows fetch `finetune/glm/*.py` and the
data from this repo and push their results to its `main`. The same workflow files are now
here on `main`; they can also run from here.
