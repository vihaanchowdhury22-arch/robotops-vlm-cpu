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
| Qwen2.5-VL-3B-Instruct base | - | 1.0 | 0.5417 | 0.7917 | 1.0 | 11 |
| Qwen2.5-VL-3B-Instruct + LoRA (27 steps, 150-min budget) | r=16 | 1.0 | 1.0 | 0.75 | 1.0 | 0 |
| GLM-4.6V-Flash base (4-bit NF4) | - | 1.0 | 1.0 | 1.0 | 1.0 | 0 |

* Qwen run 4: `results/base_heldout.json`, `results/tuned_heldout.json`, `logs/train.txt`, `logs/eval_base.txt`, `logs/eval_tuned.txt`.
  27 of 174 steps, train loss 0.2071, runner AMD EPYC 7763. All 6 obstacle errors are held-out `chair_06`
  (`HOVER` and `target_visible` right, `obstacle_ahead` false). Base mostly answered `LAND`.
* GLM base: `results/glm_base_heldout.json`. 24/24 right, all reasons equal to the labels.
  Runner AMD EPYC (fast; do not compare GLM and Qwen speed across different runners).
* GLM fine-tune: adapter training was still running when this table was written
  (run `glm-train`, `robotops-glm-cpu`); `results/glm_tuned_heldout.json` will be added when its
  evaluation finishes.

Qwen run history (runs 1-4, with pass/fail notes and next steps) is in `finetune/README.md`.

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
| `outputs/glm46v-flash-lora/` | GLM LoRA adapter (comes from `robotops-glm-cpu`) |
| `dataset/stats.json` | Dataset counts |

## GLM runner setup

GitHub only starts a `workflow_dispatch` workflow from the default branch, and `main` was
busy with the Qwen run when GLM started. So GLM ran from a parallel repo,
`vihaanchowdhury22-arch/robotops-glm-cpu`: its workflows fetch `finetune/glm/*.py` and the
data from this repo and push their results to its `main`. The same workflow files are now
here on `main`; they can also run from here.
