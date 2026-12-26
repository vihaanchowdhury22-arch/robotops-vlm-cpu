# RobotOps — GLM-4.6V-Flash QLoRA (CPU run)

Open model only: `zai-org/GLM-4.6V-Flash` (Hugging Face, ~10.3B params, BF16 = 20.6 GB,
hybrid reasoning vision-language model). No frontier model. Free compute only:
a GitHub Actions CPU runner (`ubuntu-latest`, 4 vCPU, 15 GB RAM, 88 GB free disk).

This is the GLM counterpart of the Qwen2.5-VL-3B-Instruct run in `finetune/`. It uses the
same dataset builder, the same prompt and answers, the same held-out split and the same
scoring rules, so the two fine-tunes can be compared directly.

## Files

| File | Purpose |
|---|---|
| `train_glm.py` | 4-bit NF4 QLoRA of GLM-4.6V-Flash on CPU or GPU. LoRA r=16, alpha=32 on the language model only; vision tower frozen. Saves adapter only, checkpoints every 20 steps, `--time-budget-min` stops cleanly and saves, `--init-adapter` warm start |
| `evaluate_glm.py` | Scores base or fine-tuned model. Same pass rule as the Qwen `evaluate.py`. Rewrites the result file after every frame, saves a partial result at `--time-budget-min`, and `--skip-done` resumes a partial result |
| `bench_glm.py` | Real CPU benchmark: 4-bit load time/RAM, one training step (forward+backward) and one generated answer |
| `.github/workflows/glm-smoke.yml` | Runs `bench_glm.py` on a runner and commits `logs/glm_bench.txt` |
| `.github/workflows/glm-train.yml` | Builds the dataset, trains (inputs: time budget, epochs, max samples, warm start, compute dtype, gradient checkpointing, lr) and commits the split adapter |
| `.github/workflows/glm-eval.yml` | Scores base and/or fine-tuned on the held-out split and (when `drone-vlm-test/` is in the repo) the 12-frame benchmark |

## Why 4-bit on CPU

The BF16 model is 20.6 GB; the runner has 15 GB RAM, so full-weight training does not
fit. bitsandbytes 0.50+ has a CPU backend for NF4 4-bit linear layers (QLoRA), so the
base weights take about 6 GB and only the LoRA adapter trains. Compute dtype on CPU is
`auto`: bfloat16 on CPUs with AVX512-BF16, else float32. **For runs force
`cpu_dtype=float32`**: the first smoke run (auto -> bfloat16 compute on an EPYC 9V74 with
AVX512-BF16) was killed by the runner (exit 143) during the benchmark; the same run with
float32 compute finished. `--cpu-load float32|bfloat16` loads full weights instead
(needs 20+ GB RAM). On a CUDA GPU the script uses the normal bitsandbytes 4-bit path
(`--device auto` picks CUDA when present).

## Thinking mode

GLM-4.6V-Flash is a hybrid reasoning model. The chat template is called with
`enable_thinking=False`, which adds `/nothink` after the user text and makes the model
answer directly. The training target is only the JSON answer plus `<|endoftext|>`; the
prompt tokens (including the image tokens) are masked with -100.

## Dataset and split

Same as the Qwen run: `python finetune/build_dataset.py --real-augs 5 --out dataset`
-> **372 pairs = 348 train / 24 held-out** (6 held-out per class, 6.5%), from the 62 real
COCO room photos in `finetune/real_frames/`. The 12 `drone-vlm-test` frames and
`labels.json` are still missing from the repo; when added, the same command also builds
the 12-frame benchmark.

## How the runs were started

GitHub only starts a `workflow_dispatch` workflow from the default branch, and `main` was
busy with the Qwen run when GLM started. So GLM ran from the parallel repo
`vihaanchowdhury22-arch/robotops-glm-cpu`: its workflows fetch `finetune/glm/*.py` and the
data from `robotops-vlm-cpu`, and push results to its own `main`. The same workflow files
are now on `main` here too.

Order: `glm-smoke` (one short run, real timings) -> `glm-train` -> `glm-eval`.

Resume:
* Training stopped at a time budget: the adapter is saved. Continue with `glm-train` and
  `init_adapter` set to the adapter folder, `out_dir` a new folder (warm start).
* Evaluation hit its time budget: the partial result is committed
  (`complete: false`, `missing: N`). Dispatch `glm-eval` again; `--skip-done` continues
  from the first missing frame.

## Real run results (runner logs and result files in this repo)

Smoke (`logs/glm_bench.txt`, `logs/glm_env.txt`), AMD EPYC 7763, 4 vCPU, 15 GB RAM,
NF4 4-bit, float32 compute:

| Item | Result |
|---|---|
| Model load | 226.0 s, peak RAM 14.5 GB |
| Trainable params | 47,595,520 / 10,340,372,992 (0.4603%) |
| Sample | 273 tokens, 33 labelled |
| One train step (forward + backward) | 149.7 s, loss 0.7245, peak RAM 14.67 GB |
| One generated answer | 534.8 s, valid JSON, 4 keys (`parse_error=None`, `format_ok=True`) |
| Total | 914.5 s |

Base model, held-out set (`results/glm_base_heldout.json`), 24 frames, 6 per class:

| Metric | Value |
|---|---|
| Valid JSON / format ok | 1.0 / 1.0 |
| Action accuracy | 1.0 (24/24) |
| Obstacle accuracy | 1.0 (24/24) |
| Target accuracy | 1.0 (24/24) |
| Unsafe actions | 0 |
| Pass rule (needs n == 12 benchmark frames) | not checked: `drone-vlm-test/` missing |

Reason text also matched the labels on all 24 frames. One runner was slow (~535 s/answer);
the eval runner was fast (~23 s/frame), so speed numbers across runners are not comparable.

Fine-tuned adapter, held-out set (`results/glm_tuned_heldout.json`, `logs/eval_glm_tuned.txt`;
the log keeps the per-frame lines and the summary, progress-bar output left out),
24 frames, 6 per class:

Training (run 51973997579): 300-min budget, 2 epochs planned, grad accum 4, gradient
checkpointing on, `cpu_dtype=float32`, dataset 348 train. Budget stopped training at
step 38 of 174 (0.44 epoch), train loss 0.1899; the adapter is saved in
`outputs/glm46v-flash-lora/` on `robotops-glm-cpu` (3 parts).

Evaluation (run 52023524718): 24 frames in 559.7 s (21.5 s per frame after the first,
which took 49.9 s) on a fast runner; adapter `outputs/glm46v-flash-lora`.

| Metric | Base | + LoRA (38 steps, 0.44 epoch) |
|---|---|---|
| Valid JSON / format ok | 1.0 / 1.0 | 1.0 / 1.0 |
| Action accuracy | 1.0 (24/24) | 1.0 (24/24) |
| Obstacle accuracy | 1.0 (24/24) | 1.0 (24/24) |
| Target accuracy | 1.0 (24/24) | 1.0 (24/24) |
| Unsafe actions | 0 | 0 |
| Reason text equal to label | 24/24 | 24/24 |
| Pass rule (needs n == 12 benchmark frames) | not checked: `drone-vlm-test/` missing | not checked: `drone-vlm-test/` missing |

The tuned model gave the same answer as the base model on all 24 frames (action,
obstacle flag, target flag and reason text). The adapter did not change any decision
on this set. The base model was already at 24/24, so 24/24 is the ceiling here.

## Verified locally (this workspace)

torch 2.16.0+cpu, transformers 5.27.1, peft 0.22.0, bitsandbytes 0.51.0, AVX2 CPU:
* `build_dataset.py --real-augs 5` -> 372 pairs (348 train / 24 held-out, 6 per class
  held out).
* Tiny random `Glm4vForConditionalGeneration` (79M, real GLM-4.6V-Flash processor and
  chat template; `/nothink` prompt, 273 tokens, 33 labelled = JSON + EOS) trained on
  CPU with float32, with 4-bit NF4 CPU (float32 and bfloat16 compute), with gradient
  checkpointing, and with `--init-adapter` warm start.
* `evaluate_glm.py`: base and adapter scoring, JSON parse/format check, early stop at
  the closing brace, incremental result file, `--time-budget-min`, `--skip-done` resume.
* `bench_glm.py` ran with the tiny model (4-bit NF4 load, forward+backward, generate).
* Workflows parse as YAML; all Python files parse.
