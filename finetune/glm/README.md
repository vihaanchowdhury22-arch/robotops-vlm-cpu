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
| `.github/workflows/glm-train.yml` | Builds the dataset, trains (inputs: time budget, epochs, max samples, warm start, compute dtype, gradient checkpointing) and commits the split adapter |
| `.github/workflows/glm-eval.yml` | Scores base and/or fine-tuned on the held-out split and (when `drone-vlm-test/` is in the repo) the 12-frame benchmark |

## Why 4-bit on CPU

The BF16 model is 20.6 GB; the runner has 15 GB RAM, so full-weight training does not
fit. bitsandbytes 0.50+ has a CPU backend for NF4 4-bit linear layers (QLoRA), so the
base weights take about 6 GB and only the LoRA adapter trains. Compute dtype on CPU is
`auto`: bfloat16 on CPUs with AVX512-BF16, else float32 (measured about 17x faster than
emulated bf16 on CPUs without it). `--cpu-load float32|bfloat16` loads full weights
instead (needs 20+ GB RAM). On a CUDA GPU the script uses the normal bitsandbytes 4-bit
path (`--device auto` picks CUDA when present).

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

## Workflows (branch `glm`)

The Qwen run was still using `main`, so GLM work lives on branch `glm` until the Qwen
run finishes. Dispatch with the GitHub UI (Actions -> workflow -> Run workflow, branch
`glm`) or the API (`ref: glm`).

Order: `glm-smoke` (one short run, real timings) -> `glm-train` -> `glm-eval`.

Resume:
* Training stopped at a time budget: the adapter is saved. Continue with `glm-train` and
  `init_adapter` set to the adapter folder, `out_dir` a new folder (warm start).
* Evaluation hit its time budget: the partial result is committed
  (`complete: false`, `missing: N`). Dispatch `glm-eval` again; `--skip-done` continues
  from the first missing frame.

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

## Not verified yet

Real GLM-4.6V-Flash training and scores on a runner: see the tables below (filled in
only from real run logs and result files).
