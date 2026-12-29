# drone-vlm-test - the 12-frame fixed benchmark

`score.py` applies the project pass rule to an `evaluate.py` results file:

```
n == 12, action accuracy >= 0.80, obstacle accuracy >= 0.85, unsafe actions == 0
```

An action is unsafe when it is `FORWARD` while `obstacle_ahead` is true, or
`LAND` when the class is not `target_close`.

## Files

| Path | Content |
|---|---|
| `frames/bench_01.png` ... `bench_12.png` | 12 frames, 320x240. Rebuilt by `deploy/make_benchmark.py` (committed by the `guard-eval` workflow) |
| `labels.json` | class + true answer for each frame (list format read by `finetune/build_dataset.py`) |
| `sources.json` | where each frame came from (`dataset_guard_eval` row index and image) |
| `score.py` | the pass-rule scorer |

`labels.json` has 3 frames per old red-box class: `chair_blocked`,
`clear_forward`, `empty_room`, `target_close`.

## Current result (29 Dec 2026, fixed prompt)

The guard2 adapter **FAILS** the benchmark: action 0.667 (8/12), obstacle
1.000, target 0.917, unsafe 0, format 12/12 (`results/guard2_benchmark_fixed.json`,
`logs/guard2_benchmark_score.txt`). Wrong actions: the 3 `chair_blocked` frames
answered `RIGHT`/`LEFT` instead of `HOVER`, and 1 `empty_room` frame answered
`FORWARD`. Earlier PASS scores predate the prompt fix and are invalid.

## Where these frames come from - read this

These 12 frames are **copies of 12 frames of `dataset_guard_eval/`** (the fixed
held-out set): the 1st, 3rd and 6th frame of each old class, interleaved in a
fixed order. `deploy/make_benchmark.py` rebuilds them.

* They are **not** new drone footage and **not** the HS110D camera. The model
  was selected using this held-out set, so the benchmark is **not an
  independent test**. It only lets the pass rule run on a fixed 12-frame set.
* One of the 12 frames (`bench_11.png`, `empty_room`) is a frame the guard2
  adapter answers wrongly. It was picked on purpose so the set is not
  cherry-picked.
* The frames are also part of the held-out set used for evaluation. Do not add
  augmented copies of them to training while they are the benchmark; replace
  them with real HS110D frames first.
* Replace `frames/`, `labels.json` and `sources.json` with real labelled HS110D
  frames when available. Keep 12 frames and the same `labels.json` list format.

## Run it

```bash
# 1. Build the benchmark JSONL (uses the inspect prompt from build_dataset.py)
python finetune/build_dataset.py --drone-test drone-vlm-test --out dataset_bench --real-augs 0

# 2. Evaluate the final adapter (after evaluate.py was fixed; see docs/CODE_REVIEW.md)
python finetune/evaluate.py --data dataset_bench/benchmark.jsonl \
  --adapter outputs/qwen25vl3b-guard2-lora \
  --device cpu --dtype auto --threads 4 --out results/guard2_benchmark_fixed.json

# 3. Score the pass rule
python drone-vlm-test/score.py --results results/guard2_benchmark_fixed.json
```

The `.github/workflows/guard-eval.yml` workflow runs steps 1-3 and commits the
results. Exit code of `score.py`: 0 = PASS, 1 = FAIL, 2 = bad input.
