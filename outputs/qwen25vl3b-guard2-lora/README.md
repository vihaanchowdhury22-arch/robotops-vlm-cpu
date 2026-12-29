---
base_model: Qwen/Qwen2.5-VL-3B-Instruct
library_name: peft
pipeline_tag: text-generation
tags:
- base_model:adapter:Qwen/Qwen2.5-VL-3B-Instruct
- lora
- transformers
---

# Qwen2.5-VL-3B guard-mode LoRA (run 2, final pick)

LoRA adapter for `Qwen/Qwen2.5-VL-3B-Instruct`. It adds GUARD MODE person
tracking to the existing red-box inspection skill.

## What it does

The model reads one 320x240 indoor camera frame and returns one JSON object:

```json
{"obstacle_ahead": false, "target_visible": true, "action": "LEFT", "reason": "..."}
```

In GUARD MODE a cyan rectangle marks the restricted zone. If a person is in
the zone, `target_visible` is true and the action steers to track them
(`LEFT`, `RIGHT`, `FORWARD`, `BACKWARD`, or `HOVER`). If no person is in the
zone, `target_visible` is false and the action is `HOVER`. `LAND` is never
correct in guard mode. The old red-box task uses the same answer keys.

## Training

* Adapter: LoRA r=16, alpha=32, language model only.
* Run 2 warm-starts from `outputs/qwen25vl3b-guard-lora` (run 1).
* Train data: 112 focused rows = 98 guard + 14 old red-box replay frames.
* 3 epochs, 84 steps, train loss 0.058 -> 0.032.
* Workflow: `.github/workflows/guard-train2.yml`, run
  https://github.com/vihaanchowdhury22-arch/robotops-vlm-cpu/actions/runs/52379627403
* Guard data source: `abhinand4as/people-luggage-detection` (Hugging Face,
  CC BY 4.0).

## Held-out scores (fixed 88-frame set, `dataset_guard_eval/`)

| Set | Action acc. | Target acc. | Obstacle acc. | Unsafe |
|---|---:|---:|---:|---:|
| Guard (64) | 0.953 | 1.000 | 1.000 | 0 |
| Old red-box (24) | 0.958 | 0.958 | 1.000 | 0 |
| All (88) | 0.955 | 0.989 | 1.000 | 0 |

Valid JSON rate: 1.000. Details: `results/guard2_tuned_heldout.json`,
`docs/GUARD_MODE.md`.

## Load

GitHub rejects files over 100 MB, so the weights are split into two parts.
Rejoin them first:

```bash
cat adapter_model.safetensors.part-* > adapter_model.safetensors
```

Then load with `peft` on top of `Qwen/Qwen2.5-VL-3B-Instruct`. See
`HOW_TO_LOAD.txt` for the evaluate command.

## Limits

* Tested only on fixed CCTV-style held-out images, not on real drone footage.
* One decision per frame; no track ID across frames.
* Held-out guard set has 64 frames; `intruder_close` has 8 held-out frames.
* 4 errors on 88 frames: 3 guard guidance errors (answered `FORWARD`) and
  1 old empty-room false alarm. All are safe actions.
* See `docs/CODE_REVIEW.md` and `docs/GUARD_MODE.md` for the full review guide.
