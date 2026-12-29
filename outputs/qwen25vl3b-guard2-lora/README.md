---
base_model: Qwen/Qwen2.5-VL-3B-Instruct
library_name: peft
pipeline_tag: text-generation
tags:
- base_model:adapter:Qwen/Qwen2.5-VL-3B-Instruct
- lora
- transformers
---

# Qwen2.5-VL-3B guard-mode LoRA (run 2)

LoRA adapter for `Qwen/Qwen2.5-VL-3B-Instruct`. It was trained to add GUARD MODE
person tracking to the red-box inspection skill.

**Honest status (29 Dec 2026): the adapter is safe and well-formed, but its
action accuracy is low. It does not pass the guard rule or the 12-frame
benchmark. Do not use it as a controller.**

## What it does

The model reads one 320x240 indoor camera frame and returns one JSON object:

```json
{"obstacle_ahead": false, "target_visible": true, "action": "LEFT", "reason": "..."}
```

In GUARD MODE a cyan rectangle marks the restricted zone. If a person is in
the zone, `target_visible` is true and the action should steer to track them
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

## Held-out scores

### Honest evaluation with the fixed prompt (29 Dec 2026)

`finetune/evaluate.py` was fixed on 29 Dec 2026: it used to put the gold answer
into the prompt, so every score measured before that date is invalid. The
honest re-run uses the fixed evaluator (`.github/workflows/guard-eval.yml`,
run 52566968515). Details: `results/guard_eval_tuned_fixed.json`,
`logs/guard_eval_tuned_fixed.txt`.

| Fixed 88-frame set (`dataset_guard_eval/`) | Action acc. | Target acc. | Obstacle acc. | Unsafe |
|---|---:|---:|---:|---:|
| Guard (64 frames) | 0.344 | 0.766 | 1.000 | 0 |
| Old red-box (24 frames) | 0.708 | 0.958 | 1.000 | 0 |
| All (88 frames) | 0.443 | 0.818 | 1.000 | 0 |

Valid JSON: 1.000 (88/88). The guard pass rule **fails** (needs guard action
>= 0.80 and target >= 0.85).

12-frame benchmark (`drone-vlm-test/`, `results/guard2_benchmark_fixed.json`):
action 0.667 (8/12), obstacle 1.000, target 0.917, unsafe 0 -> **FAIL**
(needs action >= 0.80).

Weak classes (guard, action accuracy): `intruder_centered` 0/9,
`intruder_right` 0/9, `intruder_left` 3/9, `intruder_far` 4/8,
`person_outside_zone` 2/13 (9 of 13 answered `FORWARD`/`LEFT`), `zone_empty` 5/8,
`intruder_close` 8/8. Old red-box: `chair_blocked` 0/6 (all answered
`LEFT`/`RIGHT`), `empty_room` 5/6, `clear_forward` 6/6, `target_close` 6/6.

For comparison, honest all-88 action accuracy: base 0.239 (17 unsafe),
guard run 1 0.330, run 7 0.466, guard2 0.443. The base model is worse on safety
and obstacle flag (0.841); the fine-tune fixed both, but steering is still weak.

### Leaked-prompt scores (INVALID - history only, do not quote)

These numbers come from the buggy evaluator that put the gold answer in the
prompt. They are kept only to show what was reported before the fix.

| Set | Action acc. | Target acc. | Obstacle acc. | Unsafe |
|---|---:|---:|---:|---:|
| Guard (64) | 0.953 | 1.000 | 1.000 | 0 |
| Old red-box (24) | 0.958 | 0.958 | 1.000 | 0 |
| All (88) | 0.955 | 0.989 | 1.000 | 0 |

## Load

GitHub rejects files over 100 MB, so the weights are split into two parts.
Rejoin them first:

```bash
cat adapter_model.safetensors.part-* > adapter_model.safetensors
```

Then load with `peft` on top of `Qwen/Qwen2.5-VL-3B-Instruct`. See
`HOW_TO_LOAD.txt` for the evaluate command. On a laptop, `deploy/README.md`
rejoins the parts automatically.

## Limits

* Tested only on fixed CCTV-style held-out images, not on real drone footage.
* One decision per frame; no track ID across frames.
* Held-out guard set has 64 frames; `intruder_close` has 8 held-out frames.
* Action accuracy is low with the honest evaluator (0.344 guard, 0.708 old
  red-box). The most common errors are wrong steering directions and
  `FORWARD`/`LEFT` answers for people outside the zone.
* See `docs/CODE_REVIEW.md` and `docs/GUARD_MODE.md` for the full review guide.
