# sim - box-to-rule controller and closed-loop 2D bench

The honest guard2 VLM numbers are weak on steering (guard action **0.344**,
target 0.766 on the 64 guard held-out frames). The guard label rule in
`finetune/build_guard_dataset.py` is pure geometry. So this folder tests the
design lesson: **detector boxes -> geometry rule -> `make_safe()`**, and checks
the control loop in a small 2D simulation.

| File | Job |
|---|---|
| `rule_controller.py` | Guard rule (exact copy of the label geometry), chair safety rule, inspect red-box rule. Guard path needs only the standard library. |
| `eval_heldout.py` | Runs a COCO detector on the 88 held-out frames and scores the rule on the same frames and scoring rules as `finetune/evaluate.py` (also prints the guard2 VLM baseline). |
| `run_sim.py` | Closed-loop 2D sim: drone, moving person, chairs; compares guard2 VLM + safety, rule without chairs, rule with chairs. |
| `selftest.py` | Offline tests: rule equals the dataset builder, sim determinism/safety, stored results match a rerun. |

Results: `results/rule_heldout_rfdetr_nano.json`,
`results/rule_heldout_torchvision_mobilenet.json`, `results/sim_results.json`,
`results/sim_results_detmiss15.json`, `results/sim_results_step.json`,
`results/roboflow_check.json`.
Logs: `logs/rule_heldout_*.txt`, `logs/sim_report*.txt`,
`logs/roboflow_check.txt`.

## 1. Held-out frames: detector + rule vs the VLM

Same 64 guard frames (`dataset_guard_eval/`), same scoring, and the same guard
task pass bar as the VLM (`finetune/evaluate.py`: n >= 20, action >= 0.80,
target >= 0.85, unsafe == 0).

| Controller | Guard action | Guard target | Guard unsafe | Guard rule |
|---|---:|---:|---:|---|
| guard2 VLM + `make_safe()` (honest, from `results/guard_eval_tuned_fixed.json`) | 0.344 | 0.766 | 0 | FAIL |
| **RF-DETR-Nano (Roboflow) + guard rule + chair safety** | **0.828** | **0.938** | **0** | **PASS** |
| RF-DETR-Small (Roboflow) + guard rule + chair safety | 0.859 | 0.938 | 0 | PASS |
| RF-DETR-Base (Roboflow) + guard rule + chair safety | 0.813 | 0.922 | 0 | PASS |
| torchvision FasterRCNN MobileNetV3-Large-320 + guard rule + chair safety | 0.625 | 0.688 | 0 | FAIL |

Default setting: person/chair score threshold 0.4, pick the person in the zone
whose box centre is nearest the zone centre (`zone_center`).

* **Sensitivity grid** (threshold 0.3 / 0.4 / 0.5 / 0.6 x pick
  `zone_center` / `largest` / `score` x chair rule on/off = 24 settings):
  RF-DETR-Nano action **0.734-0.828**, target 0.844-0.938. Only 4 of 24
  settings pass the guard rule (all `zone_center` pick at threshold 0.3-0.4).
  The default was chosen on this same held-out set, so 0.828 is **not an
  independent test**. For the torchvision baseline the grid gives action
  0.609-0.625 and no setting passes (0/24).
* **Box ceiling:** 0.859 action = best possible with any selection rule using
  these boxes and the geometry rule. 8/64 frames have no person detected,
  20/64 have more than one person inside the zone, 9/64 have conflicting
  actions among the inside people.
* **Obstacle label:** every guard gold label has `obstacle_ahead=false` (the
  guard source has no obstacle labels). The chair rule flags 3/64 guard frames,
  which is the safe answer but scores as obstacle accuracy 0.953. The chair
  rule blocks `FORWARD` via `make_safe()`.
* **Legacy red-box frames (24):** inspect rule scores action 1.000, target
  1.000, obstacle 1.000 (guard2 VLM: action 0.708, obstacle 1.000). The red-box
  thresholds (`RED_MIN_AREA = 1000` px, close height >= 0.35 of the frame) were
  measured on those 24 frames, so this is a pipeline check, **not**
  generalisation evidence.
* **All 88 frames:** rule action 0.875, target 0.955, obstacle 0.966, unsafe 0
  (guard2 VLM: action 0.443, target 0.818, obstacle 1.000, unsafe 0).
* **Speed (sandbox, 4 CPU cores, stored run):** RF-DETR-Nano median 577 ms/frame
  (max 1190 ms/frame), 88 frames in 60.2 s. RF-DETR-Small median 1815 ms/frame
  (max 4464 ms/frame), 88 frames in 199.5 s, guard action 0.859 (best). RF-DETR-Base
  median 1477 ms/frame (max 4999 ms/frame), 88 frames in 169.2 s, guard action 0.813.
  Earlier runs on the same shared VM were faster (about 0.3-0.5 s/frame), so treat
  this as a CPU estimate. Weights: nano 366 MB, small ~368 MB, base bigger; all from
  `repo.roboflow.com`; the `rfdetr` pip package needs torch + torchvision.
  torchvision MobileNet baseline: median 200 ms/frame (max 1017 ms/frame), 27.6 s
  for 88 frames, but it misses the person on 17/64 guard frames, which caps it at
  0.625 action.

Why the weak detector differs: the guard geometry needs the person box centre
x and height fraction. RF-DETR-Nano finds small and edge people better on
these 320x240 CCTV-style frames.

## 2. Closed-loop 2D simulation

`run_sim.py` builds an 8 m x 6 m room with a drone, a person and chairs. The
camera projects boxes into the 320x240 guard frame (60 degree horizontal FOV,
guard zone `deploy/robotops_vlm.DEFAULT_ZONE`). 11 scenarios: centred, left,
right, far, close, person enters zone, person walks left, chair blocking the
path, flanking chairs, empty room with a chair, person crossing. 100 seeds,
60 steps per episode (dt = 0.5 s). Deterministic.

The VLM controller is an **error model**: it samples actions from guard2's
measured per-class action counts on the 64 guard frames
(`results/guard_eval_tuned_fixed.json`), then applies `make_safe()`. guard2
never predicts an obstacle in guard mode (measured 0/64), so the sampled VLM
never sees a chair. guard2 uses greedy decoding, so the main run
(`--vlm-persistence episode`, the default) draws **one action per guard class
per episode and reuses it**. A second run (`--vlm-persistence step`) draws a
new action every step as a pessimistic bound (`results/sim_results_step.json`).

| Controller | Safe episodes | Crash | Unsafe episode | Ideal tracking | In zone |
|---|---:|---:|---:|---:|---:|
| `vlm_guard2`, one draw per class per episode (default) | 35.8% | 59.8% | 12.1% | 12.5% | 33.3% |
| `vlm_guard2`, new draw every step (`--vlm-persistence step`) | 33.0% | 62.9% | 25.1% | 4.5% | 13.5% |
| `rule_geometry` (person box -> rule, no chairs) | 90.9% | 0.0% | 9.1% | 83.0% | 86.5% |
| **`rule_boxes` (person + chair boxes -> rule + chair safety)** | **100.0%** | **0.0%** | **0.0%** | **74.2%** | **86.5%** |

* Safe = no crash (wall, chair, person) and no `FORWARD` while a chair is in
  the forward corridor within 2.5 m. Ideal tracking = person in the zone at a
  safe distance and centred (the `intruder_centered` state).
* `rule_geometry` has a higher ideal-tracking score than `rule_boxes` because it
  flies toward the person behind the blocking chair (until the person looks
  "centred") - mean 2.0 unsafe `FORWARD` steps per episode, all in the
  `chair_blocking` scenario. Read **safe + tracking** together; the chair rule
  costs tracking in that one scenario and keeps it safe.
* VLM sampling matters: one answer per class keeps the person in the zone more
  often than a redraw every step (33.3% vs 13.5%), but the VLM is still safe in
  only 35.8% of episodes (33.0% with redraws). Both runs are stored.
* With detector noise (15% box miss per step + 2% box x jitter,
  `results/sim_results_detmiss15.json`): `rule_boxes` safe 90.9%, unsafe 9.1%,
  ideal tracking 77.3%; `rule_geometry` safe 90.9%, tracking 79.5%; `vlm_guard2`
  unchanged at 35.8% safe / 12.5% tracking. The unsafe rule episodes are the
  chair scenario when the chair box is missed.
* The per-class VLM counts come from 8-13 held-out frames per class (`selftest`
  checks that the sampled policy's expected action accuracy equals the measured
  0.3438). This is a control-loop test, not a new VLM measurement, not real
  camera images and not a 3D simulator. It does not model frame content, model
  history or prompt wording.

## 3. Roboflow check

`deploy/roboflow_check.py` tests both things called Roboflow. Local run
(29 Dec 2026): `results/roboflow_check.json`, `logs/roboflow_check.txt`.
Hosted run (30 Dec 2026): `results/roboflow_check_hosted.json`,
`logs/roboflow_check_hosted.txt`.

| Check | Result |
|---|---|
| `api.roboflow.com` reachable | HTTP 200 (API welcome message) |
| `detect.roboflow.com/coco/3` and `serverless.roboflow.com/coco/40` without a key | HTTP 401 - hosted inference needs an API key |
| `repo.roboflow.com/rfdetr/nano_coco/checkpoint_best_regular.pth` | HTTP 200, 366,287,238 bytes, no account |
| Roboflow RF-DETR-Nano local on `guard_heldout_051.jpg` (29 Dec) | works: person box 0.469 -> `intruder_far` / `FORWARD` |
| `GET api.roboflow.com/usage/plan` with the key (30 Dec) | HTTP 200: `free_tier=true`, `is_pro=false`, `is_enterprise=false`, `is_trial=false`, `over_quota=false` |
| Serverless Cloud API `coco/40` (RF-DETR Medium on COCO) on the same frame (30 Dec) | works: HTTP 200 in 542.8 ms, 2 person boxes (0.496, 0.409) -> `intruder_far` / `FORWARD`, no safety overrides |

How the hosted run was made:

```bash
python deploy/roboflow_check.py --hosted --hosted-model coco/40 \
    --probe-out results/roboflow_check_hosted.json --log logs/roboflow_check_hosted.txt
```

It needs only `ROBOFLOW_API_KEY` in the environment (Freebuff Settings ->
Project settings -> Secrets). The call is plain HTTPS (`POST
https://serverless.roboflow.com/coco/40` with the base64 image in the body);
`inference-sdk` is not needed, so no `supervision` version conflict.

Cost: the script asks `GET https://api.roboflow.com/usage/plan` first and runs
`--hosted` only on the Free Tier (not pro, not enterprise, not trial) and under
quota. The Free Tier costs $0, needs no credit card, has no flex (on-demand)
credits and includes 10 credits a month (roboflow.com/pricing, 30 Dec 2026).
Included credits are used first, and one RF-DETR image costs about 0.000188
credits, so 10 credits cover about 53,000 images. A paid or over-quota
workspace is refused (`cost_guard_refused`), and so is any unclear plan
response (missing flags, non-object JSON or a plan-check error: fail closed),
so the check cannot charge money. `sim/selftest.py` tests this offline with a
stub HTTP layer: refused plans send no request; a Free Tier plan hits
`/coco/40` with a Bearer header and a base64 body; the key never appears in
the result. The script sends at most one image per run; the single hosted
call on 30 Dec 2026 is estimated at about 0.000188 of the 10 free credits from
the published rate (Roboflow usage was not read back), $0.

## Run it

```bash
# rule + sim self-tests (no weights, no network, no torch)
python sim/selftest.py

# closed-loop sim (fast, pure Python)
python sim/run_sim.py --seeds 100 --out results/sim_results.json --log logs/sim_report.txt
python sim/run_sim.py --seeds 100 --det-miss 0.15 --box-jitter 0.02 \
    --out results/sim_results_detmiss15.json --log logs/sim_report_detmiss15.txt
python sim/run_sim.py --seeds 100 --vlm-persistence step \
    --out results/sim_results_step.json --log logs/sim_report_step.txt

# held-out rule evaluation (needs: pip install rfdetr ; CPU torch)
python sim/eval_heldout.py --detector rfdetr --variant nano \
    --out results/rule_heldout_rfdetr_nano.json --log logs/rule_heldout_rfdetr_nano.txt
python sim/eval_heldout.py --detector torchvision \
    --out results/rule_heldout_torchvision_mobilenet.json --log logs/rule_heldout_torchvision_mobilenet.txt

# Roboflow check
python deploy/roboflow_check.py --local --probe-out results/roboflow_check.json --log logs/roboflow_check.txt
```

## Limits and next steps

* Not an independent test: the default threshold/pick and the legacy red
  thresholds were selected on the same held-out frames. A real test needs new
  frames (recorded phone/HS110D clips, hand-labelled).
* Guard gold labels have no obstacle flag; chair safety is an extra rule.
  Whether "chair in the central corridor" is the right obstacle rule for real
  rooms is untested (the sim uses the same geometry).
* The 2D sim is a logic check, not a flight simulator. No latency, wind,
  camera blur, altitude change, or person identity tracking.
* `deploy/copilot.py --controller rule` runs RF-DETR + rule on the laptop; the
  default copilot mode still runs the 3B VLM.
* Hosted Roboflow was tested on one frame only (one hosted call, `coco/40`).
  It is not an 88-frame accuracy benchmark of the hosted model; the 88-frame
  numbers come from local RF-DETR.
* RF-DETR-Small / Base were run: Small has the best accuracy (guard action
  0.859) but is slowest (median 1815 ms/frame); Base is worse than Nano
  (0.813) and slower (median 1477 ms/frame). Nano stays the practical CPU
  pick.
