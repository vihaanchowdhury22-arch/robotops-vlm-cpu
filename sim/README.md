# sim - box-to-rule controller and closed-loop 2D bench

The honest guard2 VLM numbers are weak on steering (guard action **0.344**,
target 0.766 on the 64 guard held-out frames). The guard label rule in
`finetune/build_guard_dataset.py` is pure geometry. So this folder tests the
design lesson: **detector boxes -> geometry rule -> `make_safe()`**, and checks
the control loop in a small 2D simulation.

| File | Job |
|---|---|
| `rule_controller.py` | Guard rule (exact copy of the label geometry), chair safety rule, inspect red-box rule. Guard path needs only the standard library. |
| `eval_heldout.py` | Runs a COCO detector on the 88 held-out frames and scores the rule on the same frames and scoring rules as `finetune/evaluate.py` (also prints the guard2 VLM baseline). `--detector roboflow-hosted` uses the Roboflow Serverless Cloud API on the Free Tier. |
| `build_external_eval.py` | Builds the 56-frame external set from HF `LibreYOLO/coco-val2017-mini500`: downloads the annotations and selected images, builds 320x240 cyan-zone frames, maps COCO gold person/chair boxes, records the chair sampling pool, makes contact sheets for hand labelling. |
| `eval_external.py` | Scores the rule + chair safety on the external hand-labelled set (COCO gold boxes, hosted `coco/40`, or a boxes JSON) and prints person/chair threshold grids. |
| `extract_clip_frames.py` | Real-clip step 1: extracts 320x240 cyan-zone frames every N seconds from phone/HS110D video clips (OpenCV or ffmpeg), writes `rows.jsonl` in the external-eval format, a `hand_labels.json` template (rubric + blank entry per frame id; never overwrites an existing file) and optional 2x2 contact sheets for hand labelling. |
| `export_local_boxes.py` | Real-clip step 3: runs local RF-DETR (Nano/Small/Base, same loader as `deploy/roboflow_check.py --local`) over a `rows.jsonl` frame set and writes the boxes JSON for `eval_external.py --detector boxes`. |
| `run_sim.py` | Closed-loop 2D sim: drone, moving person, chairs; compares guard2 VLM + safety, rule without chairs, rule with chairs. |
| `check_doc_numbers.py` | Checks that the external-test numbers quoted in the six markdown docs (headline scores, chair counts, main-40/add-on split, grids, mismatch ids, timings, box counts) match the stored result and boxes JSON. Run by `selftest.py`; exits 1 on a mismatch or missing input, and has an in-memory tamper self-test. The findings PDF is not parsed. |
| `selftest.py` | Offline tests: rule equals the dataset builder, sim determinism/safety, stored results match a rerun, external doc numbers match the stored JSON (tampered copies must fail). |

Results: `results/rule_heldout_rfdetr_nano.json` (also `..._small.json`, `..._base.json`),
`results/rule_heldout_roboflow_hosted_coco40.json` (hosted `coco/40`, 30 Dec),
`results/rule_heldout_torchvision_mobilenet.json`, `results/sim_results.json`,
`results/sim_results_detmiss15.json`, `results/sim_results_step.json`,
`results/roboflow_check.json`, `results/roboflow_check_hosted.json`,
`results/rule_external_coco_gold.json`, `results/rule_external_coco_hosted.json`,
`results/rule_external_coco_local_rfdetr_{nano,small,base}.json`,
`results/rule_external_real_clips.json`.
Logs: `logs/rule_heldout_*.txt`, `logs/sim_report*.txt`,
`logs/roboflow_check.txt`, `logs/roboflow_check_hosted.txt`,
`logs/rule_external_coco_gold.txt`, `logs/rule_external_coco_hosted.txt`,
`logs/rule_external_coco_local_rfdetr_{nano,small,base}.txt`,
`logs/export_local_boxes_external*.txt`, `logs/rule_external_real_clips.txt`.
Data for the real-clip test: `dataset_real_clips/` (frames, rows, hand labels,
sources).

## 1. Held-out frames: detector + rule vs the VLM

Same 64 guard frames (`dataset_guard_eval/`), same scoring, and the same guard
task pass bar as the VLM (`finetune/evaluate.py`: n >= 20, action >= 0.80,
target >= 0.85, unsafe == 0).

| Controller | Guard action | Guard target | Guard unsafe | Guard rule |
|---|---:|---:|---:|---|
| guard2 VLM + `make_safe()` (honest, from `results/guard_eval_tuned_fixed.json`) | 0.344 | 0.766 | 0 | FAIL |
| **RF-DETR-Nano (Roboflow, local CPU) + guard rule + chair safety** | **0.828** | **0.938** | **0** | **PASS** |
| **RF-DETR Medium `coco/40` (Roboflow hosted Serverless Cloud API, Free Tier) + guard rule + chair safety** | **0.859** | **0.938** | **0** | **PASS** |
| RF-DETR-Small (Roboflow) + guard rule + chair safety | 0.859 | 0.938 | 0 | PASS |
| RF-DETR-Base (Roboflow) + guard rule + chair safety | 0.813 | 0.922 | 0 | PASS |
| torchvision FasterRCNN MobileNetV3-Large-320 + guard rule + chair safety | 0.625 | 0.688 | 0 | FAIL |

Default setting: person/chair score threshold 0.4, pick the person in the zone
whose box centre is nearest the zone centre (`zone_center`).

**Hosted `coco/40` vs local RF-DETR-Nano (30 Dec 2026):** hosted guard action
0.859 (55/64) vs local 0.828 (53/64); target 0.938 and obstacle 0.953 are equal;
both have 0 unsafe actions and both pass the guard rule. 62/64 guard frames get
the same action and 60/64 the same rule class. Hosted is right on 2 frames where
Nano is wrong (`guard_heldout_011`, `guard_heldout_031`) and wrong on none where
Nano is right. On all 88 frames hosted action is 0.898 vs Nano 0.875; on the 24
legacy frames both score 1.000 (in-sample). Hosted is RF-DETR Medium on COCO and
Nano is a smaller model, so this comparison mixes model size and serving path.

* **Sensitivity grid** (threshold 0.3 / 0.4 / 0.5 / 0.6 x pick
  `zone_center` / `largest` / `score` x chair rule on/off = 24 settings):
  RF-DETR-Nano action **0.734-0.828**, target 0.844-0.938. Only 4 of 24
  settings pass the guard rule (all `zone_center` pick at threshold 0.3-0.4).
  The default was chosen on this same held-out set, so 0.828 is **not an
  independent test**. For hosted `coco/40` the grid gives action 0.797-0.859 and
  18/24 settings pass (all at threshold 0.3-0.5; all six 0.6 settings miss the
  0.85 target bar). For the torchvision baseline the grid gives action
  0.609-0.625 and no setting passes (0/24).
* **Box ceiling:** 0.859 action = best possible with any selection rule using
  these boxes and the geometry rule. 8/64 frames have no person detected,
  20/64 have more than one person inside the zone, 9/64 have conflicting
  actions among the inside people. For hosted `coco/40`: ceiling 0.891 action,
  8/64 frames have no person detected, 24/64 have more than one person inside,
  11/64 have conflicting actions.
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
* **Speed - hosted `coco/40` (Roboflow server, 30 Dec 2026, 88 frames, one
  sequential call per frame):** 9.3 s for all 88 frames, median 87 ms/frame
  (mean 101, p95 142, max 599 ms/frame). Latency is measured on this sandbox
  around each HTTPS POST, so it includes network round trip and Roboflow queue
  time. The first call took 501 ms and the slowest call (the 4th frame) took
  599 ms; the cause of those two slow calls is not known. The other 86 calls
  were 51-178 ms (p25 75 ms, median 87 ms, p75 104 ms). 88/88 calls returned
  HTTP 200, 0 retries.
  This is one run from one network location; real latency will change with the
  link and Roboflow load.
* **Speed - local RF-DETR (sandbox, 4 CPU cores, stored 29 Dec run):**
  RF-DETR-Nano median 577 ms/frame (max 1190 ms/frame), 88 frames in 60.2 s.
  RF-DETR-Small median 1815 ms/frame (max 4464 ms/frame), 88 frames in 199.5 s,
  guard action 0.859 (ties hosted). RF-DETR-Base median 1477 ms/frame
  (max 4999 ms/frame), 88 frames in 169.2 s, guard action 0.813. Earlier runs on
  the same shared VM were faster (about 0.3-0.5 s/frame), so treat this as a
  CPU estimate. Weights: nano 366 MB, small ~368 MB, base bigger; all from
  `repo.roboflow.com`; the `rfdetr` pip package needs torch + torchvision.
  torchvision MobileNet baseline: median 200 ms/frame (max 1017 ms/frame), 27.6 s
  for 88 frames, but it misses the person on 17/64 guard frames, which caps it at
  0.625 action.
  In these stored runs the hosted batch had about 6.5x lower wall time
  (9.3 s vs 60.2 s) and median (87 vs 577 ms/frame) than local Nano, but it
  sends every frame to an external service; local Nano needs no account and no
  network after the 366 MB weights download.
* **Hosted cost:** 88 frames x about 0.000188 credits = 0.016544 credits, about
  0.17% of the 10 free monthly credits (the earlier one-frame probe adds
  0.000188, total about 0.016732). The batch guard counts the worst case with
  retries: 88 frames with up to 1 retry per frame = 176 calls = 0.033088 credits
  (about 0.33%), still inside the free allowance; the stored run used 88 calls
  (0 retries). The plan check before and after the run showed Free Tier and not
  over quota ($0, no card, no flex credits). This is an estimate from the
  published rate; Roboflow usage was not read back.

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
| Serverless Cloud API `coco/40` on all 88 held-out frames (30 Dec) | works: 88/88 HTTP 200, 0 retries; guard action 0.859 / target 0.938 / unsafe 0 -> PASS; 9.3 s total, median 87 ms/frame (max 599 ms); 0.016544 credits ($0, Free Tier before and after) |

How the hosted runs were made:

```bash
# one frame (single-frame probe)
python deploy/roboflow_check.py --hosted --hosted-model coco/40 \
    --probe-out results/roboflow_check_hosted.json --log logs/roboflow_check_hosted.txt

# all 88 held-out frames, same scoring and pass rule as the local runs
python sim/eval_heldout.py --detector roboflow-hosted --hosted-model coco/40 \
    --out results/rule_heldout_roboflow_hosted_coco40.json \
    --log logs/rule_heldout_roboflow_hosted_coco40.txt
```

It needs only `ROBOFLOW_API_KEY` in the environment (Freebuff Settings ->
Project settings -> Secrets). The calls are plain HTTPS (`POST
https://serverless.roboflow.com/coco/40` with the base64 image in the body);
`inference-sdk` is not needed, so no `supervision` version conflict. The
88-frame eval loops over `dataset_guard_eval/dataset_heldout.jsonl` once and
runs the same `guard_decision`, `inspect_decision`, scoring and pass rule as
the local detector runs.

Cost: the script asks `GET https://api.roboflow.com/usage/plan` first and runs
`--hosted` only on the Free Tier (not pro, not enterprise, not trial) and under
quota. The Free Tier costs $0, needs no credit card, has no flex (on-demand)
credits and includes 10 credits a month (roboflow.com/pricing, 30 Dec 2026).
Included credits are used first, and one RF-DETR image costs about 0.000188
credits, so 10 credits cover about 53,000 images. A paid or over-quota
workspace is refused (`cost_guard_refused`), and so is any unclear plan
response (missing flags, non-object JSON or a plan-check error: fail closed),
so the check cannot charge money. For a batch, `batch_cost()` also refuses a
model with no published rate in the script's table and a batch whose worst-case
credits with retries exceed the 10 free monthly credits, before any frame is
sent; every hosted request also re-checks the plan itself.
`sim/selftest.py` tests this offline with a stub HTTP layer: refused plans send
no request; a Free Tier plan hits `/coco/40` with a Bearer header and a base64
body; the batch guard allows 88 frames (0.016544 credits) and refuses paid,
unclear, unknown-rate and over-allowance batches; the key never appears in the
result. The single-frame script sends one image per run; the 88-frame eval
sends the 88 held-out frames once (the batch guard allows up to 176 calls with
1 retry per frame = 0.033088 credits worst case). The two hosted runs on 30 Dec
2026 (one probe frame + 88 eval frames) are estimated at 0.016732 of the 10
free monthly credits from the published rate (Roboflow usage was not read
back), $0. The plan check after the 88-frame batch still showed Free Tier and
not over quota.

## 4. External hand-labelled test (COCO val2017 via Hugging Face, 30-31 Dec 2026)

First external proxy test of the rule and the chair rule on new real frames with
hand labels, including chairs. Full report: [`../docs/EXTERNAL_TEST.md`](../docs/EXTERNAL_TEST.md);
data: `dataset_external_eval/`; results: `results/rule_external_coco_gold.json`,
`results/rule_external_coco_hosted.json`,
`results/rule_external_coco_local_rfdetr_{nano,small,base}.json`.

Data: 56 frames from HF `LibreYOLO/coco-val2017-mini500` (official COCO
val2017 images + boxes; `person` id 1, `chair` id 62). 40 main frames: 24
inside-zone, 8 outside-zone, 8 empty-zone; 20 with chair boxes, 32 with person
boxes. 16 add-on `chair_miss_pool` frames (`ext_041`..`ext_056`) drawn from
the rule-miss chair pool so blocking chairs that the geometry could miss are
tested. Chair pools: `rule_hit` 13, `rule_miss` 23, `no_chair` 20; 36 frames
have chair boxes, 42 have person boxes. Frames are 320x240 cover-crops with
the cyan zone. Hand labels are in `dataset_external_eval/hand_labels.json`:
visual, but the reviewer is the rule's author, and 13 borderline main action
labels were settled after the COCO focus-box geometry was printed (not blind).
Still COCO photos, not HS110D/phone/drone clips; n=56.

| Arm vs hand labels | Action | Target | Chair flag agrees | Unsafe | Guard pass bar |
|---|---:|---:|---:|---:|---|
| COCO gold boxes + rule + chair safety | 0.768 | 0.893 | 0.964 | 0 | FAIL |
| Hosted `coco/40` + rule + chair safety | 0.804 | 0.929 | 0.929 | 0 | PASS (marginal) |
| Local RF-DETR-Nano + rule + chair safety | 0.750 | 0.893 | 0.946 | 0 | FAIL |
| Local RF-DETR-Small + rule + chair safety | 0.768 | 0.893 | 0.982 | 0 | FAIL |
| Local RF-DETR-Base + rule + chair safety | 0.750 | 0.875 | 0.911 | 0 | FAIL |

Main 40 alone: gold action 0.750 / hosted 0.775 / local Nano 0.725 / Small 0.750
/ Base 0.725 (all FAIL); target: gold 0.875, hosted 0.900, Nano 0.875, Small
0.875, Base 0.850. Add-on 16 action: gold 13/16, hosted 14/16, Nano/Small/Base
13/16.

* **Chair rule:** gold: TP 11, FP 2, FN 0, TN 43 (sens 1.00, spec 0.956,
  balanced 0.978); hosted: TP 9, FP 2, FN 2, TN 43 (sens 0.818, spec 0.956,
  balanced 0.887); local RF-DETR-Nano: TP 10, FP 2, FN 1, TN 43 (sens 0.909,
  spec 0.956, balanced 0.932); local RF-DETR-Small: TP 11, FP 1, FN 0, TN 44
  (sens 1.00, spec 0.978, balanced 0.989; best chair arm); local RF-DETR-Base:
  TP 8, FP 2, FN 3, TN 43 (sens 0.727, spec 0.956, balanced 0.841). On the 25
  frames with a chair box that are hand non-blocking, gold/hosted/Nano score
  23/25 = 0.92 (gold, hosted, Nano, Base), Small 24/25 = 0.96. **Sampling caveat:**
  all 11 hand-labelled blocking chairs are in the 13-frame `rule_hit` pool,
  so gold sensitivity 1.0 is partly by construction; the 23 `rule_miss` chair
  frames (7 main + 16 add-on) contain 0 hand-blocking chairs (0/23, 95% CI
  0-0.143). Gold and hosted flag none of them; only local Nano flags one
  non-blocking `rule_miss` frame (`ext_033`, FP). FPs: gold and hosted
  `ext_025` (mid-distance armchair, bottom ~0.59) and `ext_034` (chair arm at
  bottom-left corner, cx 0.22); local Nano `ext_034` and `ext_033` (not
  `ext_025`); local Small only `ext_025` (its box bottom is about 0.75 and
  score 0.61, so the bottom and score cuts do not remove it); local Base
  `ext_025` and `ext_034`. Detector misses: hosted `ext_018`, `ext_027`;
  local Nano only `ext_027` (catches `ext_018`); local Small none (11/11);
  local Base `ext_018`, `ext_027` (detector misses, top scores 0.392/0.396)
  and `ext_032` (crowded restaurant chairs, boxes under the 0.14 height cut).
  No unsafe FORWARD with a chair ahead in any arm.
  Chair grid: `(+-0.28, bottom 0.60)` leaves `ext_034` in gold (0.989) and
  `ext_025` in hosted (0.898), and on local Nano removes `ext_034` (`ext_033`
  stays, 0.943); `(+-0.25, bottom 0.55)` leaves `ext_025` in gold (0.989) and
  hosted (0.853), and `ext_033` in local Nano (0.943); `(+-0.25, 0.14, 0.60)`
  clears both on gold (1.000, unique best) but hosted drops to 0.853 and local
  Nano stays 0.943 (`ext_033` FP, `ext_027` FN).
  Local Small's default 0.989 is already the grid best (no combo reaches 1.000
  because `ext_025` stays); local Base is default 0.841, range 0.773-0.887,
  best 0.887 only at corridor +-0.28, min height 0.10, bottom 0.60, which
  recovers `ext_032` but adds a `rule_miss` FP (`ext_049`); bottom 0.60 alone
  gives 0.853. Do not retune on 56 frames.
* **Person action:** the 0.80 bar is missed by gold (0.768, CI 0.642-0.859),
  local RF-DETR-Small (0.768, CI 0.642-0.859), local Nano and Base (0.750, CI
  0.623-0.845); hosted is just above it (0.804, CI 0.682-0.887). Seven
  mismatches in every arm are the x deadband: the rule turns outside 0.38-0.62,
  the hand rubric only outside the centre third (0.33-0.67), so people at cx
  0.34-0.38 or 0.63-0.67 get LEFT/RIGHT where the hand label says centred.
  The person grid (81 combos) gives default 0.768 gold / 0.804 hosted / 0.750
  Nano / 0.768 Small / 0.750 Base; best 0.875 in gold and hosted (x_left 0.33;
  x_right 0.67 gold, 0.62 or 0.67 hosted; all 9 height combos), 0.839 for
  local Nano (x_left 0.33, close height 0.56, x_right 0.62 or 0.67, all 3 far
  heights) and Small (x_left 0.33, x_right 0.62 or 0.67, any far height, close
  height 0.56 or 0.62), and 0.821 for local Base (x_left 0.33, x_right 0.62 or
  0.67, all 9 height combos). Height cuts made no difference to the best.
  0.38/0.62 are the guard label-builder cut points, so changing them would
  also mean new guard labels and VLM training.
* **Target visible:** gold 0.893, hosted 0.929, local RF-DETR-Nano 0.893,
  local Small 0.893, local RF-DETR-Base 0.875. Gold misses 6: urinal
  reflection, bus cab, dark background, TV-screen face, a hand in the zone,
  and a real head whose COCO box centre is outside the zone (`ext_019`).
  Hosted misses 4: a small edge pedestrian (`ext_004`), `ext_015`, `ext_038`,
  `ext_040`. Local Nano and Small miss 6: `ext_004` and `ext_030` (small edge
  people), `ext_015`, `ext_038`, `ext_040`, `ext_048`. Local Base misses 7:
  those six plus `ext_010` (woman at the right edge: HOVER/no target vs RIGHT).
* **Hosted arm:** 56/56 HTTP 200, 0 retries, 5.67 s, median 90.8 ms/frame
  (mean 101.2 ms, p95 326.8 ms, max 410 ms), Free Tier before and after, est.
  0.010528 credits of 10 ($0).
* **Local arms (Nano 30 Dec 2026; Small and Base 31 Dec 2026):** real local
  RF-DETR runs on all 56 frames with the same exporter and eval (`rfdetr`
  1.14.3 + CPU torch 2.16.0+cpu, public weights, `--score-floor 0.25
  --threads 4`; offline, $0, no account). Boxes files (with a `meta` block:
  detector, weights, score floor, timing, versions):
  `dataset_external_eval/boxes_local_rfdetr_{nano,small,base}.json`.
  Nano: 192 person + 168 chair boxes (360 total); Small: 198 person + 161
  chair boxes (359 total); Base: 192 person + 179 chair boxes (371 total).
  Back-to-back run 31 Dec 2026 in order Nano, Small, Base with the same
  exporter options (per-frame predict time incl. image load and preprocess,
  not model load; 4 CPU threads; about 162 s wall time for all three runs
  incl. model load per process): Nano 14.6 s total, median 229.1 ms/frame,
  max 631.6 ms; Small 29.0 s total, median 412.1 ms/frame, max 3127.9 ms;
  Base 86.5 s total, median 1115.8 ms/frame, max 5899.1 ms. Time grows with
  model size. Earlier separate runs varied with host load (Nano 31.6 s stored
  and 12.6 s; Small 20.5 s; Base 53.9 s); the back-to-back numbers are the
  comparable set. Re-running the exporter gave identical boxes, so scores are
  unchanged. Hosted `coco/40`
  (RF-DETR Medium) is best on action and target (0.804 / 0.929) and fastest
  here (5.67 s); local Small has the best chair confusion of all five arms
  (11/1/0/44, balanced 0.989), followed by gold 0.978, Nano 0.932, hosted
  0.887 and Base 0.841. All four detectors are COCO-trained on COCO images,
  so detector accuracy is optimistic for all of them, and the gap mixes model
  size with serving path.
* **Not exercised:** legacy red-target thresholds (`RED_MIN_AREA`,
  `RED_CLOSE_H_FRAC`); COCO has no red target class.
* **Still needed:** real HS110D/phone clips labelled with the same rubric, not
  pre-selected by the rule. The helpers are in place:
  `sim/extract_clip_frames.py` (clips -> 320x240 cyan-zone frames + `rows.jsonl`
  + `hand_labels.json` template with the `dataset_external_eval/hand_labels.json`
  rubric + contact sheets), fill the template, `sim/export_local_boxes.py`
  (local RF-DETR -> boxes JSON), then
  `sim/eval_external.py --detector boxes --boxes ...`. Protocol:
  `docs/EXTERNAL_TEST.md` section 6.   A synthetic test clip and a stub detector
  test the clip path offline; no real clip was recorded here. Local RF-DETR
  Nano, Small and Base have run on the 56 COCO frames (local arms above) and
  all three reproduce in `sim/selftest.py` from stored boxes; none has yet run
  on a real clip.

## 5. Real handheld clips (Wikimedia Commons, 31 Dec 2026)

Second external check, this time on video frames: 10 segments from 8
CC-licensed Wikimedia Commons handheld/phone-style clips (restaurant, deli,
indoor passage, hotel-room tours; CC BY 4.0, CC BY-SA 4.0, CC BY 3.0), 60
frames at one every 2.0 s, 320x240 cyan-zone. Not HS110D/drone footage and not
the guard source. Data: `dataset_real_clips/`; full report:
[`../docs/EXTERNAL_TEST.md`](../docs/EXTERNAL_TEST.md) section 8.

One reviewer (Freebuff, who wrote the rule) labelled the frames from 2x2 sheets
and 3x zoomed/cropped single frames before any detector or rule output; labels
were frozen after the hosted run. Target true 38/60, chair true 15/60; actions
BACKWARD 12, FORWARD 10, HOVER 37, LEFT 1, RIGHT 0. Detector: hosted Roboflow `coco/40`
(RF-DETR Medium on COCO), threshold 0.4, pick `zone_center`, Free Tier, $0.

| Arm vs hand labels (60 frames) | Action | Target | Chair flag agrees | Unsafe | Guard pass bar |
|---|---:|---:|---:|---:|---|
| Hosted `coco/40` + rule + chair safety | 0.7333 (44/60), CI 0.6099-0.8287 | 1.0000 (60/60), CI 0.9398-1.0 | 0.8500 (51/60) | 1 | FAIL |

* **Chair rule:** TP 14, FP 8, FN 1, TN 37; sensitivity 0.9333 (95% CI
  0.7018-0.9881), specificity 0.8222 (95% CI 0.6867-0.9071), precision 0.6364,
  balanced accuracy 0.8778. The rule flagged 22 frames, changed FORWARD->HOVER
  on 8, and reduced unsafe FORWARD-with-chair from 8 (no chair rule) to 1.
  FP ids: `clip_001`, `clip_008`, `clip_030`, `clip_033`, `clip_037`,
  `clip_038`, `clip_047`, `clip_057`; FN/unsafe: `clip_004` (orange chairs
  behind the foreground table; two central boxes height 0.11-0.12 below the
  0.14 height cut, one height 0.15 at `cx` 0.21 just outside the corridor).
  Chair grid (64 combos): default balanced 0.8778, range 0.844-0.944; best
  0.944 in-sample at corridor +-0.20 or +-0.22, height >= 0.10, bottom >= 0.60
  (15 TP, 5 FP, 0 FN, 40 TN). Clue only, not tuned.
* **Person action mismatches (16):** 4 are the chair block working on frames
  with hand action FORWARD and hand chair true (`clip_010`, `clip_053`,
  `clip_054`, `clip_055`), counted wrong because the hand action rubric is
  person-only; 4 are person selection (`clip_001`, `clip_008`, `clip_022`:
  `zone_center` picked a tiny far person over a large close person in the
  zone; `clip_023`: close left person overlaps the zone but its box centre is
  outside it, so a centre person was picked); 8 are cut-point differences
  (`clip_006`, `clip_007`, `clip_013`, `clip_014`, `clip_021`, `clip_056`,
  `clip_059`, `clip_060`). Raw person geometry action 0.7500; no-chair person
  action 0.7500 (0.6053 on the 38 hand-target frames). Safe-action diagnostic
  (hand action, FORWARD->HOVER when hand chair true): 49/60 = 0.8167, still 1
  unsafe (`clip_004`). Person grid (81 combos): default 0.7500, range
  0.6667-0.8833, best 0.8833 in-sample at x 0.33/0.67, far 0.18, close 0.68.
* **Target visible:** 60/60 (detector found a person in the zone on all 38
  target frames and none on all 22 no-target frames).
* **Hosted call:** 60/60 HTTP 200, 0 retries, 5.6 s total, median 83.1 ms/frame
  (mean 92.9, p95 127.6, max 586.4 ms); Free Tier before and after; estimated
  0.01128 credits (worst case 0.02256), $0; usage was not read back.
* **Limits:** CC handheld tourism/restaurant/hotel clips, not HS110D/drone;
  one reviewer who knows the rule; one detector arm (local RF-DETR arms did
  not run on these clips); 60 frames from 10 segments of 8 clips, so frames
  within a clip are correlated. Hand labels include only 1 LEFT and 0 RIGHT
  frames, so left/right turning is practically untested. What to try next:
  close-first or largest-box person pick (with zone overlap by box body, not
  centre only), a 0.10 chair height cut, and a safe-action reading of the
  action bar; validate on new clips, do not tune on these 60.

## Run it

```bash
# rule + sim self-tests (no weights, no network, no torch)
python sim/selftest.py
# doc-number check alone (external-test numbers in docs vs stored result/boxes JSON; exits 1 on drift or missing input)
python sim/check_doc_numbers.py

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

# hosted Roboflow eval on all 88 frames (needs ROBOFLOW_API_KEY, Free Tier only, $0)
python sim/eval_heldout.py --detector roboflow-hosted --hosted-model coco/40 \
    --out results/rule_heldout_roboflow_hosted_coco40.json --log logs/rule_heldout_roboflow_hosted_coco40.txt

# Roboflow check
python deploy/roboflow_check.py --local --probe-out results/roboflow_check.json --log logs/roboflow_check.txt

# external hand-labelled test (COCO val2017 via HF; see docs/EXTERNAL_TEST.md)
python sim/build_external_eval.py --cache hf_work/coco_mini500 \
    --out dataset_external_eval --sheets hf_work/sheets
python sim/eval_external.py --detector gold \
    --out results/rule_external_coco_gold.json --log logs/rule_external_coco_gold.txt
python sim/eval_external.py --detector roboflow-hosted --hosted-model coco/40 \
    --out results/rule_external_coco_hosted.json --log logs/rule_external_coco_hosted.txt
# local RF-DETR arms on the same 56 frames (needs rfdetr + CPU torch; offline)
# Nano ran 30 Dec 2026; Small and Base ran 31 Dec 2026, same options
python sim/export_local_boxes.py --data dataset_external_eval/rows.jsonl \
    --out dataset_external_eval/boxes_local_rfdetr_nano.json --variant nano \
    --score-floor 0.25 --threads 4 --log logs/export_local_boxes_external.txt
python sim/eval_external.py --detector boxes \
    --boxes dataset_external_eval/boxes_local_rfdetr_nano.json \
    --out results/rule_external_coco_local_rfdetr_nano.json \
    --log logs/rule_external_coco_local_rfdetr_nano.txt
python sim/export_local_boxes.py --data dataset_external_eval/rows.jsonl \
    --out dataset_external_eval/boxes_local_rfdetr_small.json --variant small \
    --score-floor 0.25 --threads 4 --log logs/export_local_boxes_external_small.txt
python sim/eval_external.py --detector boxes \
    --boxes dataset_external_eval/boxes_local_rfdetr_small.json \
    --out results/rule_external_coco_local_rfdetr_small.json \
    --log logs/rule_external_coco_local_rfdetr_small.txt
python sim/export_local_boxes.py --data dataset_external_eval/rows.jsonl \
    --out dataset_external_eval/boxes_local_rfdetr_base.json --variant base \
    --score-floor 0.25 --threads 4 --log logs/export_local_boxes_external_base.txt
python sim/eval_external.py --detector boxes \
    --boxes dataset_external_eval/boxes_local_rfdetr_base.json \
    --out results/rule_external_coco_local_rfdetr_base.json \
    --log logs/rule_external_coco_local_rfdetr_base.txt

# real handheld CC clips (dataset_real_clips/ is already extracted and labelled; hosted coco/40, Free Tier)
python sim/eval_external.py --data dataset_real_clips/rows.jsonl \
    --labels dataset_real_clips/hand_labels.json --detector roboflow-hosted \
    --hosted-model coco/40 --out results/rule_external_real_clips.json \
    --log logs/rule_external_real_clips.txt

# real clips: frames + rows.jsonl + hand_labels.json template (+ contact sheets), fill labels, local RF-DETR boxes, score
python sim/extract_clip_frames.py --video clips/ --out dataset_hs110d --prefix hs110d \
    --every 1.0 --sheets hf_work/hs110d_sheets
# edit dataset_hs110d/hand_labels.json: fill target/action/chair/note for every id
python sim/export_local_boxes.py --data dataset_hs110d/rows.jsonl \
    --out dataset_hs110d/boxes_nano.json
python sim/eval_external.py --data dataset_hs110d/rows.jsonl \
    --labels dataset_hs110d/hand_labels.json --detector boxes \
    --boxes dataset_hs110d/boxes_nano.json
```

## Limits and next steps

* The 88-frame held-out scores are not an independent test: the default
  threshold/pick and the legacy red thresholds were selected on those frames.
  The first external proxy test is the 56-frame hand-labelled COCO val2017 set
  in section 4 (gold action 0.768 FAIL, local Small 0.768 FAIL, local Nano
  and Base 0.750 FAIL, hosted 0.804 marginal PASS; chair TP 11 / FP 2 gold,
  TP 10 / FP 2 / FN 1 Nano, TP 11 / FP 1 / FN 0 Small, TP 8 / FP 2 / FN 3
  Base, TP 9 / FP 2 / FN 2 hosted; chair recall sampling caveat in section 4).
  Real CC handheld clips are tested in section 5 (hosted action 0.7333 FAIL,
  target 1.0000, chair TP 14 / FP 8 / FN 1, unsafe 1). Real HS110D/drone clips
  are still needed.
* Guard gold labels have no obstacle flag; chair safety is an extra rule.
  First external evidence is in section 4 (36 chair-box frames: gold flags
  13/13 rule-hit frames = 11 hand-confirmed blocking + 2 false flags, and 0/23
  rule-miss frames, which hold 0 hand-blocking chairs; hosted finds 9 TP, 2 FP,
  2 detector misses, 0/23 rule-miss; local RF-DETR-Nano finds 10 TP, 2 FP
  (`ext_033`, `ext_034`), 1 miss (`ext_027`); local Small finds 11 TP, 1 FP
  (`ext_025`), 0 misses; local Base finds 8 TP, 2 FP, 3 misses; chair-present
  specificity 23/25 = 0.92 for gold, hosted, Nano and Base, 24/25 = 0.96 Small).
  The 2D sim still uses the same geometry. Real-room chair semantics now have
  one small video-frame check (section 5: hosted TP 14 / FP 8 / FN 1, unsafe 1,
  the miss being chairs hidden behind a foreground table); real HS110D/drone
  rooms remain untested.
* The 2D sim is a logic check, not a flight simulator. No latency, wind,
  camera blur, altitude change, or person identity tracking.
* `deploy/copilot.py --controller rule` runs RF-DETR + rule on the laptop; the
  default copilot mode still runs the 3B VLM.
* Hosted Roboflow `coco/40` was scored on all 88 held-out frames (30 Dec
  2026) with the same pass rule, but only on these fixed frames: it is not an
  independent test. It is RF-DETR Medium on COCO, a different size from local
  RF-DETR-Nano, so the +0.031 guard action gap mixes model size and serving
  path. Hosted latency is one sandbox measurement and includes network time;
  the cost is an estimate from the published rate (usage was not read back).
* RF-DETR-Small / Base were run locally. On the 64 guard frames, Small
  (guard action 0.859) ties the hosted model but is slowest in that stored run
  (median 1815 ms/frame); Base is worse than Nano (0.813). On the 56-frame
  external set (section 4), Small has the best chair result (11 TP, 1 FP, 0 FN,
  balanced 0.989) while its action 0.768 still fails; Base is worst on all
  headline metrics there, and its back-to-back run is slowest (86.5 s). Nano
  stays the practical local CPU pick for the copilot (median 577 ms/frame on the 88
  frames); hosted `coco/40` is faster and slightly better here but needs
  network and a Roboflow account key.
