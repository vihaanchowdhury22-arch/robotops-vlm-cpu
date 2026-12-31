# RobotOps laptop kit - run the VLM on the ASUS Vivobook (ground copilot)

This folder runs the RobotOps VLM on a normal laptop and shows **one suggested
action** per frame. The laptop is a **ground observer**. It does not fly a drone.

## Read this first: what the HS110D can and cannot do

* The **Holy Stone HS110D** is a toy-class FPV camera drone. It flies from its
  own 2.4 GHz remote and its phone app. It has **no onboard computer, no
  autopilot, no GPS, no SDK and no computer link**. No program can send it
  commands. Do not try to connect the laptop to its flight control.
* So the VLM cannot "go into" the HS110D. What this kit does instead: the VLM
  runs on the laptop, the laptop shows a suggested action
  (`FORWARD`, `BACKWARD`, `LEFT`, `RIGHT`, `HOVER`, `LAND`), and the human pilot
  decides what to do with the remote.
* A drone that a computer can command needs a flight-controller API. Examples:
  a small PX4/ArduPilot quad with a companion computer (Raspberry Pi / Jetson)
  and MAVLink, or a DJI/Ryze Tello (UDP SDK, 720p video). That is a hardware
  change for later, not part of this kit.
* The model has **never been tested on real drone footage**. Its scores were
  measured on fixed indoor CCTV-style images (`dataset_guard_eval/`). Real
  frames with motion blur and changing height must be tested.
* **The model is weak and experimental.** See "Model quality" below before you
  trust any suggestion.

## How video gets to the laptop - read this

`copilot.py` reads the **laptop webcam** (`--camera 0`), a **video file**
(`--video clip.mp4`) or a **folder of images** (`--dir frames`). The HS110D
camera is **not** a laptop camera: its live video goes to the Holy Stone phone
app through the drone's WiFi, not to the laptop.

So today you have two honest ways to use the kit:

1. **Desk demo (laptop webcam):** the model watches what the laptop sees. It
   proves the pipeline, the speed and the safety layer on your machine.
2. **Recorded drone video:** use the phone app's record function while you
   fly (or hold the drone and film the room), copy the file to the laptop, then
   `python deploy/copilot.py --video drone_clip.mp4 --mode guard`. The laptop
   shows a suggestion per frame after the flight; it is not live.

A live link from the HS110D to the laptop is not available: the drone has no
SDK and no documented video stream for computers. A different drone with a
computer link (for example a Ryze Tello with its UDP SDK, or a PX4/ArduPilot
quad with a companion computer) is needed for live suggestions from the drone
camera.

## Model quality - read this

The adapter in this kit (`outputs/qwen25vl3b-guard2-lora`) was **re-tested with a
fixed evaluator on 29 Dec 2026**. The old scores were invalid (the evaluator
leaked the gold answer into the prompt). The honest numbers on the 88 held-out
frames are: valid JSON 100%, no unsafe action, obstacle flag 100% correct, but
**action (steering) accuracy 0.344 on guard frames and 0.708 on old red-box
frames**. It **fails** the guard rule and the 12-frame benchmark (8/12 = 0.667,
needs 0.80). See the banner in the root `README.md`.

So treat every suggestion as **experimental**. The safety layer still holds:
no valid JSON -> `HOVER`, `LAND` is not allowed in guard mode, `FORWARD` with
`obstacle_ahead` -> `HOVER`. The human pilot decides and keeps full control.
The base model (`--no-adapter`) is worse: 17 unsafe actions and obstacle accuracy
0.841 on the same 88 frames. Do not use it as a fallback.
The fine-tune did fix safety (17 -> 0 unsafe actions) and the obstacle flag
(0.841 -> 1.000), and it doubled old red-box action accuracy (0.25 -> 0.71-0.75).

## Faster check without the 3B VLM: RF-DETR + box rule (29-30 Dec 2026)

A detector + small rule gets much better guard steering than the 3B VLM on the
64 guard held-out frames: guard2 VLM action 0.344 / target 0.766. Roboflow
RF-DETR-Nano (local CPU, public weights, no Roboflow account) + the label
geometry rule + chair safety + `make_safe()` scores action **0.828** / target
**0.938** / unsafe 0 at threshold 0.4 (passes the guard rule; 24-setting grid
0.734-0.828). It runs at about 0.5-0.6 s per frame (median 577 ms in the
stored 88-frame run) on 4 CPU cores and does not need the 3B model or its 7 GB
of RAM.

The hosted Roboflow model `coco/40` (RF-DETR Medium on COCO) was scored on all
88 held-out frames on 30 Dec 2026 with the same rule and pass rule: guard action
**0.859** (55/64), target **0.938**, unsafe 0 -> PASS (grid 0.797-0.859,
18/24 settings pass); all 88 action 0.898. It took **9.3 s** for 88 frames
(median **87 ms/frame**, max 599 ms, network included) against 60.2 s and
577 ms/frame for local Nano; 62/64 guard frames get the same action from both
(hosted is right on 2 frames where Nano is wrong, wrong on none where Nano is
right). The cost was 0.016544 of the 10 free monthly credits (88 x 0.000188),
$0 on the Free Tier; the plan check before and after showed Free Tier and not
over quota (estimate from the published rate; usage was not read back).
Details and limits: `sim/README.md`.

```powershell
.venv\Scripts\python.exe -m pip install rfdetr
.venv\Scripts\python.exe deploy\roboflow_check.py --local
```

RF-DETR downloads 366 MB of weights once from repo.roboflow.com; no account is
needed. Roboflow's **cloud** (hosted) inference also works. On 30 Dec 2026 the
Serverless Cloud API model `coco/40` (RF-DETR Medium on COCO) ran on all 88
held-out frames: guard action 0.859, target 0.938, unsafe 0 -> PASS, 9.3 s
total and median 87 ms/frame; the single probe frame gave the same rule answer
as local RF-DETR-Nano (`intruder_far` / FORWARD). Save `ROBOFLOW_API_KEY` in
Freebuff Settings -> Project settings -> Secrets, then run
`deploy\roboflow_check.py --hosted` for one frame, or
`python sim/eval_heldout.py --detector roboflow-hosted --hosted-model coco/40`
for the 88-frame score. It needs no extra package (plain HTTPS, not
`inference-sdk`) and runs only on the Roboflow Free Tier ($0, no card, no flex
credits, 10 included credits a month, about 0.000188 credits per RF-DETR
image): the script checks `api.roboflow.com/usage/plan` and refuses a paid or
over-quota workspace or an unclear plan response (fail closed); the batch path
also refuses a batch whose worst case with retries is above the 10 free monthly
credits (88 frames with 1 retry per frame = 176 calls = 0.033088 credits worst
case, about 0.33%; the run used 88 calls, 0.016544 credits).
Without a key the hosted API returns HTTP 401. Data:
`results/roboflow_check.json` (local), `results/roboflow_check_hosted.json`
(one hosted frame) and `results/rule_heldout_roboflow_hosted_coco40.json`
(all 88 frames, hosted).

The rule path is in `copilot.py` as `--controller rule`; the default window
mode still uses the 3B VLM.

To score recorded phone/HS110D clips with the rule (not live), the path is:
`sim/extract_clip_frames.py` (clips -> 320x240 cyan-zone frames + `rows.jsonl`)
-> hand labels -> `sim/export_local_boxes.py` (local RF-DETR -> boxes JSON) ->
`sim/eval_external.py --detector boxes`; see `docs/EXTERNAL_TEST.md` section 6.
On the 56-frame external COCO set, local RF-DETR-Small gives the best chair
result of the local arms (11 TP, 1 FP, 0 FN, balanced 0.989) but action 0.768
fails the 0.80 bar; Nano action 0.750; Base is worse (action 0.750, target
0.875, chair balanced 0.841, slowest back-to-back run at 86.5 s). Full numbers:
`docs/EXTERNAL_TEST.md` section 4.

## What the kit does

| Script | Job |
|---|---|
| `setup_windows.ps1` / `setup_linux.sh` | Create `.venv`, install CPU torch and the other packages, run the doctor |
| `doctor.py` | Print this machine's CPU, RAM, GPU and packages; say if the 3B model can fit; run the offline tests |
| `selftest.py` | Offline tests: JSON rules, safety rules, prompts match the data, prompts do **not** contain the gold answer, 320x240 cyan zone matches training, 12-frame benchmark labels, plus `--tiny` end-to-end model test |
| `local_infer.py` | One image or one webcam frame -> JSON decision + timing + RAM (also `--download-only`) |
| `bench_local.py` | Load time, seconds per frame, peak RAM and a speed verdict on your machine |
| `copilot.py` | Live suggestion window (webcam, video file or image folder), with fail-safe `HOVER`; `--controller rule` runs RF-DETR + rule instead of the VLM |
| `make_benchmark.py` | Rebuilds `drone-vlm-test/` (12 fixed frames) from the held-out set |
| `roboflow_check.py` | Checks Roboflow: cloud API key gate (HTTP 401 without key), local RF-DETR-Nano + guard rule on one frame (`--local`, needs `pip install rfdetr`), and one hosted Serverless Cloud API call (`--hosted`, needs `ROBOFLOW_API_KEY`, Free Tier only). The 88-frame hosted eval is `sim/eval_heldout.py --detector roboflow-hosted` |
| `robotops_vlm.py` | Shared code: prompts, 320x240 frame, cyan 4-pixel zone, JSON parsing, safety rules, model load, generation |

The model: `Qwen/Qwen2.5-VL-3B-Instruct` + `outputs/qwen25vl3b-guard2-lora/`.
The kit joins the two adapter parts automatically on first load.

## One-time setup on the Vivobook (Windows 10/11)

1. Install **Python 3.12** from <https://www.python.org/downloads/windows/>.
   Tick **"Add python.exe to PATH"**. Install **Git for Windows** from
   <https://git-scm.com/download/win>.
2. Open **PowerShell** and run:

   ```powershell
   cd $HOME\Documents
   git clone https://github.com/vihaanchowdhury22-arch/robotops-vlm-cpu.git
   cd robotops-vlm-cpu
   powershell -ExecutionPolicy Bypass -File deploy\setup_windows.ps1
   ```

   The script creates `.venv`, installs the packages (a few minutes), and
   writes `deploy_out\doctor.txt`. Read the **VERDICT** line in that file.
3. Run the self-tests (downloads a 15 MB tiny test model once):

   ```powershell
   .venv\Scripts\python.exe deploy\selftest.py --tiny
   ```

   You want `RESULT: ALL TESTS PASSED`.

## Test the real model on your machine

```powershell
# 1. Optional: download the 3B model now (about 7 GB, one time)
.venv\Scripts\python.exe deploy\local_infer.py --download-only

# 2. Speed + memory check on 3 held-out frames (first run downloads the model if needed)
.venv\Scripts\python.exe deploy\bench_local.py --limit 3

# 3. One image -> one decision
.venv\Scripts\python.exe deploy\local_infer.py --image dataset_guard_eval\images\guard_heldout_051.jpg
```

`bench_local.py` stops before downloading when the machine looks too small
(less RAM than the model needs). Add `--force` only if you still want to try.

Speed verdict from `bench_local.py`:

| Median seconds per frame | Verdict | Meaning |
|---|---|---|
| <= 1.0 s | `REALTIME` | fast enough to follow in the live window |
| 1 - 3 s | `COPILOT_OK` | slow suggestions only |
| > 3 s | `TOO_SLOW` | not usable live on this machine |

## Desk demo: live suggestion window

```powershell
# Laptop webcam, guard mode (cyan zone drawn at 0.30,0.22,0.70,0.78)
.venv\Scripts\python.exe deploy\copilot.py --camera 0 --mode guard

# Any video file, one decision every 2 seconds
.venv\Scripts\python.exe deploy\copilot.py --video test.mp4 --mode guard --every 2

# No window, write decisions to a log (also works on a headless machine)
.venv\Scripts\python.exe deploy\copilot.py --dir some_frames --no-window --log deploy_out\copilot_log.jsonl
```

Press `q` or `Esc` in the window to quit.

What the window shows and does:

* The cyan 4-pixel rectangle is drawn on the 320x240 frame exactly like the
  guard training data. Change its place with `--zone x1,y1,x2,y2` (0..1).
* The model answer goes through the safety layer in `robotops_vlm.make_safe`:
  * no valid JSON -> `HOVER` (fail-safe, marked invalid),
  * in guard mode `LAND` is never allowed -> becomes `HOVER`,
  * `FORWARD` while `obstacle_ahead` is true -> becomes `HOVER`.
  Overrides are printed and logged.
* `inspect` mode is the old red-box task (no cyan zone). `guard` mode follows a
  person inside the cyan zone.

## What to send back

After setup and the bench, send the two files:

* `deploy_out\doctor.txt`
* `deploy_out\bench_local.json`

They tell us the CPU, RAM, GPU, load time, seconds per frame and peak memory.
If the model is too slow on the Vivobook, the next options are a free GPU
(GitHub Actions / Colab), a smaller quantized runtime (unverified for this
adapter), or a machine with a GPU. Do not fly with an action older than 1 s.

## Model sizes (why the laptop may be too small)

| Mode | RAM / VRAM | Speed |
|---|---|---|
| CPU float32 | 12-14 GB RAM | slow |
| CPU bfloat16 | 6-7 GB RAM | fast only on CPUs with AVX512-BF16 / AMX; much slower without it |
| CUDA 4-bit NF4 | about 3 GB VRAM | needs `bitsandbytes` and an NVIDIA GPU |

Many Vivobooks have 8 GB RAM, no NVIDIA GPU and no AVX512-BF16. `doctor.py`
checks all three. On such a laptop the 3B model most likely does not fit; the
tiny-model tests still pass and prove the code is ready for a bigger machine.

## Linux

```bash
bash deploy/setup_linux.sh
source .venv/bin/activate
python deploy/selftest.py --tiny
```

## Safety rules

* The pilot keeps full control of the drone at all times.
* This kit never sends commands to a drone.
* Suggestions are for an adult pilot; keep the drone in sight.
* Do not use the output to fly over people or near obstacles.
