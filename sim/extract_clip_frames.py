#!/usr/bin/env python3
"""Extract 320x240 cyan-zone frames from phone/HS110D clips for the rule test.

First step of the real-clip path (docs/EXTERNAL_TEST.md section 6):

  1. sim/extract_clip_frames.py  clips -> images/*.jpg + rows.jsonl + hand_labels.json
                                 template (+ contact sheets)
  2. hand labels                  fill the blank entries in hand_labels.json
  3. sim/export_local_boxes.py   local RF-DETR boxes -> boxes.json
  4. sim/eval_external.py --detector boxes --boxes boxes.json ...

It samples one frame every --every seconds (default 1.0 s, starting at
--start, default 0.0 s), makes the guard frame with
deploy/robotops_vlm.fit_320x240 + draw_zone (cover-crop to 320x240, 4 px cyan
zone), and writes rows in the same format as dataset_external_eval/rows.jsonl:
  id, image, task, group, zone, persons, chairs, source, clip, time_s
persons and chairs stay empty (no gold boxes on real clips; use a boxes JSON).
group defaults to "clip"; edit it per frame (inside/outside/empty) if you
want the by-group table. Do not pick frames by the chair rule or the
thresholds.

hand_labels.json is a template: the same rubric as
dataset_external_eval/hand_labels.json plus blank entries (target, action
and chair are null) for every frame id. Fill every entry before scoring;
sim/eval_external.py refuses blank entries. An existing hand_labels.json is
never overwritten (so a rerun with --overwrite cannot wipe hand labels).

Video decode: OpenCV (cv2.VideoCapture, installed by deploy/setup_*.sh) when
it is available, else the ffmpeg command line (--backend cv2|ffmpeg|auto).

Usage:
  python sim/extract_clip_frames.py --video clips/clip1.mp4 clips/clip2.mp4 \\
      --out dataset_hs110d --prefix hs110d --every 1.0 \\
      --zone 0.30,0.22,0.70,0.78 --sheets hf_work/hs110d_sheets
"""
from __future__ import annotations

import argparse
import io
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import rule_controller as rc  # noqa: E402

ROOT = HERE.parent
rv = rc.rv
W, H = rv.FRAME_W, rv.FRAME_H
VIDEO_EXT = (".mp4", ".mov", ".avi", ".mkv", ".m4v", ".webm", ".3gp", ".mpg", ".mpeg")
DEFAULT_EVERY = 1.0
DEFAULT_PREFIX = "clip"
DEFAULT_GROUP = "clip"
JPEG_QUALITY = 88


def expand_clips(items) -> list[Path]:
    """Files and folders -> list of video files (folders sorted, no duplicates)."""
    out, seen = [], set()
    for item in items:
        p = Path(item)
        if p.is_dir():
            cand = sorted(f for f in p.iterdir() if f.is_file() and f.suffix.lower() in VIDEO_EXT)
        elif p.is_file():
            cand = [p]
        else:
            raise SystemExit(f"clip not found: {p}")
        for f in cand:
            rp = f.resolve()
            if rp not in seen:
                seen.add(rp)
                out.append(f)
    if not out:
        raise SystemExit("no video files found (looked for " + ", ".join(VIDEO_EXT) + ")")
    return out


def find_ffmpeg():
    env = os.environ.get("FFMPEG")
    if env and Path(env).is_file():
        return env
    return shutil.which("ffmpeg")


def find_ffprobe(ffmpeg=None):
    env = os.environ.get("FFPROBE")
    if env and Path(env).is_file():
        return env
    probe = shutil.which("ffprobe")
    if probe:
        return probe
    if ffmpeg:
        cand = Path(ffmpeg).with_name("ffprobe" + (".exe" if os.name == "nt" else ""))
        if cand.is_file():
            return str(cand)
    return None


def sample_times(duration: float, every: float, start: float = 0.0) -> list[float]:
    """Target times start, start+every, ... strictly before duration."""
    if every <= 0:
        raise ValueError("every must be > 0")
    if start < 0:
        raise ValueError("start must be >= 0")
    if not duration or duration <= 0:
        return []
    times, k, eps = [], 0, 1e-6
    while True:
        t = start + k * every
        if t >= duration - eps:
            break
        times.append(round(t, 3))
        k += 1
    return times


def pick_backend(backend: str = "auto", cv2_mod=None):
    """Return (name, module_or_ffmpeg_path) for auto|cv2|ffmpeg. Fail with a hint."""
    if backend in ("auto", "cv2"):
        mod = cv2_mod
        if mod is None:
            try:
                import cv2 as mod  # type: ignore
            except Exception:
                mod = None
        if mod is not None:
            return "cv2", mod
        if backend == "cv2":
            raise SystemExit("OpenCV (cv2) is not installed; run deploy/setup_windows.ps1 or "
                             "deploy/setup_linux.sh, or use --backend ffmpeg")
    ffmpeg = find_ffmpeg()
    if ffmpeg:
        return "ffmpeg", ffmpeg
    if backend == "ffmpeg":
        raise SystemExit("ffmpeg was not found on PATH; install OpenCV with the deploy setup script or install ffmpeg")
    raise SystemExit("neither OpenCV (cv2) nor ffmpeg is available to read video clips")


def video_duration_ffmpeg(path: Path, ffmpeg: str) -> float:
    ffprobe = find_ffprobe(ffmpeg)
    if ffprobe:
        r = subprocess.run([ffprobe, "-v", "error", "-show_entries", "format=duration",
                            "-of", "csv=p=0", str(path)], capture_output=True, text=True)
        try:
            return float(r.stdout.strip().splitlines()[0])
        except (ValueError, IndexError):
            pass
    r = subprocess.run([ffmpeg, "-hide_banner", "-i", str(path)], capture_output=True, text=True)
    m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", r.stderr)
    if not m:
        raise RuntimeError(f"could not read the duration of {path}")
    return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))


def ffmpeg_frame(ffmpeg: str, path: Path, t: float):
    """One RGB PIL frame from path at about t seconds (accurate seek)."""
    from PIL import Image

    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-ss", f"{t:.3f}", "-i", str(path),
           "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "pipe:1"]
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode != 0 or not r.stdout:
        err = r.stderr.decode("utf-8", "replace").strip().splitlines()
        detail = err[-1] if err else "no output"
        raise RuntimeError(f"ffmpeg could not read {path.name} at {t:.3f} s: {detail}")
    return Image.open(io.BytesIO(r.stdout)).convert("RGB")


def collect_clip_frames(path, every: float, start: float = 0.0, backend: str = "auto", cv2_mod=None):
    """Yield (target_time_s, PIL RGB full-size frame) for one clip."""
    from PIL import Image

    name, tool = pick_backend(backend, cv2_mod)
    path = Path(path)
    if name == "cv2":
        cv2 = tool
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise RuntimeError(f"could not open video {path}")
        try:
            # Phone clips often carry rotation metadata; apply it when OpenCV supports it.
            if hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO"):
                try:
                    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
                except Exception:
                    pass
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            if fps <= 0:
                raise RuntimeError(f"could not read the FPS of {path}")
            next_k, idx = 0, 0
            while True:
                ok, bgr = cap.read()
                if not ok:
                    break
                t = idx / fps
                target = start + next_k * every
                if t + 0.5 / fps >= target:
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    yield round(target, 3), Image.fromarray(rgb)
                    next_k += 1
                    while start + next_k * every <= t + 0.5 / fps:
                        next_k += 1
                idx += 1
        finally:
            cap.release()
        return
    ffmpeg = tool
    duration = video_duration_ffmpeg(path, ffmpeg)
    for t in sample_times(duration, every, start):
        yield t, ffmpeg_frame(ffmpeg, path, t)


def make_frame(im, zone):
    """Cover-crop to 320x240 and draw the 4 px cyan zone (same as the guard data)."""
    return rv.draw_zone(rv.fit_320x240(im), zone)


# Same rubric text as dataset_external_eval/hand_labels.json (selftest checks it).
RUBRIC = {
    "target": "true when a real person (not a photo on a screen, not a reflection) is clearly visible inside the cyan rectangle, even partly; false otherwise.",
    "action": "If target is false: HOVER. If target is true, for the person in the zone: LEFT when the person's centre is in the left third of the frame; RIGHT when in the right third; otherwise centred: FORWARD when the person looks far (visible body height under about 1/4 of the frame), BACKWARD when close (over about 2/3), HOVER otherwise. The rubric uses thirds and quarters, not the rule's 0.38/0.62 and 0.22/0.62 cut points.",
    "chair": "true when a chair is clearly visible ahead in the central band of the frame and looks close (its base reaches the lower third of the frame, or it stands right behind the foreground table/counter), so a straight FORWARD move could hit it. false when there is no chair ahead, only side or far background chairs, or only a chair arm at the frame edge. Chairs hidden behind a table count as close when the back of the chair is right behind the table edge in the centre of the frame.",
}
TEMPLATE_HOW = (
    "Fill target (true/false), action (FORWARD/BACKWARD/LEFT/RIGHT/HOVER) and chair (true/false) "
    "for every id, add a short note, fill labeller and date, then replace this text with how the "
    "labels were made (sheets or crops viewed, any box geometry printed, second reviewer). Label "
    "each frame from the frame only (contact sheets; no boxes, no rule output); a reviewer who "
    "has not seen the rule is better. sim/eval_external.py refuses blank entries."
)
BLANK_LABEL = {"target": None, "action": None, "chair": None, "note": ""}


def labels_template(rows, out_dir) -> dict:
    """hand_labels.json document: rubric + one blank entry per row id."""
    return {
        "labeller": "",
        "date": "",
        "source_frames": str(Path(out_dir) / "rows.jsonl"),
        "how": TEMPLATE_HOW,
        "rubric": dict(RUBRIC),
        "labels": {r["id"]: dict(BLANK_LABEL) for r in rows},
    }


def ensure_labels_file(rows, out_dir, say=print):
    """Write hand_labels.json template when missing; never overwrite existing labels.

    Returns (path, created). An existing file is kept even when its ids do not
    match the new rows; a warning is printed so the user can reconcile it.
    """
    out = Path(out_dir)
    path = out / "hand_labels.json"
    want = {r["id"] for r in rows}
    if path.exists():
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
            have = set(doc.get("labels", {})) if isinstance(doc, dict) else set()
        except Exception:
            have = set()
        if have != want:
            say(f"  WARNING: existing {path.name} has {len(have)} id(s), new rows have {len(want)}; "
                f"reconcile or delete it before scoring")
        else:
            say(f"  kept existing {path.name} (hand labels were not changed)")
        return path, False
    path.write_text(json.dumps(labels_template(rows, out), indent=1) + "\n", encoding="utf-8")
    say(f"  wrote {path.name} template: {len(rows)} blank entries")
    return path, True


def extract_clips(clips, out_dir, *, prefix=DEFAULT_PREFIX, group=DEFAULT_GROUP,
                  zone=rv.DEFAULT_ZONE, every=DEFAULT_EVERY, start=0.0, backend="auto",
                  cv2_mod=None, sheets=None, overwrite=False, quality=JPEG_QUALITY,
                  say=print):
    """Write images/<id>.jpg + rows.jsonl for all clips.

    Returns (rows, sheet_files, labels_path, labels_created).
    """
    out = Path(out_dir)
    rows_path = out / "rows.jsonl"
    if rows_path.exists() and not overwrite:
        raise SystemExit(f"{rows_path} already exists; use --overwrite to replace it")
    frames_dir = out / "images"
    frames_dir.mkdir(parents=True, exist_ok=True)
    zone = tuple(float(v) for v in zone)
    zone_list = [round(v, 4) for v in zone]
    rows, n = [], 0
    for clip in clips:
        clip = Path(clip)
        count0 = n
        for t, full_im in collect_clip_frames(clip, every, start, backend, cv2_mod):
            n += 1
            fid = f"{prefix}_{n:03d}"
            make_frame(full_im, zone).save(frames_dir / f"{fid}.jpg", quality=quality)
            rows.append({
                "id": fid,
                "image": f"images/{fid}.jpg",
                "task": "guard_external",
                "group": group,
                "zone": zone_list,
                "persons": [],
                "chairs": [],
                "source": f"clip:{clip.name}@t={t:.2f}s",
                "clip": clip.name,
                "time_s": t,
            })
        say(f"  {clip.name}: {n - count0} frames")
        if n == count0:
            say(f"  WARNING: no frames extracted from {clip.name} (check clip duration and --start/--every)")
    if not rows:
        raise SystemExit("no frames extracted from any clip")
    with open(rows_path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    labels_path, labels_created = ensure_labels_file(rows, out, say=say)
    sheet_files = []
    if sheets:
        import build_external_eval as bee  # lazy: Pillow only when sheets are requested
        sheet_files = bee.make_sheets(rows, out, Path(sheets))
    return rows, sheet_files, labels_path, labels_created


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--video", nargs="+", required=True, help="video files and/or folders of clips")
    ap.add_argument("--out", required=True, help="dataset folder (images/ and rows.jsonl go here)")
    ap.add_argument("--prefix", default=DEFAULT_PREFIX,
                    help="frame id prefix (default clip -> clip_001, clip_002, ...)")
    ap.add_argument("--group", default=DEFAULT_GROUP,
                    help="group value written to every row (default clip; edit per frame later)")
    ap.add_argument("--every", type=float, default=DEFAULT_EVERY,
                    help="seconds between extracted frames (default 1.0; protocol 0.5-1.0)")
    ap.add_argument("--start", type=float, default=0.0, help="time of the first frame in seconds (default 0)")
    ap.add_argument("--zone", default=",".join(str(v) for v in rv.DEFAULT_ZONE),
                    help="guard zone x1,y1,x2,y2 in 0..1 (default 0.30,0.22,0.70,0.78)")
    ap.add_argument("--backend", choices=["auto", "cv2", "ffmpeg"], default="auto",
                    help="video reader: cv2 if installed, else ffmpeg (auto)")
    ap.add_argument("--sheets", default=None, help="optional folder for 2x2 contact sheets to hand-label from")
    ap.add_argument("--overwrite", action="store_true", help="replace an existing rows.jsonl in --out")
    args = ap.parse_args()
    if args.every <= 0:
        ap.error("--every must be > 0")
    if args.start < 0:
        ap.error("--start must be >= 0")
    try:
        zone = rv.parse_zone(args.zone)
    except ValueError as exc:
        ap.error(str(exc))
    clips = expand_clips(args.video)
    print(f"Extracting from {len(clips)} clip(s): every {args.every} s from {args.start} s, zone {zone}")
    rows, sheet_files, labels_path, labels_created = extract_clips(
        clips, args.out, prefix=args.prefix, group=args.group, zone=zone,
        every=args.every, start=args.start, backend=args.backend,
        sheets=args.sheets, overwrite=args.overwrite)
    print(f"Wrote {len(rows)} frames and {Path(args.out) / 'rows.jsonl'}")
    if sheet_files:
        print(f"Wrote {len(sheet_files)} contact sheet(s) to {sheet_files[0].parent}")
    if labels_created:
        print(f"Hand labels: fill every blank entry in {labels_path} (target, action, chair, note) before scoring.")
    else:
        print(f"Hand labels: {labels_path} was kept as is (not changed).")
    print("Then:  python sim/export_local_boxes.py --data <rows.jsonl> --out <boxes.json>")
    print("Then:  python sim/eval_external.py --data <rows.jsonl> --labels <hand_labels.json> "
          "--detector boxes --boxes <boxes.json>")


if __name__ == "__main__":
    main()
