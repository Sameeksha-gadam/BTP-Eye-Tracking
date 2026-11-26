"""
calibration_v2.py
=================

Improved nine-point calibration. Produces calibration_data_v2.csv.
(The original calibration.py and calibration_data.csv are left untouched.)

How a session works
-------------------
1. INTRO   : a mirrored webcam preview lets you position your face.
             Press SPACE when the status says "Face OK".
2. ROUNDS  : the 9 targets are shown in a NEW RANDOM ORDER in every round
             (default 3 rounds = 27 target visits).
3. Each target visit has two phases:
     SETTLE  (default 1.2 s): a shrinking ring draws your eyes to the dot.
             NO samples are taken, so your eyes and head can arrive and settle.
     COLLECT : one sample at most every 0.15 s (not consecutive frames),
             until 10 valid samples are collected or 6 s pass.
   A frame is rejected if eye_features rejects it (no face, no iris, blink,
   landmark failure, non-finite value), or if the head or eyes are still
   MOVING (see MotionMonitor).
4. Between rounds you can blink and rest. Press SPACE to continue.

Keys: SPACE start/continue, P pause/resume, Q or ESC abort.
On abort, the samples collected so far are saved to
calibration_data_v2_partial.csv, never to the main output file.

Coordinate convention (same as screen_utils.py)
-----------------------------------------------
The process is made DPI aware, so the fullscreen canvas is drawn 1:1 on
PHYSICAL screen pixels, origin top-left, y downwards. Each target is saved as
  target_x_norm, target_y_norm : fraction of screen width/height (0..1)
  target_x_px,   target_y_px   : the exact pixel where the dot was drawn
Target IDs use the same reading order as the original calibration.py:
  1 2 3 / 4 5 6 / 7 8 9  (1 = top-left, 9 = bottom-right).

Run `python calibration_v2.py --help` for options, or
`python calibration_v2.py --selftest` for offline checks without a webcam.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import time
from collections import Counter, deque
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path

import numpy as np

import eye_features as ef
import screen_utils

WINDOW_NAME = "Calibration v2"
TARGET_FRACTIONS = [0.1, 0.5, 0.9]       # same layout as the original calibration
MAX_CONSECUTIVE_READ_FAILURES = 30

META_COLUMNS = [
    "sample_id", "round_id", "visit_id", "target_id",
    "target_x_px", "target_y_px", "target_x_norm", "target_y_norm",
    "screen_w", "screen_h", "frame_w", "frame_h", "frame_index",
    "timestamp_s",          # seconds since the session started
    "t_since_onset_s",      # seconds since this target appeared
    "face_speed", "head_speed", "eye_speed",  # motion when the sample was taken
]
CSV_COLUMNS = META_COLUMNS + ef.ALL_FEATURE_NAMES


@dataclass
class Settings:
    rounds: int = 3
    samples_per_visit: int = 10
    settle_s: float = 1.2
    interval_s: float = 0.15
    visit_timeout_s: float = 6.0
    # Motion limits, all measured over a ~0.25 s window:
    max_face_speed: float = 0.6   # head translation, inter-eye distances per second
    max_head_speed: float = 20.0  # head rotation (yaw/pitch), degrees per second
    max_eye_speed: float = 0.6    # eye features (h_ratio/v_axis), units per second
    camera: int = 0
    seed: int | None = None
    output: str = "calibration_data_v2.csv"


# Targets and schedule

def make_targets(screen_w: int, screen_h: int) -> list[dict]:
    """Nine targets in reading order. The pixel position is computed ONCE here
    and used for both drawing and the saved label."""
    targets = []
    tid = 1
    for fy in TARGET_FRACTIONS:
        for fx in TARGET_FRACTIONS:
            targets.append({
                "target_id": tid,
                "x_norm": fx, "y_norm": fy,
                "x_px": int(round(fx * (screen_w - 1))),
                "y_px": int(round(fy * (screen_h - 1))),
            })
            tid += 1
    return targets


def make_schedule(n_targets: int, rounds: int, rng: random.Random) -> list[tuple[int, int]]:
    """Return [(round_id, target_id), ...]. Every round is a random permutation
    of all targets. The same target never appears twice in a row across a
    round boundary."""
    schedule, previous = [], None
    for r in range(1, rounds + 1):
        order = list(range(1, n_targets + 1))
        rng.shuffle(order)
        if previous is not None and order[0] == previous and n_targets > 1:
            order[0], order[-1] = order[-1], order[0]
        schedule.extend((r, t) for t in order)
        previous = order[-1]
    return schedule


# Motion monitor: rejects samples while head or eyes are moving

class MotionMonitor:
    """
    Estimates how fast the head and eyes are moving, by comparing the current
    valid frame with the most recent valid frame at least `window_s` older:

      face_speed : face-centre movement, in inter-eye distances per second.
                   Using inter-eye distance makes it independent of how far
                   you sit from the camera.
      head_speed : head rotation speed sqrt(d_yaw^2 + d_pitch^2)/dt, deg/s
      eye_speed  : change of the mean (h_ratio, v_axis) of both eyes per
                   second. High during and just after a saccade.

    Returns None while there is not enough recent history, for example just
    after the face reappears.
    """

    def __init__(self, window_s: float = 0.25, max_gap_s: float = 0.3):
        self.window_s = window_s
        self.max_gap_s = max_gap_s
        self.hist: deque = deque()

    def reset(self):
        self.hist.clear()

    def update(self, t: float, result: ef.FeatureResult, frame_w: int, frame_h: int):
        if not result.valid:
            return None
        f = result.features
        if self.hist and t - self.hist[-1][0] > self.max_gap_s:
            self.hist.clear()          # tracking was lost; old history is stale
        scale = max(f["face_scale"], 1e-6)
        state = np.array([
            f["face_x"] / scale,                             # face x, in inter-eye distances
            f["face_y"] * frame_h / (scale * frame_w),       # face y, in inter-eye distances
            f["head_yaw"], f["head_pitch"],
            (f["r_h_ratio"] + f["l_h_ratio"]) / 2,
            (f["r_v_axis"] + f["l_v_axis"]) / 2,
        ])
        self.hist.append((t, state))
        # Keep only one entry older than the window (the reference) plus newer ones.
        while len(self.hist) >= 2 and self.hist[1][0] <= t - self.window_s:
            self.hist.popleft()
        t0, s0 = self.hist[0]
        if t - t0 < self.window_s:
            return None
        d = (state - s0) / (t - t0)
        return {
            "face_speed": float(np.hypot(d[0], d[1])),
            "head_speed": float(np.hypot(d[2], d[3])),
            "eye_speed": float(np.hypot(d[4], d[5])),
        }


def check_sample(result: ef.FeatureResult, speeds, cfg: Settings) -> str:
    """Return 'ok' or the reason this frame cannot be used as a sample."""
    if not result.valid:
        return result.reason.split(":")[0]
    if speeds is None:
        return "motion_warmup"
    if speeds["face_speed"] > cfg.max_face_speed or speeds["head_speed"] > cfg.max_head_speed:
        return "head_moving"
    if speeds["eye_speed"] > cfg.max_eye_speed:
        return "eye_moving"
    return "ok"


def build_row(sample_id, round_id, visit_id, target, screen_wh, frame_wh,
              frame_index, timestamp_s, t_since_onset, speeds, result) -> dict:
    row = {
        "sample_id": sample_id, "round_id": round_id, "visit_id": visit_id,
        "target_id": target["target_id"],
        "target_x_px": target["x_px"], "target_y_px": target["y_px"],
        "target_x_norm": target["x_norm"], "target_y_norm": target["y_norm"],
        "screen_w": screen_wh[0], "screen_h": screen_wh[1],
        "frame_w": frame_wh[0], "frame_h": frame_wh[1],
        "frame_index": frame_index,
        "timestamp_s": round(timestamp_s, 4),
        "t_since_onset_s": round(t_since_onset, 4),
        **{k: speeds[k] for k in ("face_speed", "head_speed", "eye_speed")},
    }
    for name in ef.ALL_FEATURE_NAMES:
        row[name] = result.features[name]
    return row


# Saving and summary

def backup_if_exists(path: Path) -> Path | None:
    """Never silently overwrite a previous v2 dataset: rename it first."""
    if path.exists():
        stamp = datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y%m%d_%H%M%S")
        backup = path.with_name(f"{path.stem}_{stamp}{path.suffix}")
        path.rename(backup)
        return backup
    return None


def save_csv(rows: list[dict], path: Path):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def print_summary(rows, rejects: Counter, incomplete, schedule, cfg, duration_s):
    print("\n================ CALIBRATION v2 SUMMARY ================")
    print(f"Target visits completed : {len(schedule) - len(incomplete)} / {len(schedule)}")
    print(f"Total samples saved     : {len(rows)} "
          f"(planned {len(schedule) * cfg.samples_per_visit})")
    print(f"Session duration        : {duration_s:.1f} s")

    per_target = Counter(r["target_id"] for r in rows)
    per_round = Counter(r["round_id"] for r in rows)
    print("\nSamples per target:")
    for tid in range(1, 10):
        print(f"  target {tid}: {per_target.get(tid, 0)}")
    print("Samples per round:", dict(sorted(per_round.items())))

    total_rejected = sum(rejects.values())
    print(f"\nRejected candidate frames (during COLLECT): {total_rejected}")
    for reason, n in rejects.most_common():
        print(f"  {reason:<20} {n}")

    if incomplete:
        print("\nINCOMPLETE visits (timed out):")
        for v in incomplete:
            print(f"  round {v['round_id']} target {v['target_id']}: "
                  f"{v['collected']}/{cfg.samples_per_visit} samples")

    if rows:
        arr = np.array([[r[c] for c in ef.ALL_FEATURE_NAMES] for r in rows], dtype=float)
        n_missing = int(np.isnan(arr).sum())
        n_inf = int(np.isinf(arr).sum())
        print(f"\nMissing (NaN) feature values: {n_missing}   Infinite values: {n_inf}")
        print("Mean motion at sample time: "
              f"face {np.mean([r['face_speed'] for r in rows]):.3f}, "
              f"head {np.mean([r['head_speed'] for r in rows]):.2f} deg/s, "
              f"eye {np.mean([r['eye_speed'] for r in rows]):.3f}")
    print("=========================================================")
    print("NOTE: this summary does not prove the data is good for training.")
    print("Run the Phase 4 verification on the saved CSV next.")


# Drawing helpers

def _text(img, msg, y, scale, color=(255, 255, 255), thick=2, center_x=None):
    import cv2
    (tw, th), _ = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    x = (img.shape[1] - tw) // 2 if center_x is None else int(center_x - tw / 2)
    cv2.putText(img, msg, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def _draw_target(img, x, y, phase, settle_frac=0.0, progress=0.0, ui=1.0):
    import cv2
    if phase == "settle":
        # Shrinking ring pulls the eyes to the centre.
        r = int((12 + 60 * (1 - settle_frac)) * ui)
        cv2.circle(img, (x, y), r, (200, 200, 200), 2, cv2.LINE_AA)
        cv2.circle(img, (x, y), int(10 * ui), (255, 255, 255), -1, cv2.LINE_AA)
    else:
        cv2.circle(img, (x, y), int(10 * ui), (0, 220, 0), -1, cv2.LINE_AA)
        cv2.ellipse(img, (x, y), (int(22 * ui), int(22 * ui)), -90, 0,
                    int(360 * progress), (0, 220, 0), 3, cv2.LINE_AA)
    cv2.circle(img, (x, y), max(2, int(3 * ui)), (0, 0, 255), -1, cv2.LINE_AA)  # fixation point


def _draw_preview(canvas, frame, result, top, max_w):
    """Mirrored webcam preview with iris markers (shown only on intro/break)."""
    import cv2
    view = frame.copy()
    for geo in result.debug.get("eyes", {}).values():
        cv2.circle(view, tuple(int(v) for v in geo["iris"]), 4, (0, 0, 255), -1)
    view = cv2.flip(view, 1)
    scale = max_w / view.shape[1]
    view = cv2.resize(view, (int(view.shape[1] * scale), int(view.shape[0] * scale)))
    h, w = view.shape[:2]
    x0 = (canvas.shape[1] - w) // 2
    if top + h <= canvas.shape[0]:
        canvas[top:top + h, x0:x0 + w] = view


# Main calibration session

def run_calibration(cfg: Settings) -> int:
    import cv2

    dpi_mode = screen_utils.enable_dpi_awareness()   # BEFORE any window exists
    screen_w, screen_h = screen_utils.get_screen_size()
    dpi_scale = screen_utils.get_dpi_scale()
    print(f"Screen: {screen_w}x{screen_h} physical px (DPI mode: {dpi_mode}, "
          f"scale {dpi_scale:.2f})")

    seed = cfg.seed if cfg.seed is not None else int(time.time())
    rng = random.Random(seed)
    targets = {t["target_id"]: t for t in make_targets(screen_w, screen_h)}
    schedule = make_schedule(len(targets), cfg.rounds, rng)
    print(f"Random seed: {seed}  |  {cfg.rounds} rounds x 9 targets = {len(schedule)} visits")

    out_path = Path(cfg.output)
    if not out_path.is_absolute():
        out_path = ef.PROJECT_DIR / out_path
    partial_path = out_path.with_name(out_path.stem + "_partial" + out_path.suffix)

    rows: list[dict] = []
    rejects: Counter = Counter()
    incomplete: list[dict] = []
    aborted, abort_reason = False, ""
    window_check = None
    ui = screen_h / 1080.0                   # UI scale for text and dots

    try:
        cap = ef.open_camera(cfg.camera)
    except RuntimeError as exc:
        print("ERROR:", exc)
        return 1
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)   # reduce stale buffered frames (if supported)
    except Exception:
        pass
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Camera: {frame_w}x{frame_h}")

    t_start = time.perf_counter()
    try:
        with ef.FaceFeatureProcessor() as proc:
            cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
            cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

            motion = MotionMonitor()
            state = "intro"
            paused = False
            visit = 0                         # index into schedule
            onset = collect_start = 0.0
            last_accept = -1e9
            collected = 0
            read_failures = 0
            frame_index = 0

            def start_visit(now):
                nonlocal state, onset, collected, last_accept
                state, onset, collected, last_accept = "settle", now, 0, -1e9

            while True:
                ok, frame = cap.read()
                now = time.perf_counter()
                if not ok or frame is None:
                    read_failures += 1
                    if read_failures >= MAX_CONSECUTIVE_READ_FAILURES:
                        aborted, abort_reason = True, "webcam stopped delivering frames"
                        break
                    if cv2.waitKey(10) & 0xFF in (ord("q"), 27):
                        aborted, abort_reason = True, "user quit"
                        break
                    continue
                read_failures = 0
                frame_index += 1
                if frame.shape[1] != frame_w or frame.shape[0] != frame_h:
                    frame_h, frame_w = frame.shape[:2]

                result = proc.process(frame)               # RAW frame (not mirrored)
                speeds = motion.update(now, result, frame_w, frame_h)

                canvas = np.full((screen_h, screen_w, 3), 30, dtype=np.uint8)
                round_id, target_id = schedule[min(visit, len(schedule) - 1)]
                target = targets[target_id]

                # State machine
                if paused:
                    pass
                elif state == "settle":
                    if now - onset >= cfg.settle_s:
                        state, collect_start = "collect", now
                elif state == "collect":
                    if now - last_accept >= cfg.interval_s:
                        verdict = check_sample(result, speeds, cfg)
                        if verdict == "ok":
                            rows.append(build_row(
                                len(rows) + 1, round_id, visit + 1, target,
                                (screen_w, screen_h), (frame_w, frame_h), frame_index,
                                now - t_start, now - onset, speeds, result))
                            collected += 1
                            last_accept = now
                        else:
                            rejects[verdict] += 1
                    timed_out = now - collect_start > cfg.visit_timeout_s
                    if collected >= cfg.samples_per_visit or timed_out:
                        if collected < cfg.samples_per_visit:
                            incomplete.append({"round_id": round_id, "target_id": target_id,
                                               "collected": collected})
                        visit += 1
                        if visit >= len(schedule):
                            break                       # finished
                        if schedule[visit][0] != round_id:
                            state = "round_break"
                        else:
                            start_visit(now)
                        round_id, target_id = schedule[visit]
                        target = targets[target_id]

                # Drawing
                face_ok = result.valid
                status_col = (0, 220, 0) if face_ok else (0, 140, 255)
                status_msg = "Face OK" if face_ok else f"Not tracking: {result.reason.split(':')[0]}"

                if state in ("intro", "round_break"):
                    if state == "intro":
                        lines = ["EYE-TRACKING CALIBRATION",
                                 "Sit 50-60 cm from the screen and keep your head as still as you can.",
                                 "A dot will appear. Look at its RED CENTRE with your eyes only.",
                                 "Do not move your eyes away until the dot jumps.",
                                 "SPACE = start    P = pause    Q / ESC = abort"]
                    else:
                        lines = [f"Round {round_id - 1} of {cfg.rounds} complete",
                                 "Blink and relax. Keep roughly the same seating position.",
                                 "Press SPACE to start the next round."]
                    for i, msg in enumerate(lines):
                        _text(canvas, msg, int((90 + 50 * i) * ui), (1.1 if i == 0 else 0.8) * ui)
                    _text(canvas, status_msg, int((90 + 50 * len(lines) + 20) * ui), 0.9 * ui, status_col)
                    _draw_preview(canvas, frame, result,
                                  int((90 + 50 * len(lines) + 50) * ui), int(screen_w * 0.35))
                else:
                    settle_frac = min(1.0, (now - onset) / cfg.settle_s)
                    _draw_target(canvas, target["x_px"], target["y_px"],
                                 "settle" if state == "settle" else "collect",
                                 settle_frac, collected / cfg.samples_per_visit, ui)
                    phase_txt = "get ready..." if state == "settle" else f"collecting {collected}/{cfg.samples_per_visit}"
                    header = (f"Round {round_id}/{cfg.rounds}   Point {visit + 1}/{len(schedule)}   "
                              f"{phase_txt}   Total samples {len(rows)}")
                    _text(canvas, header, int(35 * ui), 0.6 * ui, (180, 180, 180), 1)
                    if not face_ok:
                        _text(canvas, status_msg, int(65 * ui), 0.7 * ui, status_col)
                    if paused:
                        _text(canvas, "PAUSED - press P to resume", screen_h // 2 - int(80 * ui),
                              1.0 * ui, (0, 200, 255))

                cv2.imshow(WINDOW_NAME, canvas)
                key = cv2.waitKey(1) & 0xFF

                if window_check is None:
                    try:
                        window_check = cv2.getWindowImageRect(WINDOW_NAME)
                    except Exception:
                        window_check = (-1, -1, -1, -1)

                if key in (ord("q"), 27):
                    aborted, abort_reason = True, "user quit"
                    break
                if key == ord("p") and state in ("settle", "collect"):
                    paused = not paused
                    if not paused:
                        # Restart this visit's settle phase; samples already
                        # collected for this visit are kept.
                        kept = collected
                        start_visit(now)
                        collected = kept
                if key == ord(" "):
                    if state == "intro" and face_ok:
                        motion.reset()
                        start_visit(now)
                    elif state == "round_break":
                        motion.reset()
                        start_visit(now)
                # Detect the window being closed with the mouse.
                try:
                    if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                        aborted, abort_reason = True, "window closed"
                        break
                except cv2.error:
                    aborted, abort_reason = True, "window closed"
                    break
    except Exception as exc:                       # keep the data collected so far
        aborted, abort_reason = True, f"error: {exc!r}"
        import traceback
        traceback.print_exc()
    finally:
        cap.release()
        cv2.destroyAllWindows()
        cv2.waitKey(1)

    duration = time.perf_counter() - t_start

    if window_check and window_check[2] > 0 and (window_check[2], window_check[3]) != (screen_w, screen_h):
        print(f"\nWARNING: the fullscreen window was {window_check[2]}x{window_check[3]} but the "
              f"screen was detected as {screen_w}x{screen_h}. The canvas was stretched, so use the "
              "*_norm target columns (fractions of the screen) as the labels.")

    if not rows:
        print("\nNo samples were collected; nothing saved.")
        if aborted:
            print("Reason:", abort_reason)
        return 1

    final_path = partial_path if aborted else out_path
    backup = backup_if_exists(final_path)
    save_csv(rows, final_path)

    meta = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "feature_set_version": ef.FEATURE_SET_VERSION,
        "feature_columns": ef.ALL_FEATURE_NAMES,
        "feature_groups": ef.FEATURE_GROUPS,
        "screen_w": screen_w, "screen_h": screen_h,
        "dpi_mode": dpi_mode, "dpi_scale": dpi_scale,
        "window_rect": list(window_check) if window_check else None,
        "frame_w": frame_w, "frame_h": frame_h,
        "seed": seed, "schedule": schedule,
        "settings": asdict(cfg),
        "rejected_counts": dict(rejects),
        "incomplete_visits": incomplete,
        "aborted": aborted, "abort_reason": abort_reason,
        "n_samples": len(rows), "duration_s": round(duration, 1),
    }
    meta_path = final_path.with_name(final_path.stem + "_meta.json")
    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)

    print_summary(rows, rejects, incomplete, schedule, cfg, duration)
    if aborted:
        print(f"\nSession ABORTED ({abort_reason}). Partial data saved to: {final_path}")
    else:
        print(f"\nSaved {len(rows)} samples to: {final_path}")
    if backup:
        print(f"(Previous file was kept as: {backup.name})")
    print(f"Session metadata: {meta_path.name}")
    return 0 if not aborted else 2


# Offline self-test (no webcam / no window)

def selftest() -> bool:
    import tempfile
    from types import SimpleNamespace
    fails = 0

    def check(name, cond, detail=""):
        nonlocal fails
        print(("PASS  " if cond else "FAIL  ") + name + (f"   {detail}" if detail else ""))
        fails += 0 if cond else 1

    # Targets
    t = make_targets(1920, 1080)
    check("9 targets with ids 1..9", [x["target_id"] for x in t] == list(range(1, 10)))
    check("target 1 top-left, 9 bottom-right, 5 centre",
          t[0]["x_px"] < t[2]["x_px"] and t[0]["y_px"] < t[6]["y_px"]
          and (t[4]["x_norm"], t[4]["y_norm"]) == (0.5, 0.5))
    check("pixel label = fraction x (size-1)",
          all(x["x_px"] == round(x["x_norm"] * 1919) and x["y_px"] == round(x["y_norm"] * 1079) for x in t),
          f"target 9 at {t[8]['x_px']},{t[8]['y_px']}")

    # Schedule
    sched = make_schedule(9, 3, random.Random(1))
    rounds_ok = all(sorted(tid for r, tid in sched if r == k) == list(range(1, 10)) for k in (1, 2, 3))
    check("each round visits all 9 targets exactly once", rounds_ok and len(sched) == 27)
    check("no target repeated back-to-back", all(a[1] != b[1] for a, b in zip(sched, sched[1:])))
    check("order differs between rounds",
          [t for r, t in sched if r == 1] != [t for r, t in sched if r == 2])
    check("same seed -> same schedule", sched == make_schedule(9, 3, random.Random(1)))
    no_repeat = all(
        all(a[1] != b[1] for a, b in zip(s, s[1:]))
        for s in (make_schedule(9, 5, random.Random(k)) for k in range(500)))
    check("no back-to-back repeat over 500 random seeds", no_repeat)

    # Motion monitor
    def fake(fx=0.5, fy=0.5, yaw=0.0, h=0.5):
        f = {n: 0.0 for n in ef.ALL_FEATURE_NAMES}
        f.update(face_x=fx, face_y=fy, face_scale=0.1, head_yaw=yaw, head_pitch=0.0,
                 r_h_ratio=h, l_h_ratio=h, r_v_axis=0.0, l_v_axis=0.0)
        return ef.FeatureResult(True, "ok", f)

    cfg = Settings()
    mm = MotionMonitor()
    out = [mm.update(i / 30, fake(), 1280, 720) for i in range(20)]
    check("warm-up returns None at first", out[0] is None)
    check("static head -> all speeds ~0", out[-1] is not None and max(out[-1].values()) < 1e-9)
    check("static head -> sample accepted", check_sample(fake(), out[-1], cfg) == "ok")

    mm = MotionMonitor()
    for i in range(20):  # head turning at 60 deg/s
        s = mm.update(i / 30, fake(yaw=2.0 * i), 1280, 720)
    check("turning head (60 deg/s) -> head_moving", check_sample(fake(), s, cfg) == "head_moving",
          f"head_speed={s['head_speed']:.1f}")
    mm = MotionMonitor()
    for i in range(20):  # face sliding 0.1 inter-eye distances per frame = 3/s
        s = mm.update(i / 30, fake(fx=0.5 + 0.01 * i), 1280, 720)
    check("sliding face -> head_moving", check_sample(fake(), s, cfg) == "head_moving",
          f"face_speed={s['face_speed']:.2f}")
    mm = MotionMonitor()
    for i in range(20):  # saccade-like eye change (1.2 units/s, twice the limit)
        s = mm.update(i / 30, fake(h=0.5 + 0.04 * i), 1280, 720)
    check("moving eyes -> eye_moving", check_sample(fake(), s, cfg) == "eye_moving",
          f"eye_speed={s['eye_speed']:.2f}")
    mm = MotionMonitor()
    for i in range(20):
        mm.update(i / 30, fake(), 1280, 720)
    check("gap > 0.3 s resets history -> warm-up again",
          mm.update(20 / 30 + 1.0, fake(), 1280, 720) is None)
    check("invalid frame -> its own rejection reason",
          check_sample(ef.FeatureResult(False, "blink"), None, cfg) == "blink"
          and check_sample(ef.FeatureResult(False, "non_finite:head_yaw"), None, cfg) == "non_finite")

    # Real feature result -> row -> CSV round trip
    import test_eye_features as tef
    shapes = [SimpleNamespace(category_name=n, score=0.2) for n in ef.GAZE_BLENDSHAPES]
    res = ef.extract_features(tef._make_landmarks(1280, 720, iris_offset=(3, 1)), 1280, 720,
                              transform_matrix=np.eye(4), blendshapes=shapes)
    speeds = {"face_speed": 0.01, "head_speed": 0.5, "eye_speed": 0.02}
    rows = [build_row(i + 1, 1, 1, t[i % 9], (1920, 1080), (1280, 720), i, i * 0.15, 1.3,
                      speeds, res) for i in range(18)]
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "calibration_data_v2.csv"
        save_csv(rows, p)
        import pandas as pd
        df = pd.read_csv(p)
        check("CSV columns = meta + ALL_FEATURE_NAMES (in order)", list(df.columns) == CSV_COLUMNS,
              f"{len(df.columns)} columns")
        check("CSV has no missing values", int(df.isna().sum().sum()) == 0)
        check("features survive CSV round trip",
              np.allclose(df[ef.ALL_FEATURE_NAMES].iloc[0].to_numpy(),
                          res.vector(ef.ALL_FEATURE_NAMES)))
        check("labels consistent: px = norm x (screen-1)",
              np.allclose(df.target_x_px, (df.target_x_norm * (df.screen_w - 1)).round())
              and np.allclose(df.target_y_px, (df.target_y_norm * (df.screen_h - 1)).round()))
        backup = backup_if_exists(p)
        check("existing output is backed up, not overwritten",
              backup is not None and backup.exists() and not p.exists())

    print(f"\n{'ALL TESTS PASSED' if fails == 0 else f'{fails} TEST(S) FAILED'}")
    return fails == 0


def parse_args() -> tuple[Settings, bool]:
    d = Settings()
    p = argparse.ArgumentParser(description="Nine-point calibration v2 "
                                "(writes calibration_data_v2.csv)")
    p.add_argument("--rounds", type=int, default=d.rounds)
    p.add_argument("--samples-per-visit", type=int, default=d.samples_per_visit)
    p.add_argument("--settle", type=float, default=d.settle_s, help="settle time in s")
    p.add_argument("--interval", type=float, default=d.interval_s, help="min s between samples")
    p.add_argument("--timeout", type=float, default=d.visit_timeout_s, help="max collect s per visit")
    p.add_argument("--max-face-speed", type=float, default=d.max_face_speed)
    p.add_argument("--max-head-speed", type=float, default=d.max_head_speed)
    p.add_argument("--max-eye-speed", type=float, default=d.max_eye_speed)
    p.add_argument("--camera", type=int, default=d.camera)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--output", default=d.output)
    p.add_argument("--selftest", action="store_true", help="offline checks, no webcam")
    a = p.parse_args()
    cfg = Settings(a.rounds, a.samples_per_visit, a.settle, a.interval, a.timeout,
                   a.max_face_speed, a.max_head_speed, a.max_eye_speed,
                   a.camera, a.seed, a.output)
    return cfg, a.selftest


if __name__ == "__main__":
    cfg, do_selftest = parse_args()
    if do_selftest:
        sys.exit(0 if selftest() else 1)
    if cfg.rounds < 1 or cfg.samples_per_visit < 1:
        sys.exit("rounds and samples-per-visit must be >= 1")
    sys.exit(run_calibration(cfg))
