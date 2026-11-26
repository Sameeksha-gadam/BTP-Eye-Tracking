"""
realtime_gaze_tracking.py
=========================

Phase 6: real-time gaze estimation with the trained Phase 5 model
(phase5_results/gaze_model_v2.pkl: B_eye features + degree-2 polynomial Ridge).

MODES
  python realtime_gaze_tracking.py
      TRACK mode. A transparent, click-through, always-on-top overlay shows
      the gaze point over your normal desktop. A small control panel shows
      status, X/Y, FPS and latency.
      Keys (control panel must have keyboard focus; click on it):
        S = smoothing on/off   R = raw-prediction marker on/off
        + / - = smoothing alpha up/down   Q or ESC = quit
      The program never moves or clicks the mouse.

  python realtime_gaze_tracking.py --display opencv
      TRACK mode in a fullscreen OpenCV window instead of the overlay
      (fallback if the overlay does not work on a machine).

  python realtime_gaze_tracking.py --mode evaluate
      EVALUATION mode with ground truth. Shows known target dots (the 9
      calibration positions + 4 NEW in-between positions), records
      predictions while you look at them, and computes the real error.
      The gaze marker is hidden during evaluation so it cannot steer your eyes.

  python realtime_gaze_tracking.py --selftest-webcam 10
      Headless check: runs camera + MediaPipe + model for 10 s without any
      window, logs everything and prints FPS / latency / status counts.

  python realtime_gaze_tracking.py --analyze phase6_results/evaluate_.../tracking_log.csv
      Recompute the evaluation report from an existing log.

Every session writes to its own folder phase6_results/<mode>_<timestamp>/.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np

import eye_features as ef
import screen_utils
from gaze_runtime import (DEFAULT_MODEL_PATH, RESULTS_DIR, STATUS_TRACKING, EMASmoother,
                          FpsMeter, GazeLogger, GazePredictor, GazeSample, GazeTracker,
                          ModelLoadError, summarise_log)

MAX_READ_FAILURES = 30          # consecutive failed reads before trying to reopen the camera

# Marker colours (no pure magenta: that is the overlay's transparent key)
COL_SMOOTH = "#2a78d6"
COL_RAW = "#eb6834"
COL_STALE = "#8a8984"
STATUS_COLOURS = {STATUS_TRACKING: "#1a7f37", "blink": "#b26a00", "camera_error": "#c62828",
                  "model_error": "#c62828"}

# Evaluation targets: 9 calibrated positions + 4 positions never used in calibration
EVAL_TARGET_FRACTIONS = (
    [(fx, fy, "calibrated") for fy in (0.1, 0.5, 0.9) for fx in (0.1, 0.5, 0.9)]
    + [(0.3, 0.3, "novel"), (0.7, 0.3, "novel"), (0.3, 0.7, "novel"), (0.7, 0.7, "novel")]
)


def make_eval_targets(screen_w: int, screen_h: int) -> list[dict]:
    """Same pixel convention as calibration_v2.make_targets."""
    return [{"target_id": i, "x_norm": fx, "y_norm": fy, "type": kind,
             "x_px": int(round(fx * (screen_w - 1))), "y_px": int(round(fy * (screen_h - 1)))}
            for i, (fx, fy, kind) in enumerate(EVAL_TARGET_FRACTIONS, start=1)]


def new_session_dir(mode: str) -> Path:
    d = RESULTS_DIR / f"{mode}_{datetime.now():%Y%m%d_%H%M%S}"
    d.mkdir(parents=True, exist_ok=False)
    return d


def finish_session(session_dir: Path, info: dict):
    """Summarise the session log, save summary.json and print it."""
    import pandas as pd
    log = session_dir / "tracking_log.csv"
    summary = dict(info)
    if log.exists() and log.stat().st_size > 0:
        df = pd.read_csv(log)
        if len(df):
            summary.update(summarise_log(df))
    (session_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n===== SESSION SUMMARY =====")
    for k, v in summary.items():
        print(f"{k:>28}: {v:.2f}" if isinstance(v, float) else f"{k:>28}: {v}")
    print(f"Saved in: {session_dir}")
    return summary


# Camera worker thread: capture -> features -> prediction -> log

class CameraWorker(threading.Thread):
    """Runs the full per-frame pipeline in a background thread and publishes
    the latest GazeSample. The GUI thread only reads `latest`."""

    def __init__(self, tracker: GazeTracker, camera_index: int = 0, logger: GazeLogger | None = None):
        super().__init__(daemon=True)
        self.tracker, self.camera_index, self.logger = tracker, camera_index, logger
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._latest: GazeSample | None = None
        self.fps = 0.0
        self.frames = 0
        self.error: str | None = None
        self.camera_size = (0, 0)
        # Latest raw BGR camera frame, for the control-panel preview only (display, never processed).
        # The worker only replaces the reference (it never writes into a published array), so
        # publishing costs no copy on the tracking thread; latest_frame() hands out a copy.
        self._frame = None
        self._frame_id = 0
        self._frame_t: float | None = None

    @property
    def latest(self):
        with self._lock:
            return self._latest, self.fps

    def latest_frame(self, known_id: int | None = None):
        """Thread-safe: (copy of the latest raw BGR frame or None, frame id, age in s or None).
        If `known_id` equals the current id the frame is not copied again (returns None)."""
        with self._lock:
            frame, fid, ft = self._frame, self._frame_id, self._frame_t
        age = None if ft is None else time.perf_counter() - ft
        if frame is None or fid == known_id:
            return None, fid, age
        return frame.copy(), fid, age

    def _publish_frame(self, frame, t):
        with self._lock:
            self._frame, self._frame_id, self._frame_t = frame, self._frame_id + 1, t

    def stop(self):
        self._stop_event.set()

    def _publish(self, sample, fps):
        with self._lock:
            self._latest, self.fps = sample, fps

    def run(self):
        import cv2
        meter = FpsMeter()
        try:
            cap = ef.open_camera(self.camera_index)
        except RuntimeError as exc:
            self.error = str(exc)
            self._publish(self.tracker.step(ef.FeatureResult(False, "camera_error"), time.perf_counter()), 0.0)
            return
        self.camera_size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        failures = 0
        try:
            with ef.FaceFeatureProcessor(blink_threshold=self.tracker.predictor.blink_threshold) as proc:
                while not self._stop_event.is_set():
                    ok, frame = cap.read()
                    t = time.perf_counter()
                    if not ok or frame is None:
                        failures += 1
                        sample = self.tracker.step(ef.FeatureResult(False, "camera_error"), t)
                        self._publish(sample, 0.0)
                        if failures >= MAX_READ_FAILURES:
                            # Webcam disconnected? Try to reopen it every second.
                            cap.release()
                            time.sleep(1.0)
                            try:
                                cap = ef.open_camera(self.camera_index)
                                failures = 0
                            except RuntimeError as exc:
                                self.error = f"camera lost: {exc}"
                        else:
                            time.sleep(0.02)
                        continue
                    failures, self.error = 0, None
                    self.frames += 1
                    self._publish_frame(frame, t)              # preview only (reference, no copy)
                    result = proc.process(frame)               # raw (not mirrored) frame
                    sample = self.tracker.step(result, t)
                    sample.latency_ms = (time.perf_counter() - t) * 1000.0
                    fps = meter.tick(t)
                    if self.logger:
                        self.logger.write(sample, self.frames, fps)
                    self._publish(sample, fps)
        except Exception as exc:                               # never die silently
            self.error = f"worker crashed: {exc!r}"
            import traceback
            traceback.print_exc()
        finally:
            cap.release()


# TRACK mode, overlay display (tkinter + Win32 click-through)

def make_click_through(tk_window) -> bool:
    """Let mouse clicks pass through the overlay and keep it out of the
    taskbar/focus (Windows only). Returns True if the style was applied."""
    if not sys.platform.startswith("win"):
        return False
    import ctypes
    user32 = ctypes.windll.user32
    hwnd = user32.GetParent(tk_window.winfo_id())
    GWL_EXSTYLE = -20
    WS_EX_LAYERED, WS_EX_TRANSPARENT = 0x00080000, 0x00000020
    WS_EX_TOOLWINDOW, WS_EX_NOACTIVATE = 0x00000080, 0x08000000
    style = user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
    user32.SetWindowLongW(hwnd, GWL_EXSTYLE,
                          style | WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE)
    new = user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
    return bool(new & WS_EX_TRANSPARENT)


class GazeOverlay:
    """Fullscreen transparent always-on-top canvas with the gaze markers."""
    KEY = "#ff00ff"   # this exact colour becomes fully transparent

    def __init__(self, root, screen_w, screen_h):
        import tkinter as tk
        self.top = tk.Toplevel(root)
        self.top.overrideredirect(True)
        self.top.geometry(f"{screen_w}x{screen_h}+0+0")
        self.top.configure(bg=self.KEY)
        self.top.attributes("-topmost", True)
        self.top.attributes("-transparentcolor", self.KEY)
        self.canvas = tk.Canvas(self.top, width=screen_w, height=screen_h, bg=self.KEY,
                                highlightthickness=0, bd=0)
        self.canvas.pack()
        c = self.canvas
        self.ring = c.create_oval(0, 0, 0, 0, outline="black", width=3, state="hidden")
        self.dot = c.create_oval(0, 0, 0, 0, fill=COL_SMOOTH, outline="white", width=3, state="hidden")
        self.raw = c.create_oval(0, 0, 0, 0, fill=COL_RAW, outline="black", width=1, state="hidden")
        self.top.update_idletasks()
        self.click_through = make_click_through(self.top)

    @staticmethod
    def _place(c, item, x, y, r):
        c.coords(item, x - r, y - r, x + r, y + r)
        c.itemconfigure(item, state="normal")

    def update(self, s: GazeSample | None, show_raw: bool):
        c = self.canvas
        if s is None or math.isnan(s.display_x_px):
            for it in (self.ring, self.dot, self.raw):
                c.itemconfigure(it, state="hidden")
            return
        x, y = s.display_x_px, s.display_y_px
        self._place(c, self.ring, x, y, 17)
        self._place(c, self.dot, x, y, 13)
        c.itemconfigure(self.dot, fill=COL_STALE if s.stale else COL_SMOOTH)
        if show_raw and s.valid and s.smoothing_enabled and not math.isnan(s.raw_x_px):
            # raw marker clamped to the screen so it stays visible
            rx = min(max(s.raw_x_px, 0), c.winfo_width() - 1)
            ry = min(max(s.raw_y_px, 0), c.winfo_height() - 1)
            self._place(c, self.raw, rx, ry, 5)
        else:
            c.itemconfigure(self.raw, state="hidden")


# Display-only helpers for the control panel. They only READ the existing displayed gaze point
# (GazeSample.display_x_px / display_y_px, i.e. the same point the overlay draws); they do not
# predict, smooth or log anything and do not change the tracker.

DIR_CENTER, DIR_LEFT, DIR_RIGHT, DIR_UP, DIR_DOWN = "CENTER", "LEFT", "RIGHT", "UP", "DOWN"
DIR_ARROWS = {DIR_CENTER: "●", DIR_LEFT: "←", DIR_RIGHT: "→", DIR_UP: "↑", DIR_DOWN: "↓"}


class GazeDirection:
    """LEFT / RIGHT / UP / DOWN / CENTER of the displayed gaze point relative to the screen centre.

    Offsets are normalised: dx = -1 at the left edge, +1 at the right edge (dy likewise, -1 = top).
      * CENTER zone: |dx| and |dy| below `centre_frac` (0.30 = the middle 30 % of each half-axis,
        i.e. +-288 x +-162 px on 1920x1080, wider than the ~100-150 px typical tracking error);
      * outside it, the dominant axis decides (LEFT/RIGHT vs UP/DOWN);
      * hysteresis: leaving CENTER needs centre_frac + hysteresis, re-entering needs
        centre_frac - hysteresis; switching between the horizontal and vertical pair needs the
        other axis to be `axis_ratio` times larger;
      * dwell: a new direction is shown only after it has persisted for `dwell_s` seconds.
    Invalid frames show no direction; a short gap (blink) keeps the state, a gap longer than
    `reset_s` forgets it so a stale direction is never resumed."""

    def __init__(self, screen_w: int, screen_h: int, centre_frac: float = 0.30, hysteresis: float = 0.06,
                 axis_ratio: float = 1.25, dwell_s: float = 0.20, reset_s: float = 0.5):
        self.cx, self.cy = (screen_w - 1) / 2.0, (screen_h - 1) / 2.0
        self.centre_frac, self.hysteresis, self.axis_ratio = centre_frac, hysteresis, axis_ratio
        self.dwell_s, self.reset_s = dwell_s, reset_s
        self.reset()

    def reset(self):
        self.current: str | None = None
        self.pending: str | None = None
        self.pending_since = 0.0
        self.last_valid_t: float | None = None

    def offsets(self, x: float, y: float) -> tuple[float, float]:
        dx = (x - self.cx) / self.cx if self.cx > 0 else 0.0
        dy = (y - self.cy) / self.cy if self.cy > 0 else 0.0
        return min(1.0, max(-1.0, dx)), min(1.0, max(-1.0, dy))

    def zone(self, dx: float, dy: float) -> str:
        cur = self.current
        t = self.centre_frac
        if cur == DIR_CENTER:
            t += self.hysteresis
        elif cur is not None:
            t -= self.hysteresis
        ax, ay = abs(dx), abs(dy)
        if ax < t and ay < t:
            return DIR_CENTER
        if cur in (DIR_LEFT, DIR_RIGHT):
            horizontal = not ay > self.axis_ratio * ax
        elif cur in (DIR_UP, DIR_DOWN):
            horizontal = ax > self.axis_ratio * ay
        else:
            horizontal = ax >= ay
        if horizontal:
            return DIR_LEFT if dx < 0 else DIR_RIGHT
        return DIR_UP if dy < 0 else DIR_DOWN

    def update(self, x: float, y: float, t: float) -> str | None:
        """Valid gaze point at time t -> displayed direction (None while still settling)."""
        if x is None or y is None or math.isnan(x) or math.isnan(y):
            return self.invalid(t)
        if self.last_valid_t is not None and t - self.last_valid_t > self.reset_s:
            self.reset()
        self.last_valid_t = t
        cand = self.zone(*self.offsets(x, y))
        if cand == self.current:
            self.pending = None
        elif cand != self.pending:
            self.pending, self.pending_since = cand, t
        elif t - self.pending_since >= self.dwell_s:
            self.current, self.pending = cand, None
        return self.current

    def invalid(self, t: float) -> None:
        """No valid prediction at time t: nothing is displayed; long gaps forget the state."""
        if self.last_valid_t is None or t - self.last_valid_t > self.reset_s:
            self.reset()
        self.pending = None
        return None


class GazeMonitor:
    """Small proportional picture of the screen with a dot at the displayed gaze point."""
    BG, EDGE, GRID, ZONE = "#1e1e1e", "#9a9a9a", "#3a3a3a", "#5a5a5a"
    R = 7

    def __init__(self, parent, screen_w: int, screen_h: int, width: int = 320, centre_frac: float = 0.30):
        import tkinter as tk
        self.sw, self.sh = screen_w, screen_h
        self.w = width
        self.h = max(1, int(round(width * screen_h / screen_w)))
        self.canvas = c = tk.Canvas(parent, width=self.w, height=self.h, bg=self.BG,
                                    highlightthickness=1, highlightbackground=self.EDGE, bd=0)
        c.create_line(self.w / 2, 0, self.w / 2, self.h, fill=self.GRID)
        c.create_line(0, self.h / 2, self.w, self.h / 2, fill=self.GRID)
        zx, zy = centre_frac * self.w / 2, centre_frac * self.h / 2      # the CENTER zone of GazeDirection
        c.create_rectangle(self.w / 2 - zx, self.h / 2 - zy, self.w / 2 + zx, self.h / 2 + zy,
                           outline=self.ZONE, dash=(3, 3))
        self.dot = c.create_oval(0, 0, 0, 0, fill=COL_SMOOTH, outline="white", width=2, state="hidden")
        self.msg = c.create_text(self.w / 2, self.h / 2, text="", fill="#e0e0e0",
                                 font=("Consolas", 12, "bold"))
        self.state = "hidden"

    def to_canvas(self, x: float, y: float) -> tuple[float, float]:
        """Screen px -> canvas px, kept inside the drawing so the dot is always fully visible."""
        u = x * (self.w - 1) / max(1, self.sw - 1)
        v = y * (self.h - 1) / max(1, self.sh - 1)
        r = self.R + 1
        return min(max(u, r), self.w - 1 - r), min(max(v, r), self.h - 1 - r)

    def show(self, x: float, y: float, held: bool = False):
        u, v = self.to_canvas(x, y)
        c = self.canvas
        c.coords(self.dot, u - self.R, v - self.R, u + self.R, v + self.R)
        c.itemconfigure(self.dot, state="normal", fill=COL_STALE if held else COL_SMOOTH,
                        outline="#cccccc" if held else "white")
        c.itemconfigure(self.msg, text="")
        self.state = "held" if held else "valid"

    def hide(self, message: str = ""):
        self.canvas.itemconfigure(self.dot, state="hidden")
        self.canvas.itemconfigure(self.msg, text=message)
        self.state = "hidden"


class TrackingApp:
    """Control panel (normal window) + overlay; polls the worker ~60 times/s."""

    def __init__(self, worker: CameraWorker, tracker: GazeTracker, screen_w, screen_h,
                 show_raw: bool, log_path: Path | None):
        import tkinter as tk
        self.worker, self.tracker, self.show_raw = worker, tracker, show_raw
        self.root = tk.Tk()
        self.root.title("Gaze tracking - control panel")
        self.root.geometry("+30+30")
        self.root.attributes("-topmost", True)
        self.root.protocol("WM_DELETE_WINDOW", self.quit)
        font = ("Consolas", 11)
        self.status = tk.Label(self.root, font=("Consolas", 13, "bold"), anchor="w")
        self.status.pack(fill="x", padx=10, pady=(10, 2))
        self.info = tk.Label(self.root, font=font, justify="left", anchor="w")
        self.info.pack(fill="x", padx=10)
        vis = tk.Frame(self.root)                    # [ webcam preview ] [ direction / X,Y / screen monitor ]
        vis.pack(fill="x", padx=10, pady=(6, 0))
        left = tk.Frame(vis)
        left.pack(side="left", anchor="n")
        self._build_preview(tk, left)
        right = tk.Frame(vis)
        right.pack(side="left", anchor="n", padx=(14, 0))
        self._build_gaze_panel(tk, right, screen_w, screen_h)
        tk.Label(self.root, font=("Consolas", 9), fg="#52514e", justify="left", anchor="w",
                 text="Keys: S smoothing | R raw marker | +/- alpha | Q/Esc quit\n"
                      "Blue = displayed gaze, orange = raw prediction, grey = held (no new data)"
                      + (f"\nLog: {log_path}" if log_path else "")
                 ).pack(fill="x", padx=10, pady=(4, 10))
        for key in ("q", "Q", "<Escape>"):
            self.root.bind(key, lambda e: self.quit())
        self.root.bind("s", lambda e: self._toggle_smoothing())
        self.root.bind("S", lambda e: self._toggle_smoothing())
        self.root.bind("r", lambda e: self._toggle_raw())
        self.root.bind("R", lambda e: self._toggle_raw())
        for k in ("+", "=", "<KP_Add>"):
            self.root.bind(k, lambda e: self._alpha(+0.05))
        for k in ("-", "_", "<KP_Subtract>"):
            self.root.bind(k, lambda e: self._alpha(-0.05))
        self.overlay = GazeOverlay(self.root, screen_w, screen_h)
        if not self.overlay.click_through:
            print("NOTE: could not make the overlay click-through on this system.")
        self.root.after(15, self._tick)
        if self._preview_on:
            self.root.after(self.PREVIEW_MS, self._preview_tick)

    # Live webcam preview (display only; reads the CameraWorker's latest frame, never the camera)
    PREVIEW_MAX = (640, 360)      # box size; the whole frame is scaled to fit (no crop), aspect ratio kept
    PREVIEW_MS = 40               # ~25 fps refresh, independent of the 15 ms gaze tick
    PREVIEW_STALE_S = 1.0         # no new frame for this long -> "No camera frame" over the last image
    MONITOR_W = 320               # gaze-position monitor width; height follows the screen aspect

    _REASON = {"blink": "BLINK", "no_face": "NO FACE", "no_iris_landmarks": "NO IRIS",
               "camera_error": "CAMERA ERROR", "model_error": "MODEL ERROR"}

    def _build_gaze_panel(self, tk, parent, screen_w, screen_h):
        self.direction = GazeDirection(screen_w, screen_h)
        tk.Label(parent, text="GAZE DIRECTION", font=("Consolas", 10, "bold"), fg="#52514e",
                 anchor="w").pack(fill="x")
        self.dir_label = tk.Label(parent, text="STARTING...", font=("Segoe UI", 24, "bold"),
                                  fg=COL_STALE, width=14, anchor="w")
        self.dir_label.pack(fill="x")
        self.xy_label = tk.Label(parent, text="X    -  px   Y    -  px", font=("Consolas", 14, "bold"),
                                 anchor="w")
        self.xy_label.pack(fill="x", pady=(0, 6))
        self.monitor = GazeMonitor(parent, screen_w, screen_h, width=self.MONITOR_W,
                                   centre_frac=self.direction.centre_frac)
        self.monitor.canvas.pack(anchor="w")
        self.monitor.hide("STARTING")
        tk.Label(parent, font=("Consolas", 9), fg="#52514e", justify="left", anchor="w",
                 text=f"Screen {screen_w}x{screen_h} (scaled). Dashed box = CENTER zone.\n"
                      "Blue = displayed gaze, grey = held (no new data)").pack(fill="x")

    def _set_label(self, widget, text, fg):
        if widget.cget("text") != text or widget.cget("fg") != fg:   # touch Tk only on change
            widget.configure(text=text, fg=fg)

    def _update_gaze_panel(self, s):
        """Direction + X/Y + monitor from the SAME displayed point the overlay shows."""
        if s is None:
            self._set_label(self.dir_label, "STARTING...", COL_STALE)
            self.monitor.hide("STARTING")
            return
        x, y = s.display_x_px, s.display_y_px
        have_xy = not (math.isnan(x) or math.isnan(y))
        if s.valid and have_xy:
            d = self.direction.update(x, y, s.t)
            if d is None:
                self._set_label(self.dir_label, "DETECTING...", COL_STALE)
            else:
                self._set_label(self.dir_label, f"{DIR_ARROWS[d]} {d}", COL_SMOOTH)
            self._set_label(self.xy_label, f"X {x:5.0f} px   Y {y:5.0f} px", "#000000")
            self.monitor.show(x, y)
            return
        self.direction.invalid(s.t)                      # never show a direction without valid gaze
        reason = self._REASON.get(s.status, s.status.upper())
        self._set_label(self.dir_label, f"NO GAZE ({reason})", COL_STALE)
        if have_xy:                                      # held point (short blink): grey, marked held
            self._set_label(self.xy_label, f"X {x:5.0f} px   Y {y:5.0f} px (held)", COL_STALE)
            self.monitor.show(x, y, held=True)
        else:
            self._set_label(self.xy_label, "X    -  px   Y    -  px", COL_STALE)
            self.monitor.hide(reason)

    def show_paused(self):
        """Paused: no direction, no dot (called by the pausable control panel)."""
        self.direction.reset()
        self._set_label(self.dir_label, "PAUSED", COL_STALE)
        self._set_label(self.xy_label, "X    -  px   Y    -  px", COL_STALE)
        self.monitor.hide("PAUSED")

    def _build_preview(self, tk, parent=None):
        parent = self.root if parent is None else parent
        self._preview_id = None
        self._photo = None        # the ONE PhotoImage, reused (paste) so no image piles up
        self._preview_err = False
        try:
            from PIL import Image, ImageTk
            self._pil = (Image, ImageTk)
            self._preview_on = True
        except ImportError:
            self._pil = None
            self._preview_on = False
            print("NOTE: Pillow not installed - webcam preview disabled (pip install pillow).")
        w, h = self.PREVIEW_MAX
        box = tk.Frame(parent, width=w, height=h, bg="#202020")
        box.pack_propagate(False)                    # fixed size: layout does not jump
        box.pack(anchor="w")
        self.preview = tk.Label(box, bg="#202020", fg="#e0e0e0", font=("Consolas", 14, "bold"),
                                compound="center",
                                text="Starting camera..." if self._preview_on else "Preview off (no Pillow)")
        self.preview.pack(fill="both", expand=True)
        tk.Label(parent, font=("Consolas", 9), fg="#52514e", anchor="w",
                 text="Webcam preview (mirrored, display only)").pack(fill="x")

    def _preview_tick(self):
        if not self._preview_on:
            return
        try:
            self._update_preview()
        except Exception as exc:                     # the preview must never stop tracking or the GUI
            if not self._preview_err:
                print(f"NOTE: webcam preview error ({exc!r}); tracking continues.")
                self._preview_err = True
        self.root.after(self.PREVIEW_MS, self._preview_tick)

    def _update_preview(self):
        get = getattr(self.worker, "latest_frame", None)
        if get is None:                              # e.g. a worker without frames (tests)
            return
        frame, fid, age = get(self._preview_id)
        if frame is None:                            # no new frame since the last refresh
            if age is None or age > self.PREVIEW_STALE_S:
                msg = "Waiting for camera..." if age is None else "No camera frame"
                if self.preview.cget("text") != msg:
                    self.preview.configure(text=msg)
            return
        import cv2
        Image, ImageTk = self._pil
        self._preview_id = fid
        fh, fw = frame.shape[:2]
        scale = min(self.PREVIEW_MAX[0] / fw, self.PREVIEW_MAX[1] / fh)
        size = (max(1, int(round(fw * scale))), max(1, int(round(fh * scale))))
        small = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        small = cv2.cvtColor(cv2.flip(small, 1), cv2.COLOR_BGR2RGB)   # mirror for display, BGR -> RGB
        img = Image.fromarray(small)
        if self._photo is None or (self._photo.width(), self._photo.height()) != size:
            self._photo = ImageTk.PhotoImage(img)    # created once (again only if the size changes)
            self.preview.configure(image=self._photo)
            self.preview.image = self._photo         # keep a reference so Tk does not drop it
        else:
            self._photo.paste(img)                   # update in place: no new image objects
        if self.preview.cget("text"):
            self.preview.configure(text="")

    def _toggle_smoothing(self):
        self.tracker.smoother.enabled = not self.tracker.smoother.enabled

    def _toggle_raw(self):
        self.show_raw = not self.show_raw

    def _alpha(self, d):
        a = round(min(1.0, max(0.05, self.tracker.smoother.alpha + d)), 2)
        self.tracker.smoother.set_alpha(a)

    def _tick(self):
        s, fps = self.worker.latest
        self.overlay.update(s, self.show_raw)
        self._update_gaze_panel(s)
        sm = self.tracker.smoother
        if s is None:
            self.status.config(text="Starting camera...", fg="#52514e")
        else:
            label = {"tracking": "TRACKING", "blink": "BLINK - holding last point",
                     "no_face": "NO FACE", "no_iris_landmarks": "IRIS LANDMARKS MISSING",
                     "camera_error": "CAMERA ERROR"}.get(s.status, s.status.upper())
            if s.status != STATUS_TRACKING and s.stale:
                label += " (held)"
            if s.valid and s.out_of_range:
                label += " - OUTSIDE CALIBRATED RANGE"
            self.status.config(text=label, fg=STATUS_COLOURS.get(s.status, "#b26a00"))
            fmt = lambda v: "   -  " if math.isnan(v) else f"{v:6.0f}"
            self.info.config(text=(
                f"Displayed X,Y : {fmt(s.display_x_px)} , {fmt(s.display_y_px)} px"
                f"{'  (clamped)' if s.clamped else ''}\n"
                f"Raw X,Y       : {fmt(s.raw_x_px)} , {fmt(s.raw_y_px)} px\n"
                f"FPS {fps:5.1f} | latency {s.latency_ms:5.1f} ms | model {s.model_ms:4.2f} ms\n"
                f"Smoothing {'ON ' if sm.enabled else 'OFF'} alpha={sm.alpha:.2f} | "
                f"raw marker {'ON' if self.show_raw else 'OFF'}"
                + (f"\nExtrapolating: {s.out_of_range}" if s.valid and s.out_of_range else "")
                + (f"\n{self.worker.error}" if self.worker.error else "")))
        if not self.worker.is_alive() and self.worker.error:
            self.status.config(text="STOPPED: " + self.worker.error[:60], fg="#c62828")
        self.root.after(15, self._tick)

    def quit(self):
        self._preview_on = False
        self.worker.stop()
        self.worker.join(timeout=3)
        self.root.destroy()

    def run(self):
        self.root.mainloop()


# TRACK mode, OpenCV fullscreen fallback (single thread)

def run_track_opencv(tracker: GazeTracker, args, screen_w, screen_h, logger):
    import cv2
    win = "Gaze tracking (Q quit, S smoothing, R raw, +/- alpha)"
    cap = ef.open_camera(args.camera)
    meter, frames, failures, show_raw, fps = FpsMeter(), 0, 0, args.show_raw, 0.0
    ui = screen_h / 1080
    t_stop = time.perf_counter() + args.duration if args.duration else math.inf
    try:
        with ef.FaceFeatureProcessor(blink_threshold=tracker.predictor.blink_threshold) as proc:
            cv2.namedWindow(win, cv2.WINDOW_NORMAL)
            cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
            while time.perf_counter() < t_stop:
                ok, frame = cap.read()
                t = time.perf_counter()
                if not ok or frame is None:
                    failures += 1
                    if failures > MAX_READ_FAILURES:
                        print("Webcam stopped delivering frames.")
                        break
                    s = tracker.step(ef.FeatureResult(False, "camera_error"), t)
                else:
                    failures = 0
                    frames += 1
                    s = tracker.step(proc.process(frame), t)
                    s.latency_ms = (time.perf_counter() - t) * 1000
                    fps = meter.tick(t)
                    if logger:
                        logger.write(s, frames, fps)
                canvas = np.full((screen_h, screen_w, 3), 30, np.uint8)
                # (OpenCV colours are BGR)
                if not math.isnan(s.display_x_px):
                    p = (int(s.display_x_px), int(s.display_y_px))
                    cv2.circle(canvas, p, int(17 * ui), (0, 0, 0), 3)
                    cv2.circle(canvas, p, int(13 * ui), (138, 137, 132) if s.stale else (214, 120, 42), -1)
                    if show_raw and s.valid and tracker.smoother.enabled:
                        cv2.circle(canvas, (int(np.clip(s.raw_x_px, 0, screen_w - 1)),
                                            int(np.clip(s.raw_y_px, 0, screen_h - 1))), 5, (52, 104, 235), -1)
                txt = (f"{s.status.upper()}{' (held)' if s.stale else ''} | X {s.display_x_px:.0f} "
                       f"Y {s.display_y_px:.0f} | FPS {fps:.1f}"
                       f" | latency {s.latency_ms:.0f} ms | smoothing "
                       f"{'ON' if tracker.smoother.enabled else 'OFF'} a={tracker.smoother.alpha:.2f}")
                cv2.putText(canvas, txt, (20, int(30 * ui)), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * ui,
                            (200, 200, 200), 1, cv2.LINE_AA)
                cv2.imshow(win, canvas)
                k = cv2.waitKey(1) & 0xFF
                if k in (ord("q"), 27):
                    break
                if k == ord("s"):
                    tracker.smoother.enabled = not tracker.smoother.enabled
                if k == ord("r"):
                    show_raw = not show_raw
                if k in (ord("+"), ord("=")):
                    tracker.smoother.set_alpha(min(1.0, round(tracker.smoother.alpha + 0.05, 2)))
                if k in (ord("-"), ord("_")):
                    tracker.smoother.set_alpha(max(0.05, round(tracker.smoother.alpha - 0.05, 2)))
    finally:
        cap.release()
        cv2.destroyAllWindows()


# EVALUATION mode (known targets = ground truth)

def run_evaluate(tracker: GazeTracker, args, screen_w, screen_h, session_dir: Path) -> dict:
    import cv2
    from calibration_v2 import _draw_preview, _draw_target, _text, make_schedule

    targets = {t["target_id"]: t for t in make_eval_targets(screen_w, screen_h)}
    seed = args.seed if args.seed is not None else int(time.time())
    schedule = make_schedule(len(targets), args.eval_rounds, random.Random(seed))
    extra_cols = ["phase", "target_id", "target_type", "round_id", "visit_id",
                  "target_x_px", "target_y_px", "t_since_onset_s"]
    logger = GazeLogger(session_dir / "tracking_log.csv", tracker.predictor.feature_names, extra_cols)
    win = "Gaze evaluation"
    ui = screen_h / 1080
    aborted, reason = False, ""
    try:
        cap = ef.open_camera(args.camera)
    except RuntimeError as exc:
        logger.close()
        print("ERROR:", exc)
        return {"aborted": True, "abort_reason": str(exc)}
    meter, frames, failures = FpsMeter(), 0, 0
    state, visit, onset = "intro", 0, 0.0
    try:
        with ef.FaceFeatureProcessor(blink_threshold=tracker.predictor.blink_threshold) as proc:
            cv2.namedWindow(win, cv2.WINDOW_NORMAL)
            cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
            while True:
                ok, frame = cap.read()
                t = time.perf_counter()
                if not ok or frame is None:
                    failures += 1
                    if failures > MAX_READ_FAILURES:
                        aborted, reason = True, "webcam stopped delivering frames"
                        break
                    cv2.waitKey(10)
                    continue
                failures, frames = 0, frames + 1
                result = proc.process(frame)
                s = tracker.step(result, t)
                s.latency_ms = (time.perf_counter() - t) * 1000
                fps = meter.tick(t)
                round_id, tid = schedule[min(visit, len(schedule) - 1)]
                tgt = targets[tid]

                if state == "settle" and t - onset >= args.settle:
                    state = "collect"
                elif state == "collect" and t - onset >= args.settle + args.collect:
                    visit += 1
                    if visit >= len(schedule):
                        break
                    state = "break" if schedule[visit][0] != round_id else "settle"
                    onset = t
                    round_id, tid = schedule[visit]
                    tgt = targets[tid]

                if state in ("settle", "collect"):
                    logger.write(s, frames, fps, {
                        "phase": state, "target_id": tid, "target_type": tgt["type"],
                        "round_id": round_id, "visit_id": visit + 1,
                        "target_x_px": tgt["x_px"], "target_y_px": tgt["y_px"],
                        "t_since_onset_s": round(t - onset, 4)})

                canvas = np.full((screen_h, screen_w, 3), 30, np.uint8)
                ok_col = (0, 220, 0) if result.valid else (0, 140, 255)
                status = "Face OK" if result.valid else f"Not tracking: {s.status}"
                if state in ("intro", "break"):
                    lines = (["GAZE EVALUATION (ground truth)",
                              "Sit as during calibration. Keep your head still.",
                              "Look at the RED CENTRE of each dot until it jumps.",
                              "Your predicted gaze is NOT shown during the test.",
                              "SPACE = start    Q / ESC = abort"] if state == "intro" else
                             [f"Round {round_id - 1} of {args.eval_rounds} done",
                              "Blink and relax. Press SPACE to continue."])
                    for i, msg in enumerate(lines):
                        _text(canvas, msg, int((90 + 50 * i) * ui), (1.1 if i == 0 else 0.8) * ui)
                    _text(canvas, status, int((90 + 50 * len(lines) + 20) * ui), 0.9 * ui, ok_col)
                    _draw_preview(canvas, frame, result, int((90 + 50 * len(lines) + 50) * ui),
                                  int(screen_w * 0.35))
                else:
                    frac = min(1.0, (t - onset) / args.settle)
                    prog = max(0.0, (t - onset - args.settle) / args.collect)
                    _draw_target(canvas, tgt["x_px"], tgt["y_px"], state, frac, prog, ui)
                    _text(canvas, f"Round {round_id}/{args.eval_rounds}   Point {visit + 1}/{len(schedule)}",
                          int(35 * ui), 0.6 * ui, (180, 180, 180), 1)
                    if not result.valid:
                        _text(canvas, status, int(65 * ui), 0.7 * ui, ok_col)
                cv2.imshow(win, canvas)
                k = cv2.waitKey(1) & 0xFF
                if k in (ord("q"), 27):
                    aborted, reason = True, "user quit"
                    break
                if k == ord(" ") and state in ("intro", "break") and result.valid:
                    state, onset = "settle", time.perf_counter()
    finally:
        cap.release()
        cv2.destroyAllWindows()
        logger.close()
    info = {"mode": "evaluate", "seed": seed, "rounds": args.eval_rounds, "settle_s": args.settle,
            "collect_s": args.collect, "visits_completed": min(visit, len(schedule)),
            "visits_planned": len(schedule), "aborted": aborted, "abort_reason": reason}
    return info


def analyse_evaluation(log_csv: Path, screen_w: int, screen_h: int, out_dir: Path | None = None,
                       info: dict | None = None) -> dict:
    """Ground-truth error of raw and smoothed predictions during COLLECT phases."""
    import pandas as pd
    out_dir = out_dir or Path(log_csv).parent
    df = pd.read_csv(log_csv)
    c = df[df.phase == "collect"].copy()
    if c.empty:
        print("No COLLECT samples in log; nothing to analyse.")
        return {}
    v = c[c.valid.astype(bool)].copy()
    res = {"collect_frames": int(len(c)), "valid_frames": int(len(v)),
           "valid_fraction": float(len(v) / len(c)),
           "invalid_status_counts": {k: int(n) for k, n in c[~c.valid.astype(bool)].status.value_counts().items()}}

    def err(sub, kind):
        dx = sub[f"{kind}_x_px"] - sub.target_x_px
        dy = sub[f"{kind}_y_px"] - sub.target_y_px
        e = np.hypot(dx, dy)
        return {"n": int(len(sub)), "mae_x_px": float(dx.abs().mean()), "mae_y_px": float(dy.abs().mean()),
                "euclid_mean_px": float(e.mean()), "euclid_median_px": float(e.median()),
                "euclid_rmse_px": float(np.sqrt((e ** 2).mean())),
                "mae_x_norm": float(dx.abs().mean() / screen_w), "mae_y_norm": float(dy.abs().mean() / screen_h)}

    for kind in ("raw", "smooth"):
        res[kind] = {"all": err(v, kind)}
        for ttype, sub in v.groupby("target_type"):
            res[kind][ttype] = err(sub, kind)
        # jitter: RMS distance of predictions from their own visit mean
        jit = []
        for _, g in v.groupby("visit_id"):
            if len(g) > 2:
                d = np.hypot(g[f"{kind}_x_px"] - g[f"{kind}_x_px"].mean(),
                             g[f"{kind}_y_px"] - g[f"{kind}_y_px"].mean())
                jit.append(np.sqrt((d ** 2).mean()))
        res[kind]["jitter_rms_px_median_over_visits"] = float(np.median(jit)) if jit else math.nan
        # accuracy of the per-visit average gaze (bias without jitter)
        vm = v.groupby("visit_id")[[f"{kind}_x_px", f"{kind}_y_px", "target_x_px", "target_y_px"]].mean()
        res[kind]["visit_mean_error_px"] = float(np.hypot(vm[f"{kind}_x_px"] - vm.target_x_px,
                                                          vm[f"{kind}_y_px"] - vm.target_y_px).mean())

    per_t = []
    for (tid, ttype), g in v.groupby(["target_id", "target_type"]):
        per_t.append({"target_id": tid, "type": ttype, "target_x_px": g.target_x_px.iloc[0],
                      "target_y_px": g.target_y_px.iloc[0], "n_valid": len(g),
                      "raw_error_px": float(np.hypot(g.raw_x_px - g.target_x_px, g.raw_y_px - g.target_y_px).mean()),
                      "smooth_error_px": float(np.hypot(g.smooth_x_px - g.target_x_px,
                                                        g.smooth_y_px - g.target_y_px).mean()),
                      "mean_pred_x_px": g.smooth_x_px.mean(), "mean_pred_y_px": g.smooth_y_px.mean()})
    per_t = pd.DataFrame(per_t)
    per_t.to_csv(out_dir / "evaluation_per_target.csv", index=False)
    (out_dir / "evaluation_metrics.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

    # figures
    import verify_calibration_v2 as viz
    plt = viz._setup_matplotlib()
    fig, ax = plt.subplots(figsize=(10, 6.2), constrained_layout=True)
    ax.add_patch(plt.Rectangle((0, 0), screen_w, screen_h, fill=False, edgecolor=viz.INK_2))
    ax.scatter(v.raw_x_px, v.raw_y_px, s=6, color=viz.NEUTRAL, alpha=0.3, edgecolors="none",
               label="raw prediction (one frame)")
    for _, r in per_t.iterrows():
        ax.plot([r.target_x_px, r.mean_pred_x_px], [r.target_y_px, r.mean_pred_y_px],
                color=COL_SMOOTH, linewidth=1.5)
    ax.scatter(per_t.mean_pred_x_px, per_t.mean_pred_y_px, s=40, color=COL_SMOOTH, zorder=3,
               label="mean smoothed prediction")
    for ttype, marker in (("calibrated", "o"), ("novel", "s")):
        p = per_t[per_t.type == ttype]
        ax.scatter(p.target_x_px, p.target_y_px, s=110, marker=marker, facecolors="none",
                   edgecolors=viz.INK, linewidths=1.6, zorder=4, label=f"{ttype} target")
    ax.set_xlim(-150, screen_w + 150)
    ax.set_ylim(screen_h + 150, -150)
    ax.set_aspect("equal")
    ax.set_xlabel("screen x (px)")
    ax.set_ylabel("screen y (px)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=4)
    ax.set_title("Live evaluation: predictions vs known targets")
    fig.savefig(out_dir / "evaluation_predictions_on_screen.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4.2), constrained_layout=True)
    xx = np.arange(len(per_t))
    ax.bar(xx - 0.2, per_t.raw_error_px, 0.38, color=COL_RAW, label="raw")
    ax.bar(xx + 0.2, per_t.smooth_error_px, 0.38, color=COL_SMOOTH, label="smoothed")
    ax.set_xticks(xx, [f"T{t}\n{k}" for t, k in zip(per_t.target_id, per_t.type)])
    ax.set_ylabel("mean Euclidean error (px)")
    ax.set_title("Live evaluation error per target")
    ax.legend()
    ax.grid(axis="x", visible=False)
    fig.savefig(out_dir / "evaluation_error_per_target.png", dpi=130)
    plt.close(fig)

    # markdown
    L = ["# Live evaluation result", "",
         f"Log: `{Path(log_csv).name}`. Ground truth = known target positions; only frames in the "
         "COLLECT phase (after the settle time) are scored. Screen "
         f"{screen_w} x {screen_h} px.", ""]
    if info:
        L += [f"Session: {json.dumps({k: info[k] for k in info if k in ('visits_completed', 'visits_planned', 'aborted', 'abort_reason', 'seed')})}", ""]
    L += [f"- Collect frames: {res['collect_frames']}, valid: {res['valid_frames']} "
          f"({res['valid_fraction']:.1%}); invalid reasons: {res['invalid_status_counts']}", "",
          "| prediction | targets | n | mean error px | median px | RMSE px | X MAE px | Y MAE px |",
          "|---|---|---|---|---|---|---|---|"]
    for kind in ("raw", "smooth"):
        for grp in ("all", "calibrated", "novel"):
            if grp in res[kind]:
                m = res[kind][grp]
                L.append(f"| {kind} | {grp} | {m['n']} | {m['euclid_mean_px']:.1f} | {m['euclid_median_px']:.1f} | "
                         f"{m['euclid_rmse_px']:.1f} | {m['mae_x_px']:.1f} | {m['mae_y_px']:.1f} |")
    L += ["", f"- Jitter (RMS spread around each visit's mean, median over visits): raw "
              f"{res['raw']['jitter_rms_px_median_over_visits']:.1f} px, smoothed "
              f"{res['smooth']['jitter_rms_px_median_over_visits']:.1f} px.",
          f"- Error of the per-visit AVERAGE gaze (bias only): raw {res['raw']['visit_mean_error_px']:.1f} px, "
          f"smoothed {res['smooth']['visit_mean_error_px']:.1f} px.", "",
          "Per target: `evaluation_per_target.csv`; figures: `evaluation_predictions_on_screen.png`, "
          "`evaluation_error_per_target.png`."]
    (out_dir / "evaluation_report.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    return res


# Headless webcam self-test

def run_webcam_selftest(tracker: GazeTracker, args, session_dir: Path) -> dict:
    logger = GazeLogger(session_dir / "tracking_log.csv", tracker.predictor.feature_names)
    worker = CameraWorker(tracker, args.camera, logger)
    print(f"Running camera + MediaPipe + model for {args.selftest_webcam:.0f} s (no window)...")
    worker.start()
    t_end = time.perf_counter() + args.selftest_webcam
    while time.perf_counter() < t_end and worker.is_alive():
        time.sleep(0.2)
    worker.stop()
    worker.join(timeout=5)
    logger.close()
    return {"mode": "selftest_webcam", "camera_size": list(worker.camera_size),
            "worker_error": worker.error, "frames_processed": worker.frames}


# Entry point

def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=["track", "evaluate"], default="track")
    p.add_argument("--display", choices=["overlay", "opencv"], default="overlay",
                   help="track mode display (default: transparent overlay)")
    p.add_argument("--model", default=str(DEFAULT_MODEL_PATH))
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--alpha", type=float, default=0.3, help="EMA smoothing factor (0,1]; 1 = none")
    p.add_argument("--no-smooth", action="store_true", help="start with smoothing disabled")
    p.add_argument("--hold", type=float, default=0.3,
                   help="seconds to keep showing the last point (grey) after tracking is lost")
    p.add_argument("--show-raw", action="store_true", help="also show the raw prediction marker")
    p.add_argument("--no-log", action="store_true", help="track mode: do not write a CSV log")
    p.add_argument("--duration", type=float, default=None, metavar="SECONDS",
                   help="track mode: stop automatically after this many seconds")
    p.add_argument("--eval-rounds", type=int, default=2)
    p.add_argument("--settle", type=float, default=1.2, help="evaluation settle time (s)")
    p.add_argument("--collect", type=float, default=2.0, help="evaluation collect time (s)")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--selftest-webcam", type=float, default=None, metavar="SECONDS")
    p.add_argument("--analyze", default=None, metavar="LOG_CSV")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    dpi_mode = screen_utils.enable_dpi_awareness()          # before ANY window is created
    screen_w, screen_h = screen_utils.get_screen_size()

    if args.analyze:
        analyse_evaluation(Path(args.analyze), screen_w, screen_h)
        return 0

    try:
        predictor = GazePredictor(args.model)
    except ModelLoadError as exc:
        print("ERROR:", exc)
        return 1
    for w in predictor.warnings:
        print("WARNING:", w)
    print(f"Model: {predictor.bundle['model_name']} on {predictor.bundle['feature_group']} "
          f"features {predictor.feature_names}")
    print(f"Screen: {screen_w}x{screen_h} physical px (DPI mode {dpi_mode}, "
          f"scale {screen_utils.get_dpi_scale():.2f})")
    if (screen_w, screen_h) != predictor.calibration_screen:
        print(f"WARNING: model was calibrated on a {predictor.calibration_screen[0]}x"
              f"{predictor.calibration_screen[1]} screen. Fractions are mapped to the CURRENT screen; "
              "re-calibrate on this screen for meaningful accuracy.")

    smoother = EMASmoother(alpha=args.alpha, enabled=not args.no_smooth)
    tracker = GazeTracker(predictor, screen_w, screen_h, smoother, hold_s=args.hold)
    base_info = {"screen": [screen_w, screen_h], "dpi_mode": dpi_mode,
                 "model": str(Path(args.model).name), "alpha": args.alpha,
                 "smoothing_start": not args.no_smooth, "hold_s": args.hold,
                 "started": datetime.now().isoformat(timespec="seconds")}

    if args.selftest_webcam:
        d = new_session_dir("selftest_webcam")
        info = run_webcam_selftest(tracker, args, d)
        finish_session(d, {**base_info, **info})
        return 0 if info["frames_processed"] > 0 else 1

    if args.mode == "evaluate":
        d = new_session_dir("evaluate")
        info = run_evaluate(tracker, args, screen_w, screen_h, d)
        finish_session(d, {**base_info, **info})
        log = d / "tracking_log.csv"
        if log.exists():
            analyse_evaluation(log, screen_w, screen_h, d, info)
        return 0

    # track mode
    d = None if args.no_log else new_session_dir("track")
    logger = None if d is None else GazeLogger(d / "tracking_log.csv", predictor.feature_names)
    try:
        if args.display == "opencv":
            run_track_opencv(tracker, args, screen_w, screen_h, logger)
            info = {"mode": "track", "display": "opencv"}
        else:
            worker = CameraWorker(tracker, args.camera, logger)
            worker.start()
            app = TrackingApp(worker, tracker, screen_w, screen_h, args.show_raw,
                              d / "tracking_log.csv" if d else None)
            if args.duration:
                app.root.after(int(args.duration * 1000), app.quit)
            app.run()
            worker.stop()
            worker.join(timeout=3)
            info = {"mode": "track", "display": "overlay", "click_through": app.overlay.click_through,
                    "camera_size": list(worker.camera_size), "worker_error": worker.error}
    finally:
        if logger:
            logger.close()
    if d:
        finish_session(d, {**base_info, **info})
    return 0


if __name__ == "__main__":
    sys.exit(main())
