"""
calibration_posture.py
======================

P1 - POSTURE-CONSISTENT CALIBRATION (accuracy-improvement task).

The accuracy diagnosis (accuracy_improvement/accuracy_diagnosis.md) found that the
final session's calibration drifted 11.3 deg in head pitch, 9.5 deg in roll and 24 %
in face size between rounds, while the samples were still accepted because
calibration_v2 only rejects frames while the head is MOVING (speed), not when it has
slowly moved AWAY from the starting posture. The 8 eye features measure eye-in-head
rotation, so a posture change shifts them although gaze did not change.

This module is a NEW calibration procedure; calibration_v2.py is not modified. It
reuses calibration_v2's targets, random schedule, motion gate, sample rows, CSV format,
settings and drawing, and adds:

  1. BASELINE  : after SPACE, the user looks at a centre dot; 1.5 s of steady frames
                 give the baseline posture (median of yaw, pitch, roll, face x/y, scale).
                 The baseline must itself be steady, otherwise it is re-measured.
  2. MONITOR   : every frame, the posture (median of the last 5 valid frames, so one
                 noisy frame cannot reject a sample) is compared with the baseline.
  3. GATE      : a candidate sample is accepted only if the existing checks pass
                 (valid face/eyes, not moving) AND the posture is within the limits.
  4. PAUSE     : if the posture stays outside the limits for 1.0 s, the visit pauses
                 and a "return to your position" screen shows what is off (original
                 P1 screen: green bar = inside the limit, orange = outside). The visit
                 continues automatically once every bar has been GREEN for 0.5 s; it
                 restarts with its settle phase (samples kept). In a round break, SPACE
                 is accepted as soon as every bar is green.
  4b. INDICATOR: PostureIndicator decides the bar colours. A colour changes only after
                 the new state has lasted indicator_debounce_s (0.3 s), so noise around a
                 limit does not make the bars flicker. Resuming and the round-break
                 SPACE use the SAME debounced state, so a green screen always means
                 "ready" (2026-11-22). Sample acceptance does NOT use the indicator:
                 every sample is still checked against the strict limits on the current
                 (5-frame median) posture, and the pause trigger is unchanged.
  5. RETRY     : a visit that times out is repeated once at the end of its round for
                 the missing samples only.
  6. QUALITY   : quality_gate() - a strict check (completeness, finite values,
                 balance, posture drift, round-to-round consistency, within-calibration
                 leave-one-round-out error). If it fails, no model is trained.

Units of the posture deviation (all relative to the baseline):
  yaw, pitch, roll : degrees (MediaPipe facial transformation matrix)
  move             : face-centre displacement in INTER-EYE DISTANCES (distance-
                     independent; same unit as calibration_v2.MotionMonitor)
  scale_pct        : change of face_scale (inter-eye distance / image width) in %,
                     a proxy for distance to the camera (+5 % = about 5 % closer)

Target coordinates are NEVER used to accept or reject a sample.

Output (same CSV format as calibration_v2, so verification/training/runtime work
unchanged), in the session folder:
  calibration_data_session.csv, calibration_data_session_meta.json   (as calibration_v2)
  posture_samples.csv     posture deviation of every accepted sample
  posture_baseline.json   baseline posture, limits, pauses, retries
  posture_quality.json / posture_quality.md   written by quality_gate()

Run standalone:  python calibration_posture.py --output <folder>   (folder must be new)
Self-test:       python -m unittest test_calibration_posture
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from collections import Counter, deque
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

import calibration_v2 as cv2cal
import eye_features as ef
import screen_utils

WINDOW_NAME = "Calibration (posture-consistent)"
POSTURE_KEYS = ("yaw", "pitch", "roll", "move", "scale_pct")
POSTURE_LABELS = {"yaw": "head turn (yaw)", "pitch": "head tilt up/down (pitch)",
                  "roll": "head tilt sideways (roll)", "move": "face position",
                  "scale_pct": "distance to screen"}
POSTURE_UNITS = {"yaw": "deg", "pitch": "deg", "roll": "deg", "move": "eye dist.", "scale_pct": "%"}
CORE_FEATURES = ["r_h_ratio", "l_h_ratio", "r_v_axis", "l_v_axis", "r_openness", "l_openness"]
MODEL_FEATURES = ["r_h_ratio", "r_v_axis", "r_v_lid", "r_openness",
                  "l_h_ratio", "l_v_axis", "l_v_lid", "l_openness"]
HEAD_COLUMNS = ["head_yaw", "head_pitch", "head_roll", "face_x", "face_y", "face_scale"]
CAL_FILENAME = "calibration_data_session.csv"     # same name as phase7_change_b / the app


# ----------------------------------------------------------------------------- settings
@dataclass
class PostureLimits:
    """Maximum allowed deviation from the baseline posture.

    Derived from the three existing calibrations (accuracy_improvement/p1/threshold_derivation.csv),
    deviation from the first visit, 99th percentile:
                         yaw    pitch   roll   move   scale
      Change B (good)    0.5    2.1     0.9    0.08   1.2 %   LORO  89 px
      Phase 3  (fair)    5.6    4.7     4.0    0.31   9.9 %   LORO 112 px
      final    (bad)     7.4   11.9     7.3    1.38  23.8 %   LORO 264 px
    Each limit is above the good session's 99th percentile (so normal fixation
    behaviour such as turning slightly towards a corner target is accepted) and at
    most a third of the bad session's drift."""
    yaw_deg: float = 2.5
    pitch_deg: float = 3.0
    roll_deg: float = 3.0
    move_eye_dist: float = 0.25
    scale_pct: float = 5.0

    def as_dict(self) -> dict:
        return {"yaw": self.yaw_deg, "pitch": self.pitch_deg, "roll": self.roll_deg,
                "move": self.move_eye_dist, "scale_pct": self.scale_pct}


@dataclass
class PostureSettings(cv2cal.Settings):
    """calibration_v2 Settings (procedure unchanged) + posture parameters."""
    limits: PostureLimits = field(default_factory=PostureLimits)
    median_frames: int = 5          # posture = median of the last N valid frames (~0.17 s)
    pause_after_s: float = 1.0      # out of limits this long -> pause the visit
    # Resume when every bar is green, i.e. within resume_factor x each limit. 1.0 since
    # 2026-11-22: the original bars turn green at the limit itself, and an 80 % rule made
    # "all bars green but no resume" possible. Time hysteresis comes from
    # indicator_debounce_s + resume_hold_s. Sample acceptance is unaffected (strict limits).
    resume_factor: float = 1.0
    resume_hold_s: float = 0.5      # ... continuously for this long (automatic resume)
    # Display/resume debounce: a bar's colour (green / yellow / red) changes only after the
    # new zone has lasted this long; shorter excursions do not reset the resume countdown.
    # Must be shorter than pause_after_s so a bar is red before a pause starts. Sample
    # acceptance is NOT affected (strict limits on every frame).
    indicator_debounce_s: float = 0.3
    # Freshness (2026-11-23): the posture estimate is STALE when no valid frame has been
    # seen for longer than this. Stale posture is never shown as green, never allows a
    # resume / SPACE, never starts a pause, and the median window, debounce history and
    # resume hold restart when the face returns. 0.5 s = the runtime smoother's gap reset;
    # in the real evaluation logs the median blink gap is 0.16 s and ~81 % of blink gaps
    # are <= 0.5 s, so normal blinks do not reset the bars (0.25 s would reset ~26 %).
    posture_valid_timeout_s: float = 0.5
    baseline_s: float = 1.5         # baseline measurement window
    baseline_min_frames: int = 20
    # Baseline must be steady (range of the median-filtered posture in the window).
    # 1.5 deg: range of the 5-frame-median head angles within instructed 2 s fixations in
    # the earlier evaluations was p95 0.50 (Change B) / 0.75 (Change A), max 1.72; the
    # drifting final session had p90 2.53 (accuracy_improvement/p1/fixation_steadiness.csv).
    baseline_max_range_deg: float = 1.5
    baseline_max_range_move: float = 0.1
    baseline_max_range_scale_pct: float = 2.0
    retry_incomplete: bool = True
    output: str = CAL_FILENAME


@dataclass
class GateSettings:
    """Strict calibration quality gate (all must pass to train)."""
    rounds: int = 3
    min_samples_per_target_round: int = 8      # of 10 planned
    min_count_balance: float = 0.8             # min/max samples per target
    min_samples_within_limits: float = 0.95    # share of samples within the posture limits
    min_core_profile_corr: float = 0.80        # Change B 0.886, Phase 3 0.875, final 0.690
    max_core_round_offset_ratio: float = 0.50  # Change B 0.331, Phase 3 0.339, final 0.807
    max_loro_px: float = 150.0                 # Change B 89, Phase 3 112, final 264


# ----------------------------------------------------------------------------- posture maths
def posture_of(features: dict) -> dict | None:
    """The six posture values of a frame, or None if any is missing/non-finite."""
    vals = {k: features.get(k) for k in HEAD_COLUMNS}
    if any(v is None or not math.isfinite(v) for v in vals.values()) or vals["face_scale"] <= 0:
        return None
    return vals


def deviation(post: dict, base: dict, frame_w: int, frame_h: int) -> dict:
    """Deviation of `post` from `base` in the documented units."""
    s = base["face_scale"]
    dx = (post["face_x"] - base["face_x"]) / s
    dy = (post["face_y"] - base["face_y"]) * frame_h / (s * frame_w)
    return {"yaw": post["head_yaw"] - base["head_yaw"],
            "pitch": post["head_pitch"] - base["head_pitch"],
            "roll": post["head_roll"] - base["head_roll"],
            "move": float(math.hypot(dx, dy)),
            "scale_pct": 100.0 * (post["face_scale"] / s - 1.0)}


def violations(dev: dict, limits: PostureLimits, factor: float = 1.0) -> list[str]:
    lim = limits.as_dict()
    return [k for k in POSTURE_KEYS if abs(dev[k]) > factor * lim[k]]


def median_posture(posts) -> dict:
    return {k: float(np.median([p[k] for p in posts])) for k in HEAD_COLUMNS}


class BaselineCapture:
    """Collects steady frames for `baseline_s` and returns the median posture."""

    def __init__(self, cfg: PostureSettings, frame_w: int, frame_h: int):
        self.cfg, self.fw, self.fh = cfg, frame_w, frame_h
        self.reset()

    def reset(self):
        self.buf: list[tuple[float, dict]] = []
        self.window: deque = deque(maxlen=self.cfg.median_frames)

    def add(self, t: float, result, speeds) -> str:
        """Returns 'collecting', 'unstable' (window restarted) or 'ready'."""
        post = posture_of(result.features) if result.valid else None
        moving = speeds is None or cv2cal.check_sample(result, speeds, self.cfg) != "ok"
        if post is None or moving:
            if self.buf and t - self.buf[-1][0] > 0.3:     # lost for a while: start again
                self.reset()
            return "collecting"
        self.window.append(post)
        self.buf.append((t, median_posture(self.window)))
        if self.buf[-1][0] - self.buf[0][0] < self.cfg.baseline_s or len(self.buf) < self.cfg.baseline_min_frames:
            return "collecting"
        if not self.is_steady():
            self.reset()
            return "unstable"
        return "ready"

    def is_steady(self) -> bool:
        base = median_posture([p for _, p in self.buf])
        devs = [deviation(p, base, self.fw, self.fh) for _, p in self.buf]
        rng = {k: max(d[k] for d in devs) - min(d[k] for d in devs) for k in POSTURE_KEYS}
        c = self.cfg
        return (max(rng["yaw"], rng["pitch"], rng["roll"]) <= c.baseline_max_range_deg
                and rng["move"] <= c.baseline_max_range_move
                and rng["scale_pct"] <= c.baseline_max_range_scale_pct)

    def baseline(self) -> dict:
        return median_posture([p for _, p in self.buf])


ZONE_OK, ZONE_NEAR, ZONE_OUT = "ok", "near", "out"       # green / yellow / red
_ZONE_RANK = {ZONE_OK: 0, ZONE_NEAR: 1, ZONE_OUT: 2}


def posture_zone(value: float, limit: float, resume_factor: float) -> str:
    """'ok' within resume_factor x limit, 'near' within the limit, 'out' outside it."""
    a = abs(value)
    if a <= resume_factor * limit:
        return ZONE_OK
    return ZONE_NEAR if a <= limit else ZONE_OUT


_ZONES_BY_RANK = {v: k for k, v in _ZONE_RANK.items()}


class PostureIndicator:
    """Debounced posture zone per variable, for the bar colours AND the resume decision.

    BETTER (e.g. orange -> green): only after the measured zone has been better than the
      shown one CONTINUOUSLY for `debounce_s`; the new zone is the worst one seen in that
      run and its start time is the start of the run (so the resume hold only counts
      time that was really inside).
    WORSE (e.g. green -> orange): after `debounce_s` continuously worse, OR when at least
      half of the frames of the last `window_s` were worse (catches a posture hovering at
      the limit, which would otherwise look green). A short excursion (e.g. 0.2 s, a sneeze)
      changes nothing, and the shown zone keeps its start time.

    This class never decides whether a sample is accepted; that uses the strict limits on
    the current posture (PostureMonitor.violations)."""

    def __init__(self, limits: PostureLimits, resume_factor: float, debounce_s: float, window_s: float = 1.0):
        self.limits, self.resume_factor, self.debounce_s = limits, resume_factor, debounce_s
        self.window_s = max(window_s, debounce_s)
        self.shown: dict[str, str] = {}
        self.since: dict[str, float] = {}
        self._hist: dict[str, deque] = {}
        self._worse: dict[str, list | None] = {}     # [run start, worst rank in run]
        self._better: dict[str, list | None] = {}

    def _set(self, k: str, rank: int, since: float):
        self.shown[k], self.since[k] = _ZONES_BY_RANK[rank], since
        self._worse[k] = self._better[k] = None
        h = self._hist.get(k)
        while h and h[0][0] < since:            # the hovering check only looks at frames
            h.popleft()                         # since the current zone began

    def update(self, t: float, dev: dict):
        lim = self.limits.as_dict()
        for k in POSTURE_KEYS:
            r = _ZONE_RANK[posture_zone(dev[k], lim[k], self.resume_factor)]
            if k not in self.shown:                        # first measurement: shown as it is
                self._hist[k] = deque([(t, r)])
                self._set(k, r, t)
                continue
            h = self._hist[k]
            h.append((t, r))
            while h and h[0][0] < t - self.window_s:
                h.popleft()
            s = _ZONE_RANK[self.shown[k]]
            if r > s:
                run = self._worse[k]
                self._worse[k] = [t, r] if run is None else [run[0], max(run[1], r)]
                self._better[k] = None
            elif r < s:
                run = self._better[k]
                self._better[k] = [t, r] if run is None else [run[0], max(run[1], r)]
                self._worse[k] = None
            else:
                self._worse[k] = self._better[k] = None
            if h[-1][0] - h[0][0] >= 0.5 * self.window_s:  # hovering: majority of the window worse
                for rr in (2, 1):
                    if rr > s and 2 * sum(1 for _, x in h if x >= rr) >= len(h):
                        self._set(k, rr, t)
                        break
        self._promote(t)

    def _promote(self, t: float):
        for k in list(self.shown):
            for runs in (self._worse, self._better):
                run = runs.get(k)
                if run is not None and t - run[0] >= self.debounce_s:
                    self._set(k, run[1], run[0])
                    break

    def zones(self, t: float) -> dict:
        self._promote(t)
        return dict(self.shown)

    def all_ok_since(self, t: float) -> float | None:
        """Since when every variable has been shown green, or None."""
        z = self.zones(t)
        if len(z) == len(POSTURE_KEYS) and all(v == ZONE_OK for v in z.values()):
            return max(self.since.values())
        return None


class PostureMonitor:
    """Median-filtered posture deviation with persistence.

    - violations()   : strict limits on the current posture  -> sample acceptance
    - should_pause() : strict limits exceeded for pause_after_s (unchanged rule)
    - can_resume()   : every variable shown GREEN by the indicator for resume_hold_s
                       and the current posture within the strict limits"""

    def __init__(self, cfg: PostureSettings, baseline: dict, frame_w: int, frame_h: int):
        self.cfg, self.base, self.fw, self.fh = cfg, baseline, frame_w, frame_h
        self.window: deque = deque(maxlen=cfg.median_frames)
        self.dev: dict | None = None
        self.out_since: float | None = None      # first time the posture went out of limits
        self.indicator = PostureIndicator(cfg.limits, cfg.resume_factor, cfg.indicator_debounce_s)
        self._last_t: float | None = None
        self.last_valid_t: float | None = None   # time of the last frame with a valid posture
        self.fresh_since: float | None = None    # first valid frame after creation / a stale reset

    def has_fresh_posture(self, t: float) -> bool:
        """True while the posture estimate is backed by a valid frame at most
        posture_valid_timeout_s old (a normal blink keeps it fresh)."""
        return (self.dev is not None and self.last_valid_t is not None
                and t - self.last_valid_t <= self.cfg.posture_valid_timeout_s)

    def _drop_stale(self):
        """Forget everything derived from the old posture: the next valid frame starts a
        new median window, a new (undebounced) bar state and a new resume hold."""
        self.dev = None
        self.window.clear()
        self.out_since = None
        self.fresh_since = None
        self.indicator = PostureIndicator(self.cfg.limits, self.cfg.resume_factor, self.cfg.indicator_debounce_s)

    def update(self, t: float, result) -> dict | None:
        post = posture_of(result.features) if result.valid else None
        if post is None:
            # Invalid frame (blink, face lost): the old estimate is kept but NOT fed to the
            # indicator or the pause timer. After the timeout it is discarded.
            if self.dev is not None and not self.has_fresh_posture(t):
                self._drop_stale()
            return self.dev
        self.window.append(post)
        self.dev = deviation(median_posture(self.window), self.base, self.fw, self.fh)
        self.last_valid_t = self._last_t = t
        if self.fresh_since is None:
            self.fresh_since = t
        if violations(self.dev, self.cfg.limits):
            self.out_since = t if self.out_since is None else self.out_since
        else:
            self.out_since = None
        self.indicator.update(t, self.dev)
        return self.dev

    @property
    def resume_since(self) -> float | None:
        """Start of the current all-green period (kept for compatibility; read-only)."""
        return None if self._last_t is None else self.indicator.all_ok_since(self._last_t)

    def violations(self) -> list[str]:
        return ["unavailable"] if self.dev is None else violations(self.dev, self.cfg.limits)

    def should_pause(self, t: float) -> bool:
        return (self.has_fresh_posture(t) and self.out_since is not None
                and t - self.out_since >= self.cfg.pause_after_s)

    def resume_progress(self, t: float) -> float:
        """0..1 progress of the all-green hold (for the countdown display)."""
        s = self.indicator.all_ok_since(t) if self.has_fresh_posture(t) else None
        return 0.0 if s is None else min(1.0, max(0.0, self.last_valid_t - s) / self.cfg.resume_hold_s)

    def can_resume(self, t: float) -> bool:
        """Automatic resume after a pause: every bar green for resume_hold_s (fresh posture only)."""
        if not self.has_fresh_posture(t) or violations(self.dev, self.cfg.limits):
            return False
        s = self.indicator.all_ok_since(t)
        # The hold counts only time backed by valid frames (up to the last one): a blink
        # pauses the countdown, it neither restarts nor completes it.
        return s is not None and self.last_valid_t - s >= self.cfg.resume_hold_s

    def ready_for_space(self, t: float) -> bool:
        """Round break: SPACE is accepted as soon as every bar is shown green (and the
        current posture is fresh and within the strict limits). After the face was lost
        long enough to make the posture stale, fresh frames are needed for at least the
        debounce time first (a single returning frame is not enough)."""
        if not self.has_fresh_posture(t) or violations(self.dev, self.cfg.limits):
            return False
        if self.fresh_since is None or t - self.fresh_since < self.cfg.indicator_debounce_s:
            return False
        return self.indicator.all_ok_since(t) is not None


def recovery_status(monitor: PostureMonitor | None, t: float, waiting_for_space: bool = False) -> dict:
    """Summary of the recovery state (used by the tests to check that colours and the
    resume decision agree; not drawn on the restored screen). Derived from the same
    state as can_resume() / ready_for_space().
    code: 'unavailable' | 'outside' | 'recovering' | 'holding' | 'ready'
    ('recovering' only occurs with resume_factor < 1)."""
    if monitor is None or monitor.dev is None:
        return {"code": "unavailable", "text": "Face not detected - look at the screen.", "progress": 0.0, "zones": {}}
    zones = monitor.indicator.zones(t)
    hold = monitor.cfg.resume_hold_s
    names = lambda ks: ", ".join(POSTURE_LABELS[k] for k in ks)
    out = [k for k in POSTURE_KEYS if zones.get(k) == ZONE_OUT]
    near = [k for k in POSTURE_KEYS if zones.get(k) == ZONE_NEAR]
    progress = monitor.resume_progress(t)
    if out:
        code, text = "outside", f"Outside the allowed range: {names(out)}. Move back slowly until the bar is GREEN."
    elif near:
        code, text = "recovering", (f"Almost there: {names(near)} is inside the limit but too close to its edge "
                                    f"(YELLOW). Move a little further - every bar must be GREEN.")
    elif (monitor.ready_for_space(t) if waiting_for_space else monitor.can_resume(t)):
        code, text = "ready", ("Ready - press SPACE to start the next round." if waiting_for_space
                               else "Ready - continuing.")
    else:
        code = "holding"
        text = f"All bars GREEN - keep still for {max(0.0, hold * (1 - progress)):.1f} s more."
    return {"code": code, "text": text, "progress": progress, "zones": zones}


# ----------------------------------------------------------------------------- state machine
class PostureCalibration:
    """Camera- and window-free state machine (driven by run_posture_calibration or tests).

    States: intro -> baseline -> settle -> collect -> ... -> round_break -> ... -> done
            settle/collect -> posture_pause -> settle (same visit)"""

    def __init__(self, cfg: PostureSettings, targets: dict, schedule, screen_wh, frame_wh, t0: float = 0.0):
        self.cfg, self.targets = cfg, targets
        self.screen_wh, self.frame_wh, self.t0 = screen_wh, frame_wh, t0
        self.queue = [{"round_id": r, "target_id": t, "need": cfg.samples_per_visit, "retry": False}
                      for r, t in schedule]
        self.qi = 0
        self.state = "intro"
        self.rows: list[dict] = []
        self.posture_rows: list[dict] = []
        self.rejects: Counter = Counter()
        self.events: list[dict] = []
        self.baseline_cap = BaselineCapture(cfg, *frame_wh)
        self.baseline_attempts = 0
        self.monitor: PostureMonitor | None = None
        self.baseline: dict | None = None
        self.onset = self.collect_start = 0.0
        self.collect_used = 0.0
        self.collected = 0
        self.last_accept = -1e9
        self.message = ""

    # -- helpers
    @property
    def visit(self) -> dict:
        return self.queue[min(self.qi, len(self.queue) - 1)]

    def collected_for(self, round_id: int, target_id: int) -> int:
        return sum(1 for r in self.rows if r["round_id"] == round_id and r["target_id"] == target_id)

    def _start_visit(self, now: float, keep: bool = False):
        self.state, self.onset, self.last_accept, self.message = "settle", now, -1e9, ""
        if not keep:
            self.collected, self.collect_used = 0, 0.0

    def _next_visit(self, now: float):
        v = self.visit
        if self.collected < v["need"]:
            if self.cfg.retry_incomplete and not v["retry"]:
                end = self.qi + 1
                while end < len(self.queue) and self.queue[end]["round_id"] == v["round_id"]:
                    end += 1
                self.queue.insert(end, {**v, "need": v["need"] - self.collected, "retry": True})
                self.events.append({"t": round(now - self.t0, 3), "event": "visit_retry_queued",
                                    "round_id": v["round_id"], "target_id": v["target_id"],
                                    "missing": v["need"] - self.collected})
        self.qi += 1
        if self.qi >= len(self.queue):
            self.state = "done"
        elif self.queue[self.qi]["round_id"] != v["round_id"]:
            self.state = "round_break"
        else:
            self._start_visit(now)

    def incomplete(self) -> list[dict]:
        out = []
        for r in sorted({v["round_id"] for v in self.queue}):
            for t in sorted({v["target_id"] for v in self.queue if v["round_id"] == r}):
                n = self.collected_for(r, t)
                if n < self.cfg.samples_per_visit:
                    out.append({"round_id": r, "target_id": t, "collected": n})
        return out

    def posture_ok_now(self) -> bool:
        return self.monitor is not None and self.monitor.dev is not None and not self.monitor.violations()

    # -- input
    def press_space(self, now: float, result) -> bool:
        if self.state == "intro" and result.valid:
            self.state = "baseline"
            self.baseline_cap.reset()
            return True
        if self.state == "round_break":
            # Accepted when every bar is shown green (debounced) and the posture is within
            # the strict limits now, so green bars and SPACE always agree.
            if self.monitor is not None and self.monitor.ready_for_space(now):
                self._start_visit(now)
                return True
            self.message = "Return to your starting position first (see the bars)."
        return False

    def step(self, now: float, result, speeds, frame_index: int = 0):
        if self.monitor is not None:
            self.monitor.update(now, result)
        s = self.state
        if s == "baseline":
            st = self.baseline_cap.add(now, result, speeds)
            if st == "unstable":
                self.baseline_attempts += 1
                self.message = "Not steady - keep still and look at the dot."
            elif st == "ready":
                self.baseline = self.baseline_cap.baseline()
                self.monitor = PostureMonitor(self.cfg, self.baseline, *self.frame_wh)
                self.monitor.update(now, result)
                self.events.append({"t": round(now - self.t0, 3), "event": "baseline_set",
                                    "attempts_rejected": self.baseline_attempts})
                self.message = ""
                self._start_visit(now)
        elif s in ("settle", "collect"):
            if self.monitor.should_pause(now):
                if s == "collect":
                    self.collect_used += now - self.collect_start
                self.state = "posture_pause"
                self.events.append({"t": round(now - self.t0, 3), "event": "posture_pause",
                                    "round_id": self.visit["round_id"], "target_id": self.visit["target_id"],
                                    "violations": self.monitor.violations(),
                                    "deviation": {k: round(v, 3) for k, v in self.monitor.dev.items()}})
                return
            if s == "settle":
                if now - self.onset >= self.cfg.settle_s:
                    self.state, self.collect_start = "collect", now
                return
            if now - self.last_accept >= self.cfg.interval_s:
                verdict = cv2cal.check_sample(result, speeds, self.cfg)
                if verdict == "ok":
                    if posture_of(result.features) is None:
                        verdict = "posture_unavailable"
                    else:
                        bad = self.monitor.violations()
                        verdict = "ok" if not bad else "posture_" + bad[0]
                if verdict == "ok":
                    v, target = self.visit, self.targets[self.visit["target_id"]]
                    row = cv2cal.build_row(len(self.rows) + 1, v["round_id"], self.qi + 1, target,
                                           self.screen_wh, self.frame_wh, frame_index,
                                           now - self.t0, now - self.onset, speeds, result)
                    self.rows.append(row)
                    frame_dev = deviation(posture_of(result.features), self.baseline, *self.frame_wh)
                    self.posture_rows.append({"sample_id": row["sample_id"],
                                              **{f"dev_{k}": self.monitor.dev[k] for k in POSTURE_KEYS},
                                              **{f"frame_dev_{k}": frame_dev[k] for k in POSTURE_KEYS}})
                    self.collected += 1
                    self.last_accept = now
                else:
                    self.rejects[verdict] += 1
            used = self.collect_used + (now - self.collect_start)
            if self.collected >= self.visit["need"] or used > self.cfg.visit_timeout_s:
                self._next_visit(now)
        elif s == "posture_pause":
            if self.monitor.can_resume(now):
                self.events.append({"t": round(now - self.t0, 3), "event": "posture_resumed"})
                self._start_visit(now, keep=True)      # collect_used kept: the pause does not count
        # intro / round_break / done: nothing to do per frame

    def summary(self) -> dict:
        pauses = sum(1 for e in self.events if e["event"] == "posture_pause")
        return {"baseline": self.baseline, "baseline_attempts_rejected": self.baseline_attempts,
                "posture_pauses": pauses,
                "retries": sum(1 for e in self.events if e["event"] == "visit_retry_queued"),
                "events": self.events}


# ----------------------------------------------------------------------------- quality gate
def _loro_px(df, W: int, H: int) -> tuple[float, list[float]]:
    """Within-calibration error of the FIXED Phase 5 pipeline (clone), trained on TWO rounds.

    3 rounds: classic leave-one-round-out (train on 2, test on the third) - unchanged.
    More rounds (optional 4-round calibration): train on every PAIR of rounds and test on
    each remaining round; the fold value of a round is its mean over those pairs. Training
    on two rounds keeps the number comparable with the 150 px gate limit, which was derived
    from 3-round calibrations (more training rounds would lower it and weaken the gate)."""
    import itertools
    import warnings
    import joblib
    from sklearn.base import clone
    ref = joblib.load(ef.PROJECT_DIR / "phase5_results" / "gaze_model_v2.pkl")
    X = df[MODEL_FEATURES].to_numpy(float)
    Y = df[["target_x_norm", "target_y_norm"]].to_numpy(float)
    T = df[["target_x_px", "target_y_px"]].to_numpy(float)
    rounds = sorted(df.round_id.unique())
    r_arr = df.round_id.to_numpy()
    per_round: dict = {r: [] for r in rounds}
    pairs = list(itertools.combinations(rounds, 2)) if len(rounds) > 3 else \
        [tuple(x for x in rounds if x != r) for r in rounds]
    for pair in pairs:
        tr = np.isin(r_arr, pair)
        m = clone(ref["pipeline"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m.fit(X[tr], Y[tr])
        for r in rounds:
            if r in pair:
                continue
            te = r_arr == r
            p = m.predict(X[te]) * [W - 1, H - 1]
            per_round[r].append(float(np.hypot(*(p - T[te]).T).mean()))
    folds = [float(np.mean(per_round[r])) for r in rounds]
    return float(np.mean(folds)), folds


def quality_gate(df, baseline: dict | None, limits: PostureLimits | None = None,
                 gate: GateSettings | None = None, aborted: bool = False,
                 compute_loro: bool = True) -> dict:
    """Strict check of a calibration DataFrame (calibration_v2 CSV format).

    baseline=None (for calibrations made without this module): the median posture of
    the first visit is used as a stand-in baseline, stated in the result."""
    import pandas as pd
    from verify_calibration_v2 import round_consistency
    limits, gate = limits or PostureLimits(), gate or GateSettings()
    checks = []

    def add(name, ok, detail):
        checks.append({"check": name, "pass": bool(ok), "detail": detail})

    add("calibration finished (not aborted)", not aborted, "aborted" if aborted else "finished")
    rounds = sorted(int(r) for r in df.round_id.unique()) if len(df) else []
    add(f"all {gate.rounds} rounds present", rounds == list(range(1, gate.rounds + 1)), f"rounds {rounds}")
    counts = df.groupby(["round_id", "target_id"]).size() if len(df) else pd.Series(dtype=int)
    full = pd.MultiIndex.from_product([range(1, gate.rounds + 1), range(1, 10)])
    counts = counts.reindex(full, fill_value=0)
    low = counts[counts < gate.min_samples_per_target_round]
    add(f">= {gate.min_samples_per_target_round} samples for every target in every round", low.empty,
        "min %d" % counts.min() + ("" if low.empty else f"; short: {[(int(r), int(t), int(n)) for (r, t), n in low.items()][:6]}"))
    per_t = df.target_id.value_counts().reindex(range(1, 10), fill_value=0) if len(df) else pd.Series([0] * 9)
    bal = per_t.min() / per_t.max() if per_t.max() > 0 else 0.0
    add(f"samples balanced across the 9 targets (min/max >= {gate.min_count_balance})",
        bal >= gate.min_count_balance, f"per target {per_t.min()}-{per_t.max()} (ratio {bal:.2f})")
    cols = MODEL_FEATURES + HEAD_COLUMNS
    finite = bool(len(df)) and np.isfinite(df[cols].to_numpy(float)).all()
    add("all model features and posture values finite", finite, "ok" if finite else "NaN/inf present")

    result = {"checks": checks, "limits": limits.as_dict(), "gate": asdict(gate)}
    if not len(df) or not finite:
        result["passed"] = False
        result["problems"] = [c["check"] for c in checks if not c["pass"]]
        return result

    fw, fh = int(df.frame_w.iloc[0]), int(df.frame_h.iloc[0])
    base_src = "recorded baseline"
    if baseline is None:
        first = df[df.visit_id == df.visit_id.min()]
        baseline = {k: float(first[k].median()) for k in HEAD_COLUMNS}
        base_src = "first-visit median (no recorded baseline)"
    dev = pd.DataFrame([deviation(r, baseline, fw, fh) for r in df[HEAD_COLUMNS].to_dict("records")])
    lim = limits.as_dict()
    within = pd.concat([dev[k].abs() <= lim[k] for k in POSTURE_KEYS], axis=1).all(axis=1)
    share = float(within.mean())
    add(f">= {gate.min_samples_within_limits:.0%} of samples within the posture limits", share >= gate.min_samples_within_limits,
        f"{share:.1%} within ({base_src})")
    dev["round_id"] = df.round_id.to_numpy()
    rmed = dev.groupby("round_id")[list(POSTURE_KEYS)].median()
    bad_r = [(int(r), k, round(float(rmed.loc[r, k]), 2)) for r in rmed.index for k in POSTURE_KEYS
             if abs(rmed.loc[r, k]) > lim[k]]
    add("every round's median posture within the limits", not bad_r, "ok" if not bad_r else f"outside: {bad_r}")
    drift = {k: float(rmed[k].max() - rmed[k].min()) for k in POSTURE_KEYS}
    bad_d = {k: round(v, 2) for k, v in drift.items() if v > lim[k]}
    add("posture drift between rounds within the limits", not bad_d,
        ", ".join(f"{k} {v:.2f}" for k, v in drift.items()) + ("" if not bad_d else f" (exceeded: {bad_d})"))

    rc = round_consistency(df, CORE_FEATURES).set_index("feature")
    rmin, rmax = float(rc.min_profile_corr.min()), float(rc.round_offset_ratio.max())
    add(f"rounds agree: core eye-feature profile r >= {gate.min_core_profile_corr}",
        rmin >= gate.min_core_profile_corr, f"lowest r {rmin:.3f} ({rc.min_profile_corr.idxmin()})")
    add(f"rounds agree: round offset ratio <= {gate.max_core_round_offset_ratio}",
        rmax <= gate.max_core_round_offset_ratio, f"largest {rmax:.3f} ({rc.round_offset_ratio.idxmax()})")
    if compute_loro and len(rounds) >= 2:
        W, H = int(df.screen_w.iloc[0]), int(df.screen_h.iloc[0])
        loro, folds = _loro_px(df, W, H)
        add(f"within-calibration leave-one-round-out error <= {gate.max_loro_px:.0f} px",
            loro <= gate.max_loro_px, f"{loro:.1f} px (rounds: {', '.join(f'{f:.0f}' for f in folds)})")
        result["loro_px"], result["loro_folds_px"] = loro, folds

    result.update({"passed": all(c["pass"] for c in checks),
                   "problems": [f"{c['check']}: {c['detail']}" for c in checks if not c["pass"]],
                   "baseline_source": base_src, "baseline": baseline,
                   "share_within_limits": share,
                   "round_median_deviation": {int(r): {k: float(v) for k, v in row.items()} for r, row in rmed.iterrows()},
                   "drift_between_rounds": drift,
                   "core_min_profile_corr": rmin, "core_max_round_offset_ratio": rmax})
    return result


def gate_markdown(q: dict, title: str = "Posture-consistent calibration: quality gate") -> str:
    lines = [f"# {title}", "", f"**Result: {'PASSED - model may be trained' if q['passed'] else 'FAILED - no model is trained'}**", "",
             "| check | result | detail |", "|---|---|---|"]
    lines += [f"| {c['check']} | {'PASS' if c['pass'] else 'FAIL'} | {c['detail']} |" for c in q["checks"]]
    lines += ["", "Posture limits (deviation from the baseline): " +
              ", ".join(f"{k} {v} {POSTURE_UNITS[k]}" for k, v in q["limits"].items()), ""]
    return "\n".join(lines)


def run_gate_on_session(session_dir: Path, gate: GateSettings | None = None) -> dict:
    """Load a session written by this module, run the gate, write posture_quality.json/.md."""
    import pandas as pd
    session_dir = Path(session_dir)
    df = pd.read_csv(session_dir / CAL_FILENAME)
    meta = json.loads((session_dir / (Path(CAL_FILENAME).stem + "_meta.json")).read_text(encoding="utf-8"))
    pb = session_dir / "posture_baseline.json"
    info = json.loads(pb.read_text(encoding="utf-8")) if pb.exists() else {}
    limits = PostureLimits(**info["limits"]) if "limits" in info else PostureLimits()
    if gate is None:                       # number of rounds as recorded by the calibration
        gate = GateSettings(rounds=int(meta.get("settings", {}).get("rounds", GateSettings().rounds)))
    q = quality_gate(df, info.get("baseline"), limits, gate, aborted=bool(meta.get("aborted")))
    (session_dir / "posture_quality.json").write_text(json.dumps(q, indent=2, default=float), encoding="utf-8")
    (session_dir / "posture_quality.md").write_text(gate_markdown(q), encoding="utf-8")
    return q


# ----------------------------------------------------------------------------- saving
def save_session(cal: PostureCalibration, out_csv: Path, meta_extra: dict, aborted: bool, abort_reason: str,
                 duration: float) -> Path | None:
    import csv
    if not cal.rows:
        return None
    out_csv = Path(out_csv)
    final = out_csv.with_name(out_csv.stem + "_partial" + out_csv.suffix) if aborted else out_csv
    cv2cal.save_csv(cal.rows, final)
    with open(final.parent / "posture_samples.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(cal.posture_rows[0].keys()))
        w.writeheader()
        w.writerows(cal.posture_rows)
    meta = {"created": datetime.now().isoformat(timespec="seconds"),
            "calibration_method": "posture_consistent (calibration_posture.py)",
            "feature_set_version": ef.FEATURE_SET_VERSION, "feature_columns": ef.ALL_FEATURE_NAMES,
            "feature_groups": ef.FEATURE_GROUPS,
            "screen_w": cal.screen_wh[0], "screen_h": cal.screen_wh[1],
            "frame_w": cal.frame_wh[0], "frame_h": cal.frame_wh[1],
            "schedule": [[v["round_id"], v["target_id"]] for v in cal.queue],
            "settings": {k: v for k, v in asdict(cal.cfg).items() if k != "limits"},
            "rejected_counts": dict(cal.rejects), "incomplete_visits": cal.incomplete(),
            "aborted": aborted, "abort_reason": abort_reason,
            "n_samples": len(cal.rows), "duration_s": round(duration, 1), **meta_extra}
    (final.with_name(final.stem + "_meta.json")).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    info = {**cal.summary(), "limits": asdict(cal.cfg.limits),
            "posture_settings": {k: getattr(cal.cfg, k) for k in
                                 ("median_frames", "pause_after_s", "resume_factor", "resume_hold_s",
                                  "indicator_debounce_s", "baseline_s", "baseline_min_frames", "baseline_max_range_deg",
                                  "baseline_max_range_move", "baseline_max_range_scale_pct", "retry_incomplete")}}
    (final.parent / "posture_baseline.json").write_text(json.dumps(info, indent=2, default=float), encoding="utf-8")
    return final


# ----------------------------------------------------------------------------- drawing
def _draw_posture_bars(canvas, dev: dict | None, limits: PostureLimits, top: int, ui: float,
                       zones: dict | None = None):
    """One bar per posture variable: green inside the limit, orange outside (original
    P1 appearance). `zones` (from PostureIndicator) makes the colour debounced; without
    it the current value is compared with the limit directly. The numbers are the
    measured values (not smoothed)."""
    import cv2
    lim = limits.as_dict()
    w = int(canvas.shape[1] * 0.30)
    x0 = (canvas.shape[1] - w) // 2
    for i, k in enumerate(POSTURE_KEYS):
        y = top + int(i * 42 * ui)
        cv2.putText(canvas, POSTURE_LABELS[k], (x0 - int(330 * ui), y + int(14 * ui)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55 * ui, (200, 200, 200), 1, cv2.LINE_AA)
        cv2.rectangle(canvas, (x0, y), (x0 + w, y + int(18 * ui)), (70, 70, 70), 1)
        cx = x0 + w // 2
        # limit marks at +-limit (bar spans +-2 x limit)
        for s in (-1, 1):
            xl = int(cx + s * w / 4)
            cv2.line(canvas, (xl, y - 3), (xl, y + int(21 * ui)), (150, 150, 150), 1)
        if dev is None:
            continue
        v = max(-2.0, min(2.0, dev[k] / lim[k]))
        inside = (zones[k] != ZONE_OUT) if zones and k in zones else abs(dev[k]) <= lim[k]
        col = (0, 200, 0) if inside else (0, 140, 255)
        cv2.rectangle(canvas, (min(cx, int(cx + v * w / 4)), y + 3), (max(cx, int(cx + v * w / 4)), y + int(15 * ui)), col, -1)
        cv2.putText(canvas, f"{dev[k]:+.1f} {POSTURE_UNITS[k]}", (x0 + w + int(15 * ui), y + int(14 * ui)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55 * ui, col, 1, cv2.LINE_AA)


# ----------------------------------------------------------------------------- live session
def run_posture_calibration(cfg: PostureSettings, extra_meta: dict | None = None) -> int:
    """Live calibration with webcam and fullscreen window. Returns 0 (complete), 1 (nothing
    saved / camera error) or 2 (aborted, partial data saved)."""
    import cv2

    dpi_mode = screen_utils.enable_dpi_awareness()
    screen_w, screen_h = screen_utils.get_screen_size()
    dpi_scale = screen_utils.get_dpi_scale()
    window_check = None
    seed = cfg.seed if cfg.seed is not None else int(time.time())
    rng = random.Random(seed)
    targets = {t["target_id"]: t for t in cv2cal.make_targets(screen_w, screen_h)}
    schedule = cv2cal.make_schedule(len(targets), cfg.rounds, rng)
    out_csv = Path(cfg.output)
    if not out_csv.is_absolute():
        out_csv = ef.PROJECT_DIR / out_csv
    print(f"Screen {screen_w}x{screen_h} (DPI mode {dpi_mode}); seed {seed}; "
          f"limits {cfg.limits.as_dict()}")
    try:
        cap = ef.open_camera(cfg.camera)
    except RuntimeError as exc:
        print("ERROR:", exc)
        return 1
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except Exception:
        pass
    frame_w, frame_h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    ui = screen_h / 1080.0
    t_start = time.perf_counter()
    cal = PostureCalibration(cfg, targets, schedule, (screen_w, screen_h), (frame_w, frame_h), t_start)
    aborted, abort_reason, read_failures, frame_index = False, "", 0, 0
    try:
        with ef.FaceFeatureProcessor() as proc:
            cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
            cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
            motion = cv2cal.MotionMonitor()
            while cal.state != "done":
                ok, frame = cap.read()
                now = time.perf_counter()
                if not ok or frame is None:
                    read_failures += 1
                    if read_failures >= cv2cal.MAX_CONSECUTIVE_READ_FAILURES:
                        aborted, abort_reason = True, "webcam stopped delivering frames"
                        break
                    if cv2.waitKey(10) & 0xFF in (ord("q"), 27):
                        aborted, abort_reason = True, "user quit"
                        break
                    continue
                read_failures = 0
                frame_index += 1
                result = proc.process(frame)
                speeds = motion.update(now, result, frame_w, frame_h)
                cal.step(now, result, speeds, frame_index)
                if cal.state == "done":
                    break

                canvas = np.full((screen_h, screen_w, 3), 30, dtype=np.uint8)
                v = cal.visit
                face_ok = result.valid
                status_col = (0, 220, 0) if face_ok else (0, 140, 255)
                status_msg = "Face OK" if face_ok else f"Not tracking: {result.reason.split(':')[0]}"
                dev = cal.monitor.dev if cal.monitor else None
                if cal.state == "intro":
                    lines = ["POSTURE-CONSISTENT CALIBRATION",
                             "Sit comfortably 50-60 cm from the screen, face centred, in a position you can HOLD.",
                             "Press SPACE: look at the centre dot for 2 s while your posture is measured.",
                             "Then look at the RED CENTRE of each dot until it jumps. Keep your head still.",
                             "SPACE = start    Q / ESC = abort"]
                    for i, msg in enumerate(lines):
                        cv2cal._text(canvas, msg, int((90 + 50 * i) * ui), (1.1 if i == 0 else 0.8) * ui)
                    cv2cal._text(canvas, status_msg, int((90 + 50 * len(lines) + 20) * ui), 0.9 * ui, status_col)
                    cv2cal._draw_preview(canvas, frame, result, int((90 + 50 * len(lines) + 50) * ui), int(screen_w * 0.35))
                elif cal.state == "baseline":
                    cx, cy = screen_w // 2, screen_h // 2
                    cv2cal._draw_target(canvas, cx, cy, "collect", 1.0, 0.0, ui)
                    cv2cal._text(canvas, "Measuring your posture - look at the dot and keep still",
                                 int(120 * ui), 0.8 * ui)
                    if cal.message:
                        cv2cal._text(canvas, cal.message, int(170 * ui), 0.8 * ui, (0, 140, 255))
                elif cal.state in ("posture_pause", "round_break"):
                    if cal.state == "posture_pause":
                        lines = ["PAUSED - please return to your starting position",
                                 "Move until all bars are green. The dot continues automatically."]
                    else:
                        lines = [f"Round {v['round_id'] - 1} of {cfg.rounds} complete - blink and relax",
                                 "Return to your starting position (all bars green), then press SPACE."]
                    for i, msg in enumerate(lines):
                        cv2cal._text(canvas, msg, int((110 + 55 * i) * ui), (1.0 if i == 0 else 0.75) * ui,
                                     (0, 200, 255) if i == 0 and cal.state == "posture_pause" else (255, 255, 255))
                    zones = cal.monitor.indicator.zones(now) if cal.monitor and cal.monitor.dev else None
                    _draw_posture_bars(canvas, dev, cfg.limits, int(260 * ui), ui, zones=zones)
                    if cal.message and cal.state == "round_break":
                        cv2cal._text(canvas, cal.message, int(520 * ui), 0.75 * ui, (0, 140, 255))
                    cv2cal._text(canvas, status_msg, int(580 * ui), 0.8 * ui, status_col)
                    cv2cal._draw_preview(canvas, frame, result, int(610 * ui), int(screen_w * 0.25))
                else:
                    target = targets[v["target_id"]]
                    settle_frac = min(1.0, (now - cal.onset) / cfg.settle_s)
                    cv2cal._draw_target(canvas, target["x_px"], target["y_px"],
                                        "settle" if cal.state == "settle" else "collect",
                                        settle_frac, cal.collected / max(1, v["need"]), ui)
                    phase = "get ready..." if cal.state == "settle" else f"collecting {cal.collected}/{v['need']}"
                    cv2cal._text(canvas, f"Round {v['round_id']}/{cfg.rounds}   Point {cal.qi + 1}/{len(cal.queue)}"
                                 f"   {phase}   Total samples {len(cal.rows)}", int(35 * ui), 0.6 * ui, (180, 180, 180), 1)
                    # Original warning text/colour; shown from the debounced state (no
                    # flicker). Samples are still rejected on every out-of-limit frame.
                    zones = cal.monitor.indicator.zones(now) if cal.monitor and cal.monitor.dev else {}
                    bad = [k for k in POSTURE_KEYS if zones.get(k) == ZONE_OUT]
                    if bad:
                        cv2cal._text(canvas, "Posture: " + ", ".join(POSTURE_LABELS.get(b, b) for b in bad)
                                     + " - return to your starting position", int(65 * ui), 0.65 * ui, (0, 140, 255))
                    elif not face_ok:
                        cv2cal._text(canvas, status_msg, int(65 * ui), 0.7 * ui, status_col)
                cv2.imshow(WINDOW_NAME, canvas)
                key = cv2.waitKey(1) & 0xFF
                if window_check is None:            # same check as calibration_v2 (used by the verifier)
                    try:
                        window_check = cv2.getWindowImageRect(WINDOW_NAME)
                    except Exception:
                        window_check = (-1, -1, -1, -1)
                if key in (ord("q"), 27):
                    aborted, abort_reason = True, "user quit"
                    break
                if key == ord(" "):
                    if cal.press_space(now, result):
                        motion.reset()
                try:
                    if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                        aborted, abort_reason = True, "window closed"
                        break
                except cv2.error:
                    aborted, abort_reason = True, "window closed"
                    break
    except Exception as exc:
        aborted, abort_reason = True, f"error: {exc!r}"
        import traceback
        traceback.print_exc()
    finally:
        cap.release()
        cv2.destroyAllWindows()
        cv2.waitKey(1)

    duration = time.perf_counter() - t_start
    if window_check and window_check[2] > 0 and (window_check[2], window_check[3]) != (screen_w, screen_h):
        print(f"WARNING: the fullscreen window was {window_check[2]}x{window_check[3]} but the screen is "
              f"{screen_w}x{screen_h}; the verification will flag this.")
    saved = save_session(cal, out_csv, {"seed": seed, "dpi_mode": dpi_mode, "dpi_scale": dpi_scale,
                                        "window_rect": list(window_check) if window_check else None,
                                        **(extra_meta or {})},
                         aborted, abort_reason, duration)
    if saved is None:
        print("No samples were collected; nothing saved." + (f" Reason: {abort_reason}" if aborted else ""))
        return 1
    s = cal.summary()
    print(f"\nSaved {len(cal.rows)} samples to {saved}")
    print(f"Posture pauses: {s['posture_pauses']}, retried visits: {s['retries']}, "
          f"baseline attempts rejected: {s['baseline_attempts_rejected']}")
    print("Rejected candidate frames:", dict(cal.rejects.most_common()))
    if cal.incomplete():
        print("Incomplete (round, target):", [(i["round_id"], i["target_id"], i["collected"]) for i in cal.incomplete()])
    if aborted:
        print(f"Session ABORTED ({abort_reason}); partial data only.")
        return 2
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Posture-consistent calibration (P1).")
    ap.add_argument("--output", required=True, help="NEW folder for this calibration session")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--seed", type=int, default=None)
    d = PostureLimits()
    ap.add_argument("--max-yaw", type=float, default=d.yaw_deg)
    ap.add_argument("--max-pitch", type=float, default=d.pitch_deg)
    ap.add_argument("--max-roll", type=float, default=d.roll_deg)
    ap.add_argument("--max-move", type=float, default=d.move_eye_dist)
    ap.add_argument("--max-scale-pct", type=float, default=d.scale_pct)
    a = ap.parse_args(argv)
    out = Path(a.output)
    if out.exists() and any(out.iterdir()):
        ap.error(f"{out} is not empty; use a new folder")
    out.mkdir(parents=True, exist_ok=True)
    cfg = PostureSettings(output=str(out / CAL_FILENAME), camera=a.camera, seed=a.seed,
                          limits=PostureLimits(a.max_yaw, a.max_pitch, a.max_roll, a.max_move, a.max_scale_pct))
    code = run_posture_calibration(cfg)
    if code == 0:
        q = run_gate_on_session(out)
        print(gate_markdown(q))
    return code


if __name__ == "__main__":
    sys.exit(main())
