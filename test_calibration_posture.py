"""
Tests for P1 posture-consistent calibration (calibration_posture.py) and its
integration in eye_tracker_app.py.

All tests are OFFLINE: the calibration state machine is driven with simulated
MediaPipe results (no webcam, no window). Simulated data is used only to test the
logic; it is never reported as an experimental result.

Run: python -m unittest -v test_calibration_posture
"""
from __future__ import annotations

import hashlib
import math
import random
import shutil
import unittest
import uuid
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

import calibration_posture as cp
import calibration_v2 as cv2cal
import eye_features as ef
import eye_tracker_app as app
import phase7_change_b as cb
from test_eye_tracker_app import PROTECTED as PROTECTED_APP

P = ef.PROJECT_DIR
PROTECTED = {**PROTECTED_APP,
             "calibration_v2.py": "a1e428f8a17ee9a0a0f4ec7da4ee249e",
             "final_results/sessions/session_20261113_210319/calibration_data_session.csv": "8e636efbf46bf4d84d05b9cf67f1fc06",
             "final_results/sessions/session_20261113_210319/gaze_model_session.pkl": "0629acb8a4ecb960ef6d6826cc73a23c",
             "accuracy_improvement/p1/eye_tracker_app_before_p1.py": "b8c372fe40f430ac3199516ba264a509",
             }
SPEEDS = {"face_speed": 0.01, "head_speed": 0.2, "eye_speed": 0.01}   # steady (below the motion limits)
FW, FH, SW, SH = 1280, 720, 1920, 1080
BASE = {"head_yaw": -1.0, "head_pitch": -5.0, "head_roll": 2.0, "face_x": 0.5, "face_y": 0.55, "face_scale": 0.065}


def md5(p: Path) -> str:
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def make_result(gx=0.5, gy=0.5, posture=None, valid=True, noise=0.003, rng=None):
    """Simulated FeatureResult: eye features depend on the gaze point (gx, gy) in screen
    fractions, posture values are given directly."""
    rng = rng or np.random.default_rng(0)
    n = lambda: float(rng.normal(0, noise))
    f = {k: 0.1 + n() for k in ef.ALL_FEATURE_NAMES}         # no exactly-constant columns (as with a real webcam)
    f.update({
        "r_h_ratio": 0.45 - 0.17 * (gx - 0.5) + n(), "l_h_ratio": 0.57 - 0.17 * (gx - 0.5) + n(),
        "r_v_axis": -0.065 + 0.03 * (gy - 0.5) + n(), "l_v_axis": -0.060 + 0.03 * (gy - 0.5) + n(),
        "r_v_lid": 0.42 - 0.03 * (gy - 0.5) + n(), "l_v_lid": 0.43 - 0.03 * (gy - 0.5) + n(),
        "r_openness": 0.34 - 0.06 * (gy - 0.5) + n(), "l_openness": 0.33 - 0.06 * (gy - 0.5) + n(),
    })
    post = dict(posture or BASE)
    for k in ("head_yaw", "head_pitch", "head_roll"):
        post[k] += float(rng.normal(0, 0.05))                 # measured pose noise is ~0.04-0.24 deg
    for k in ("face_x", "face_y"):
        post[k] += float(rng.normal(0, 1e-4))
    post["face_scale"] *= 1 + float(rng.normal(0, 1e-3))
    f.update(post)
    return ef.FeatureResult(valid, "ok" if valid else "blink: eyes closed", f if valid else f, {})


def shifted(**kw):
    p = dict(BASE)
    for k, v in kw.items():
        p[k] = p[k] + v
    return p


def new_cal(cfg=None, seed=1):
    cfg = cfg or cp.PostureSettings()
    targets = {t["target_id"]: t for t in cv2cal.make_targets(SW, SH)}
    schedule = cv2cal.make_schedule(9, cfg.rounds, random.Random(seed))
    return cp.PostureCalibration(cfg, targets, schedule, (SW, SH), (FW, FH), 0.0)


def simulate(cal, posture_fn=lambda t, cal: BASE, valid_fn=lambda t, cal: True, fps=30.0, t_max=900.0):
    """Drive a whole calibration. posture_fn/valid_fn may depend on time and state."""
    rng = np.random.default_rng(42)
    t, i, dt = 0.0, 0, 1.0 / fps
    cal.press_space(t, make_result(rng=rng))
    while cal.state != "done" and t < t_max:
        if cal.state in ("settle", "collect"):
            tg = cal.targets[cal.visit["target_id"]]
            gx, gy = tg["x_norm"], tg["y_norm"]
        else:
            gx = gy = 0.5
        res = make_result(gx, gy, posture_fn(t, cal), valid_fn(t, cal), rng=rng)
        cal.step(t, res, SPEEDS, i)
        if cal.state == "round_break":
            cal.press_space(t, res)
        t += dt
        i += 1
    return cal


def baseline_monitor(cfg=None):
    cfg = cfg or cp.PostureSettings()
    return cfg, cp.PostureMonitor(cfg, dict(BASE), FW, FH)


class TestPostureMaths(unittest.TestCase):
    def test_deviation_units(self):
        d = cp.deviation(shifted(head_yaw=1.5, face_x=0.065 * 0.5, face_scale=0.065 * 0.10), BASE, FW, FH)
        self.assertAlmostEqual(d["yaw"], 1.5)
        self.assertAlmostEqual(d["move"], 0.5, places=6)          # half an inter-eye distance
        self.assertAlmostEqual(d["scale_pct"], 10.0, places=6)

    def test_limits_are_documented_values(self):
        self.assertEqual(cp.PostureLimits().as_dict(),
                         {"yaw": 2.5, "pitch": 3.0, "roll": 3.0, "move": 0.25, "scale_pct": 5.0})

    def test_missing_head_pose_is_not_a_posture(self):
        self.assertIsNone(cp.posture_of({**BASE, "head_pitch": float("nan")}))


class TestPostureMonitor(unittest.TestCase):
    def feed(self, mon, post, n=10, t0=0.0):
        for k in range(n):
            mon.update(t0 + k / 30, make_result(posture=post))
        return mon.violations()

    def test_stable_posture_accepted(self):
        _, mon = baseline_monitor()
        self.assertEqual(self.feed(mon, shifted(head_yaw=1.0, head_pitch=-2.0, head_roll=1.5)), [])

    def test_excessive_yaw(self):
        _, mon = baseline_monitor()
        self.assertEqual(self.feed(mon, shifted(head_yaw=3.5)), ["yaw"])

    def test_excessive_pitch(self):
        _, mon = baseline_monitor()
        self.assertEqual(self.feed(mon, shifted(head_pitch=-4.0)), ["pitch"])

    def test_excessive_roll(self):
        _, mon = baseline_monitor()
        self.assertEqual(self.feed(mon, shifted(head_roll=3.6)), ["roll"])

    def test_face_movement(self):
        _, mon = baseline_monitor()
        self.assertEqual(self.feed(mon, shifted(face_x=0.065 * 0.4)), ["move"])
        _, mon = baseline_monitor()
        self.assertEqual(self.feed(mon, shifted(face_x=0.065 * 0.1)), [])

    def test_face_scale_change(self):
        _, mon = baseline_monitor()
        self.assertEqual(self.feed(mon, shifted(face_scale=0.065 * 0.08)), ["scale_pct"])   # +8 % closer
        _, mon = baseline_monitor()
        self.assertEqual(self.feed(mon, shifted(face_scale=-0.065 * 0.03)), [])             # -3 % ok

    def test_single_noisy_frame_ignored(self):
        _, mon = baseline_monitor()
        self.feed(mon, BASE, n=10)
        mon.update(1.0, make_result(posture=shifted(head_pitch=12.0)))     # one wild frame
        self.assertEqual(mon.violations(), [])
        self.assertIsNone(mon.out_since)
        mon.update(1.03, make_result(posture=shifted(head_pitch=12.0)))    # two in a row
        self.assertEqual(mon.violations(), [])

    def test_blink_frames_do_not_change_posture(self):
        _, mon = baseline_monitor()
        self.feed(mon, BASE, n=5)
        # blink right after the last valid frame (0.2 s; a frame 0.87 s later would now be
        # STALE by design since the 2026-11-23 freshness fix)
        mon.update(0.2, make_result(posture=shifted(head_yaw=20.0), valid=False))
        self.assertEqual(mon.violations(), [])

    def test_pause_needs_persistence_and_resume_needs_hysteresis(self):
        # The 80 % resume hysteresis is still available as a setting (default 1.0 since
        # 2026-11-22, see test_resume_default_is_green_bars); this test checks that mechanism.
        cfg, mon = baseline_monitor(cp.PostureSettings(resume_factor=0.8))
        t = 0.0
        for _ in range(20):                                  # 0.67 s out of limits: no pause yet
            mon.update(t, make_result(posture=shifted(head_pitch=4.0))); t += 1 / 30
        self.assertFalse(mon.should_pause(t))
        for _ in range(15):                                  # > 1.0 s in total: pause
            mon.update(t, make_result(posture=shifted(head_pitch=4.0))); t += 1 / 30
        self.assertTrue(mon.should_pause(t))
        for _ in range(30):                                  # back to 2.9 deg: inside limit, not inside 80 %
            mon.update(t, make_result(posture=shifted(head_pitch=2.9))); t += 1 / 30
        self.assertFalse(mon.can_resume(t))
        for _ in range(20):                                  # 0.67 s within 80 % of the limits
            mon.update(t, make_result(posture=shifted(head_pitch=1.0))); t += 1 / 30
        self.assertTrue(mon.can_resume(t))

    def test_resume_default_is_green_bars(self):
        """Default: resume once back INSIDE the limit (green bar) for debounce + hold; never
        while outside it."""
        cfg, mon = baseline_monitor()
        self.assertEqual(cfg.resume_factor, 1.0)
        t = 0.0
        for _ in range(40):                                  # 1.3 s outside: paused
            mon.update(t, make_result(posture=shifted(head_pitch=4.0))); t += 1 / 30
        self.assertTrue(mon.should_pause(t))
        t_back = t
        while t < t_back + 1.5:                              # 2.9 deg: inside the 3.0 deg limit
            mon.update(t, make_result(posture=shifted(head_pitch=2.9)))
            if t < t_back + cfg.indicator_debounce_s:
                self.assertFalse(mon.can_resume(t))
            t += 1 / 30
        self.assertTrue(mon.can_resume(t))
        self.assertEqual(mon.violations(), [])


class TestBaseline(unittest.TestCase):
    def test_steady_baseline(self):
        cfg = cp.PostureSettings()
        b = cp.BaselineCapture(cfg, FW, FH)
        st = [b.add(k / 30, make_result(posture=BASE), SPEEDS) for k in range(60)]
        self.assertIn("ready", st)
        self.assertAlmostEqual(b.baseline()["head_pitch"], BASE["head_pitch"], delta=0.05)

    def test_drifting_baseline_is_remeasured(self):
        cfg = cp.PostureSettings()
        b = cp.BaselineCapture(cfg, FW, FH)
        st = [b.add(k / 30, make_result(posture=shifted(head_pitch=0.05 * k)), SPEEDS) for k in range(60)]
        self.assertIn("unstable", st)
        self.assertNotIn("ready", st)


class TestStateMachine(unittest.TestCase):
    def test_stable_session_complete(self):
        cal = simulate(new_cal())
        self.assertEqual(cal.state, "done")
        self.assertEqual(len(cal.rows), 270)
        self.assertEqual(cal.incomplete(), [])
        self.assertEqual(cal.summary()["posture_pauses"], 0)
        self.assertFalse(any(k.startswith("posture") for k in cal.rejects))
        df = pd.DataFrame(cal.rows)
        self.assertTrue((df.groupby(["round_id", "target_id"]).size() == 10).all())

    def test_short_deviation_rejects_samples_without_pause(self):
        def post(t, cal):
            return shifted(head_yaw=4.0) if 20.0 <= t < 20.6 else BASE
        cal = simulate(new_cal(), post)
        self.assertGreater(cal.rejects.get("posture_yaw", 0), 0)
        self.assertEqual(cal.summary()["posture_pauses"], 0)
        self.assertEqual(len(cal.rows), 270)
        # no accepted sample has an out-of-limit filtered posture
        self.assertTrue(all(abs(r["dev_yaw"]) <= 2.5 for r in cal.posture_rows))

    def test_sustained_deviation_pauses_then_resumes(self):
        def post(t, cal):
            return shifted(head_pitch=-6.0) if 30.0 <= t < 34.0 else BASE
        cal = simulate(new_cal(), post)
        ev = [e["event"] for e in cal.events]
        self.assertIn("posture_pause", ev)
        self.assertIn("posture_resumed", ev)
        self.assertEqual(cal.state, "done")
        self.assertEqual(len(cal.rows), 270)
        pause = next(e for e in cal.events if e["event"] == "posture_pause")
        self.assertEqual(pause["violations"], ["pitch"])

    def test_round_break_requires_posture(self):
        cal = new_cal()
        cal.state = "round_break"
        cal.monitor = cp.PostureMonitor(cal.cfg, dict(BASE), FW, FH)
        for k in range(10):
            cal.monitor.update(k / 30, make_result(posture=shifted(face_scale=0.065 * 0.15)))
        self.assertFalse(cal.press_space(1.0, make_result()))
        self.assertEqual(cal.state, "round_break")
        for k in range(10):
            cal.monitor.update(2 + k / 30, make_result(posture=BASE))
        # SPACE right after the green frames (freshness fix 2026-11-23: SPACE 0.7 s after the
        # last frame, with no frames in between, is stale and correctly refused)
        self.assertTrue(cal.press_space(2.4, make_result()))
        self.assertEqual(cal.state, "settle")

    def test_insufficient_samples_retry_then_incomplete(self):
        lost = lambda t, cal: not (cal.state in ("settle", "collect") and cal.visit["target_id"] == 5)
        cal = simulate(new_cal(), valid_fn=lost)
        self.assertEqual(cal.state, "done")
        self.assertEqual(cal.summary()["retries"], 3)            # one retry per round for target 5
        self.assertEqual({(i["round_id"], i["target_id"]) for i in cal.incomplete()}, {(1, 5), (2, 5), (3, 5)})
        q = cp.quality_gate(pd.DataFrame(cal.rows), cal.baseline, compute_loro=False)
        self.assertFalse(q["passed"])
        self.assertTrue(any("samples for every target" in p for p in q["problems"]))

    def test_retry_fills_missing_samples(self):
        # face lost for the first 4 s of collection of target 7 in round 1 only
        state = {"t0": None}

        def valid(t, cal):
            v = cal.visit
            if cal.state == "collect" and v["round_id"] == 1 and v["target_id"] == 7 and not v["retry"]:
                state["t0"] = state["t0"] if state["t0"] is not None else t
                return t - state["t0"] > 5.5
            return True
        cal = simulate(new_cal(), valid_fn=valid)
        self.assertEqual(cal.incomplete(), [])
        self.assertEqual(cal.collected_for(1, 7), 10)
        self.assertEqual(cal.summary()["retries"], 1)

    def test_gate_never_uses_target_coordinates_for_sample_acceptance(self):
        # Identical frames, different target labels -> identical accept/reject decisions.
        a, b = new_cal(seed=1), new_cal(seed=1)
        for t in b.targets.values():
            t["x_px"], t["y_px"] = 0, 0
        simulate(a); simulate(b)
        self.assertEqual(len(a.rows), len(b.rows))
        self.assertEqual(dict(a.rejects), dict(b.rejects))


class TestIndicatorAndRecovery(unittest.TestCase):
    """Debounced posture bars, recovery feedback and their separation from sample acceptance."""
    DT = 1 / 30

    def run_monitor(self, mon, post_fn, t0, t1, rng=None):
        """Feed frames from t0 to t1; returns [(t, raw_violations, shown_zones, can_resume)]."""
        out, t = [], t0
        while t < t1:
            mon.update(t, make_result(posture=post_fn(t), rng=rng))
            out.append((t, mon.violations(), mon.indicator.zones(t), mon.can_resume(t)))
            t += self.DT
        return out, t

    def test_settings_are_consistent(self):
        cfg = cp.PostureSettings()
        self.assertLess(cfg.indicator_debounce_s, cfg.pause_after_s)    # bar turns orange before a pause
        self.assertEqual(cfg.resume_factor, 1.0)                        # green bar == ready (restored UI)
        self.assertEqual(cfg.limits.as_dict(), cp.PostureLimits().as_dict())   # thresholds not loosened

    def test_noise_around_threshold_does_not_flicker(self):
        # 1. The median posture alternates every frame between 2.4 and 2.6 deg yaw (limit 2.5).
        _, mon = baseline_monitor()
        self.run_monitor(mon, lambda t: BASE, 0.0, 1.0)
        rec, _ = self.run_monitor(mon, lambda t: shifted(head_yaw=2.4 if int(t * 30) % 2 else 2.6), 1.0, 4.0)
        raw = [bool(v) for _, v, _, _ in rec]
        shown = [z["yaw"] for _, _, z, _ in rec]
        raw_changes = sum(a != b for a, b in zip(raw, raw[1:]))
        shown_changes = sum(a != b for a, b in zip(shown, shown[1:]))
        self.assertGreater(raw_changes, 30)                  # the strict check really flips
        self.assertLessEqual(shown_changes, 1)               # the bar does not
        self.assertEqual(shown[-1], cp.ZONE_OUT)             # and it settles on the WORSE zone
        # hovering is recognised once half of the last 1.0 s was outside (+ median delay)
        after = int((mon.indicator.window_s + 0.2) * 30)
        self.assertNotIn(cp.ZONE_OK, shown[after:])          # never green while at the limit
        self.assertFalse(any(r for _, _, _, r in rec[after:]))   # and resuming is impossible

    def test_noise_around_green_edge_does_not_flicker(self):
        # optional 80 % zone (resume_factor=0.8): its edge is debounced as well
        _, mon = baseline_monitor(cp.PostureSettings(resume_factor=0.8))
        self.run_monitor(mon, lambda t: BASE, 0.0, 1.0)
        rec, _ = self.run_monitor(mon, lambda t: shifted(head_yaw=1.95 if int(t * 30) % 2 else 2.05), 1.0, 4.0)
        shown = [z["yaw"] for _, _, z, _ in rec]
        self.assertLessEqual(sum(a != b for a, b in zip(shown, shown[1:])), 1)

    def test_brief_disturbance_no_pause_and_countdown_kept(self):
        # 2. A 0.2 s disturbance (e.g. a sneeze) outside the strict limit
        cfg, mon = baseline_monitor()
        self.run_monitor(mon, lambda t: BASE, 0.0, 2.0)
        since = mon.indicator.all_ok_since(2.0)
        rec, t = self.run_monitor(mon, lambda t: shifted(head_yaw=6.0), 2.0, 2.2)
        self.assertTrue(any(v for _, v, _, _ in rec))         # strict check sees it ...
        self.assertTrue(all(z["yaw"] == cp.ZONE_OK for _, _, z, _ in rec))   # ... the bar stays green
        rec, t = self.run_monitor(mon, lambda t: BASE, t, 4.0)
        self.assertFalse(any(mon.should_pause(tt) for tt, *_ in rec))
        self.assertEqual(mon.indicator.all_ok_since(t), since)   # countdown not restarted
        self.assertTrue(mon.can_resume(t))

    def test_brief_disturbance_in_session_no_pause(self):
        # sneeze-like: 0.4 s of wild posture plus 0.2 s without a face, during collection
        def post(t, cal):
            return shifted(head_pitch=8.0, head_yaw=-5.0) if 40.0 <= t < 40.4 else BASE
        cal = simulate(new_cal(), post, valid_fn=lambda t, cal: not (40.4 <= t < 40.6))
        self.assertEqual(cal.summary()["posture_pauses"], 0)
        self.assertEqual(cal.state, "done")
        self.assertEqual(len(cal.rows), 270)

    def _recovery_scenario(self, cfg):
        """Pause (pitch -6 deg, 10-13 s), then 90 % of the pitch limit (13-16 s), then a
        well-centred posture. Returns (statuses during the pause, resume time, cal)."""
        cal = new_cal(cfg)
        rng = np.random.default_rng(5)
        phase = {"stage": "deviate"}

        def post(t):                                     # all within round 1 (no round break)
            if t < 10.0 or phase["stage"] == "done":
                return BASE
            if t < 13.0:
                return shifted(head_pitch=-6.0)
            if t < 16.0:
                return shifted(head_pitch=-2.7)          # 90 % of the 3.0 deg limit
            return shifted(head_pitch=-1.5, head_yaw=1.0)  # 50 % / 40 %: green zone
        t, i, statuses, resumed_at = 0.0, 0, [], None
        cal.press_space(t, make_result(rng=rng))
        while t < 20.0:
            if cal.state in ("settle", "collect"):
                tg = cal.targets[cal.visit["target_id"]]
                gx, gy = tg["x_norm"], tg["y_norm"]
            else:
                gx = gy = 0.5
            was = cal.state
            cal.step(t, make_result(gx, gy, post(t), rng=rng), SPEEDS, i)
            if was == "posture_pause":
                statuses.append((t, cp.recovery_status(cal.monitor, t)["code"]))
                if cal.state != "posture_pause" and resumed_at is None:
                    resumed_at = t
            t += self.DT
            i += 1
        return statuses, resumed_at, cal

    def test_stable_recovery_resumes_default(self):
        # 3. Restored default: back inside the limit (green bar) -> resumes after a bounded
        # delay; accepted samples are still all inside the strict limits.
        statuses, resumed_at, cal = self._recovery_scenario(cp.PostureSettings())
        self.assertIn("outside", {c for tt, c in statuses if tt < 13.0})
        self.assertIsNotNone(resumed_at)
        hold, deb = cal.cfg.resume_hold_s, cal.cfg.indicator_debounce_s
        self.assertGreaterEqual(resumed_at, 13.0 + deb)
        self.assertLess(resumed_at - 13.0, deb + hold + 0.2)    # bounded, predictable delay
        self.assertIn("holding", {c for tt, c in statuses})
        lim = cp.PostureLimits().as_dict()
        self.assertTrue(all(abs(r[f"dev_{k}"]) <= lim[k] for r in cal.posture_rows for k in cp.POSTURE_KEYS))

    def test_stable_recovery_with_80pct_zone(self):
        # Optional resume_factor=0.8: 90 % of the limit is shown as 'recovering' and does not
        # resume; the well-centred posture then resumes after the countdown.
        statuses, resumed_at, cal = self._recovery_scenario(cp.PostureSettings(resume_factor=0.8))
        self.assertIn("outside", {c for tt, c in statuses if tt < 13.0})
        codes_yellow = {c for tt, c in statuses if 14.0 <= tt < 16.0}
        self.assertEqual(codes_yellow, {"recovering"})          # not green, not resuming
        self.assertIsNotNone(resumed_at)
        self.assertGreaterEqual(resumed_at, 16.0)
        hold, deb = cal.cfg.resume_hold_s, cal.cfg.indicator_debounce_s
        self.assertLess(resumed_at - 16.0, deb + hold + 0.2)
        self.assertIn("holding", {c for tt, c in statuses if tt >= 16.0})

    def test_sustained_deviation_pauses_and_bar_red_first(self):
        # 4.
        cfg, mon = baseline_monitor()
        self.run_monitor(mon, lambda t: BASE, 0.0, 1.0)
        rec, _ = self.run_monitor(mon, lambda t: shifted(head_yaw=3.0), 1.0, 3.0)
        t_pause = next(tt for tt, *_ in rec if mon.should_pause(tt) or tt >= 3.0)
        pause_times = [tt for tt, *_ in rec if tt >= 1.0 + cfg.pause_after_s + 0.15]
        self.assertTrue(all(mon.should_pause(tt) for tt in pause_times))
        red_at = next(tt for tt, _, z, _ in rec if z["yaw"] == cp.ZONE_OUT)
        self.assertLess(red_at, 1.0 + cfg.pause_after_s)          # red before the pause
        self.assertLessEqual(t_pause, 3.0)

    def test_samples_never_accepted_outside_strict_limits(self):
        # 5. Posture hovering around the limits with short excursions; the bars are debounced,
        # but every accepted sample's (median) posture must be inside the strict limits.
        rng_p = np.random.default_rng(11)
        lim = cp.PostureLimits().as_dict()

        def post(t, cal):
            if t < 5.0:                                      # steady while the baseline is measured
                return BASE
            wob = math.sin(t * 2.3)
            spike = 1.0 if (int(t * 7) % 23 == 0) else 0.0
            return shifted(head_yaw=2.3 * wob + 1.5 * spike, head_pitch=2.6 * math.sin(t * 1.1),
                           face_scale=0.065 * 0.046 * math.sin(t * 0.7))
        cal = simulate(new_cal(seed=3), post, t_max=600)
        self.assertGreater(len(cal.rows), 50)
        self.assertGreater(sum(v for k, v in cal.rejects.items() if k.startswith("posture")), 0)
        for r in cal.posture_rows:
            for k in cp.POSTURE_KEYS:
                self.assertLessEqual(abs(r[f"dev_{k}"]), lim[k] + 1e-9, (k, r))

    def test_green_bar_during_glitch_still_rejects_sample(self):
        # The indicator never decides sample acceptance.
        cal = new_cal()
        rng = np.random.default_rng(2)
        t, i = 0.0, 0
        cal.press_space(t, make_result(rng=rng))
        while not (cal.state == "collect" and cal.collected >= 3):
            cal.step(t, make_result(posture=BASE, rng=rng), SPEEDS, i); t += self.DT; i += 1
        before_rows, before_rej = len(cal.rows), cal.rejects.get("posture_yaw", 0)
        t_end = t + 0.25
        while t < t_end:                                     # 0.25 s < debounce: bar stays green
            cal.step(t, make_result(posture=shifted(head_yaw=5.0), rng=rng), SPEEDS, i)
            if cal.monitor.violations():
                self.assertEqual(cal.monitor.indicator.zones(t)["yaw"], cp.ZONE_OK)
            t += self.DT; i += 1
        self.assertGreater(cal.rejects.get("posture_yaw", 0), before_rej)
        accepted = cal.posture_rows[before_rows:]
        self.assertTrue(all(abs(r["dev_yaw"]) <= 2.5 for r in accepted))

    def test_status_and_resume_never_contradict(self):
        # Bar colours, status and the actual resume / SPACE decisions agree on every frame,
        # for the restored default and for the optional 80 % zone.
        for cfg, expected in ((cp.PostureSettings(), {"outside", "holding", "ready"}),
                              (cp.PostureSettings(resume_factor=0.8), {"outside", "recovering", "holding", "ready"})):
            _, mon = baseline_monitor(cfg)
            rng = np.random.default_rng(7)
            walk = {"y": 0.0, "p": 0.0}

            def post(t):
                walk["y"] = float(np.clip(walk["y"] + rng.normal(0, 0.25), -4, 4))
                walk["p"] = float(np.clip(walk["p"] + rng.normal(0, 0.25), -5, 5))
                return shifted(head_yaw=walk["y"], head_pitch=walk["p"])
            t, seen = 0.0, set()
            while t < 120.0:
                mon.update(t, make_result(posture=post(t), rng=rng))
                for space in (False, True):
                    st = cp.recovery_status(mon, t, waiting_for_space=space)
                    seen.add(st["code"])
                    all_green = all(z == cp.ZONE_OK for z in st["zones"].values())
                    allowed = mon.ready_for_space(t) if space else mon.can_resume(t)
                    self.assertEqual(st["code"] == "ready", allowed)
                    if allowed:
                        self.assertTrue(all_green and not mon.violations())
                    if not all_green:
                        self.assertFalse(mon.can_resume(t) or mon.ready_for_space(t))
                        self.assertIn(st["code"], ("outside", "recovering"))
                t += self.DT
            self.assertTrue(expected <= seen, (cfg.resume_factor, seen))

    def test_round_break_space_follows_green_bars(self):
        # 7. In a round break SPACE works exactly when every bar is (debounced) green.
        cal = new_cal()
        cal.state = "round_break"
        cal.monitor = cp.PostureMonitor(cal.cfg, dict(BASE), FW, FH)
        rec, t = self.run_monitor(cal.monitor, lambda t: shifted(face_scale=0.065 * 0.07), 0.0, 1.5)   # +7 % > 5 %
        self.assertEqual(cal.monitor.indicator.zones(t)["scale_pct"], cp.ZONE_OUT)
        self.assertFalse(cal.press_space(t, make_result()))
        self.assertEqual(cal.message, "Return to your starting position first (see the bars).")
        rec, t = self.run_monitor(cal.monitor, lambda t: BASE, t, t + 0.2)          # back, bar not green yet
        self.assertEqual(cal.monitor.indicator.zones(t)["scale_pct"], cp.ZONE_OUT)
        self.assertFalse(cal.press_space(t, make_result()))
        rec, t = self.run_monitor(cal.monitor, lambda t: BASE, t, t + 0.4)          # bar green now
        self.assertTrue(all(z == cp.ZONE_OK for z in cal.monitor.indicator.zones(t).values()))
        self.assertTrue(cal.press_space(t, make_result()))
        self.assertEqual(cal.state, "settle")
        # inside the limit (90 % of it) also counts as green, as on the original screen
        cal2 = new_cal()
        cal2.state = "round_break"
        cal2.monitor = cp.PostureMonitor(cal2.cfg, dict(BASE), FW, FH)
        rec, t = self.run_monitor(cal2.monitor, lambda t: shifted(face_scale=0.065 * 0.045), 0.0, 1.0)
        self.assertTrue(cal2.press_space(t, make_result()))

    def test_round_breaks_in_full_session(self):
        cal = simulate(new_cal())
        rounds = [r["round_id"] for r in cal.rows]
        self.assertEqual(rounds, sorted(rounds))                 # rounds strictly in order
        self.assertEqual(sorted(set(rounds)), [1, 2, 3])

    def test_drawing_smoke(self):
        # The live window cannot be opened in tests; the drawing functions must not fail.
        cfg, mon = baseline_monitor()
        self.run_monitor(mon, lambda t: shifted(head_yaw=2.2, face_scale=0.065 * 0.07), 0.0, 1.0)
        canvas = np.zeros((1080, 1920, 3), np.uint8)
        st = cp.recovery_status(mon, 1.0)
        cp._draw_posture_bars(canvas, mon.dev, cfg.limits, 260, 1.0, zones=st["zones"])
        cp._draw_posture_bars(canvas, mon.dev, cfg.limits, 260, 1.0)              # original call form
        cp._draw_posture_bars(canvas, None, cfg.limits, 260, 1.0)
        self.assertFalse(hasattr(cp, "_draw_recovery_status"))                   # restored screen: no countdown
        self.assertGreater(int(canvas.sum()), 0)
        self.assertEqual(cp.recovery_status(None, 0.0)["code"], "unavailable")


class TestQualityGate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.good = simulate(new_cal())
        cls.df = pd.DataFrame(cls.good.rows)

    def test_good_simulated_session_passes(self):
        q = cp.quality_gate(self.df, self.good.baseline)
        self.assertTrue(q["passed"], q["problems"])

    def test_aborted_fails(self):
        q = cp.quality_gate(self.df, self.good.baseline, aborted=True, compute_loro=False)
        self.assertFalse(q["passed"])

    def test_missing_round_fails(self):
        q = cp.quality_gate(self.df[self.df.round_id < 3], self.good.baseline, compute_loro=False)
        self.assertFalse(q["passed"])
        self.assertTrue(any("rounds present" in p for p in q["problems"]))

    def test_non_finite_fails(self):
        d = self.df.copy()
        d.loc[3, "r_v_axis"] = np.nan
        self.assertFalse(cp.quality_gate(d, self.good.baseline, compute_loro=False)["passed"])

    def test_posture_drift_fails(self):
        d = self.df.copy()
        d.loc[d.round_id == 3, "head_pitch"] += 6.0
        q = cp.quality_gate(d, self.good.baseline, compute_loro=False)
        self.assertFalse(q["passed"])
        self.assertTrue(any("drift" in p for p in q["problems"]))

    def test_inconsistent_rounds_fail(self):
        d = self.df.copy()
        rng = np.random.default_rng(3)
        m = d.round_id == 2
        for f in cp.CORE_FEATURES:
            d.loc[m, f] = rng.permutation(d.loc[m, f].to_numpy())
        q = cp.quality_gate(d, self.good.baseline)
        self.assertFalse(q["passed"])

    def test_real_calibrations(self):
        """The bad final-session calibration fails; the consistent Change B calibration passes."""
        bad = pd.read_csv(P / "final_results/sessions/session_20261113_210319/calibration_data_session.csv")
        good = pd.read_csv(P / "phase7_results/change_b/session_20261113_203908/calibration_data_session.csv")
        self.assertFalse(cp.quality_gate(bad, None)["passed"])
        self.assertTrue(cp.quality_gate(good, None)["passed"])


def fake_runner_from(source: str):
    """A calibration 'runner' that writes a given session (instead of using the webcam)."""
    def run(cfg):
        out = Path(cfg.output)
        if source == "simulated_good":
            cal = simulate(new_cal(cp.PostureSettings(rounds=cfg.rounds)))
            cp.save_session(cal, out, {"seed": 1, "simulated": True, "window_rect": [0, 0, SW, SH]}, False, "", 90.0)
        else:                                    # copy of a real calibration (no posture baseline)
            src = P / source
            shutil.copy2(src / cb.CAL_FILENAME, out)
            shutil.copy2(src / "calibration_data_session_meta.json", out.with_name("calibration_data_session_meta.json"))
        return 0
    return run


class TestAppIntegration(unittest.TestCase):
    def setUp(self):
        self.before = set(app.SESSIONS_DIR.glob("session_*"))

    def tearDown(self):
        for d in set(app.SESSIONS_DIR.glob("session_*")) - self.before:
            shutil.rmtree(d, ignore_errors=True)

    def test_settings_keep_validated_procedure(self):
        cfg = app.posture_calibration_settings(app.SESSIONS_DIR / "x")
        ref = cv2cal.Settings()
        for k in cb.FIXED_CAL_SETTINGS:
            self.assertEqual(getattr(cfg, k), getattr(ref, k))
        with self.assertRaises(ValueError):
            app.posture_calibration_settings(P / "elsewhere")

    def test_failed_calibration_prevents_training(self):
        asked = []
        model = app.calibrate_and_train(method="posture", max_attempts=2,
                                        ask=lambda q: asked.append(q) or "n",
                                        runner=fake_runner_from("final_results/sessions/session_20261113_210319"))
        self.assertIsNone(model)
        self.assertEqual(len(asked), 1)                       # the user was offered a repeat
        new = set(app.SESSIONS_DIR.glob("session_*")) - self.before
        self.assertEqual(len(new), 1)
        d = new.pop()
        self.assertFalse((d / cb.MODEL_FILENAME).exists())
        self.assertTrue((d / "posture_quality.md").exists())

    def test_repeat_after_failure(self):
        runs = iter([fake_runner_from("final_results/sessions/session_20261113_210319"),
                     fake_runner_from("simulated_good")])
        model = app.calibrate_and_train(method="posture", max_attempts=3, ask=lambda q: "y",
                                        runner=lambda cfg: next(runs)(cfg))
        self.assertIsNotNone(model)

    def test_successful_calibration_dataset_format_and_training(self):
        model = app.calibrate_and_train(method="posture", runner=fake_runner_from("simulated_good"), ask=lambda q: "n")
        self.assertIsNotNone(model)
        d = model.parent
        self.assertTrue(d.name.endswith("_p1"))
        df = pd.read_csv(d / cb.CAL_FILENAME)
        self.assertEqual(list(df.columns), cv2cal.CSV_COLUMNS)     # same format as calibration_v2
        self.assertEqual(len(df), 270)
        for f in ("posture_samples.csv", "posture_baseline.json", "posture_quality.json",
                  "posture_quality.md", "calibration_quality.json", "verification/report.md"):
            self.assertTrue((d / f).exists(), f)
        ps = pd.read_csv(d / "posture_samples.csv")
        self.assertEqual(len(ps), 270)
        info = cb.check_session_model(model)
        import joblib
        b = joblib.load(model)
        self.assertEqual(b["feature_names"], cb.EXPECTED_FEATURES)
        ref = joblib.load(cb.PHASE5_MODEL)["pipeline"]
        self.assertEqual(repr(b["pipeline"]), repr(ref))           # same architecture/hyperparameters
        self.assertEqual(info["trained_on"], app.rel(d / cb.CAL_FILENAME) if hasattr(app, "rel") else info["trained_on"])

    def test_rollback_to_v2(self):
        with mock.patch.object(app, "calibrate_and_train_v2", return_value="v2-called") as m:
            self.assertEqual(app.calibrate_and_train(method="v2"), "v2-called")
            m.assert_called_once()
        with self.assertRaises(ValueError):
            app.calibrate_and_train(method="other")

    def test_cli_default_and_option(self):
        with mock.patch.object(app, "calibrate_and_train", return_value=None) as m:
            self.assertEqual(app.main([]), 1)
            self.assertEqual(m.call_args.kwargs["method"], "posture")
            app.main(["--calibration", "v2"])
            self.assertEqual(m.call_args.kwargs["method"], "v2")


class TestFourRoundOption(unittest.TestCase):
    """Optional 4-round calibration (--calibration-rounds 4); 3 rounds stays the default."""

    def setUp(self):
        self.before = set(app.SESSIONS_DIR.glob("session_*"))

    def tearDown(self):
        for d in set(app.SESSIONS_DIR.glob("session_*")) - self.before:
            shutil.rmtree(d, ignore_errors=True)

    @staticmethod
    def pair_loro(df):
        """Independent re-computation: train on every pair of rounds, test on the others."""
        import itertools
        import joblib
        from sklearn.base import clone
        ref = joblib.load(P / "phase5_results/gaze_model_v2.pkl")["pipeline"]
        rs = sorted(df.round_id.unique())
        per = {r: [] for r in rs}
        for pair in itertools.combinations(rs, 2):
            tr = df.round_id.isin(pair)
            m = clone(ref).fit(df.loc[tr, cp.MODEL_FEATURES].to_numpy(float),
                               df.loc[tr, ["target_x_norm", "target_y_norm"]].to_numpy(float))
            for r in rs:
                if r in pair:
                    continue
                te = df.round_id == r
                p = m.predict(df.loc[te, cp.MODEL_FEATURES].to_numpy(float)) * [SW - 1, SH - 1]
                per[r].append(float(np.hypot(*(p - df.loc[te, ["target_x_px", "target_y_px"]].to_numpy(float)).T).mean()))
        return float(np.mean([np.mean(v) for v in per.values()]))

    def test_settings(self):
        cfg3 = app.posture_calibration_settings(app.SESSIONS_DIR / "x")
        cfg4 = app.posture_calibration_settings(app.SESSIONS_DIR / "x", rounds=4)
        self.assertEqual((cfg3.rounds, cfg4.rounds), (3, 4))
        for k in cb.FIXED_CAL_SETTINGS:                       # everything else unchanged
            if k != "rounds":
                self.assertEqual(getattr(cfg4, k), getattr(cv2cal.Settings(), k), k)
        with self.assertRaises(ValueError):
            app.posture_calibration_settings(app.SESSIONS_DIR / "x", rounds=5)
        with self.assertRaises(ValueError):
            app.calibrate_and_train(method="v2", rounds=4)    # rollback workflow stays 3 rounds

    def test_cli(self):
        with mock.patch.object(app, "calibrate_and_train", return_value=None) as m:
            app.main([])
            self.assertEqual(m.call_args.kwargs["rounds"], 3)
            app.main(["--calibration-rounds", "4"])
            self.assertEqual(m.call_args.kwargs["rounds"], 4)
        with self.assertRaises(SystemExit):
            app.main(["--calibration-rounds", "5"])

    def test_three_round_gate_loro_unchanged(self):
        df = pd.read_csv(P / "phase7_results/change_b/session_20261113_203908/calibration_data_session.csv")
        loro, folds = cp._loro_px(df, SW, SH)
        self.assertAlmostEqual(loro, 89.15275474535095, places=6)    # value recorded in the Change B model
        self.assertAlmostEqual(loro, self.pair_loro(df), places=6)

    def test_four_round_session_and_gate(self):
        cal = simulate(new_cal(cp.PostureSettings(rounds=4)))
        self.assertEqual(cal.state, "done")
        df = pd.DataFrame(cal.rows)
        self.assertEqual(sorted(df.round_id.unique()), [1, 2, 3, 4])
        self.assertEqual(len(df), 360)
        self.assertTrue((df.groupby(["round_id", "target_id"]).size() == 10).all())
        q = cp.quality_gate(df, cal.baseline, gate=cp.GateSettings(rounds=4))
        self.assertTrue(q["passed"], q["problems"])
        self.assertAlmostEqual(q["loro_px"], self.pair_loro(df), places=6)   # trained on 2 rounds
        self.assertFalse(cp.quality_gate(df, cal.baseline, compute_loro=False)["passed"])   # 3-round gate: wrong count

    def test_app_four_round_end_to_end(self):
        model = app.calibrate_and_train(method="posture", rounds=4, runner=fake_runner_from("simulated_good"),
                                        ask=lambda q: "n")
        self.assertIsNotNone(model)
        d = model.parent
        df = pd.read_csv(d / cb.CAL_FILENAME)
        self.assertEqual(sorted(df.round_id.unique()), [1, 2, 3, 4])
        import json
        q = json.loads((d / "posture_quality.json").read_text(encoding="utf-8"))
        self.assertTrue(q["passed"])
        self.assertEqual(q["gate"]["rounds"], 4)                 # gate read the round count from the session


@unittest.skipUnless(__import__("os").environ.get("GAZE_TEST_WEBCAM") == "1", "set GAZE_TEST_WEBCAM=1 (needs a face in front of the webcam)")
class TestWebcamPosture(unittest.TestCase):
    def test_real_frames_baseline_and_monitor(self):
        """Real webcam frames -> MediaPipe -> baseline capture -> posture monitor (no window)."""
        import time
        cfg = cp.PostureSettings()
        cap = ef.open_camera(0)
        fw, fh = int(cap.get(3)), int(cap.get(4))
        base_cap, mon, motion = cp.BaselineCapture(cfg, fw, fh), None, cv2cal.MotionMonitor()
        n_valid, devs = 0, []
        try:
            with ef.FaceFeatureProcessor() as proc:
                t_end = time.perf_counter() + 6.0
                while time.perf_counter() < t_end:
                    ok, frame = cap.read()
                    if not ok:
                        continue
                    now = time.perf_counter()
                    res = proc.process(frame)
                    speeds = motion.update(now, res, fw, fh)
                    n_valid += bool(res.valid)
                    if mon is None:
                        if base_cap.add(now, res, speeds) == "ready":
                            mon = cp.PostureMonitor(cfg, base_cap.baseline(), fw, fh)
                    else:
                        d = mon.update(now, res)
                        if d:
                            devs.append(d)
        finally:
            cap.release()
        print(f"\nwebcam: {n_valid} valid frames; baseline {'set' if mon else 'NOT set'}; "
              f"{len(devs)} monitored frames; max |dev| " +
              (str({k: round(max(abs(d[k]) for d in devs), 2) for k in cp.POSTURE_KEYS}) if devs else "-"))
        self.assertGreater(n_valid, 30)
        self.assertIsNotNone(mon, "baseline was never steady")
        self.assertGreater(len(devs), 10)


class TestLiveFunctionMetadata(unittest.TestCase):
    def test_live_calibration_records_window_rect_for_verifier(self):
        import inspect
        src = inspect.getsource(cp.run_posture_calibration)
        self.assertIn("getWindowImageRect", src)
        self.assertIn('"window_rect"', src)


class TestProtected(unittest.TestCase):
    def test_existing_files_unchanged(self):
        for relpath, h in PROTECTED.items():
            self.assertEqual(md5(P / relpath), h, relpath)


if __name__ == "__main__":
    unittest.main()
