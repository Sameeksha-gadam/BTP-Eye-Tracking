"""Regression tests for stale posture readings in P1 calibration.
Run from the project directory after installing the patched calibration_posture.py:
    python -m unittest -v test_posture_freshness
"""
from types import SimpleNamespace
import unittest

import calibration_posture as cp

BASE = {
    "head_yaw": 0.0, "head_pitch": 0.0, "head_roll": 0.0,
    "face_x": 0.5, "face_y": 0.5, "face_scale": 0.1,
}


def frame(valid=True, pitch=0.0):
    features = dict(BASE)
    features["head_pitch"] = pitch
    return SimpleNamespace(valid=valid, features=features)


class TestPostureFreshness(unittest.TestCase):
    def setUp(self):
        self.cfg = cp.PostureSettings()
        self.monitor = cp.PostureMonitor(self.cfg, dict(BASE), 640, 480)

    def feed(self, start, count, valid=True, pitch=0.0):
        for i in range(count):
            t = start + i / 30
            self.monitor.update(t, frame(valid=valid, pitch=pitch))
        return start + (count - 1) / 30

    def test_stale_green_is_not_ready_after_face_loss(self):
        t = self.feed(0.0, 10)
        self.assertTrue(self.monitor.ready_for_space(t))
        t = self.feed(10 / 30, 20, valid=False)
        self.assertFalse(self.monitor.has_fresh_posture(t))
        self.assertFalse(self.monitor.ready_for_space(t))
        self.assertFalse(self.monitor.can_resume(t))
        self.assertEqual(self.monitor.indicator.shown, {})

    def test_resume_hold_restarts_when_face_returns(self):
        self.feed(0.0, 10)
        t = self.feed(10 / 30, 20, valid=False)
        self.monitor.update(t + 1 / 30, frame())
        t = t + 1 / 30
        self.assertTrue(self.monitor.has_fresh_posture(t))
        self.assertFalse(self.monitor.can_resume(t))
        t = self.feed(t + 1 / 30, 20)
        self.assertTrue(self.monitor.can_resume(t))

    def test_face_loss_does_not_trigger_pause_from_old_outlier(self):
        t = self.feed(0.0, 5, pitch=8.0)
        self.assertIsNotNone(self.monitor.out_since)
        t = self.feed(t + 1 / 30, 25, valid=False)
        self.assertFalse(self.monitor.should_pause(t))
        self.assertIsNone(self.monitor.out_since)


# ----------------------------------------------------------------------------------------
# Additional freshness tests (2026-11-23). They use the realistic simulated frames of
# test_calibration_posture (eye features + noisy posture) and the full state machine.
import numpy as np                       # noqa: E402
import test_calibration_posture as tcp   # noqa: E402  (helpers only; its tests are not collected here)

DT = 1 / 30


class TestFreshnessDetails(unittest.TestCase):
    def setUp(self):
        self.cfg, self.mon = tcp.baseline_monitor()
        self.rng = np.random.default_rng(3)

    def go(self, t0, t1, post=None, valid=True):
        t = t0
        while t < t1 - 1e-9:
            self.mon.update(t, tcp.make_result(posture=post or tcp.BASE, valid=valid, rng=self.rng))
            t += DT
        return t - DT

    def test_timeout_default_and_saved(self):
        self.assertEqual(cp.PostureSettings().posture_valid_timeout_s, 0.5)
        self.assertLess(cp.PostureSettings().posture_valid_timeout_s, cp.PostureSettings().pause_after_s)

    def test_normal_blink_keeps_green_and_readiness(self):
        t = self.go(0.0, 1.0)
        since = self.mon.indicator.all_ok_since(t)
        self.assertTrue(self.mon.ready_for_space(t))
        t = self.go(t + DT, t + DT + 0.2, valid=False)            # 0.2 s blink (typical)
        self.assertTrue(self.mon.has_fresh_posture(t))
        self.assertTrue(self.mon.ready_for_space(t))                # no flicker, SPACE still works
        self.assertIsNotNone(self.mon.dev)                          # bars stay visible
        t = self.go(t + DT, t + DT + 0.1)
        self.assertEqual(self.mon.indicator.all_ok_since(t), since)  # resume hold NOT restarted

    def test_invalid_frames_are_not_fed_to_indicator(self):
        t = self.go(0.0, 0.5)
        hist = {k: len(v) for k, v in self.mon.indicator._hist.items()}
        self.go(t + DT, t + DT + 0.3, valid=False)
        self.assertEqual({k: len(v) for k, v in self.mon.indicator._hist.items()}, hist)

    def test_returning_posture_not_mixed_with_old_frames(self):
        t = self.go(0.0, 0.5, post=tcp.shifted(head_pitch=8.0))    # out of limits before the loss
        t = self.go(t + DT, t + DT + 1.0, valid=False)             # face lost 1 s -> stale
        self.assertIsNone(self.mon.dev)
        self.assertEqual(len(self.mon.window), 0)
        self.mon.update(t + DT, tcp.make_result(posture=tcp.BASE, rng=self.rng))
        self.assertLess(abs(self.mon.dev["pitch"]), 0.5)       # old median would give ~8 deg
        self.assertEqual(self.mon.violations(), [])

    def test_pause_still_triggers_across_short_blink(self):
        out = tcp.shifted(head_pitch=8.0)
        t = self.go(0.0, 0.6, post=out)
        t = self.go(t + DT, t + DT + 0.2, valid=False)             # short blink: still fresh
        self.assertFalse(self.mon.should_pause(t))
        t = self.go(t + DT, t + DT + 0.3, post=out)
        self.assertTrue(self.mon.should_pause(t))                   # 1 s after going out, as before

    def test_stale_progress_and_status(self):
        t = self.go(0.0, 1.0)
        t = self.go(t + DT, t + DT + 0.8, valid=False)
        self.assertEqual(self.mon.resume_progress(t), 0.0)
        self.assertEqual(cp.recovery_status(self.mon, t)["code"], "unavailable")
        self.assertEqual(self.mon.violations(), ["unavailable"])

    def test_space_needs_fresh_frames_after_face_returns(self):
        t = self.go(0.0, 1.0)
        t = self.go(t + DT, t + DT + 1.0, valid=False)
        t = self.go(t + DT, t + DT + 0.1)                          # 3 fresh frames
        self.assertFalse(self.mon.ready_for_space(t))
        t = self.go(t + DT, t + DT + 0.3)
        self.assertTrue(self.mon.ready_for_space(t))


class TestFreshnessStateMachine(unittest.TestCase):
    def test_round_break_space_rejected_while_face_lost(self):
        cal = tcp.new_cal()
        cal.state = "round_break"
        cal.monitor = cp.PostureMonitor(cal.cfg, dict(tcp.BASE), tcp.FW, tcp.FH)
        rng, t = np.random.default_rng(5), 0.0
        while t < 1.0:
            cal.step(t, tcp.make_result(rng=rng), tcp.SPEEDS); t += DT
        lost = tcp.make_result(valid=False, rng=rng)
        while t < 2.0:
            cal.step(t, lost, tcp.SPEEDS); t += DT
        self.assertFalse(cal.press_space(t, lost))
        self.assertEqual(cal.state, "round_break")
        while t < 2.5:
            cal.step(t, tcp.make_result(rng=rng), tcp.SPEEDS); t += DT
        self.assertTrue(cal.press_space(t, tcp.make_result(rng=rng)))

    def test_pause_does_not_resume_on_stale_green(self):
        cal = tcp.new_cal()
        cal.state = "posture_pause"
        cal.monitor = cp.PostureMonitor(cal.cfg, dict(tcp.BASE), tcp.FW, tcp.FH)
        rng, t = np.random.default_rng(6), 0.0
        while t < 0.4:                                   # green but hold (0.5 s) not reached
            cal.step(t, tcp.make_result(rng=rng), tcp.SPEEDS); t += DT
        lost = tcp.make_result(valid=False, rng=rng)
        while t < 2.0:                                   # stale old green must not finish the hold
            cal.step(t, lost, tcp.SPEEDS); t += DT
            self.assertEqual(cal.state, "posture_pause")
        start = t
        while cal.state == "posture_pause" and t < 5.0:
            cal.step(t, tcp.make_result(rng=rng), tcp.SPEEDS); t += DT
        self.assertGreaterEqual(t - start, cal.cfg.resume_hold_s)   # hold restarted after return

    def test_session_with_frequent_blinks_is_not_frustrating(self):
        # A 0.2 s blink every 2.5 s: no pause, complete balanced data.
        cal = tcp.simulate(tcp.new_cal(), valid_fn=lambda t, cal: (t % 2.5) > 0.2)
        self.assertEqual(cal.state, "done")
        self.assertEqual(cal.summary()["posture_pauses"], 0)
        self.assertEqual(cal.incomplete(), [])

    def test_session_with_face_losses_completes(self):
        # 1 s face loss every 12 s: no false pauses, calibration still completes.
        cal = tcp.simulate(tcp.new_cal(), valid_fn=lambda t, cal: (t % 12.0) > 1.0)
        self.assertEqual(cal.state, "done")
        self.assertEqual(cal.summary()["posture_pauses"], 0)
        self.assertEqual(cal.incomplete(), [])


if __name__ == "__main__":
    unittest.main()
