"""
test_eye_tracker_app.py
=======================

Tests for the final application (eye_tracker_app.py).

    python -m unittest -v test_eye_tracker_app

Opt-in GUI test (opens the control panel + overlay for about 2 s, no camera):
    PowerShell: $env:GAZE_TEST_GUI=1; python -m unittest -v test_eye_tracker_app

Training tests use a COPY of existing calibration data in a temporary session
folder that is deleted afterwards. They test the workflow, not accuracy.
"""

import hashlib
import json
import math
import os
import shutil
import unittest
from pathlib import Path

import pandas as pd

import eye_features as ef
import eye_tracker_app as app
import gaze_runtime as gr
import phase7_change_b as cb
from test_phase7_change_b import PROTECTED as PROTECTED_B

P = ef.PROJECT_DIR
CB_SESSION = P / "phase7_results/change_b/session_20261113_203908"
PROTECTED = {**PROTECTED_B,
             "phase7_change_b.py": "7227542df56e75d99b452e8a9ae6f049",
             "phase7_results/change_b/session_20261113_203908/calibration_data_session.csv": "e5e13ee20c9b297e185ec123a8bc6ee1",
             "phase7_results/change_b/session_20261113_203908/gaze_model_session.pkl": "2a2ee313c639dcc2a14e9db30eb06a7f",
             "phase7_results/change_b/session_20261113_203908/evaluation/evaluate_20261113_204041/tracking_log.csv": "2780cf45637a6401b0eca09155855883",
             "phase7_results/change_b/session_20261113_203908/comparison/comparison_report.md": "091bcbb41dd1c667551980c1acb45136"}
TEST_SESSION_NAME = "session_99990101_000000_test"


def make_session(name=TEST_SESSION_NAME) -> Path:
    d = app.SESSIONS_DIR / name
    d.mkdir(parents=True)
    shutil.copy2(CB_SESSION / cb.CAL_FILENAME, d / cb.CAL_FILENAME)
    shutil.copy2(CB_SESSION / "calibration_data_session_meta.json", d / "calibration_data_session_meta.json")
    return d


class TestCalibrationStep(unittest.TestCase):
    def test_settings_are_the_validated_procedure(self):
        cfg = app.calibration_settings(app.SESSIONS_DIR / "x")
        orig = json.loads(cb.ORIG_CAL_META.read_text())["settings"]
        for k in cb.FIXED_CAL_SETTINGS:
            self.assertEqual(getattr(cfg, k), orig[k], k)
        self.assertTrue(cfg.output.endswith(cb.CAL_FILENAME))

    def test_output_outside_sessions_refused(self):
        for bad in (P, P / "phase7_results" / "change_b" / "x", P / "phase5_results"):
            with self.assertRaises(ValueError):
                app.calibration_settings(bad)

    def test_quality_gate(self):
        good = {"n_samples": 270, "samples_per_target": {str(i): 30 for i in range(1, 10)}, "missing_values": 0,
                "verification_verdict": "**Verdict: USABLE FOR TRAINING WITH CAUTION**"}
        self.assertEqual(app.quality_problems(good), [])
        self.assertTrue(app.quality_problems({**good, "n_samples": 40}))
        self.assertTrue(app.quality_problems({**good, "samples_per_target": {"1": 30}}))
        self.assertTrue(app.quality_problems({**good, "missing_values": 3}))
        self.assertTrue(app.quality_problems({**good, "verification_verdict": "**Verdict: NOT SUITABLE for training"}))


class TestSessionModels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.session = make_session()
        cls.model = cb.train(cls.session)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.session, ignore_errors=True)

    def test_trained_session_model_is_found_as_latest(self):
        self.assertEqual(app.latest_model(), self.model)
        self.assertIn(self.session, app.list_sessions())

    def test_model_has_exact_features_and_checks_pass(self):
        info = cb.check_session_model(self.model)
        p = gr.GazePredictor(self.model)
        self.assertEqual(p.feature_names, cb.EXPECTED_FEATURES)
        self.assertEqual(info["warnings"], [])

    def test_broken_newer_session_is_skipped(self):
        bad = app.SESSIONS_DIR / "session_99990101_000001_test"
        bad.mkdir()
        try:
            shutil.copy2(self.model, bad / cb.MODEL_FILENAME)        # model without its calibration CSV
            self.assertEqual(app.latest_model(), self.model)
        finally:
            shutil.rmtree(bad, ignore_errors=True)

    def test_comparison_on_real_logs(self):
        # Change B's real evaluation stands in for "this run": the FINAL row must equal Change B's.
        run = sorted(CB_SESSION.glob("evaluation/evaluate_*"))[0]
        out = self.session / "cmp"
        shutil.copytree(run, out)
        app.write_comparison(out, CB_SESSION / cb.CAL_FILENAME, {})
        df = pd.read_csv(out / "final_comparison.csv").set_index("evaluation")
        self.assertEqual(len(df), 4)
        self.assertAlmostEqual(df.loc["FINAL (this run)", "smooth_mean_px"],
                               df.loc["Phase 7 Change B (same-session model)", "smooth_mean_px"])
        self.assertAlmostEqual(df.loc["Phase 6 (original model)", "smooth_mean_px"], 156.39, places=2)
        self.assertTrue((out / "final_evaluation_report.md").exists())


class TestTrackingPieces(unittest.TestCase):
    def test_pausable_logger(self):
        pred = gr.GazePredictor()
        tr = gr.GazeTracker(pred, 1920, 1080)
        d = app.FINAL_DIR / "_test_logger"
        d.mkdir(parents=True, exist_ok=True)
        try:
            lg = app.PausableLogger(d / "log.csv", pred.feature_names)
            r = ef.FeatureResult(False, "no_face")
            lg.write(tr.step(r, 0.0), 1, 30.0)
            lg.paused = True
            lg.write(tr.step(r, 0.1), 2, 30.0)
            lg.paused = False
            lg.write(tr.step(r, 0.2), 3, 30.0)
            lg.close()
            self.assertEqual(list(pd.read_csv(d / "log.csv").frame), [1, 3])
        finally:
            shutil.rmtree(d, ignore_errors=True)

    def test_bad_model_handled_gracefully(self):
        self.assertEqual(app.run_tracking(P / "does_not_exist.pkl"), 1)

    def test_cli_list_and_use_last_without_sessions_message(self):
        self.assertEqual(app.main(["--list"]), 0)


class TestProtectedFiles(unittest.TestCase):
    def test_previous_results_and_code_unchanged(self):
        for relpath, h in PROTECTED.items():
            self.assertEqual(hashlib.md5((P / relpath).read_bytes()).hexdigest(), h, relpath)


def pump(a, seconds=0.2):
    """Let the 15 ms Tk timer run several times (real time must pass)."""
    import time
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        a.root.update()
        time.sleep(0.01)


@unittest.skipUnless(os.environ.get("GAZE_TEST_GUI") == "1", "set GAZE_TEST_GUI=1 to run")
class TestFinalTrackingAppGUI(unittest.TestCase):
    """Real control panel + overlay, driven by a fake worker (no camera)."""

    def test_pause_resume_exit(self):
        import screen_utils
        screen_utils.enable_dpi_awareness()
        sw, sh = screen_utils.get_screen_size()

        class FakeWorker:
            error = None
            camera_size = (1280, 720)

            def __init__(self):
                self.sample = gr.GazeSample(t=0.0, status="tracking", valid=True, raw_x_px=600, raw_y_px=400,
                                            display_x_px=600.0, display_y_px=400.0, latency_ms=15.0, model_ms=1.0)
                self.stopped = False

            @property
            def latest(self):
                return self.sample, 30.0

            def is_alive(self):
                return not self.stopped

            def stop(self):
                self.stopped = True

            def join(self, timeout=None):
                pass

        pred = gr.GazePredictor()
        tracker = gr.GazeTracker(pred, sw, sh)
        worker = FakeWorker()
        App = app.make_app_class()
        a = App(worker, tracker, sw, sh, False, None, None, model_label="test")
        pump(a)
        c = a.overlay.canvas
        self.assertEqual(c.itemcget(a.overlay.dot, "state"), "normal")
        self.assertEqual([round(v) for v in c.coords(a.overlay.dot)], [587, 387, 613, 413])
        self.assertIn("TRACKING", a.status.cget("text"))
        a.toggle_pause()
        pump(a)
        self.assertEqual(c.itemcget(a.overlay.dot, "state"), "hidden")
        self.assertIn("PAUSED", a.status.cget("text"))
        self.assertEqual(a.pause_btn.cget("text"), "Resume (P)")
        a.toggle_pause()
        pump(a)
        self.assertEqual(c.itemcget(a.overlay.dot, "state"), "normal")
        worker.sample = gr.GazeSample(t=1.0, status="no_face", valid=False)       # tracking lost
        pump(a)
        self.assertEqual(c.itemcget(a.overlay.dot, "state"), "hidden")
        self.assertIn("NO FACE", a.status.cget("text"))
        a.quit()
        self.assertTrue(worker.stopped)


if __name__ == "__main__":
    unittest.main(verbosity=2)
