"""
test_phase7_change_a.py
=======================

Tests for Phase 7 Change A (extra logging + steady-fixation analysis).

    python -m unittest -v test_phase7_change_a

Opt-in live test (opens the webcam for about 6 s, no window):
    PowerShell: $env:GAZE_TEST_WEBCAM=1; python -m unittest -v test_phase7_change_a
"""

import hashlib
import math
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import eye_features as ef
import gaze_runtime as gr
import phase7_change_a_analysis as an
import phase7_instrumentation as p7
from calibration_v2 import Settings

P = ef.PROJECT_DIR
W, H = 1920, 1080
# MD5 of files that Change A must NOT modify (recorded before Change A).
PROTECTED = {
    "eye_features.py": "37a6a8b1e8758859fc8356366f609398",
    "calibration_v2.py": "a1e428f8a17ee9a0a0f4ec7da4ee249e",
    "gaze_runtime.py": "a33a58912e269eb44fbd6306238f4047",
    "realtime_gaze_tracking.py": "44ada6b6647bdccbd5bc367203162205",  # 2026-11-25 webcam preview + gaze panel (user request); previous c535aba7..., backup accuracy_improvement/before_webcam_preview/
    "screen_utils.py": "5ac2dddbf3eb2ad0bfd453ac8fe5367c",
    "calibration_data.csv": "8bc65105829f172163171a2aecd31e29",
    "calibration_data_v2.csv": "eca61772ca079dd7392d6b32e8037971",
    "gaze_model.pkl": "f67d0a7130297433a06d19b2379f7103",
    "phase5_results/gaze_model_v2.pkl": "7da6b62665e4d67e8c28f87450109d55",
    "phase6_results/evaluate_20261113_195848/tracking_log.csv": "19a49449b9633462353b6bef6691e157",
}

_PRED = None


def predictor():
    global _PRED
    if _PRED is None:
        _PRED = gr.GazePredictor()
    return _PRED


CAL_ROW = pd.read_csv(P / "calibration_data_v2.csv").iloc[0]


def result(frame_size=(1280, 720), **over):
    f = {n: float(CAL_ROW[n]) for n in ef.ALL_FEATURE_NAMES}
    f.update(over)
    r = ef.FeatureResult(True, "ok", f)
    if frame_size:
        r.frame_size = frame_size
    return r


class TestSettingsAndClasses(unittest.TestCase):
    def test_thresholds_are_the_calibration_ones(self):
        s = p7.calibration_motion_settings()
        self.assertEqual((s.max_face_speed, s.max_head_speed, s.max_eye_speed), (0.6, 20.0, 0.6))

    def test_processor_records_frame_size_and_same_result(self):
        frame = np.zeros((480, 640, 3), np.uint8)
        with p7.InstrumentedFeatureProcessor() as proc:
            r = proc.process(frame)
        self.assertEqual(r.reason, "no_face")
        self.assertEqual(r.frame_size, (640, 480))

    def test_context_manager_restores_originals(self):
        import realtime_gaze_tracking as rgt
        before = (ef.FaceFeatureProcessor, rgt.GazeTracker, rgt.GazeLogger, rgt.RESULTS_DIR)
        with tempfile.TemporaryDirectory() as d:
            with p7.instrumented(results_dir=Path(d)):
                self.assertIs(ef.FaceFeatureProcessor, p7.InstrumentedFeatureProcessor)
                self.assertIs(rgt.GazeTracker, p7.InstrumentedTracker)
                self.assertIs(rgt.GazeLogger, p7.InstrumentedLogger)
                self.assertEqual(rgt.RESULTS_DIR, Path(d))
            try:
                with p7.instrumented(results_dir=Path(d)):
                    raise RuntimeError("boom")
            except RuntimeError:
                pass
        self.assertEqual((ef.FaceFeatureProcessor, rgt.GazeTracker, rgt.GazeLogger, rgt.RESULTS_DIR), before)


class TestInstrumentedTracker(unittest.TestCase):
    def make(self):
        return (p7.InstrumentedTracker(predictor(), W, H, gr.EMASmoother(alpha=0.3)),
                gr.GazeTracker(predictor(), W, H, gr.EMASmoother(alpha=0.3)))

    def test_predictions_identical_to_phase6_tracker(self):
        inst, plain = self.make()
        for i in range(40):
            r = result(r_h_ratio=float(CAL_ROW.r_h_ratio) + 0.001 * i)
            a, b = inst.step(r, i / 30), plain.step(r, i / 30)
            for k in ("status", "valid", "raw_x_px", "raw_y_px", "smooth_x_px", "smooth_y_px",
                      "display_x_px", "display_y_px", "clamped", "stale", "out_of_range"):
                self.assertEqual(getattr(a, k), getattr(b, k), k)

    def test_head_values_copied_from_feature_result(self):
        inst, _ = self.make()
        s = inst.step(result(), 0.0)
        for c in p7.HEAD_COLUMNS:
            self.assertEqual(s.p7[c], float(CAL_ROW[c]))
        self.assertEqual((s.p7["frame_w"], s.p7["frame_h"]), (1280, 720))

    def test_warmup_then_steady(self):
        inst, _ = self.make()
        verdicts = [inst.step(result(), i / 30).p7["motion_verdict"] for i in range(20)]
        self.assertEqual(verdicts[0], "motion_warmup")
        self.assertEqual(verdicts[-1], "ok")
        s = inst.step(result(), 20 / 30)
        self.assertTrue(s.p7["steady"])
        self.assertAlmostEqual(s.p7["head_speed"], 0.0)

    def test_head_turning_and_eye_moving(self):
        inst, _ = self.make()
        for i in range(20):
            s = inst.step(result(head_yaw=float(CAL_ROW.head_yaw) + 2.0 * i), i / 30)  # 60 deg/s
        self.assertEqual(s.p7["motion_verdict"], "head_moving")
        self.assertAlmostEqual(s.p7["head_speed"], 60.0, places=6)
        inst, _ = self.make()
        for i in range(20):
            h = float(CAL_ROW.r_h_ratio) + 0.04 * i
            s = inst.step(result(r_h_ratio=h, l_h_ratio=float(CAL_ROW.l_h_ratio) + 0.04 * i), i / 30)
        self.assertEqual(s.p7["motion_verdict"], "eye_moving")

    def test_matches_calibration_motion_monitor_exactly(self):
        from calibration_v2 import MotionMonitor, check_sample
        inst, _ = self.make()
        ref, cfg = MotionMonitor(), Settings()
        rng = np.random.default_rng(1)
        for i in range(60):
            r = result(face_x=float(CAL_ROW.face_x) + rng.normal(0, 0.002),
                       head_pitch=float(CAL_ROW.head_pitch) + rng.normal(0, 0.5))
            s = inst.step(r, i / 30)
            sp = ref.update(i / 30, r, 1280, 720)
            self.assertEqual(s.p7["motion_verdict"], check_sample(r, sp, cfg))
            if sp:
                self.assertEqual(s.p7["face_speed"], sp["face_speed"])

    def test_invalid_frames(self):
        inst, _ = self.make()
        s = inst.step(ef.FeatureResult(False, "blink"), 0.0)
        self.assertEqual(s.p7["motion_verdict"], "blink")
        self.assertFalse(s.p7["steady"])
        self.assertTrue(all(math.isnan(s.p7[c]) for c in p7.HEAD_COLUMNS + p7.MOTION_COLUMNS))
        s = inst.step(ef.FeatureResult(False, "camera_error"), 0.1)   # no frame size
        self.assertEqual(s.p7["motion_verdict"], "camera_error")
        self.assertTrue(math.isnan(s.p7["frame_w"]))

    def test_blink_frame_keeps_head_values_but_is_not_steady(self):
        inst, _ = self.make()
        r = result()
        blink = ef.FeatureResult(False, "blink", dict(r.features))
        blink.frame_size = (1280, 720)
        s = inst.step(blink, 0.0)
        self.assertFalse(s.valid)
        self.assertEqual(s.p7["motion_verdict"], "blink")
        self.assertFalse(s.p7["steady"])
        self.assertEqual(s.p7["head_pitch"], float(CAL_ROW.head_pitch))
        self.assertTrue(math.isnan(s.p7["head_speed"]))       # MotionMonitor ignores invalid frames

    def test_missing_frame_size_never_counts_as_steady(self):
        inst, _ = self.make()
        for i in range(20):
            s = inst.step(result(frame_size=None), i / 30)
        self.assertEqual(s.p7["motion_verdict"], "motion_warmup")


class TestLogger(unittest.TestCase):
    def test_phase6_columns_kept_and_extra_columns_written(self):
        inst = p7.InstrumentedTracker(predictor(), W, H)
        extra = ["phase", "target_id"]
        with tempfile.TemporaryDirectory() as d:
            lg = p7.InstrumentedLogger(Path(d) / "log.csv", predictor().feature_names, extra)
            ref = gr.GazeLogger(Path(d) / "ref.csv", predictor().feature_names, extra)
            for i in range(25):
                s = inst.step(result(), i / 30)
                lg.write(s, i, 30.0, {"phase": "collect", "target_id": 5})
            lg.close()
            ref.close()
            df = pd.read_csv(Path(d) / "log.csv")
            ref_cols = list(pd.read_csv(Path(d) / "ref.csv").columns)
        self.assertEqual(list(df.columns)[:len(ref_cols) - 8], ref_cols[:len(ref_cols) - 8])
        for c in p7.EXTRA_COLUMNS + predictor().feature_names:
            self.assertIn(c, df.columns)
        self.assertEqual(df.motion_verdict.iloc[0], "motion_warmup")
        self.assertEqual(df.motion_verdict.iloc[-1], "ok")
        self.assertAlmostEqual(df.face_scale.iloc[-1], float(CAL_ROW.face_scale))


def synthetic_log(path: Path):
    """2 visits x 10 COLLECT frames with known errors; 4 frames non-steady."""
    rows = []
    for v, (tx, ty, ttype) in enumerate([(192, 108, "calibrated"), (1343, 755, "novel")], start=1):
        for k in range(10):
            moving = v == 1 and k < 4
            off = (100, 0) if moving else (30, 40)
            rows.append({"phase": "collect", "valid": True, "status": "tracking", "visit_id": v,
                         "round_id": 1, "target_id": v, "target_type": ttype, "target_x_px": tx, "target_y_px": ty,
                         "raw_x_px": tx + off[0], "raw_y_px": ty + off[1],
                         "smooth_x_px": tx + off[0], "smooth_y_px": ty + off[1], "time_s": v * 3 + k / 30,
                         "head_yaw": 0.1 * k, "head_pitch": -2 + 0.1 * v, "head_roll": 2.0,
                         "face_x": 0.49 + 0.001 * k, "face_y": 0.59 + 0.01 * v, "face_scale": 0.09,
                         "face_speed": 0.01, "head_speed": 30.0 if moving else 0.5, "eye_speed": 0.01,
                         "motion_verdict": "head_moving" if moving else "ok", "steady": not moving,
                         "frame_w": 1280, "frame_h": 720, "clamped": False, "out_of_range": ""})
    rows.append({**rows[-1], "valid": False, "status": "blink", "motion_verdict": "blink", "steady": False})
    rows.append({**rows[-1], "phase": "settle", "status": "tracking", "valid": True, "raw_x_px": 9999})
    pd.DataFrame(rows).to_csv(path, index=False)


class TestAnalysis(unittest.TestCase):
    def test_accounting_and_metrics(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "tracking_log.csv"
            synthetic_log(log)
            m = an.analyse(log, Path(d), screen=(W, H))
            fa = m["frame_accounting"]
            self.assertEqual(fa["collect_frames"], 21)
            self.assertEqual(fa["valid_frames"], 20)
            self.assertEqual(fa["invalid_by_status"], {"blink": 1})
            self.assertEqual(fa["steady_frames_included"], 16)
            self.assertEqual(fa["excluded_by_reason"], {"head_moving": 4})
            self.assertAlmostEqual(m["steady"]["raw"]["all"]["euclid_mean_px"], 50.0)
            self.assertAlmostEqual(m["all_valid"]["raw"]["all"]["euclid_mean_px"], (4 * 100 + 16 * 50) / 20)
            for f in ("change_a_report.md", "change_a_metrics_table.csv", "fig_a1_all_vs_steady.png",
                      "fig_a2_head_vs_error.png", "fig_a3_session_timeline.png"):
                self.assertTrue((Path(d) / f).exists(), f)

    def test_all_valid_metrics_equal_phase6_analysis(self):
        import realtime_gaze_tracking as rgt
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "tracking_log.csv"
            synthetic_log(log)
            m = an.analyse(log, Path(d), screen=(W, H))
            old = rgt.analyse_evaluation(log, W, H, Path(d))
        for kind in ("raw", "smooth"):
            for grp in ("all", "calibrated", "novel"):
                for k, v in old[kind][grp].items():
                    self.assertAlmostEqual(m["all_valid"][kind][grp][k], v, msg=f"{kind}/{grp}/{k}")
            self.assertAlmostEqual(m["all_valid"][kind]["visit_mean_error_px"], old[kind]["visit_mean_error_px"])

    def test_old_phase6_log_is_rejected_clearly(self):
        with self.assertRaises(ValueError):
            an.analyse(P / "phase6_results/evaluate_20261113_195848/tracking_log.csv", Path(tempfile.gettempdir()))


class TestProtectedFiles(unittest.TestCase):
    def test_phase1_to_6_files_unchanged(self):
        for rel, md5 in PROTECTED.items():
            self.assertEqual(hashlib.md5((P / rel).read_bytes()).hexdigest(), md5, rel)


@unittest.skipUnless(os.environ.get("GAZE_TEST_WEBCAM") == "1", "set GAZE_TEST_WEBCAM=1 to run")
class TestLiveInstrumented(unittest.TestCase):
    def test_headless_run_logs_real_measurements(self):
        with tempfile.TemporaryDirectory() as d:
            with p7.instrumented(results_dir=Path(d)) as rgt:
                rgt.main(["--selftest-webcam", "6"])
            log = next(Path(d).glob("selftest_webcam_*/tracking_log.csv"))
            df = pd.read_csv(log)
        v = df[df.valid]
        print(f"\n    frames {len(df)}, valid {len(v)}, verdicts {df.motion_verdict.value_counts().to_dict()}")
        self.assertTrue(set(p7.EXTRA_COLUMNS) <= set(df.columns))
        if len(v):
            self.assertTrue(v.face_scale.notna().all())
            self.assertTrue((v.frame_w == 1280).all())


if __name__ == "__main__":
    unittest.main(verbosity=2)
